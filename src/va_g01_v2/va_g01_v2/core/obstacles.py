from dataclasses import dataclass
from typing import List
import numpy as np
import open3d as o3d


@dataclass
class ObstacleBox:
    id: int
    center: np.ndarray      # (x, y, z) in base_link
    extent: np.ndarray      # (dx, dy, dz) full side lengths (yaw-aligned)
    rotation: np.ndarray    # 3x3 rotation matrix, yaw only (no roll/pitch)
    num_points: int
    distance: float         # horizontal distance of centre to ego origin
    footprint: float        # extent_x * extent_y
    aspect_ratio: float     # height / max(width, depth)
    threat: str             # "high" | "medium" | "low" | "ignore"


class ObstacleDetector:
    """2D DBSCAN clustering + yaw-only boxes + rule-based threat level.

    Clustering is done in the XY plane (Z ignored). This is much more robust
    for a 16-beam Velodyne: poles and car bodies stay connected even when the
    vertical sampling is sparse. Boxes only rotate about Z (yaw) so they do
    not twitch with roll/pitch noise.
    """

    def __init__(
        self,
        eps: float = 0.55,
        min_points: int = 6,
        min_height: float = 0.20,
        # --- threat thresholds (configurable via params.yaml) ---
        ignore_height: float = 0.25,
        large_footprint: float = 8.0,
        large_max_xy: float = 4.0,
        high_threat_dist: float = 15.0,
        high_aspect: float = 2.0,
        high_footprint: float = 2.0,
        medium_threat_dist: float = 20.0,
        medium_min_height: float = 0.70,
        min_points_reliable: int = 8,
    ):
        self.eps = eps
        self.min_points = min_points
        self.min_height = min_height

        self.ignore_height = ignore_height
        self.large_footprint = large_footprint
        self.large_max_xy = large_max_xy
        self.high_threat_dist = high_threat_dist
        self.high_aspect = high_aspect
        self.high_footprint = high_footprint
        self.medium_threat_dist = medium_threat_dist
        self.medium_min_height = medium_min_height
        self.min_points_reliable = min_points_reliable

    def detect(self, pcd: o3d.geometry.PointCloud) -> List[ObstacleBox]:
        pts = np.asarray(pcd.points)
        if len(pts) < self.min_points:
            return []

        # --- 2D clustering (ignore Z) ---------------------------------
        # Project to XY so vertically sparse objects (poles, car sides)
        # still form a single cluster with a VLP-16.
        pts_2d = pts.copy()
        pts_2d[:, 2] = 0.0
        pcd_2d = o3d.geometry.PointCloud()
        pcd_2d.points = o3d.utility.Vector3dVector(pts_2d)

        labels = np.array(
            pcd_2d.cluster_dbscan(
                eps=self.eps,
                min_points=self.min_points,
                print_progress=False,
            )
        )
        max_label = int(labels.max()) if labels.size > 0 else -1
        boxes: List[ObstacleBox] = []

        for cluster_id in range(max_label + 1):
            idx = np.where(labels == cluster_id)[0]
            if len(idx) < self.min_points:
                continue

            cluster_pts = pts[idx]
            center, extent, rotation = self._yaw_only_box(cluster_pts)

            height = float(extent[2])
            if height < self.min_height:
                continue

            max_xy = float(max(extent[0], extent[1]))
            footprint = float(extent[0] * extent[1])
            aspect = height / max(max_xy, 0.05)
            distance = float(np.hypot(center[0], center[1]))
            n_pts = int(len(idx))

            threat = self._classify_threat(
                height=height,
                footprint=footprint,
                max_xy=max_xy,
                aspect=aspect,
                distance=distance,
                num_points=n_pts,
            )

            if threat == "ignore":
                continue

            boxes.append(
                ObstacleBox(
                    id=cluster_id,
                    center=center,
                    extent=extent,
                    rotation=rotation,
                    num_points=n_pts,
                    distance=distance,
                    footprint=footprint,
                    aspect_ratio=aspect,
                    threat=threat,
                )
            )

        return boxes

    @staticmethod
    def _yaw_only_box(points: np.ndarray):
        """Axis-aligned-in-Z box: PCA on XY for yaw, full Z range for height.

        Returns (center, extent, rotation) with rotation = Rz(yaw) only.
        """
        xy = points[:, :2]
        z = points[:, 2]

        # Centre
        cx, cy = xy.mean(axis=0)
        cz = 0.5 * (z.min() + z.max())
        center = np.array([cx, cy, cz], dtype=np.float64)

        # PCA on XY → main axis (yaw)
        if len(xy) >= 2:
            centered = xy - np.array([cx, cy])
            cov = centered.T @ centered / max(len(xy) - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Column with largest eigenvalue
            axis = eigvecs[:, int(np.argmax(eigvals))]
            yaw = float(np.arctan2(axis[1], axis[0]))
        else:
            yaw = 0.0

        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(
            [
                [c, -s, 0.0],
                [s,  c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        # Project XY onto the yaw axes to get side lengths
        # local x =  cos*X + sin*Y
        # local y = -sin*X + cos*Y
        local_x = c * (xy[:, 0] - cx) + s * (xy[:, 1] - cy)
        local_y = -s * (xy[:, 0] - cx) + c * (xy[:, 1] - cy)

        dx = float(local_x.max() - local_x.min()) if len(local_x) else 0.1
        dy = float(local_y.max() - local_y.min()) if len(local_y) else 0.1
        dz = float(z.max() - z.min()) if len(z) else 0.1

        # Avoid degenerate zero-size boxes
        extent = np.array(
            [max(dx, 0.1), max(dy, 0.1), max(dz, 0.1)],
            dtype=np.float64,
        )
        return center, extent, rotation

    def _classify_threat(
        self,
        height: float,
        footprint: float,
        max_xy: float,
        aspect: float,
        distance: float,
        num_points: int,
    ) -> str:
        """Rule-based threat level from pure geometry.

        high   – compact or thin-vertical objects close to the vehicle
        medium – discrete objects of moderate size / distance
        low    – large structures, distant objects, sparse clusters
        ignore – very low clutter
        """
        if height < self.ignore_height:
            return "ignore"

        # Large / elongated structures (walls, big bushes)
        if footprint > self.large_footprint or max_xy > self.large_max_xy:
            return "low"

        # Sparse far clusters → unreliable size, treat as low
        if num_points < self.min_points_reliable and distance > self.high_threat_dist:
            return "low"

        # Near + thin vertical (poles, people, thin trunks) or compact (cars)
        if distance < self.high_threat_dist and (
            aspect > self.high_aspect or footprint < self.high_footprint
        ):
            return "high"

        # Tall enough and not too far → medium (vehicles, bushes)
        if distance < self.medium_threat_dist and height >= self.medium_min_height:
            return "medium"

        return "low"
