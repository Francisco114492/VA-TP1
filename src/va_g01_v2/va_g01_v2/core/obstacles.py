from dataclasses import dataclass
from typing import List, Tuple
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
    yaw: float              # radians, principal axis in XY
    longitudinal: bool      # True if elongated and roughly parallel to X (road direction)


class ObstacleDetector:
    """2D DBSCAN + yaw-only boxes + subdivision of large clusters + threat level.

    Large clusters (walls, dense vegetation) are split into a XY grid so the
    visualisation is not one giant grey box. Elongated clusters whose principal
    axis is nearly parallel to the vehicle X axis are tagged as longitudinal
    (typical of rails, hedges, barriers along the road).
    """

    def __init__(
        self,
        eps: float = 0.55,
        min_points: int = 6,
        min_height: float = 0.20,
        # subdivision of large clusters
        subdivide_max_xy: float = 3.0,
        subdivide_cell: float = 2.0,
        # threat thresholds
        ignore_height: float = 0.25,
        large_footprint: float = 8.0,
        large_max_xy: float = 4.0,
        high_threat_dist: float = 15.0,
        high_aspect: float = 2.0,
        high_footprint: float = 2.0,
        medium_threat_dist: float = 20.0,
        medium_min_height: float = 0.70,
        min_points_reliable: int = 8,
        # longitudinal prior (parallel to vehicle X)
        long_align_deg: float = 25.0,
        long_min_aspect_xy: float = 2.5,
    ):
        self.eps = eps
        self.min_points = min_points
        self.min_height = min_height

        self.subdivide_max_xy = subdivide_max_xy
        self.subdivide_cell = subdivide_cell

        self.ignore_height = ignore_height
        self.large_footprint = large_footprint
        self.large_max_xy = large_max_xy
        self.high_threat_dist = high_threat_dist
        self.high_aspect = high_aspect
        self.high_footprint = high_footprint
        self.medium_threat_dist = medium_threat_dist
        self.medium_min_height = medium_min_height
        self.min_points_reliable = min_points_reliable

        self.long_align_rad = np.deg2rad(long_align_deg)
        self.long_min_aspect_xy = long_min_aspect_xy

    def detect(self, pcd: o3d.geometry.PointCloud) -> List[ObstacleBox]:
        pts = np.asarray(pcd.points)
        if len(pts) < self.min_points:
            return []

        # 2D clustering (ignore Z) — keeps poles / car sides connected on VLP-16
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
        next_id = 0

        for cluster_id in range(max_label + 1):
            idx = np.where(labels == cluster_id)[0]
            if len(idx) < self.min_points:
                continue

            cluster_pts = pts[idx]
            pieces = self._maybe_subdivide(cluster_pts)

            for piece in pieces:
                box = self._make_box(next_id, piece)
                next_id += 1
                if box is not None:
                    boxes.append(box)

        return boxes

    def _maybe_subdivide(self, points: np.ndarray) -> List[np.ndarray]:
        """Split large clusters into a XY grid so boxes stay local."""
        xy = points[:, :2]
        span = xy.max(axis=0) - xy.min(axis=0)
        if float(span.max()) <= self.subdivide_max_xy:
            return [points]

        cell = self.subdivide_cell
        origin = xy.min(axis=0)
        grid_idx = np.floor((xy - origin) / cell).astype(np.int32)

        pieces: List[np.ndarray] = []
        # unique cells
        keys = grid_idx[:, 0] * 100000 + grid_idx[:, 1]
        for key in np.unique(keys):
            mask = keys == key
            if int(mask.sum()) < self.min_points:
                continue
            pieces.append(points[mask])

        return pieces if pieces else [points]

    def _make_box(self, box_id: int, points: np.ndarray) -> ObstacleBox | None:
        center, extent, rotation, yaw = self._yaw_only_box(points)

        height = float(extent[2])
        if height < self.min_height:
            return None

        max_xy = float(max(extent[0], extent[1]))
        min_xy = float(min(extent[0], extent[1]))
        footprint = float(extent[0] * extent[1])
        aspect = height / max(max_xy, 0.05)
        distance = float(np.hypot(center[0], center[1]))
        n_pts = int(len(points))

        # Elongated in XY and principal axis nearly parallel to vehicle X
        xy_aspect = max_xy / max(min_xy, 0.05)
        aligned = abs(self._angle_to_x(yaw)) <= self.long_align_rad
        longitudinal = bool(xy_aspect >= self.long_min_aspect_xy and aligned)

        threat = self._classify_threat(
            height=height,
            footprint=footprint,
            max_xy=max_xy,
            aspect=aspect,
            distance=distance,
            num_points=n_pts,
            longitudinal=longitudinal,
        )
        if threat == "ignore":
            return None

        return ObstacleBox(
            id=box_id,
            center=center,
            extent=extent,
            rotation=rotation,
            num_points=n_pts,
            distance=distance,
            footprint=footprint,
            aspect_ratio=aspect,
            threat=threat,
            yaw=yaw,
            longitudinal=longitudinal,
        )

    @staticmethod
    def _angle_to_x(yaw: float) -> float:
        """Smallest angle between yaw and the X axis (0 or pi)."""
        a = abs(yaw) % np.pi
        return float(min(a, np.pi - a))

    @staticmethod
    def _yaw_only_box(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """PCA on XY → yaw-only box. Returns center, extent, rotation, yaw."""
        xy = points[:, :2]
        z = points[:, 2]

        cx, cy = xy.mean(axis=0)
        cz = 0.5 * (float(z.min()) + float(z.max()))
        center = np.array([cx, cy, cz], dtype=np.float64)

        if len(xy) >= 2:
            centered = xy - np.array([cx, cy])
            cov = centered.T @ centered / max(len(xy) - 1, 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            axis = eigvecs[:, int(np.argmax(eigvals))]
            yaw = float(np.arctan2(axis[1], axis[0]))
        else:
            yaw = 0.0

        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        local_x = c * (xy[:, 0] - cx) + s * (xy[:, 1] - cy)
        local_y = -s * (xy[:, 0] - cx) + c * (xy[:, 1] - cy)

        dx = float(local_x.max() - local_x.min()) if len(local_x) else 0.1
        dy = float(local_y.max() - local_y.min()) if len(local_y) else 0.1
        dz = float(z.max() - z.min()) if len(z) else 0.1

        extent = np.array(
            [max(dx, 0.1), max(dy, 0.1), max(dz, 0.1)],
            dtype=np.float64,
        )
        return center, extent, rotation, yaw

    def _classify_threat(
        self,
        height: float,
        footprint: float,
        max_xy: float,
        aspect: float,
        distance: float,
        num_points: int,
        longitudinal: bool,
    ) -> str:
        if height < self.ignore_height:
            return "ignore"

        # Roadside barriers / rails / hedges along X → keep as low threat
        if longitudinal and max_xy > 2.0:
            return "low"

        if footprint > self.large_footprint or max_xy > self.large_max_xy:
            return "low"

        if num_points < self.min_points_reliable and distance > self.high_threat_dist:
            return "low"

        if distance < self.high_threat_dist and (
            aspect > self.high_aspect or footprint < self.high_footprint
        ):
            return "high"

        if distance < self.medium_threat_dist and height >= self.medium_min_height:
            return "medium"

        return "low"
