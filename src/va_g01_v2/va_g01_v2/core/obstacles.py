from dataclasses import dataclass
from typing import List
import numpy as np
import open3d as o3d


@dataclass
class ObstacleBox:
    id: int
    center: np.ndarray  # (x, y, z)
    extent: np.ndarray  # (dx, dy, dz)
    num_points: int


class ObstacleDetector:
    def __init__(
        self, eps: float = 0.45, min_points: int = 10, min_height: float = 0.20
    ):
        self.eps = eps
        self.min_points = min_points
        self.min_height = min_height

    def detect(self, pcd: o3d.geometry.PointCloud) -> List[ObstacleBox]:
        if len(pcd.points) < self.min_points:
            return []

        labels = np.array(
            pcd.cluster_dbscan(
                eps=self.eps, min_points=self.min_points, print_progress=False
            )
        )
        max_label = int(labels.max()) if labels.size > 0 else -1
        boxes: List[ObstacleBox] = []

        for cluster_id in range(max_label + 1):
            idx = np.where(labels == cluster_id)[0]
            cluster_pcd = pcd.select_by_index(idx)
            aabb = cluster_pcd.get_axis_aligned_bounding_box()
            extent = aabb.get_extent()

            if extent[2] < self.min_height:
                continue

            boxes.append(
                ObstacleBox(
                    id=cluster_id,
                    center=aabb.get_center(),
                    extent=extent,
                    num_points=len(idx),
                )
            )

        return boxes
