import numpy as np
import open3d as o3d


class GroundSegmenter:
    def __init__(self, distance_threshold: float = 0.12, num_iterations: int = 150):
        self.distance_threshold = distance_threshold
        self.num_iterations = num_iterations

    def segment(self, pcd: o3d.geometry.PointCloud):
        """Devolve (road_pcd, non_road_pcd, plane_model)."""
        if len(pcd.points) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        plane_model, inliers = pcd.segment_plane(
            distance_threshold=self.distance_threshold,
            ransac_n=3,
            num_iterations=self.num_iterations,
        )

        # Garante que o plano encontrado é aproximadamente horizontal (|nz| > 0.85)
        if abs(plane_model[2]) < 0.85:
            return o3d.geometry.PointCloud(), pcd, None

        road_pcd = pcd.select_by_index(inliers)
        non_road_pcd = pcd.select_by_index(inliers, invert=True)
        return road_pcd, non_road_pcd, np.asarray(plane_model)