import numpy as np
import open3d as o3d


class GroundSegmenter:
    def __init__(
        self,
        distance_threshold: float = 0.08,
        num_iterations: int = 150,
        z_max_candidate: float = 0.25,
    ):
        self.distance_threshold = distance_threshold
        self.num_iterations = num_iterations
        self.z_max_candidate = z_max_candidate

    def segment(self, pcd: o3d.geometry.PointCloud):
        """Devolve (road_pcd, non_road_pcd, plane_model) com normal nz > 0."""
        pts = np.asarray(pcd.points)
        if len(pts) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        cand_idx = np.where(pts[:, 2] <= self.z_max_candidate)[0]
        if len(cand_idx) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        cand_pcd = pcd.select_by_index(cand_idx)
        plane_model, _ = cand_pcd.segment_plane(
            distance_threshold=self.distance_threshold,
            ransac_n=3,
            num_iterations=self.num_iterations,
        )
        plane_model = np.asarray(plane_model, dtype=np.float64)

        if plane_model[2] < 0.0:
            plane_model = -plane_model

        if plane_model[2] < 0.85:
            return o3d.geometry.PointCloud(), pcd, None

        signed_dist = pts @ plane_model[:3] + plane_model[3]
        inliers = np.where(np.abs(signed_dist) <= self.distance_threshold)[0]

        road_pcd = pcd.select_by_index(inliers)
        non_road_pcd = pcd.select_by_index(inliers, invert=True)
        return road_pcd, non_road_pcd, plane_model
