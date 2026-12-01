import numpy as np
import open3d as o3d


class GroundSegmenter:
    def __init__(
        self,
        distance_threshold: float = 0.08,
        num_iterations: int = 150,
        z_min: float = -0.70,
        z_max: float = 0.30,
    ):
        self.distance_threshold = distance_threshold
        self.num_iterations = num_iterations
        self.z_min = z_min
        self.z_max = z_max

    def segment(self, pcd: o3d.geometry.PointCloud):
        """Devolve (road_pcd, non_road_pcd, plane_model) com normal nz > 0."""
        if len(pcd.points) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        pts = np.asarray(pcd.points)
        mask = (pts[:, 2] >= self.z_min) & (pts[:, 2] <= self.z_max)
        candidate_indices = np.where(mask)[0]

        if len(candidate_indices) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        candidates = pcd.select_by_index(candidate_indices)

        plane_model, _ = candidates.segment_plane(
            distance_threshold=self.distance_threshold,
            ransac_n=3,
            num_iterations=self.num_iterations,
        )
        plane_model = np.asarray(plane_model, dtype=np.float64)

        norm = np.linalg.norm(plane_model[:3])
        if norm < 1e-6:
            return o3d.geometry.PointCloud(), pcd, None
        plane_model /= norm

        # Garante que a normal do plano aponta sempre para cima (+Z)
        if plane_model[2] < 0.0:
            plane_model = -plane_model

        if plane_model[2] < 0.85:
            return o3d.geometry.PointCloud(), pcd, None

        # Classifica a nuvem completa com o modelo do plano
        signed_distances = pts @ plane_model[:3] + plane_model[3]
        inlier_mask = np.abs(signed_distances) < self.distance_threshold

        road_pcd = pcd.select_by_index(np.where(inlier_mask)[0])
        non_road_pcd = pcd.select_by_index(np.where(~inlier_mask)[0])

        return road_pcd, non_road_pcd, plane_model