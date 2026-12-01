import numpy as np
import open3d as o3d


class GroundSegmenter:
    def __init__(self, distance_threshold: float = 0.12, num_iterations: int = 150, z_min: float = -0.55, z_max: float = 0.15):
        self.distance_threshold = distance_threshold
        self.num_iterations = num_iterations
        self.z_min = z_min
        self.z_max = z_max

    def segment(self, pcd: o3d.geometry.PointCloud):
        """Devolve (road_pcd, non_road_pcd, plane_model)."""
        if len(pcd.points) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        pts = np.asarray(pcd.points)
        # limitar a deteção do chão entre dois planos horizontais cenhecidos (0 e -0.5m)
        mask = (pts[:, 2] >= self.z_min) & (pts[:, 2] <= self.z_max)
        candidate_indices = np.where(mask)[0]

        if len(candidate_indices) < 50:
            return o3d.geometry.PointCloud(), pcd, None

        candidates = pcd.select_by_index(candidate_indices)

        # aplicar ransac nos candidatos entre os dois planos
        plane_model, inliers = candidates.segment_plane(
            distance_threshold=self.distance_threshold,
            ransac_n=3,
            num_iterations=self.num_iterations,
        )

        plane_model = np.asarray(plane_model)

        # garante que o plano encontrado é aproximadamente horizontal (|nz| > 0.85)
        if abs(plane_model[2]) < 0.85:
            return o3d.geometry.PointCloud(), pcd, None

        # classificar a nuvem completa com o modelo do plano, distância = |ax + by + cz + d| / sqrt(a²+b²+c²)
        abc = plane_model[:3]
        d = plane_model[3]
        norm = np.linalg.norm(abc)
        if norm < 1e-6:
            return o3d.geometry.PointCloud(), pcd, None

        distances = np.abs(pts @ abc + d) / norm
        inlier_mask = distances < self.distance_threshold

        road_pcd = pcd.select_by_index(np.where(inlier_mask)[0])
        non_road_pcd = pcd.select_by_index(np.where(~inlier_mask)[0])

        return road_pcd, non_road_pcd, plane_model