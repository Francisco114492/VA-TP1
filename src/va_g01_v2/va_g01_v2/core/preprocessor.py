import numpy as np
import open3d as o3d


class PointCloudPreprocessor:
    def __init__(
        self, x, y, z, roll, pitch, yaw, roi_limits, voxel_size=0.10, ego_box=None
    ):
        self.translation = np.array([x, y, z], dtype=np.float64)
        self.rotation = self._euler_to_matrix(roll, pitch, yaw)
        self.roi = roi_limits  # (x_min, x_max, y_min, y_max, z_min, z_max)
        self.voxel_size = voxel_size
        self.ego_box = ego_box

    @staticmethod
    def _euler_to_matrix(r: float, p: float, y: float) -> np.ndarray:
        cr, sr = np.cos(r), np.sin(r)
        cp, sp = np.cos(p), np.sin(p)
        cy, sy = np.cos(y), np.sin(y)
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )

    def process(self, points: np.ndarray) -> o3d.geometry.PointCloud:
        if points.size == 0:
            return o3d.geometry.PointCloud()

        # 1. Transformar velodyne -> base_link
        pts = points @ self.rotation.T + self.translation

        if self.ego_box is not None:
            ex_min, ex_max, ey_min, ey_max, ez_min, ez_max = self.ego_box
            in_ego = (
                (pts[:, 0] >= ex_min)
                & (pts[:, 0] <= ex_max)
                & (pts[:, 1] >= ey_min)
                & (pts[:, 1] <= ey_max)
                & (pts[:, 2] >= ez_min)
                & (pts[:, 2] <= ez_max)
            )
            pts = pts[~in_ego]

        # 2. Cortar ROI
        x_min, x_max, y_min, y_max, z_min, z_max = self.roi
        mask = (
            (pts[:, 0] >= x_min)
            & (pts[:, 0] <= x_max)
            & (pts[:, 1] >= y_min)
            & (pts[:, 1] <= y_max)
            & (pts[:, 2] >= z_min)
            & (pts[:, 2] <= z_max)
        )
        pts = pts[mask]

        pcd = o3d.geometry.PointCloud()
        if pts.size == 0:
            return pcd

        pcd.points = o3d.utility.Vector3dVector(pts)

        # 3. Voxel downsample
        if self.voxel_size > 0.0:
            pcd = pcd.voxel_down_sample(voxel_size=self.voxel_size)

        return pcd
