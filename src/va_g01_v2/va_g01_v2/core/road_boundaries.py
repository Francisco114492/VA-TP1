from dataclasses import dataclass
from typing import Optional
import numpy as np
import open3d as o3d


@dataclass
class RoadBoundaries:
    left_points: np.ndarray        # (N, 3) linha esquerda filtrada
    right_points: np.ndarray       # (N, 3) linha direita filtrada
    center_points: np.ndarray      # (N, 3) linha central da via
    raw_left_pts: np.ndarray       # (M, 3) pontos candidatos detetados à esquerda
    raw_right_pts: np.ndarray      # (K, 3) pontos candidatos detetados à direita
    left_coeffs: Optional[np.ndarray] = None
    right_coeffs: Optional[np.ndarray] = None


class PolyKalmanFilter:
    """Filtro de Kalman linear para coeficientes [a, b, c] de y(x) = a*x^2 + b*x + c. (definição da linha da estrada)"""

    def __init__(
        self,
        q_diag=(0.005**2, 0.03**2, 0.10**2),
        r_diag=(0.02**2, 0.12**2, 0.35**2),
        max_coast_frames: int = 10,
        gate_threshold: float = 16.0,
    ):
        self.Q = np.diag(q_diag).astype(np.float64)
        self.R = np.diag(r_diag).astype(np.float64)
        self.max_coast_frames = max_coast_frames
        self.gate_threshold = gate_threshold

        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.missed_frames = 0

    def predict(self):
        if self.x is None:
            return None
        self.P = self.P + self.Q
        return self.x.copy()

    def update(self, z: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if z is None:
            if self.x is None:
                return None
            self.missed_frames += 1
            if self.missed_frames > self.max_coast_frames:
                self.x = None
                self.P = None
                return None
            return self.x.copy()

        if self.x is None:
            self.x = z.astype(np.float64).copy()
            self.P = self.R.copy() * 2.0
            self.missed_frames = 0
            return self.x.copy()

        # Inovação e gating de Mahalanobis (rejeita outliers pontuais)
        nu = z - self.x
        S = self.P + self.R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return self.x.copy()

        mahal_sq = float(nu.T @ S_inv @ nu)
        if mahal_sq > self.gate_threshold and self.missed_frames < self.max_coast_frames:
            self.missed_frames += 1
            return self.x.copy()

        K = self.P @ S_inv
        I_K = np.eye(3) - K
        self.x = self.x + K @ nu
        self.P = I_K @ self.P @ I_K.T + K @ self.R @ K.T
        self.missed_frames = 0
        return self.x.copy()


class RoadBoundaryDetector:
    def __init__(
        self,
        x_min: float = 2.0,
        x_max: float = 12.0,
        slice_step: float = 0.6,
        min_half_width: float = 1.0,
        max_half_width: float = 5.5,
        min_obs_height: float = 0.05,
        max_obs_height: float = 1.80,
        max_curvature: float = 0.06,
        ransac_thresh: float = 0.25,
        max_coast_frames: int = 10,
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.slice_step = slice_step
        self.min_half_width = min_half_width
        self.max_half_width = max_half_width
        self.min_obs_height = min_obs_height
        self.max_obs_height = max_obs_height
        self.max_curvature = max_curvature
        self.ransac_thresh = ransac_thresh

        self.kf_left = PolyKalmanFilter(max_coast_frames=max_coast_frames)
        self.kf_right = PolyKalmanFilter(max_coast_frames=max_coast_frames)
        self.rng = np.random.default_rng(42)

    @staticmethod
    def _eval_poly(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
        return coeffs[0] * x**2 + coeffs[1] * x + coeffs[2]

    @staticmethod
    def _ground_z(x: np.ndarray, y: np.ndarray, plane_model: Optional[np.ndarray]) -> np.ndarray:
        if plane_model is not None and abs(plane_model[2]) > 0.5:
            a, b, c, d = plane_model
            return -(a * x + b * y + d) / c + 0.05
        return np.full_like(x, -0.22, dtype=np.float64)

    def _fit_ridge(self, xs: np.ndarray, ys: np.ndarray, linear_only: bool = False) -> Optional[np.ndarray]:
        if linear_only or len(xs) < 5 or (xs.max() - xs.min()) < 3.0:
            A = np.column_stack([xs, np.ones_like(xs)])
            try:
                bc, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
                return np.array([0.0, bc[0], bc[1]], dtype=np.float64)
            except np.linalg.LinAlgError:
                return None

        A = np.column_stack([xs**2, xs, np.ones_like(xs)])
        reg = np.diag([100.0, 0.0, 0.0])  # amortecimento suave em 'a' para retas ficarem direitas
        try:
            coeffs = np.linalg.solve(A.T @ A + reg, A.T @ ys)
        except np.linalg.LinAlgError:
            return None

        if abs(coeffs[0]) > self.max_curvature:
            return self._fit_ridge(xs, ys, linear_only=True)
        return coeffs

    def _fit_poly_ransac(self, pts_xy: np.ndarray) -> Optional[np.ndarray]:
        n = len(pts_xy)
        if n < 3:
            return None

        xs, ys = pts_xy[:, 0], pts_xy[:, 1]
        if n < 5 or (xs.max() - xs.min()) < 3.0:
            return self._fit_ridge(xs, ys, linear_only=True)

        best_inliers = None
        best_count = 0
        for _ in range(40):
            idx = self.rng.choice(n, 3, replace=False)
            cand = self._fit_ridge(xs[idx], ys[idx], linear_only=False)
            if cand is None:
                continue
            err = np.abs(ys - self._eval_poly(cand, xs))
            inliers = err < self.ransac_thresh
            count = int(np.sum(inliers))
            if count > best_count:
                best_count = count
                best_inliers = inliers

        if best_inliers is None or best_count < 3:
            return None
        return self._fit_ridge(xs[best_inliers], ys[best_inliers])

    def _extract_side_points(self, obs_pts: np.ndarray, center_coeffs: Optional[np.ndarray]):
        left_xy, right_xy = [], []
        edges = np.arange(self.x_min, self.x_max + 1e-6, self.slice_step)

        for x0, x1 in zip(edges[:-1], edges[1:]):
            in_slice = obs_pts[(obs_pts[:, 0] >= x0) & (obs_pts[:, 0] < x1)]
            if len(in_slice) == 0:
                continue

            xm = 0.5 * (x0 + x1)
            yc = float(self._eval_poly(center_coeffs, xm)) if center_coeffs is not None else 0.0

            # Esquerda (+Y): ponto mais próximo do centro da via
            l_mask = (in_slice[:, 1] >= yc + self.min_half_width) & (
                in_slice[:, 1] <= yc + self.max_half_width
            )
            if np.any(l_mask):
                l_pts = in_slice[l_mask]
                idx = int(np.argmin(l_pts[:, 1]))
                left_xy.append([l_pts[idx, 0], l_pts[idx, 1]])

            # Direita (-Y): ponto mais próximo do centro da via
            r_mask = (in_slice[:, 1] <= yc - self.min_half_width) & (
                in_slice[:, 1] >= yc - self.max_half_width
            )
            if np.any(r_mask):
                r_pts = in_slice[r_mask]
                idx = int(np.argmax(r_pts[:, 1]))
                right_xy.append([r_pts[idx, 0], r_pts[idx, 1]])

        return (
            np.asarray(left_xy, dtype=np.float64).reshape(-1, 2),
            np.asarray(right_xy, dtype=np.float64).reshape(-1, 2),
        )

    def detect(
        self,
        non_road_pcd: o3d.geometry.PointCloud,
        plane_model: Optional[np.ndarray] = None,
    ) -> RoadBoundaries:
        # 1. Previsão temporal (KF)
        pred_l = self.kf_left.predict()
        pred_r = self.kf_right.predict()
        prev_center = (
            0.5 * (pred_l + pred_r) if (pred_l is not None and pred_r is not None) else None
        )

        # 2. Filtrar obstáculos na faixa de altura útil (passeios, postes, carros)
        pts = np.asarray(non_road_pcd.points)
        if len(pts) > 0:
            if plane_model is not None and abs(plane_model[2]) > 0.5:
                h = pts @ plane_model[:3] + plane_model[3]
            else:
                h = pts[:, 2] + 0.27
            obs_pts = pts[(h >= self.min_obs_height) & (h <= self.max_obs_height)]
        else:
            obs_pts = np.empty((0, 3), dtype=np.float64)

        # 3. Extrair candidatos laterais e ajustar polinómios
        left_xy, right_xy = self._extract_side_points(obs_pts, prev_center)
        meas_l = self._fit_poly_ransac(left_xy)
        meas_r = self._fit_poly_ransac(right_xy)

        # 4. Atualização KF
        coeffs_l = self.kf_left.update(meas_l)
        coeffs_r = self.kf_right.update(meas_r)

        # 5. Gerar pontos 3D das curvas para visualização
        xs = np.linspace(self.x_min, self.x_max, 25)
        empty = np.empty((0, 3), dtype=np.float64)

        def sample_curve(coeffs):
            if coeffs is None:
                return empty
            ys = self._eval_poly(coeffs, xs)
            zs = self._ground_z(xs, ys, plane_model)
            return np.column_stack([xs, ys, zs])

        left_pts = sample_curve(coeffs_l)
        right_pts = sample_curve(coeffs_r)
        center_pts = (
            sample_curve(0.5 * (coeffs_l + coeffs_r))
            if (coeffs_l is not None and coeffs_r is not None)
            else empty
        )

        def to_3d(xy):
            if len(xy) == 0:
                return empty
            zs = self._ground_z(xy[:, 0], xy[:, 1], plane_model)
            return np.column_stack([xy[:, 0], xy[:, 1], zs])

        return RoadBoundaries(
            left_points=left_pts,
            right_points=right_pts,
            center_points=center_pts,
            raw_left_pts=to_3d(left_xy),
            raw_right_pts=to_3d(right_xy),
            left_coeffs=coeffs_l,
            right_coeffs=coeffs_r,
        )