from dataclasses import dataclass
from typing import Optional
import numpy as np
import open3d as o3d


STATE_OK = "ESTRADA_OK"
STATE_ESTIMATED = "MARGEM_ESTIMADA"
STATE_INTERSECTION = "CRUZAMENTO"
STATE_BLOCKED = "BLOQUEADO"


@dataclass
class RoadBoundaries:
    left_points: np.ndarray  # (N, 3) linha esquerda
    right_points: np.ndarray  # (N, 3) linha direita
    center_points: np.ndarray  # (N, 3) linha central
    raw_left_pts: np.ndarray  # (M, 3) candidatos brutos à esquerda
    raw_right_pts: np.ndarray  # (K, 3) candidatos brutos à direita
    state: str = STATE_INTERSECTION
    status_text: str = STATE_INTERSECTION
    road_width: float = 4.5
    left_estimated: bool = False
    right_estimated: bool = False
    left_coeffs: Optional[np.ndarray] = None
    right_coeffs: Optional[np.ndarray] = None


class PolyKalmanFilter:
    """Filtro de Kalman linear para coeficientes [a, b, c] de y(x) = a*x^2 + b*x + c."""

    def __init__(
        self,
        q_diag=(0.015**2, 0.08**2, 0.25**2),
        r_diag=(0.02**2, 0.10**2, 0.30**2),
        max_coast_frames: int = 5,
        gate_threshold: float = 20.0,
    ):
        self.Q = np.diag(q_diag).astype(np.float64)
        self.R = np.diag(r_diag).astype(np.float64)
        self.max_coast_frames = max_coast_frames
        self.gate_threshold = gate_threshold

        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.missed_frames = 0

    def reset(self):
        self.x = None
        self.P = None
        self.missed_frames = 0

    def dampen_curvature(self, factor: float = 0.75):
        if self.x is not None:
            self.x[0] *= factor

    def predict(self) -> Optional[np.ndarray]:
        if self.x is None:
            return None
        # Se está perdido/coasting, inflaciona a incerteza para recuperar rápido
        q_scale = 4.0 if self.missed_frames > 0 else 1.0
        self.P = self.P + self.Q * q_scale
        return self.x.copy()

    def update(self, z: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if z is None:
            if self.x is None:
                return None
            self.missed_frames += 1
            if self.missed_frames > self.max_coast_frames:
                self.reset()
                return None
            return self.x.copy()

        # Novo arranque ou recuperação após cruzamento (>= 2 frames perdidos): agarra logo
        if self.x is None or self.missed_frames >= 2:
            self.x = z.astype(np.float64).copy()
            self.P = self.R.copy() * 2.0
            self.missed_frames = 0
            return self.x.copy()

        # Gating de Mahalanobis apenas quando o rastreio está estável (evita rejeitar nova estrada)
        nu = z - self.x
        S = self.P + self.R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return self.x.copy()

        mahal_sq = float(nu.T @ S_inv @ nu)
        if mahal_sq > self.gate_threshold:
            self.missed_frames += 1
            return self.x.copy()

        # Atualização (forma de Joseph)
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
        default_road_width: float = 4.5,
        min_road_width: float = 2.2,
        max_road_width: float = 8.5,
        block_x_max: float = 5.5,
        block_min_points: int = 15,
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

        self.road_width = default_road_width
        self.min_road_width = min_road_width
        self.max_road_width = max_road_width
        self.block_x_max = block_x_max
        self.block_min_points = block_min_points
        self._blocked_frames = 0

        self.kf_left = PolyKalmanFilter(max_coast_frames=max_coast_frames)
        self.kf_right = PolyKalmanFilter(max_coast_frames=max_coast_frames)
        self.rng = np.random.default_rng(42)

    @staticmethod
    def _eval_poly(coeffs: np.ndarray, x) -> np.ndarray:
        return coeffs[0] * (x**2) + coeffs[1] * x + coeffs[2]

    @staticmethod
    def _ground_z(
        x: np.ndarray, y: np.ndarray, plane_model: Optional[np.ndarray]
    ) -> np.ndarray:
        if plane_model is not None and abs(plane_model[2]) > 0.5:
            a, b, c, d = plane_model
            return -(a * x + b * y + d) / c + 0.05
        return np.full_like(x, -0.22, dtype=np.float64)

    def _fit_ridge(
        self, xs: np.ndarray, ys: np.ndarray, linear_only: bool = False
    ) -> Optional[np.ndarray]:
        if linear_only or len(xs) < 5 or (xs.max() - xs.min()) < 3.0:
            A = np.column_stack([xs, np.ones_like(xs)])
            try:
                bc, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
                return np.array([0.0, bc[0], bc[1]], dtype=np.float64)
            except np.linalg.LinAlgError:
                return None

        A = np.column_stack([xs**2, xs, np.ones_like(xs)])
        reg = np.diag([20.0, 0.0, 0.0])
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

    def _extract_side_points(
        self, obs_pts: np.ndarray, center_coeffs: Optional[np.ndarray]
    ):
        left_xy, right_xy = [], []
        edges = np.arange(self.x_min, self.x_max + 1e-6, self.slice_step)

        for x0, x1 in zip(edges[:-1], edges[1:]):
            in_slice = obs_pts[(obs_pts[:, 0] >= x0) & (obs_pts[:, 0] < x1)]
            if len(in_slice) == 0:
                continue

            xm = 0.5 * (x0 + x1)
            yc = (
                float(self._eval_poly(center_coeffs, xm))
                if center_coeffs is not None
                else 0.0
            )

            l_mask = (in_slice[:, 1] >= yc + self.min_half_width) & (
                in_slice[:, 1] <= yc + self.max_half_width
            )
            if np.any(l_mask):
                l_pts = in_slice[l_mask]
                idx = int(np.argmin(l_pts[:, 1]))
                left_xy.append([l_pts[idx, 0], l_pts[idx, 1]])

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

    def _is_corridor_blocked(self, pts: np.ndarray, heights: np.ndarray) -> bool:
        """Deteta parede, portão ou obstáculo a fechar o corredor frontal."""
        if len(pts) == 0:
            return False
        front_mask = (
            (pts[:, 0] >= 2.5)
            & (pts[:, 0] <= self.block_x_max)
            & (np.abs(pts[:, 1]) <= 1.0)
            & (heights >= 0.25)
            & (heights <= self.max_obs_height)
        )
        return int(np.sum(front_mask)) >= self.block_min_points

    def detect(
        self,
        non_road_pcd: o3d.geometry.PointCloud,
        plane_model: Optional[np.ndarray] = None,
    ) -> RoadBoundaries:
        empty = np.empty((0, 3), dtype=np.float64)

        pts = np.asarray(non_road_pcd.points)
        if len(pts) > 0:
            if plane_model is not None and abs(plane_model[2]) > 0.5:
                heights = pts @ plane_model[:3] + plane_model[3]
            else:
                heights = pts[:, 2] + 0.27
        else:
            heights = np.empty((0,), dtype=np.float64)

        # 1. Verificar se o corredor está bloqueado (ex.: portão / manobra de parede)
        if self._is_corridor_blocked(pts, heights):
            self._blocked_frames += 1
            if self._blocked_frames >= 4:
                self.kf_left.reset()
                self.kf_right.reset()
            return RoadBoundaries(
                left_points=empty,
                right_points=empty,
                center_points=empty,
                raw_left_pts=empty,
                raw_right_pts=empty,
                state=STATE_BLOCKED,
                status_text=f"{STATE_BLOCKED} | corredor frontal obstruído",
                road_width=self.road_width,
            )

        self._blocked_frames = 0

        # 2. Previsão temporal (KF) e centro de referência
        pred_l = self.kf_left.predict()
        pred_r = self.kf_right.predict()
        valid_l = pred_l is not None and self.kf_left.missed_frames == 0
        valid_r = pred_r is not None and self.kf_right.missed_frames == 0

        if valid_l and valid_r:
            prev_center = 0.5 * (pred_l + pred_r)
        elif valid_l:
            prev_center = pred_l.copy()
            prev_center[2] -= 0.5 * self.road_width
        elif valid_r:
            prev_center = pred_r.copy()
            prev_center[2] += 0.5 * self.road_width
        else:
            prev_center = None

        # 3. Filtrar obstáculos na faixa de altura útil e extrair margens
        obs_pts = (
            pts[(heights >= self.min_obs_height) & (heights <= self.max_obs_height)]
            if len(pts) > 0
            else empty
        )
        left_xy, right_xy = self._extract_side_points(obs_pts, prev_center)
        meas_l = self._fit_poly_ransac(left_xy)
        meas_r = self._fit_poly_ransac(right_xy)

        # 4. Sanidade da largura medida em x_ref = 5.0 m
        x_ref = min(5.0, 0.5 * (self.x_min + self.x_max))
        if meas_l is not None and meas_r is not None:
            w_meas = float(
                self._eval_poly(meas_l, x_ref) - self._eval_poly(meas_r, x_ref)
            )
            if self.min_road_width <= w_meas <= self.max_road_width:
                # Atualiza memória da largura (média móvel exponencial)
                self.road_width = 0.85 * self.road_width + 0.15 * w_meas
            elif w_meas > self.max_road_width:
                # Cruzamento / zona demasiado aberta: mantém só o lado mais coerente com a previsão
                err_l = (
                    abs(float(self._eval_poly(meas_l - pred_l, x_ref)))
                    if pred_l is not None
                    else 99.0
                )
                err_r = (
                    abs(float(self._eval_poly(meas_r - pred_r, x_ref)))
                    if pred_r is not None
                    else 99.0
                )
                if err_l < 1.0 and err_l < err_r:
                    meas_r = None
                elif err_r < 1.0 and err_r < err_l:
                    meas_l = None
                else:
                    meas_l, meas_r = None, None
            else:
                # Corredor demasiado estreito (< min_road_width): descarta ambas as medições
                meas_l, meas_r = None, None

        # 5. Atualização dos Filtros de Kalman
        kf_l = self.kf_left.update(meas_l)
        kf_r = self.kf_right.update(meas_r)

        fresh_l = kf_l is not None and self.kf_left.missed_frames <= 2
        fresh_r = kf_r is not None and self.kf_right.missed_frames <= 2

        left_est = False
        right_est = False

        # 6. Máquina de estados e reconstrução de margem em falta com largura W
        if fresh_l and fresh_r:
            out_l, out_r = kf_l, kf_r
            w_now = float(self._eval_poly(out_l, x_ref) - self._eval_poly(out_r, x_ref))
            if self.min_road_width <= w_now <= self.max_road_width:
                state = STATE_OK
                status_text = f"{STATE_OK} | largura={w_now:.1f}m"
            else:
                state = STATE_INTERSECTION
                status_text = (
                    f"{STATE_INTERSECTION} | largura fora de limites ({w_now:.1f}m)"
                )
        elif fresh_l:
            out_l = kf_l
            out_r = kf_l.copy()
            out_r[2] -= self.road_width
            right_est = True
            state = STATE_ESTIMATED
            status_text = f"{STATE_ESTIMATED} (dir) | W={self.road_width:.1f}m"
        elif fresh_r:
            out_r = kf_r
            out_l = kf_r.copy()
            out_l[2] += self.road_width
            left_est = True
            state = STATE_ESTIMATED
            status_text = f"{STATE_ESTIMATED} (esq) | W={self.road_width:.1f}m"
        else:
            # Ambas perdidas -> cruzamento / área aberta: endireita suavemente em coasting
            self.kf_left.dampen_curvature(0.75)
            self.kf_right.dampen_curvature(0.75)
            out_l = self.kf_left.x.copy() if self.kf_left.x is not None else None
            out_r = self.kf_right.x.copy() if self.kf_right.x is not None else None
            state = STATE_INTERSECTION
            if out_l is not None or out_r is not None:
                status_text = (
                    f"{STATE_INTERSECTION} | coasting (sem referências laterais)"
                )
            else:
                status_text = f"{STATE_INTERSECTION} | sem referências"

        # 7. Amostrar pontos 3D para visualização
        xs = np.linspace(self.x_min, self.x_max, 25)

        def sample_curve(coeffs):
            if coeffs is None:
                return empty
            ys = self._eval_poly(coeffs, xs)
            zs = self._ground_z(xs, ys, plane_model)
            return np.column_stack([xs, ys, zs])

        left_pts = sample_curve(out_l)
        right_pts = sample_curve(out_r)
        center_pts = (
            sample_curve(0.5 * (out_l + out_r))
            if (out_l is not None and out_r is not None)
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
            state=state,
            status_text=status_text,
            road_width=self.road_width,
            left_estimated=left_est,
            right_estimated=right_est,
            left_coeffs=out_l,
            right_coeffs=out_r,
        )

def fuse_obstacles_with_boundaries(
    boxes,
    bounds: RoadBoundaries,
    lane_margin: float = 0.25,
) -> Optional[float]:
    """Ajusta o nível de ameaça das caixas com base nas margens da estrada.

    Devolve a distância (m) ao obstáculo mais próximo dentro da faixa, ou None.
    """
    closest_in_lane: Optional[float] = None

    if bounds.state == STATE_BLOCKED:
        for box in boxes:
            x, y = float(box.center[0]), float(box.center[1])
            if 0.0 <= x <= 6.0 and abs(y) <= 1.2:
                box.threat = 'high'
                if closest_in_lane is None or box.distance < closest_in_lane:
                    closest_in_lane = float(box.distance)
        return closest_in_lane

    if (
        bounds.state not in (STATE_OK, STATE_ESTIMATED)
        or bounds.left_coeffs is None
        or bounds.right_coeffs is None
    ):
        return None

    for box in boxes:
        x, y = float(box.center[0]), float(box.center[1])
        if x < 0.0:
            continue

        y_left = float(RoadBoundaryDetector._eval_poly(bounds.left_coeffs, x))
        y_right = float(RoadBoundaryDetector._eval_poly(bounds.right_coeffs, x))

        if (y_right + lane_margin) <= y <= (y_left - lane_margin):
            box.threat = 'high'
            if closest_in_lane is None or box.distance < closest_in_lane:
                closest_in_lane = float(box.distance)
        elif y > (y_left + lane_margin) or y < (y_right - lane_margin):
            if box.threat == 'high':
                box.threat = 'low'

    return closest_in_lane