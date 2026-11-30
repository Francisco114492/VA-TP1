from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import open3d as o3d

from va_g01_v2.core.road_boundaries import (
    RoadBoundaries,
    STATE_BLOCKED,
    STATE_INTERSECTION,
)


@dataclass
class ParkingSpot:
    id: int
    side: str  # 'dir' ou 'esq'
    x_start: float
    x_end: float
    length: float
    width: float
    center: np.ndarray  # (3,) centro 3D no chão
    corners: np.ndarray  # (4, 3) vértices ordenados do polígono
    ground_points: int


class ParkingSpotDetector:
    """Deteta lugares candidatos de estacionamento paralelo fora das margens da estrada."""

    def __init__(
        self,
        x_min: float = 2.0,
        x_max: float = 12.0,
        bin_size: float = 0.25,
        lateral_margin: float = 0.25,
        slot_width: float = 2.0,
        min_slot_length: float = 4.5,
        min_obs_height: float = 0.15,
        max_obs_height: float = 1.80,
        max_obs_per_bin: int = 2,
        min_ground_points: int = 12,
        require_flanking_obstacle: bool = True,
        confirm_frames: int = 2,
    ):
        self.x_min = x_min
        self.x_max = x_max
        self.bin_size = bin_size
        self.lateral_margin = lateral_margin
        self.slot_width = slot_width
        self.min_slot_length = min_slot_length
        self.min_obs_height = min_obs_height
        self.max_obs_height = max_obs_height
        self.max_obs_per_bin = max_obs_per_bin
        self.min_ground_points = min_ground_points
        self.require_flanking_obstacle = require_flanking_obstacle
        self.confirm_frames = max(1, int(confirm_frames))
        self._confirm = {"dir": 0, "esq": 0}

    @staticmethod
    def _eval_poly(coeffs: np.ndarray, x):
        return coeffs[0] * (x**2) + coeffs[1] * x + coeffs[2]

    @staticmethod
    def _ground_z(
        x: np.ndarray, y: np.ndarray, plane_model: Optional[np.ndarray]
    ) -> np.ndarray:
        if plane_model is not None and abs(plane_model[2]) > 0.5:
            a, b, c, d = plane_model
            return -(a * x + b * y + d) / c + 0.04
        return np.full_like(x, -0.23, dtype=np.float64)

    def _scan_side(
        self,
        side: str,
        coeffs: Optional[np.ndarray],
        obs_pts: np.ndarray,
        road_pts: np.ndarray,
        plane_model: Optional[np.ndarray],
        id_offset: int,
    ) -> List[ParkingSpot]:
        if coeffs is None:
            self._confirm[side] = 0
            return []

        sign = 1.0 if side == "esq" else -1.0
        edges = np.arange(self.x_min, self.x_max + 1e-6, self.bin_size)
        n_bins = len(edges) - 1
        if n_bins <= 0:
            return []

        # Classificar cada fatia longitudinal dentro da faixa lateral de estacionamento
        free_bins = np.zeros(n_bins, dtype=bool)
        has_obstacle = False

        if len(obs_pts) > 0:
            obs_x = obs_pts[:, 0]
            obs_y = obs_pts[:, 1]
            y_edge_obs = self._eval_poly(coeffs, obs_x)
            y_in_obs = y_edge_obs + sign * self.lateral_margin
            y_out_obs = y_edge_obs + sign * (self.lateral_margin + self.slot_width)
            y_lo = np.minimum(y_in_obs, y_out_obs)
            y_hi = np.maximum(y_in_obs, y_out_obs)
            in_strip_obs = obs_pts[(obs_y >= y_lo) & (obs_y <= y_hi)]
        else:
            in_strip_obs = np.empty((0, 3), dtype=np.float64)

        for i in range(n_bins):
            x0, x1 = edges[i], edges[i + 1]
            if len(in_strip_obs) > 0:
                cnt = int(
                    np.sum((in_strip_obs[:, 0] >= x0) & (in_strip_obs[:, 0] < x1))
                )
            else:
                cnt = 0

            if cnt < self.max_obs_per_bin:
                free_bins[i] = True
            else:
                has_obstacle = True

        # Se exigido, garante que existe pelo menos um obstáculo a ladear a fila (evita bermas vazias)
        if self.require_flanking_obstacle and not has_obstacle:
            self._confirm[side] = 0
            return []

        # Pré-filtrar pontos de chão dentro da faixa lateral
        if len(road_pts) > 0:
            rx, ry = road_pts[:, 0], road_pts[:, 1]
            y_edge_r = self._eval_poly(coeffs, rx)
            y_in_r = y_edge_r + sign * self.lateral_margin
            y_out_r = y_edge_r + sign * (self.lateral_margin + self.slot_width)
            in_strip_road = road_pts[
                (ry >= np.minimum(y_in_r, y_out_r))
                & (ry <= np.maximum(y_in_r, y_out_r))
            ]
        else:
            in_strip_road = np.empty((0, 3), dtype=np.float64)

        # Encontrar sequências contíguas de bins livres com comprimento >= min_slot_length
        candidates: List[ParkingSpot] = []
        i = 0
        while i < n_bins:
            if not free_bins[i]:
                i += 1
                continue
            j = i
            while j < n_bins and free_bins[j]:
                j += 1

            x_start = float(edges[i])
            x_end = float(edges[j])
            length = x_end - x_start

            if length >= self.min_slot_length:
                g_pts = (
                    int(
                        np.sum(
                            (in_strip_road[:, 0] >= x_start)
                            & (in_strip_road[:, 0] <= x_end)
                        )
                    )
                    if len(in_strip_road) > 0
                    else 0
                )

                if g_pts >= self.min_ground_points:
                    xs_c = np.array([x_start, x_end, x_end, x_start], dtype=np.float64)
                    y_e = self._eval_poly(coeffs, xs_c)
                    y_in = y_e + sign * self.lateral_margin
                    y_out = y_e + sign * (self.lateral_margin + self.slot_width)
                    ys_c = np.array(
                        [y_in[0], y_in[1], y_out[2], y_out[3]], dtype=np.float64
                    )
                    zs_c = self._ground_z(xs_c, ys_c, plane_model)
                    corners = np.column_stack([xs_c, ys_c, zs_c])
                    center = corners.mean(axis=0)

                    candidates.append(
                        ParkingSpot(
                            id=id_offset + len(candidates),
                            side=side,
                            x_start=x_start,
                            x_end=x_end,
                            length=length,
                            width=self.slot_width,
                            center=center,
                            corners=corners,
                            ground_points=g_pts,
                        )
                    )
            i = j

        if candidates:
            self._confirm[side] += 1
        else:
            self._confirm[side] = 0

        if self._confirm[side] < self.confirm_frames:
            return []
        return candidates

    def detect(
        self,
        road_pcd: o3d.geometry.PointCloud,
        non_road_pcd: o3d.geometry.PointCloud,
        boundaries: RoadBoundaries,
        plane_model: Optional[np.ndarray] = None,
    ) -> List[ParkingSpot]:
        # Não procura estacionamento em cruzamentos abertos nem quando bloqueado
        if boundaries.state in (STATE_BLOCKED, STATE_INTERSECTION):
            self._confirm["dir"] = 0
            self._confirm["esq"] = 0
            return []

        road_pts = np.asarray(road_pcd.points)
        obs_all = np.asarray(non_road_pcd.points)

        if len(obs_all) > 0:
            if plane_model is not None and abs(plane_model[2]) > 0.5:
                h = obs_all @ plane_model[:3] + plane_model[3]
            else:
                h = obs_all[:, 2] + 0.27
            obs_pts = obs_all[(h >= self.min_obs_height) & (h <= self.max_obs_height)]
        else:
            obs_pts = np.empty((0, 3), dtype=np.float64)

        spots: List[ParkingSpot] = []
        # Só pesquisa num lado se essa margem for real (não estimada por largura)
        if not boundaries.right_estimated:
            spots.extend(
                self._scan_side(
                    "dir",
                    boundaries.right_coeffs,
                    obs_pts,
                    road_pts,
                    plane_model,
                    id_offset=0,
                )
            )
        else:
            self._confirm["dir"] = 0

        if not boundaries.left_estimated:
            spots.extend(
                self._scan_side(
                    "esq",
                    boundaries.left_coeffs,
                    obs_pts,
                    road_pts,
                    plane_model,
                    id_offset=100,
                )
            )
        else:
            self._confirm["esq"] = 0

        return spots
