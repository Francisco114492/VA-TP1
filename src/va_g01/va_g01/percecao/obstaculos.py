from collections import deque
from dataclasses import dataclass
import numpy as np

# 8-connected neighbor offsets for 2D grid clustering
_NEIGHBORS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@dataclass
class ObstacleCluster:
    cluster_id: int
    centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    num_points: int


def cluster_obstacles(
    points: np.ndarray,
    cell_size: float = 0.3,
    min_points: int = 10,
) -> tuple[np.ndarray, list[ObstacleCluster]]:
    """Group obstacle points using 2D grid connected-components clustering.

    Isolated clusters with fewer than `min_points` are discarded as noise.

    Args:
        points: Input (N, 3) array of obstacle XYZ points.
        cell_size: Grid cell size in meters used to connect nearby points.
        min_points: Minimum number of points required for a valid obstacle.

    Returns:
        Tuple of (filtered_points, clusters).
    """
    if points.size == 0:
        return points, []

    grid_xy = np.floor(points[:, :2] / cell_size).astype(np.int32)
    unique_cells, inverse, cell_counts = np.unique(
        grid_xy, axis=0, return_inverse=True, return_counts=True
    )

    cell_to_idx = {
        (int(cell[0]), int(cell[1])): i for i, cell in enumerate(unique_cells)
    }

    num_cells = len(unique_cells)
    cell_labels = np.full(num_cells, -1, dtype=np.int32)
    current_label = 0
    valid_labels: list[int] = []

    for start_idx in range(num_cells):
        if cell_labels[start_idx] != -1:
            continue

        queue = deque([start_idx])
        cell_labels[start_idx] = current_label
        total_points = 0

        while queue:
            idx = queue.popleft()
            total_points += int(cell_counts[idx])
            cx, cy = int(unique_cells[idx, 0]), int(unique_cells[idx, 1])

            for dx, dy in _NEIGHBORS:
                nb_idx = cell_to_idx.get((cx + dx, cy + dy))
                if nb_idx is not None and cell_labels[nb_idx] == -1:
                    cell_labels[nb_idx] = current_label
                    queue.append(nb_idx)

        if total_points >= min_points:
            valid_labels.append(current_label)
        current_label += 1

    if not valid_labels:
        return np.empty((0, 3), dtype=points.dtype), []

    point_labels = cell_labels[inverse]
    valid_mask = np.isin(point_labels, valid_labels)
    filtered_points = points[valid_mask]

    clusters: list[ObstacleCluster] = []
    for new_id, label in enumerate(valid_labels):
        cluster_pts = points[point_labels == label]
        clusters.append(
            ObstacleCluster(
                cluster_id=new_id,
                centroid=cluster_pts.mean(axis=0),
                bbox_min=cluster_pts.min(axis=0),
                bbox_max=cluster_pts.max(axis=0),
                num_points=len(cluster_pts),
            )
        )

    return filtered_points, clusters
