import numpy as np


def crop_roi(
    points: np.ndarray,
    x_min: float = -5.0,
    x_max: float = 35.0,
    y_min: float = -10.0,
    y_max: float = 10.0,
    z_min: float = -2.5,
    z_max: float = 2.0,
    min_range: float = 0.5,
) -> np.ndarray:
    """Filter point cloud by 3D bounding box and minimum radial distance."""
    if points.size == 0:
        return points

    xy_dist_sq = points[:, 0] ** 2 + points[:, 1] ** 2
    mask = (
        (points[:, 0] >= x_min)
        & (points[:, 0] <= x_max)
        & (points[:, 1] >= y_min)
        & (points[:, 1] <= y_max)
        & (points[:, 2] >= z_min)
        & (points[:, 2] <= z_max)
        & (xy_dist_sq >= min_range**2)
    )
    return points[mask]


def remove_ground_ransac(
    points: np.ndarray,
    distance_threshold: float = 0.15,
    max_iterations: int = 50,
    max_tilt_deg: float = 15.0,
    z_seed_max: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment and remove the ground plane using RANSAC.

    Args:
        points: Input (N, 3) array of XYZ points.
        distance_threshold: Max vertical/orthogonal distance (m) to be considered ground.
        max_iterations: Number of random plane hypotheses to test.
        max_tilt_deg: Max allowed angle (deg) between plane normal and +Z axis.
        z_seed_max: Only sample plane triplets below this Z height (faster convergence).
        seed: Optional RNG seed for deterministic unit tests.

    Returns:
        Tuple of (obstacle_points, ground_points).
    """
    if len(points) < 3:
        return points, np.empty((0, 3), dtype=points.dtype)

    rng = np.random.default_rng(seed)
    min_normal_z = np.cos(np.deg2rad(max_tilt_deg))

    seed_mask = points[:, 2] <= z_seed_max
    candidates = points[seed_mask] if np.count_nonzero(seed_mask) >= 3 else points
    num_candidates = len(candidates)

    best_inlier_count = 0
    best_plane: tuple[np.ndarray, float] | None = None

    for _ in range(max_iterations):
        idx = rng.choice(num_candidates, size=3, replace=False)
        p1, p2, p3 = candidates[idx]

        normal = np.cross(p2 - p1, p3 - p1)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue

        normal /= norm
        if normal[2] < 0.0:
            normal = -normal

        if normal[2] < min_normal_z:
            continue

        offset = -float(np.dot(normal, p1))
        signed_dists = points @ normal + offset
        inlier_count = int(np.count_nonzero(np.abs(signed_dists) <= distance_threshold))

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_plane = (normal, offset)

    if best_plane is None:
        return points, np.empty((0, 3), dtype=points.dtype)

    normal, offset = best_plane
    signed_dists = points @ normal + offset

    ground_mask = signed_dists <= distance_threshold
    return points[~ground_mask], points[ground_mask]
