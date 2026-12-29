"""Offline Gen1 fingertip centre comparison using recorded rays and raw joint feedback."""
import numpy as np

PAIRS = ("index_middle", "middle_ring", "ring_little")


def distances(centres):
    points = np.asarray(centres, dtype=float)
    if points.shape != (4, 3) or not np.isfinite(points).all():
        raise ValueError("Expected four measured fingertip positions")
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def centre(top_ray, wrist_ray, top_from_wrist, radius):
    """Intersect two rays offset inward from silhouette extrema, in millimetres."""
    def unit(v):
        return v / np.linalg.norm(v)

    def ray(uv, sign):
        u, v = uv
        return sign * radius * unit(np.array([0., 1., -v])), unit(np.array([u, v, 1.]))

    a, u = ray(wrist_ray, 1)
    b, v = ray(top_ray, -1)
    r, t = top_from_wrist[:3, :3], top_from_wrist[:3, 3]
    c, d = r @ a + t, r @ u
    if abs(d @ v) >= np.cos(np.deg2rad(10)):
        raise ValueError("Insufficient camera baseline")
    s, z = np.linalg.lstsq(np.column_stack([d, -v]), b-c, rcond=None)[0]
    if min(s, z) <= 0 or not np.isfinite([s, z]).all():
        raise ValueError("Unusable rays")
    # Prefer the closer wrist view. Retain the ray separation as a diagnostic.
    return a+s*u, np.linalg.norm(c+s*d-b-z*v)


def measurement(row):
    if row["status"] != "paired" or min(row["corners"]) < 12:
        raise ValueError("Missing board pose")
    matrix = np.asarray(row["top_from_wrist_mm"])
    if (matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-7)
            or np.linalg.det(matrix[:3, :3]) < 0):
        raise ValueError("Invalid camera transform")
    top, wrist = (np.asarray(row[k]) for k in ("top_rays", "wrist_rays"))
    for rays in (top, wrist):
        if rays.shape != (4, 5, 2) or not np.isfinite(rays).all():
            raise ValueError("Invalid fingertip observations")
    points, miss = zip(*(centre(a[0], b[0], matrix, 6.36) for a, b in zip(top, wrist)))
    # A finite sensitivity study, not confidence bounds. Same cap radius for each pair.
    trials = []
    for radius in (5.5, 6.36, 7.5):
        options = np.array([[centre(x, y, matrix, radius)[0] for x in a for y in b]
                            for a, b in zip(top, wrist)])
        trials.append(np.linalg.norm(options[:-1, :, None] - options[1:, None, :], axis=-1))
    samples = np.stack(trials)
    return dict(camera_mm=distances(points).tolist(), ray_miss_mm=np.array(miss).tolist(),
                sensitivity_min_mm=samples.min(axis=(0, 2, 3)).tolist(),
                sensitivity_max_mm=samples.max(axis=(0, 2, 3)).tolist())
