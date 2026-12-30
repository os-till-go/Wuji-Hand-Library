"""Read-only comparisons for the archived right Gen1. All lengths in mm."""
import numpy as np

from .spacing import centre


def scope(samples, references):
    """All 20 readings must match the same pose. Never adjust a recording."""
    q = np.asarray(samples, float)
    if q.ndim != 2 or not len(q) or q.shape[1] != 20 or not np.isfinite(q).all():
        raise ValueError("Expected recorded rows of 20 finite angles")
    result = {}
    for pose, ref in references.items():
        target = np.asarray(ref["target_rad"], float)
        tol = float(ref["tolerance_rad"])
        if (target.shape != (20,) or not np.isfinite(target).all()
                or not np.isfinite(tol) or tol <= 0):
            raise ValueError("Invalid site reference")
        d = abs(q-target).max(axis=1)
        result[pose] = dict(matches=int((d <= tol).sum()), nearest_rad=float(d.min()),
                            farthest_rad=float(d.max()))
    return result


def gaps(xyz):
    return np.linalg.norm(np.diff(xyz, axis=0), axis=1)


def compare(row):
    """Triangulate independently of FK, then test two fixed mount hypotheses."""
    tw, fw, tf = (np.asarray(row[k]) for k in
                  ("top_from_wrist_mm", "flange_from_wrist_mm", "top_from_flange_mm"))
    for m in (tw, fw, tf):
        if (m.shape != (4, 4) or not np.isfinite(m).all()
                or not np.allclose(m[3], [0, 0, 0, 1])
                or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(m[:3, :3]) < 0):
            raise ValueError("Invalid camera transform")
    rays = np.array([row["top_rays"], row["wrist_rays"]])
    n = len(row["fingers"])
    if rays.shape != (2, n, 2) or not np.isfinite(rays).all() or n not in (3, 4):
        raise ValueError("Missing fingertip observations")
    xyz, miss = zip(*(centre(a, b, tw, 6.36) for a, b in zip(*rays)))

    def flange(m):
        return np.array(xyz) @ m[:3, :3].T + m[:3, 3]

    observed = flange(fw)
    alt = flange(np.linalg.inv(tf) @ tw)
    result = dict(observed_flange_mm=observed.tolist(), observed_gap_mm=gaps(observed).tolist(),
                  chain_difference_mm=np.linalg.norm(observed-alt, axis=1).tolist(),
                  ray_miss_mm=list(miss))
    for key, palm in row["fk_palm_mm"].items():
        palm = np.asarray(palm)
        if palm.shape != (n, 3) or not np.isfinite(palm).all():
            raise ValueError("Missing FK")
        model = dict(gap_error_mm=(gaps(palm)-gaps(observed)).tolist())
        for z in (39, 41):
            diff = palm*[-1, -1, 1] + [0, 0, z] - observed
            model[f"z{z}"] = dict(delta_xyz_mm=diff.tolist(),
                                   tip_error_mm=np.linalg.norm(diff, axis=1).tolist())
        result[key] = model
    return result
