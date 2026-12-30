"""Read-only tests of fixed visual hypotheses. Pixel and metric errors stay separate."""
import numpy as np

from .right_review import gaps
from .spacing import centre


def horizontal(uv):
    p = np.asarray(uv, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all() or np.any(np.diff(p[:, 0]) >= 0):
        raise ValueError("Expected four ordered right wrist landmarks")
    return -np.diff(p[:, 0])


def pixel_summary(rows):
    observed = np.stack([horizontal(r["observed_px"]) for r in rows])
    scores = {}
    for name in rows[0]["projections_px"]:
        projected = np.stack([horizontal(r["projections_px"][name]) for r in rows])
        scores[name] = np.mean(abs(projected-observed), axis=0).tolist()
    return dict(frames=len(rows), observed_mean_px=observed.mean(axis=0).tolist(),
                mean_absolute_error_px=scores)


def robust_margin(row):
    """Smallest increase in F2–F3 error over all tested thresholds, times and mounts."""
    margins = []
    for v in row["threshold_gaps_px"]:
        for variant in row["index_checks_px"]:
            raw, joint = variant["raw"], variant["joint_fit"]
            margins.append(abs(joint-v)-abs(raw-v))
    return min(margins)


def stereo_points(row):
    tw = np.asarray(row["top_from_wrist_mm"])
    rays = np.asarray([row["top_rays"], row["wrist_rays"]])
    if (tw.shape != (4, 4) or not np.isfinite(tw).all()
            or not np.allclose(tw[3], [0, 0, 0, 1])
            or not np.allclose(tw[:3, :3].T @ tw[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(tw[:3, :3]) < 0 or rays.shape != (2, 4, 2)
            or not np.isfinite(rays).all() or min(row["board"]["corners"]) < 12
            or max(row["board"]["rms_px"]) > 1.5):
        raise ValueError("Invalid stereo observations")
    points, miss = zip(*(centre(x, y, tw, 6.36) for x, y in zip(*rays)))
    return np.array(points), np.array(miss)


def stereo_summary(rows):
    out = {}
    for name in rows[0]["predictions"]:
        gap = np.array([gaps(r["predictions"][name]["palm_mm"])-r["gap_mm"] for r in rows])
        e = np.array([r["predictions"][name]["tip_error_z41_mm"] for r in rows])
        out[name] = dict(gap_mae_mm=np.abs(gap).mean(axis=0).tolist(),
                         gap_over_3mm=(abs(gap) > 3).sum(axis=0).tolist(),
                         all_gaps_within_3mm=int(np.sum(abs(gap).max(axis=1) <= 3)),
                         all_tips_within_5mm=int(np.sum(e.max(axis=1) <= 5)))
    return out


def separation(rays):
    """Viewing angle between two normalized camera rays, not a joint angle."""
    r = np.asarray(rays, float)
    if r.shape != (2, 2) or not np.isfinite(r).all():
        raise ValueError("Expected two calibrated wrist rays")
    u, v = np.c_[r, np.ones(2)]
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)))
