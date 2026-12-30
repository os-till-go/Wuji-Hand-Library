"""Evaluate visual predictions in mm. No device, controller or target generation."""
import numpy as np

from .right_review import gaps
from .spacing import centre


def triangulate(pair, flange_from_wrist):
    tw = np.asarray(pair["top_from_wrist_mm"])
    fw = np.asarray(flange_from_wrist)
    rays = np.asarray([pair["top_rays"], pair["wrist_rays"]])
    if (rays.shape != (2, 3, 2) or not np.isfinite(rays).all()
            or min(pair["board"]["corners"]) < 12 or max(pair["board"]["rms_px"]) > 1.5):
        raise ValueError("Unreliable paired observations")
    for m in (tw, fw):
        if (m.shape != (4, 4) or not np.isfinite(m).all()
                or not np.allclose(m[3], [0, 0, 0, 1])
                or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(m[:3, :3]) < 0):
            raise ValueError("Invalid camera geometry")
    pts, miss = zip(*(centre(a, b, tw, 6.36) for a, b in zip(*rays)))
    return np.array(pts) @ fw[:3, :3].T + fw[:3, 3], np.asarray(miss)


def errors(palm, observed, z):
    """Z is a mount hypothesis, not an instrument reading."""
    palm, observed = np.asarray(palm), np.asarray(observed)
    if (palm.shape != observed.shape or palm.shape not in ((3, 3), (4, 3))
            or not np.isfinite([palm, observed]).all() or z not in (39, 41)):
        raise ValueError("Invalid landmarks or mount")
    diff = palm*[-1, -1, 1]+[0, 0, z]-observed
    return diff, gaps(palm)-gaps(observed)


def score(palm, observed):
    table = dict(palm_mm=np.asarray(palm).tolist())
    for z in (39, 41):
        diff, gap = errors(palm, observed, z)
        table[f"tip_error_z{z}_mm"] = np.linalg.norm(diff, axis=1).tolist()
    table["gap_error_mm"] = gap.tolist()
    return table
