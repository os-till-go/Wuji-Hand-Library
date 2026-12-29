"""Read-only Wuji pose catalogue. No device connection or command publishing."""

import json
from pathlib import Path

import numpy as np

from .limits import ARM_SIDES, HAND_JOINT_LOWER, HAND_JOINT_UPPER

ROOT = Path(__file__).resolve().parent
JOINTS = [f"finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]


def violations(side, angles):
    """Return joint names and signed excess in rad, negative below a lower limit."""
    i = ARM_SIDES.index(side)
    q = np.asarray(angles, dtype=float)
    if q.shape != (20,) or not np.isfinite(q).all():
        raise ValueError("Expected 20 finite Wuji joint angles in radians")
    excess = q - np.clip(q, HAND_JOINT_LOWER[i], HAND_JOINT_UPPER[i])
    return {name: float(d) for name, d in zip(JOINTS, excess) if d != 0}


def load_poses(side, root=ROOT):
    """Return a fresh mapping including raw, potentially out-of-range observations."""
    if side not in ARM_SIDES:
        raise ValueError("side must be left or right")
    doc = json.loads((Path(root) / "poses" / f"{side}.json").read_text(encoding="utf-8"))
    if (doc["side"], doc["joints"], doc["unit"]) != (side, JOINTS, "rad"):
        raise ValueError("Incompatible pose metadata")
    return doc["poses"]


def get_pose(side, name, *, field="state", root=ROOT):
    """Return a limit-checked 20-vector for offline planning, never clipped."""
    if field not in ("state", "action"):
        raise ValueError("field must be state or action")
    angles = load_poses(side, root)[name][field]
    errors = violations(side, angles)
    if errors:
        raise ValueError(f"{side}/{name}/{field} outside Wuji joint limits: {errors}")
    return np.array(angles, dtype=float)
