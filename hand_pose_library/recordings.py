"""Offline queries return original samples only. No interpolated or clipped angles."""
import json
from pathlib import Path

import numpy as np

from . import ARM_SIDES, ROOT, JOINTS, violations

TEMPLATES = ROOT / "grasp_templates"


def progress(angles):
    q = np.asarray(angles, dtype=float)
    if q.ndim != 2 or q.shape[1] != 20 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Invalid recorded trajectory")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if arc[-1] < 1e-6:
        raise ValueError("No measurable motion")
    return arc / arc[-1]


def lookup(p, fraction):
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Expected progress in [0, 1]")
    if p[0] != 0 or p[-1] != 1 or not np.isfinite(p).all() or np.any(np.diff(p) < 0):
        raise ValueError("Invalid progress index")
    if fraction == 1:
        return len(p) - 1
    values, indices = np.unique(p, return_index=True)
    return int(indices[np.argmin(abs(values - fraction))])


class GraspLibrary:
    """Look up archived demonstrations by side and reviewed source ID."""

    def __init__(self, root=TEMPLATES):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf8"))
        if self.manifest["schema"] != 1 or self.manifest["joints"] != JOINTS:
            raise ValueError("Unexpected catalogue format")
        self.entries = {(e["side"], e["id"]): e for e in self.manifest["templates"]}
        if len(self.entries) != len(self.manifest["templates"]):
            raise ValueError("Duplicate template")
        for side, name in self.entries:
            if side not in ARM_SIDES or not name.replace("_", "").isalnum():
                raise ValueError("Unexpected template key")

    def folder(self, side, name):
        if (side, name) not in self.entries:
            raise KeyError((side, name))
        return self.root / side / name

    def sample(self, side, name, phase, fraction):
        """Read an archival frame including warning flags, never a command target."""
        if phase not in ("close", "release"):
            raise ValueError("Choose close or release")
        with np.load(self.folder(side, name) / f"{phase}_trajectory.npz") as data:
            p = data["progress"]
            q = data["hand_state"]
            if not np.allclose(progress(q), p, atol=1e-12, rtol=0):
                raise ValueError("Progress does not match source angles")
            i = lookup(p, fraction)
            return dict(side=side, template=name, phase=phase, requested=float(fraction),
                        progress=float(p[i]), frame=int(data["frame_index"][i]),
                        timestamp=float(data["timestamp"][i]), state=q[i].tolist(),
                        action=data["hand_action"][i].tolist(), arm_state=data["arm_state"][i].tolist(),
                        arm_action=data["arm_action"][i].tolist() if "arm_action" in data else None,
                        violations=violations(side, q[i]), collisions=str(data["collision_pairs"][i]),
                        hardware_enabled=False)


def export_preview(folder):
    """Compact browser index. Frame i in the paired video is row i here."""
    meta = json.loads((folder/"metadata.json").read_text(encoding="utf8"))
    start = meta["landmarks"]["start"]
    with np.load(folder/"recording.npz") as recording:
        rows = dict(landmarks=meta["landmarks"], angle=meta["angle_from_down_deg"],
                    q=recording["hand_state"].round(5).tolist(),
                    xyz_mm=(recording["eef_position"]*1000).round(1).tolist(),
                    collision=(recording["collision_pairs"] != "").tolist(),
                    limit=[bool(violations(meta["side"], q)) for q in recording["hand_state"]])
    for phase in ("close", "release"):
        with np.load(folder/(phase+"_trajectory.npz")) as data:
            p = data["progress"]
            rows[phase] = dict(index=[int(data["frame_index"][lookup(p, i/100)])-start
                                      for i in range(101)], progress=p.tolist(),
                               offset=int(data["frame_index"][0])-start)
    (folder/"preview.json").write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False))
