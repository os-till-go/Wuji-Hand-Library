"""Compare recorded poses and rates offline. No interpolated paths or hardware targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import JOINTS
from .recordings import GraspLibrary, TEMPLATES, lookup


def peak_change(a, b):
    delta = np.abs(np.asarray(b)-np.asarray(a))
    if delta.shape != (20,) or not np.isfinite(delta).all():
        raise ValueError("Expected two finite hand observations")
    j = int(delta.argmax())
    return {"joint": JOINTS[j], "rad": float(delta[j])}


def rates(angles, stamps, frames, joints):
    if (angles.shape != (len(frames), len(joints)) or stamps.shape != frames.shape
            or not np.isfinite(angles).all() or not np.issubdtype(stamps.dtype, np.integer)
            or np.any(np.diff(frames) != 1)):
        raise ValueError("Invalid recorded samples")
    dt = np.diff(stamps.astype(np.int64))
    step = np.abs(np.diff(angles, axis=0))
    if (dt < 0).any() or np.any(step[dt == 0]) or not np.any(dt > 0):
        raise ValueError("Invalid source clock or conflicting repeated samples")
    speeds = np.divide(step, dt[:, None]*1e-9, where=dt[:, None]>0, out=np.zeros_like(step, dtype=float))
    i, j = np.unravel_index(speeds.argmax(), speeds.shape)
    return dict(joint=joints[j], peak_rad_s=float(speeds[i,j]),
                frames=[int(frames[i]), int(frames[i+1])], max_step_rad=float(step.max()),
                repeated_stamps=int(sum(dt == 0)), largest_gap_ms=float(dt.max()/1e6))


def ten_percent(clip):
    p = clip["progress"]
    q = clip["hand_state"]
    frames = clip["frame_index"]
    stamps = clip["state_stamp_ns"][:, 1]
    indices = [lookup(p, i/10) for i in range(11)]
    result = []
    for k, (a, b) in enumerate(zip(indices, indices[1:])):
        result.append(dict(percent=[10*k, 10*k+10], frames=[int(frames[a]), int(frames[b])],
                           elapsed_ms=float(stamps[b]-stamps[a])/1e6, **peak_change(q[a], q[b])))
    return result


def compare(folder=TEMPLATES):
    library = GraspLibrary(folder)
    source = folder/"spacing.json"
    static = json.loads(source.read_text())
    if static["joints"] != JOINTS or static["hardware_enabled"] is not False:
        raise ValueError("Unexpected static report")
    report = dict(hardware_enabled=False, spacing_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  clips={})
    for (side, key), entry in library.entries.items():
        if entry["hardware_enabled"] is not False:
            raise ValueError("Only offline recordings supported")
        observation = max((r for r in static["records"] if r["side"] == side),
                          key=lambda r: r["feedback_ns"])
        initial = observation["hand_state"]
        base = library.folder(side, key)
        with np.load(base/"recording.npz") as raw:
            frames = raw["frame_index"]
            stamps = raw["state_stamp_ns"]
            q = raw["hand_state"]
            result = dict(snapshot=observation["tag"], feedback_ns=observation["feedback_ns"],
                          preview_sha256=hashlib.sha256((base/"preview.json").read_bytes()).hexdigest(),
                          first_frame=int(frames[0]), to_first=peak_change(initial, q[0]),
                          hand=rates(q, stamps[:,1], frames, JOINTS),
                          arm=rates(raw["arm_state"], stamps[:,0], frames, library.manifest["arm_joints"]))
            for stage in ("close", "release"):
                with np.load(base/(stage+"_trajectory.npz")) as part:
                    indices = part["frame_index"]-frames[0]
                    if (np.any(indices < 0) or np.any(indices >= len(q)) or np.any(np.diff(indices) != 1)
                            or not np.array_equal(q[indices], part["hand_state"])
                            or not np.array_equal(stamps[indices], part["state_stamp_ns"])):
                        raise ValueError("Segment does not match the original recording")
                    result[stage] = ten_percent(part)
                    if stage == "close":
                        result["to_pregrasp"] = peak_change(initial, q[indices[0]])
        report["clips"].setdefault(side, {})[key] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=TEMPLATES)
    path = parser.parse_args().folder
    (path/"transitions.json").write_text(json.dumps(compare(path), allow_nan=False, indent=2)+"\n")
