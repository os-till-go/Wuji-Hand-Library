"""Read the archived 54-column Gen1 state and action rows only.

The recorded layout is left (arm 7, hand 20), then right (arm 7, hand 20).
This module neither imports the deployment client nor decodes policy tokens.
"""
import json
from pathlib import Path

import numpy as np

from . import ARM_SIDES, JOINTS
from .recordings import GraspLibrary
from .reference import TEMPLATES


def columns(field):
    if field not in ("observation.state", "action"):
        raise ValueError("Unknown field")
    prefix = "hand_" if field == "observation.state" else "hand_cmd_"
    joints = [f"fr3_joint{i}" for i in range(1, 8)] + [prefix+j for j in JOINTS]
    return [side+"_"+joint for side in ARM_SIDES for joint in joints]


def decode(features, state, action, *, side, generation):
    """Return copies for same-frame historical comparison, preserving every angle."""
    if type(generation) is not int or generation != 1 or side not in ARM_SIDES:
        raise ValueError("Select a single Gen1 side")
    start = ARM_SIDES.index(side) * 27
    result = dict(side=side, generation=1, hardware_enabled=False)
    for key, field, data in [("state", "observation.state", state), ("action", "action", action)]:
        if features.get(field, {}).get("names") != columns(field):
            raise ValueError(f"Incompatible Gen1 {field} joint order")
        raw = np.asarray(data)
        if raw.shape != (54,) or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
            raise ValueError("Expected 54 finite radians")
        result["arm_"+key] = raw[start:start+7].copy()
        result["hand_"+key] = raw[start+7:start+27].copy()
    return result


def compare_sources(root):
    """Check both demonstration windows against original Parquet files."""
    import pyarrow.parquet as pq

    library = GraspLibrary()
    totals = {}
    for side, name in TEMPLATES.items():
        item = library.entries[side, name]
        folder = Path(root) / f"classify_liquid_bottle_{item['dataset']}"
        features = json.loads((folder / "meta/info.json").read_text())["features"]
        table = pq.read_table(sorted((folder / "data").glob("*/*.parquet")),
                              filters=[("episode_index", "=", item["episode"])],
                              columns=["frame_index", "observation.state", "action"])
        with np.load(library.folder(side, name) / "recording.npz") as clip:
            frames = clip["frame_index"]
            expected = {k: clip[k] for k in ("hand_action", "hand_state", "arm_state", "arm_action")}
            for i, frame in enumerate(frames):
                row = table.slice(int(frame), 1).to_pylist()[0]
                if row["frame_index"] != frame:
                    raise ValueError(f"Frame mismatch at {name} {frame}")
                decoded = decode(features, row["observation.state"], row["action"],
                                 side=side, generation=1)
                for key, raw in expected.items():
                    if not np.array_equal(decoded[key], raw[i]):
                        raise ValueError(f"Source mismatch at {name} {frame} {key}")
            totals[name] = len(frames)
    return totals
