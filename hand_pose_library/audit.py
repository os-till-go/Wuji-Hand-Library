"""Compare recorded cycles with two explicitly separate hand descriptions."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import ARM_SIDES, JOINTS, ROOT, HAND_JOINT_LOWER, HAND_JOINT_UPPER
from .extract import read_dataset, find_cycles, FPS

PROFILES = ("library", "retarget")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")


def read_profile(path, side):
    nodes = {j.get("name"): j for j in ET.parse(path).findall("joint")}
    joints = [nodes[f"{side}_{name}"] for name in JOINTS]
    palm_axes = []
    zero_positions = []
    for i, joint in enumerate(joints):
        if i % 4 == 0:
            rotation, position = np.eye(3), np.zeros(3)
        origin = joint.find("origin")
        position = position + rotation @ np.fromstring(origin.get("xyz"), sep=" ")
        rotation = rotation @ Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        palm_axes.append(rotation @ np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        zero_positions.append(position)
    return dict(zero_palm_axes=np.array(palm_axes).tolist(),
                zero_palm_positions_m=np.array(zero_positions).tolist(), file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                axis=[list(map(float, j.find("axis").get("xyz").split())) for j in joints],
                origin=[j.find("origin").attrib for j in joints],
                **{key: [float(j.find("limit").get(key)) for j in joints]
                   for key in ("lower", "upper")})


def profiles(models):
    result = {}
    for i, side in enumerate(ARM_SIDES):
        a = read_profile(models / f"wuji-hand-description/urdf/{side}-ros.urdf", side)
        b = read_profile(models / f"wuji-description/hand/body/urdf/{side}.urdf", side)
        if not (np.array_equal(a["lower"], HAND_JOINT_LOWER[i])
                and np.array_equal(a["upper"], HAND_JOINT_UPPER[i])):
            raise ValueError(f"{side} model does not match limits.py")
        dots = np.sum(np.multiply(a["zero_palm_axes"], b["zero_palm_axes"]), axis=1)
        shift = np.subtract(a["zero_palm_positions_m"], b["zero_palm_positions_m"])
        result[side] = dict(library=a, retarget=b, joints=JOINTS,
                            zero_axis_delta_deg=np.degrees(np.arccos(np.clip(dots, -1, 1))).tolist(),
                            zero_origin_delta_mm=(1000*np.linalg.norm(shift, axis=1)).tolist())
    return result


def audit(data, models, out):
    out.mkdir(parents=True, exist_ok=True)
    config = profiles(models)
    write_json(out / "limits.json", config)
    rows = []
    totals = {}
    # A frame is counted once per side, profile and field, even for overlapping windows.
    with gzip.open(out / "violations.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "episode", "side", "frame", "field", "joint",
                         "value_rad", "lower", "upper", "signed_excess_rad", "profile"])
        for number in range(1, 17):
            folder = data / f"classify_liquid_bottle_{number}"
            for side, ep, state, action, arm in read_dataset(folder):
                cycles = list(find_cycles(state, action, arm))
                summary = totals.setdefault(side, dict(frames=0, cycles=0))
                summary["frames"] += len(state)
                summary["cycles"] += len(cycles)
                windows = np.zeros(len(state), dtype=bool)
                for a, _, c in cycles:
                    windows[max(0, a-FPS):c+FPS+1] = True
                errors = {}
                for profile in PROFILES:
                    limit = config[side][profile]
                    lo, hi = np.array(limit["lower"]), np.array(limit["upper"])
                    for field, values in [("state", state), ("action", action)]:
                        excess = values - np.clip(values, lo, hi)
                        key = f"{profile}_{field}"
                        errors[key] = np.abs(excess).max(axis=1)
                        summary[key] = summary.get(key, 0) + int(np.count_nonzero(errors[key]))
                        # Full, precise per-joint evidence for all candidate windows.
                        for frame, j in zip(*np.nonzero((excess != 0) & windows[:, None])):
                            writer.writerow([number, ep["episode_index"], side, frame, field, JOINTS[j],
                                             values[frame, j], lo[j], hi[j], excess[frame, j], profile])
                for a, b, c in cycles:
                    start, end = max(0, a-FPS), min(len(state)-1, c+FPS)
                    row = dict(dataset=number, episode=ep["episode_index"], side=side,
                               start=start, pre=a, grasp=b, release=c, end=end)
                    for k, e in errors.items():
                        row[k] = int(np.count_nonzero(e[start:end+1]))
                        row[k+"_peak"] = float(e[start:end+1].max())
                        row[k+"_core"] = int(np.count_nonzero(e[a:c+1]))
                    rows.append(row)
    with (out / "candidates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for side, summary in totals.items():
        group = [row for row in rows if row["side"] == side]
        for profile in PROFILES:
            for field in ("state", "action"):
                key = f"{profile}_{field}"
                summary[key+"_pass"] = sum(row[key] == 0 for row in group)
            summary[profile+"_both_pass"] = sum(
                row[profile+"_state"] == row[profile+"_action"] == 0 for row in group)
    write_json(out / "audit.json", totals)
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "grasp_templates")
    args = parser.parse_args()
    audit(args.data, args.models, args.out)
