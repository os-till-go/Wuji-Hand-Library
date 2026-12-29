"""Offline comparison of real demonstration windows against a dated device snapshot."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from . import ARM_SIDES, JOINTS, ROOT, load_poses

FIELDS = ("state", "action")
EXTRA = ("classify_liquid_bottle_bak", "classify_liquid_bottle_bak1",
         "classify_liquid_bottle_test", "joint_1", "test_data")


def snapshot(folder):
    doc = json.loads((folder / "device_limits.json").read_text())
    if doc["unit"] != "rad" or doc["joints"] != JOINTS:
        raise ValueError("Unexpected units or joint order")
    for side in ARM_SIDES:
        hand = doc["hands"][side]
        low, high, q = (np.asarray(hand[k]) for k in ("lower", "upper", "first_state"))
        if (hand["handedness"] != int(side == "left") or hand["errors"]
                or any(v.shape != (20,) or not np.isfinite(v).all() for v in (low, high, q))
                or np.any(low >= high)):
            raise ValueError(f"Invalid device snapshot for {side}")
    return doc["hands"]


def excess(q, limits):
    return np.maximum(np.maximum(limits["lower"] - q, q - limits["upper"]), 0.)


def violations(q, limits):
    e = excess(q, limits)
    return dict(frames=int(np.count_nonzero(e.max(axis=1))), peak_rad=float(e.max()),
                joints={JOINTS[j]: int(n) for j, n in enumerate((e > 0).sum(axis=0)) if n})


def catalogue(device, side):
    records = load_poses(side)
    return {field: [name for name, pose in records.items()
                    if np.any(excess(np.array(pose[field]), device))]
            for field in FIELDS}


def collect(data, folder, tmp, writer):
    from .extract import read_dataset, find_cycles, FPS

    devices = snapshot(folder)
    models = json.loads((folder / "limits.json").read_text())
    totals = {s: dict(frames=0, state=0, action=0) for s in ARM_SIDES}
    for side, limits in devices.items():
        totals[side]["catalogue_outside_device"] = catalogue(limits, side)
        totals[side]["index_j2_at_retarget_upper"] = 0
    rows, seen, extra = [], set(), {}
    with (folder / "candidates.csv").open() as f:
        expected = list(csv.DictReader(f))
    for name in [str(i) for i in range(1, 17)] + list(EXTRA):
        primary = name.isdecimal()
        path = data / (f"classify_liquid_bottle_{name}" if primary else name)
        if not primary:
            extra[name] = dict(side_episodes=0, duplicates=0, candidates=0)
        for side, ep, state, action, arm in read_dataset(path):
            digest = hashlib.sha256()
            for q in (state, action, arm):
                digest.update(q.tobytes())
            key = side, digest.digest()
            if primary:
                totals[side]["frames"] += len(state)
                j = JOINTS.index("finger2_joint2")
                upper = models[side]["retarget"]["upper"][j]
                totals[side]["index_j2_at_retarget_upper"] += int(
                    np.count_nonzero(np.abs(action[:, j] - upper) <= 1e-6))
                for field, q in zip(FIELDS, (state, action)):
                    totals[side][field] += violations(q, devices[side])["frames"]
            else:
                extra[name]["side_episodes"] += 1
                if key in seen:
                    extra[name]["duplicates"] += 1
                    continue
            seen.add(key)
            windows = np.zeros(len(state), dtype=bool)
            for a, b, c in find_cycles(state, action, arm):
                start, end = max(0, a-FPS), min(len(state)-1, c+FPS)
                row = dict(dataset=name, episode=ep["episode_index"], side=side,
                           start=start, pre=a, grasp=b, release=c, end=end)
                if not primary:
                    extra[name]["candidates"] += 1
                windows[start:end+1] = True
                window = np.stack([q[start:end+1] for q in (state, action)])
                for profile in ("library", "retarget", "device"):
                    limits = devices[side] if profile == "device" else models[side][profile]
                    for field, q in zip(FIELDS, window):
                        row[f"{profile}_{field}"] = violations(q, limits)["frames"]
                if primary and any(str(v) != expected[len(rows)][k]
                                   for k, v in row.items() if not k.startswith("device_")):
                    raise ValueError(f"Candidate changed: {row}")
                np.save(tmp / f"{len(rows)}.npy", window)
                rows.append(row)
            limits = devices[side]
            for field, q in zip(FIELDS, (state, action)):
                bad = excess(q, limits)
                for f, j in zip(*np.nonzero((bad > 0) & windows[:, None])):
                    low, high = limits["lower"][j], limits["upper"][j]
                    writer.writerow([name, ep["episode_index"], side, f, field, JOINTS[j],
                                     q[f, j], low, high, -bad[f, j] if q[f, j] < low else bad[f, j],
                                     limits["read_at"]])
    if sum(r["dataset"].isdecimal() for r in rows) != len(expected):
        raise ValueError("Candidate count changed")
    return rows, totals, extra


def passed(row):
    return all(int(v) == 0 for k, v in row.items()
               if k.endswith(("_state", "_action", "_intersection")))


def evidence(data, folder, rows):
    """Paired original camera frames for all windows passing every numerical check."""
    import pyarrow.parquet as pq
    from PIL import Image
    from .build_templates import camera_frames, FPS

    selected = [r for r in rows if passed(r)]
    output = folder / "screen.jpg"
    if not selected:
        output.unlink(missing_ok=True)
        return
    sheet = Image.new("RGB", (8 * 224, len(selected) * 126))
    for i, row in enumerate(selected):
        name = row["dataset"]
        root = data / (f"classify_liquid_bottle_{name}" if name.isdecimal() else name)
        episodes = pq.read_table(sorted((root / "meta/episodes").glob("*/*.parquet")))
        ep, = [e for e in episodes.to_pylist() if e["episode_index"] == int(row["episode"])]
        for j, view in enumerate(("top", row["side"])):
            key = "videos/observation.images." + view
            path = root / key / f"chunk-{ep[key+'/chunk_index']:03d}" / f"file-{ep[key+'/file_index']:03d}.mp4"
            offset = round(FPS * ep[key+"/from_timestamp"])
            for k, stage in enumerate(("pre", "grasp", "release", "end")):
                photo, = camera_frames(path, offset + int(row[stage]), 1)
                sheet.paste(photo.resize((224, 126)), ((2*k+j)*224, i*126))
    sheet.save(output, quality=93)


def screen(data, models, folder, python):
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        with gzip.open(tmp / "device_violations.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "episode", "side", "frame", "field", "joint",
                             "value_rad", "lower", "upper", "signed_excess_rad", "read_at"])
            rows, totals, extra = collect(data, folder, tmp, writer)
        for side in ARM_SIDES:
            indices = [i for i, r in enumerate(rows) if r["side"] == side]
            (tmp / f"{side}.json").write_text(json.dumps(indices))
        subprocess.run([python, "-s", "-B", "-m", "hand_pose_library.mesh_review",
                        str(models), str(folder), temp], check=True)
        report = json.loads((tmp / "review.json").read_text())
        for i, row in enumerate(rows):
            flags = report["windows"][str(i)]
            for profile in ("library", "retarget"):
                for field in FIELDS:
                    key = f"{profile}_{field}_intersection"
                    row[key] = flags[key]
        del report["windows"]
        shutil.copyfile(tmp / "device_violations.csv.gz", folder / "device_violations.csv.gz")
    report.update(primary=totals, extra=extra)
    for group in ("primary", "supplementary"):
        for side in ARM_SIDES:
            subset = [r for r in rows if r["side"] == side
                      and r["dataset"].isdecimal() == (group == "primary")]
            stats = report.setdefault(group, {}).setdefault(side, {})
            stats["windows"] = len(subset)
            for profile in ("device", "library", "retarget"):
                stats[profile+"_pass"] = sum(r[profile+"_state"] == r[profile+"_action"] == 0
                                             for r in subset)
            for field in FIELDS:
                for profile in ("library", "retarget"):
                    key = f"{profile}_{field}_intersection"
                    stats[key+"_free"] = sum(r[key] == 0 for r in subset)
            stats["all_pass"] = sum(map(passed, subset))
    with (folder / "screen.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (folder / "review.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    evidence(data, folder, rows)
    print(totals, report["supplementary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT / "grasp_templates")
    parser.add_argument("--python", default="/usr/bin/python3")
    args = parser.parse_args()
    screen(args.data, args.models, args.folder, args.python)
