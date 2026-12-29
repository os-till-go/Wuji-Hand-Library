"""Mine paired pregrasp, hold and release examples from 30 Hz LeRobot v3 recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.cluster.vq import kmeans2
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths

from . import ARM_SIDES, JOINTS, violations

PHASES = ("pregrasp", "grasp", "release")
# The wrist video shows an empty hand moving away after a previous release.
REJECTED_HOLDS = {("left", "classify_liquid_bottle_4", 3, 657)}
FPS = 30
WINDOW = 11


def read_dataset(folder):
    meta = folder / "meta"
    info = json.loads((meta / "info.json").read_text())
    record = json.loads((meta / "wuji_vr_recording.json").read_text())
    if (info["robot_type"] != "franka_dual_gello_joint_absolute_wujihand"
            or info["fps"] != FPS or info["codebase_version"] != "v3.0"
            or record["units"]["hand_joint_position"] != "rad"
            or record["action_semantics"]["hand_action"] != "absolute_joint_command"):
        raise ValueError(f"Unsupported recording: {folder}")
    table = pq.read_table(sorted((folder / "data").glob("*/*.parquet")),
                          columns=["episode_index", "frame_index", "observation.state", "action"])
    episodes = pq.read_table(sorted((meta / "episodes").glob("*/*.parquet"))).to_pylist()
    if len(episodes) != info["total_episodes"] or len(table) != info["total_frames"]:
        raise ValueError(f"Incomplete dataset: {folder}")
    arrays = {}
    for key, prefix in [("observation.state", "hand_"), ("action", "hand_cmd_")]:
        names = info["features"][key]["names"]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate features: {folder}/{key}")
        matrix = np.stack(table[key].to_numpy()).astype(float)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite values: {folder}/{key}")
        for side in ARM_SIDES:
            arrays[side, key] = matrix[:, [names.index(f"{side}_{prefix}{j}") for j in JOINTS]]
            if key == "observation.state":
                arrays[side, "arm"] = matrix[:, [names.index(f"{side}_fr3_joint{i}") for i in range(1, 8)]]
    ep_ids, frames = (table[k].to_numpy() for k in ("episode_index", "frame_index"))
    cursor = 0
    for ep in sorted(episodes, key=lambda e: e["dataset_from_index"]):
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        sl = slice(start, end)
        if (start != cursor or end - start != ep["length"]
                or not np.all(ep_ids[sl] == ep["episode_index"])
                or not np.array_equal(frames[sl], np.arange(ep["length"]))):
            raise ValueError(f"Episode boundary mismatch: {folder}/{ep['episode_index']}")
        cursor = end
        for side in ARM_SIDES:
            yield side, ep, *(arrays[side, k][sl] for k in ("observation.state", "action", "arm"))
    if cursor != len(table):
        raise ValueError(f"Unindexed rows: {folder}")


def find_cycles(state, action, arm):
    """Propose a triplet only for stable closures with arm movement and reopening."""
    # Finger 2..5 flexion excludes the lateral joint 2. Smooth before peak detection.
    fingers = state.reshape(-1, 5, 4)[:, 1:]
    curl = uniform_filter1d(fingers[:, :, [0, 2, 3]].sum(axis=2).mean(axis=1), 9)
    peaks, props = find_peaks(curl, prominence=0.32, distance=FPS, wlen=FPS * 15)
    _, levels, left, right = peak_widths(
        curl, peaks, prominence_data=tuple(props[k] for k in ("prominences", "left_bases", "right_bases")))
    spread = (maximum_filter1d(state, WINDOW, axis=0)
              - minimum_filter1d(state, WINDOW, axis=0)).max(axis=1)
    half = WINDOW // 2
    for level, begin, end in zip(levels, left, right):
        a, b = int(np.ceil(begin)), int(np.floor(end))
        if b - a < FPS * 1.3 or np.linalg.norm(np.ptp(arm[a:b], axis=0)) < 0.18:
            continue
        # Reject empty-hand retractions with little sustained tracking discrepancy.
        # This is a selection heuristic, not a contact sensor.
        error = np.abs(action[a:b] - state[a:b]).max(axis=1)
        if np.median(error) < 0.055:
            continue
        # Stay near the closing/opening transitions to avoid unrelated idle postures.
        poses = []
        for lo, hi, holding in [(a - 40, a, False), (a, b, True), (b, b + 40, False)]:
            idx = np.arange(max(half, lo + half), min(len(state) - half, hi - half))
            idx = idx[(spread[idx] < (0.10 if holding else 0.18))
                      & ((curl[idx] > level) if holding else (curl[idx] < level))]
            if not len(idx):
                break
            if holding:
                center = np.median(state[idx], axis=0)
                score = np.linalg.norm(state[idx] - center, axis=1) + spread[idx]
            else:
                score = curl[idx] + 0.6 * spread[idx]
            poses.append(int(idx[np.argmin(score)]))
        if len(poses) == 3:
            yield poses


def snapshot(folder, ep, side, state, action, frame):
    s, a = state[frame], action[frame]
    videos = {}
    for camera in ("top", side):
        key = f"videos/observation.images.{camera}"
        path = f"{key}/chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        offset = round(ep[key + "/from_timestamp"] * FPS)
        videos[camera] = {"path": path, "frame": offset + frame}
    return dict(dataset=folder.name, episode=ep["episode_index"], frame=frame, videos=videos,
                state=s.tolist(), action=a.tolist(), max_error_rad=float(np.abs(s - a).max()),
                violations={k: violations(side, q) for k, q in [("state", s), ("action", a)]})


def representatives(cycles, count):
    """Cluster measured holds. Keep all three real frames from the same event."""
    if not cycles:
        raise ValueError("No complete cycles detected")
    x = np.array([triple[1]["state"] for triple in cycles])
    n = min(count, len(np.unique(x, axis=0)))
    centers, _ = kmeans2(x, n, minit="++", iter=40, seed=42, missing="raise")
    distances = np.linalg.norm(x[:, None, :] - centers, axis=2)
    labels = distances.argmin(axis=1)
    for i in np.argsort(-np.bincount(labels, minlength=n), kind="stable"):
        ids = np.flatnonzero(labels == i)
        best = ids[distances[ids, i].argmin()]
        yield cycles[best], len(ids)


def extract(data, output, count):
    cycles = {s: [] for s in ARM_SIDES}
    starts = {s: [] for s in ARM_SIDES}
    total = frames = 0
    for number in range(1, 17):
        folder = data / f"classify_liquid_bottle_{number}"
        for side, ep, state, action, arm in read_dataset(folder):
            if side == "left":
                total += 1
                frames += len(state)
            if number == 4:
                starts[side].append(snapshot(folder, ep, side, state, action, 0))
            for indices in find_cycles(state, action, arm):
                cycles[side].append([snapshot(folder, ep, side, state, action, i) for i in indices])
    (output / "poses").mkdir(parents=True, exist_ok=True)
    for side in ARM_SIDES:
        x = np.array([p["state"] for p in starts[side]])
        home = starts[side][np.linalg.norm(x - np.median(x, axis=0), axis=1).argmin()]
        poses = {"home": dict(home, phase="home", support=len(x))}
        for group, (triple, size) in enumerate(representatives(cycles[side], count), 1):
            hold = triple[1]
            if (side, hold["dataset"], hold["episode"], hold["frame"]) in REJECTED_HOLDS:
                continue
            for stage, sample in zip(PHASES, triple):
                poses[f"{stage}_{group:02d}"] = dict(sample, phase=stage, support=size)
        doc = dict(side=side, joints=JOINTS, unit="rad", fps=FPS, episodes=total, frames=frames,
                   candidates=len(cycles[side]), poses=poses)
        (output / "poses" / f"{side}.json").write_text(json.dumps(doc, indent=2) + "\n")
        print(side, total, frames, len(cycles[side]), "cycles", len(poses), "poses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clusters", type=int, default=6)
    args = parser.parse_args()
    if args.clusters < 1:
        parser.error("--clusters must be positive")
    extract(args.data, args.output, args.clusters)
