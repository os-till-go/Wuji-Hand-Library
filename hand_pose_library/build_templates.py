"""Reproduce manually reviewed segments. All phase boundaries are inclusive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from . import JOINTS, load_poses, violations
from .audit import profiles, write_json
from .extract import FPS, read_dataset
from .recordings import TEMPLATES, progress, lookup, export_preview

# side, dataset, episode, id, class, object, original catalogue ID, phase landmarks
# Start, pregrasp, end of closure, stable hold, release onset, released, withdrawal.
REVIEWS = [
    ("right", 7, 11, "right_01", "water_bottle_side", "绿标透明瓶", "01",
     (1625, 1685, 1745, 1787, 1830, 1870, 1900)),
    ("right", 3, 6, "r03_ep06", "water_bottle_side", "绿标透明瓶", None,
     (1941, 1991, 2046, 2099, 2192, 2227, 2284)),
    ("left", 2, 36, "l02_ep36", "thin_bottle_diagonal", "细高蓝瓶", None,
     (1053, 1103, 1163, 1242, 1352, 1423, 1468)),
    ("left", 2, 22, "l02_ep22", "thin_bottle_top", "细高蓝瓶", None,
     (1118, 1168, 1222, 1310, 1437, 1595, 1635)),
    ("left", 2, 21, "l02_ep21", "unknown", "细高蓝瓶", None,
     (1202, 1230, 1300, 1448, 1551, 1677, 1745)),
    ("left", 5, 6, "l05_ep06", "thin_bottle_top", "细高蓝瓶", None,
     (829, 879, 930, 993, 1143, 1210, 1260)),
]
PHASES = ("start", "pregrasp", "closed", "grasp", "release_start", "release", "end")
# Stable pre-contact observations of the demonstrated opening. Object-specific.
OPEN = {"left": ("l05_ep06", 839), "right": ("r03_ep06", 1970)}


def times(root, ep, side, frames):
    info = json.loads((root / "meta/info.json").read_text())["features"]
    record = json.loads((root / "meta/wuji_vr_recording.json").read_text())
    if (record["action_semantics"]["arm_action"] != "absolute_joint_target"
            or record["units"]["arm_joint_position"] != "rad"
            or side+".arm_target" not in record["action_sources"]):
        raise ValueError("Unknown arm action semantics")
    keys = ["action", "timestamp", "frame_index", "observation.sample_time_ns",
            "observation.action_sample_time_ns", "observation.camera_frame_id",
            "observation.source_stamp_ns", "observation.action_source_stamp_ns"]
    table = pq.read_table(sorted((root / "data").glob("*/*.parquet")), columns=keys,
                          filters=[("episode_index", "=", ep["episode_index"])])
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(ep["length"])):
        raise ValueError("Wrong episode order")

    def select(k, names=None):
        vals = np.stack(table[k].to_numpy())[frames].reshape(len(frames), -1)
        if names is None:
            return vals[:, 0]
        return vals[:, [info[k]["names"].index(n) for n in names]]

    t = select("timestamp")
    ns = select("observation.sample_time_ns")
    action_ns = select("observation.action_sample_time_ns")
    if (not np.allclose(np.diff(t), 1/FPS, atol=2e-5) or np.any(np.diff(ns) <= 0)
            or np.any(np.diff(action_ns) <= 0)):
        raise ValueError("Time discontinuity")
    arm_action = select("action", [f"{side}_fr3_joint{i}" for i in range(1, 8)])
    return dict(arm_action=arm_action, timestamp=t, sample_time_ns=ns, action_sample_time_ns=action_ns,
                state_stamp_ns=select("observation.source_stamp_ns",
                                      [side+".arm_state", side+".hand_state"]),
                action_stamp_ns=select("observation.action_source_stamp_ns",
                                       [side+".arm_target", side+".hand_command"]),
                camera_frame_id=select("observation.camera_frame_id",
                                       ["observation.images.top", "observation.images."+side]))


def geometry(arrays, fr3, hand, side, python):
    # Keep ROS's Pinocchio / NumPy ABI separate from the data-processing packages.
    with TemporaryDirectory() as tmp:
        file = Path(tmp)/"geometry.npz"
        np.savez(file, arm_state=arrays["arm_state"], hand_state=arrays["hand_state"])
        subprocess.run([python, "-s", "-B", str(Path(__file__).with_name("geometry.py")),
                        str(file), side, str(fr3), str(hand)], check=True)
        with np.load(file) as result:
            arrays.update({k: result[k] for k in result if result[k].ndim})
            return dict(pinocchio=str(result["pinocchio"]), mesh_pairs=int(result["pair_count"]),
                        fr3_sha256=hashlib.sha256(fr3.read_bytes()).hexdigest(),
                        hand_sha256=hashlib.sha256(hand.read_bytes()).hexdigest())


def camera_frames(path, start, length):
    # Concatenated MP4s have timestamp gaps. Resolve actual PTS by display index.
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        pts = sorted(p.pts for p in movie.demux(stream) if p.pts is not None)
        if len(pts) != stream.frames or len(set(pts)) != len(pts) or start+length > len(pts):
            raise ValueError(f"Ambiguous camera frame mapping in {path}")
        movie.seek(pts[start], stream=stream)
        decoded = (f for f in movie.decode(stream) if f.pts >= pts[start])
        for i in range(start, start+length):
            frame = next(decoded)
            if frame.pts != pts[i]:
                raise ValueError("Camera seek mismatch")
            yield frame.to_image().resize((640, 360), getattr(Image, "Resampling", Image).LANCZOS)


def video(root, folder, ep, side, landmarks, arrays):
    cameras, sources = [], {}
    frames = arrays["frame_index"]
    for camera in ("top", side):
        key = f"videos/observation.images.{camera}"
        path = f"{key}/chunk-{ep[key+'/chunk_index']:03d}/file-{ep[key+'/file_index']:03d}.mp4"
        offset = round(FPS*ep[key+"/from_timestamp"])
        sources[camera] = dict(path=path, offset=offset)
        arrays[camera+"_video_frame"] = frames+offset
        cameras.append(camera_frames(root/path, int(frames[0])+offset, len(frames)))
    # The two views are encoded together so a browser seek cannot desynchronise them.
    sheet = Image.new("RGB", (800, 7*241), "#17242b")
    with av.open(str(folder/"evidence.mp4"), "w") as output:
        track = output.add_stream("libx264", rate=FPS)
        track.width, track.height, track.pix_fmt = 1280, 360, "yuv420p"
        track.options = {"crf": "23", "preset": "fast", "g": "15", "threads": "3"}
        for frame, top, wrist in zip(frames, *cameras, strict=True):
            view = Image.new("RGB", (1280, 360))
            view.paste(top)
            view.paste(wrist, (640, 0))
            output.mux(track.encode(av.VideoFrame.from_image(view)))
            if frame in landmarks:
                row = landmarks.index(frame)
                sheet.paste(view.resize((800, 225)), (0, row*241+16))
                ImageDraw.Draw(sheet).text((4, row*241), f"{PHASES[row]}   FR {frame}", fill="white")
        output.mux(track.encode())
    sheet.save(folder/"review.jpg", quality=88)
    return sources


def timing(arrays):
    camera_step = np.diff(arrays["camera_frame_id"], axis=0)
    return dict(max_state_skew_ms=float(np.abs(np.diff(arrays["state_stamp_ns"], axis=1)).max()/1e6),
                camera_order=["top", "wrist"],
                camera_repeats=(camera_step == 0).sum(axis=0).tolist(),
                camera_skips=(camera_step > 1).sum(axis=0).tolist(),
                camera_reversals=(camera_step < 0).sum(axis=0).tolist())


def export(case, args, writer, refs):
    side, number, episode, name, category, bottle, original, marks = case
    start, pre, closed, grasp, release_start, release, end = marks
    if not np.all(np.diff(marks) > 0):
        raise ValueError("Invalid phase order")
    root = args.data/f"classify_liquid_bottle_{number}"
    folder = args.out/side/name
    folder.mkdir(parents=True, exist_ok=True)
    ep, state, action, arm = next((ep, x, y, q) for s, ep, x, y, q in read_dataset(root)
                                  if s == side and ep["episode_index"] == episode)
    frames = np.arange(start, end+1)
    if start < 0 or end >= len(state):
        raise ValueError("Clip outside episode")
    arrays = dict(frame_index=frames, hand_state=state[frames], hand_action=action[frames],
                  arm_state=arm[frames], **times(root, ep, side, frames))
    model = geometry(arrays, args.fr3, args.models/f"wuji-hand-description/urdf/{side}-ros.urdf",
                     side, args.python)
    sources = video(root, folder, ep, side, marks, arrays)
    if any(len(v) != len(frames) or (v.dtype.kind == "f" and not np.isfinite(v).all())
           for v in arrays.values()):
        raise ValueError("Invalid sample")
    np.savez_compressed(folder/"recording.npz", **arrays)
    for k, frame in [("pregrasp", pre), ("grasp", grasp), ("release", release)]:
        np.save(folder/(k+".npy"), state[frame])
    reversals = {}
    for phase, a, b in [("close", pre, closed), ("release", release_start, release)]:
        segment = {k: v[a-start:b-start+1] for k, v in arrays.items()}
        segment["progress"] = progress(segment["hand_state"])
        q = segment["hand_state"]
        direction = q[-1] - q[0]
        if np.linalg.norm(direction) < 1e-6:
            raise ValueError("No net displacement")
        projection = (q-q[0]) @ direction / (direction @ direction)
        reversals[phase] = float(np.max(np.maximum.accumulate(projection) - projection))
        for fraction in (0, .25, .5, .75, 1):
            lookup(segment["progress"], fraction)
        np.savez_compressed(folder/(phase+"_trajectory.npz"), **segment)
    counts = {"state": 0, "action": 0, "collision": 0}
    for i, f in enumerate(frames):
        issues = []
        for field, values in [("state", state), ("action", action)]:
            bad = violations(side, values[f])
            counts[field] += bool(bad)
            for joint, excess in bad.items():
                j = JOINTS.index(joint)
                issues.append([field, joint, values[f, j], refs["lower"][j], refs["upper"][j], excess])
        collisions = arrays["collision_pairs"][i]
        counts["collision"] += bool(collisions)
        for issue in issues or [[""]*6]:
            writer.writerow([side, name, number, episode, f, refs["sha256"], *issue, collisions])
    # Direction is based on actual displacement of the flange, not wrist orientation alone.
    direction_end = pre+10
    xyz = arrays["eef_position"]
    delta = xyz[direction_end-start] - xyz[0]
    angle = np.degrees(np.arctan2(np.linalg.norm(delta[:2]), -delta[2]))
    wrist = Rotation.from_quat(arrays["eef_quaternion"][pre-start]).as_matrix()[:, 2]
    reasons = [key for key, n in counts.items() if n]
    if category == "unknown":
        reasons.append("direction")
    entry = dict(id=name, side=side, category=category, object=bottle, original=original,
                 dataset=number, episode=episode, frames=len(frames), flags=counts,
                 offline_checks="review" if reasons else "pass", review_reasons=reasons,
                 simulation_verified=False, hardware_verified=False, hardware_enabled=False)
    meta = dict(**entry, timing=timing(arrays), max_projected_backtrack=reversals,
                landmarks=dict(zip(PHASES, marks)), video=sources, model=model,
                direction_frames=[start, direction_end], approach_delta_m=delta.tolist(),
                angle_from_down_deg=float(angle), flange_z_at_pregrasp=wrist.tolist(),
                height_change_to_hold_m=float(xyz[grasp-start, 2]-xyz[pre-start, 2]),
                max_sample_gap_ms=float(np.max(np.diff(arrays["sample_time_ns"]))/1e6),
                max_joint_step_rad=float(np.abs(np.diff(arrays["hand_state"], axis=0)).max()),
                review="瓶身握持，顶视可见随手抬升、移到支撑面，腕部可见松开后撤手",
                palm_transform=None, bottle_diameter_m=None)
    write_json(folder/"metadata.json", meta)
    print(name, counts, round(angle, 1), meta["max_sample_gap_ms"], meta["max_joint_step_rad"], flush=True)
    export_preview(folder)
    return entry


def build(args):
    config = profiles(args.models)
    if config != json.loads((args.out/"limits.json").read_text()):
        raise ValueError("Re-run the limit audit for these models")
    entries, poses = [], {}
    with (args.out/"validation.csv").open("w", newline="") as report:
        writer = csv.writer(report, lineterminator="\n")
        writer.writerow(["side", "template", "dataset", "episode", "frame", "urdf_sha256",
                         "field", "joint", "value_rad", "lower", "upper", "excess_rad", "mesh_pairs"])
        for case in REVIEWS:
            entries.append(export(case, args, writer, config[case[0]]["library"]))
    for side, (name, frame) in OPEN.items():
        home = load_poses(side)["home"]
        np.save(args.out/side/"home.npy", home["state"])
        with np.load(args.out/side/name/"recording.npz") as clip:
            idx, = np.flatnonzero(clip["frame_index"] == frame)
            q = clip["hand_state"][idx]
            np.save(args.out/side/"open.npy", q)
            poses[side] = dict(home={k: home[k] for k in ("dataset","episode","frame","violations")},
                               open=dict(template=name, frame=frame, violations=violations(side, q),
                                         span_m=clip["tip_distances_m"][idx].tolist(),
                                         range_11_frames_rad=float(np.ptp(clip["hand_state"][idx-5:idx+6],
                                                                          axis=0).max()),
                                         verified_for_hardware=False))
    write_json(args.out/"manifest.json", dict(schema=1, fps=FPS, joints=JOINTS, poses=poses,
               arm_joints=[f"fr3_joint{i}" for i in range(1, 8)], angles="rad",
               timestamp="episode seconds", sample_time_ns="ROS clock", action="absolute joint target",
               arm_action="same-side absolute joint target in rad",
               eef="same-side fr3_link0 <- fr3_link8", translation="m", quaternion="xyzw",
               templates=entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("fr3", type=Path)
    parser.add_argument("--out", type=Path, default=TEMPLATES)
    parser.add_argument("--python", default="/usr/bin/python3", help="ROS Python with Pinocchio")
    build(parser.parse_args())
