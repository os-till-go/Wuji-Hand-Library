"""Offline extraction from the three annotated 2026-12-29 static records. No device access."""
import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import ARM_SIDES, JOINTS, ROOT
from .spacing import PAIRS, distances, measurement

# Original 1280x720 silhouette extrema, index through little. Bound to the capture times below.
PIXELS = {
    ("141826", "left"): ([(156,103),(110,116),(76.5,130),(39,142)],
                         [(589,623),(705,561),(776,493),(842,401)]),
    ("142703", "left"): ([(155,103),(110,116),(76.5,130),(39,142)],
                         [(589,623),(693,568),(775,493),(842,401)]),
    ("141826", "right"): ([(1130,60),(1180,53),(1224,54),(1259,49)],
                          [(883,524),(719,567),(596,554),(500,553)]),
    ("142703", "right"): ([(1130,61),(1180.5,53),(1225,54),(1258.5,49)],
                          [(883,524),(719,567),(596,554),(504,548)]),
    ("162415", "right"): ([(1159,79),(1218,67),(1247,63),(1270,58)],
                          [(802,455),(619,505),(535,506),(475,505)]),
}
STAMPS = {
    "141826": (1798525112634752258, 1798525116169074362, 1798525118714828251),
    "142703": (1798525630194129609, 1798525633987591587, 1798525636678369253),
    "162415": (1798532659529760936, 1798532662314750989, 1798532664883688612),
}


def cap(path):
    # Use the same 7.3 mm distal band even where the local tip frame differs.
    raw = np.fromfile(path, dtype="3<f4,(3,3)<f4,<u2", offset=84)
    vertices = raw["f1"].reshape(-1, 3).astype(float)*1000
    v = np.unique(vertices[vertices[:, 2] >= vertices[:, 2].max()-7.3], axis=0)
    fit = least_squares(lambda x: np.linalg.norm(v-x[:3], axis=1)-x[3], [-1, 0, -4, 6])
    residual = float(np.percentile(abs(fit.fun), 90))
    if not fit.success or residual > 1 or abs(fit.x[3]-6.36) > .5:
        raise ValueError("Recheck fingertip mesh")
    return dict(offset_mm=fit.x[:3].tolist(), radius_mm=float(fit.x[3]), p90_mm=residual,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def model_spacing(path, side, q, profile, caps):
    if hashlib.sha256(path.read_bytes()).hexdigest() != profile["sha256"]:
        raise ValueError("Unexpected URDF")
    joints = {j.get("name"): j for j in ET.parse(path).findall("joint")}
    points = []
    for finger in range(2, 6):
        transform = np.eye(4)
        for suffix in ("joint1", "joint2", "joint3", "joint4", "tip_fixed"):
            name = f"finger{finger}_{suffix}"
            j = joints[f"{side}_{name}"]
            origin = j.find("origin")
            local = np.eye(4)
            local[:3, 3] = 1000*np.fromstring(origin.get("xyz"), sep=" ")
            r = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            if suffix != "tip_fixed":
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                r = r * Rotation.from_rotvec(axis/np.linalg.norm(axis) * q[JOINTS.index(name)])
            local[:3, :3] = r.as_matrix()
            transform = transform @ local
        points.append((transform @ [*caps[finger-2]["offset_mm"], 1.])[:3])
    return distances(points).tolist()


def rays(cam, pixels):
    k = cam["k"]
    intr = rs.intrinsics()
    intr.width, intr.height = 1280, 720
    intr.ppx, intr.ppy, intr.fx, intr.fy = k[0, 2], k[1, 2], k[0, 0], k[1, 1]
    intr.model = rs.distortion.inverse_brown_conrady
    intr.coeffs = cam["D"].tolist()
    return [[rs.rs2_deproject_pixel_to_point(intr, [u+x, v+y], 1.)[:2]
             for x, y in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]] for u, v in pixels]


def crop(cam, uv, top, side):
    x = (0 if side == "left" else 1000) if top else 400
    y, width, height = (0, 280, 180) if top else (345, 560, 360)
    image = cam["rgb"][y:y+height, x:x+width, ::-1]
    tile = cv2.resize(image, (560, 360), interpolation=cv2.INTER_LINEAR)
    for i, (u, v) in enumerate(uv, 2):
        px = round((u-x+.5)*560/image.shape[1]-.5)
        py = round((v-y+.5)*360/image.shape[0]-.5)
        color = (70, 220, 255) if i in (3, 4) else (180, 255, 150)
        cv2.circle(tile, (px, py), 6, color, 2, cv2.LINE_AA)
        cv2.putText(tile, str(i), (px-6, py+(24 if top else -13)), 0, .55, color, 2, cv2.LINE_AA)
    return tile


def inspect(folder, side, ids, models, config, caps):
    # Use the site's calibrated offline board detector and its existing corner minimum.
    from dual_board import detect
    tag = folder.name.split("-")[1]
    paths = [folder / f"{k}.npz" for k in ("top", side+"_wrist", side+"_hand")]
    with np.load(paths[0]) as top, np.load(paths[1]) as wrist, np.load(paths[2]) as hand:
        if any(str(cam["serial"]) != sn for cam, sn in zip((top, wrist, hand), ids)):
            raise ValueError("Device identity mismatch")
        stamps = [int(c["host_ns"]) for c in (top, wrist)]
        if stamps != [STAMPS[tag][0], STAMPS[tag][1+ARM_SIDES.index(side)]]:
            raise ValueError("Unannotated camera exposure")
        if any("inverse_brown" not in str(c["model"]) or c["rgb"].shape != (720,1280,3)
               for c in (top, wrist)):
            raise ValueError("Unexpected camera profile")
        ns, q = hand["ns"], hand["q"]
        if (q.shape != (len(ns), 5, 4) or not np.isfinite(q).all() or hand["errors"].any()
                or np.ptp(q, axis=0).max() > .05 or np.any(np.diff(ns) <= 0)):
            raise ValueError("Unstable feedback or hand fault")
        for stamp in stamps:
            if not ns[0] < stamp < ns[-1] or sum(abs(ns-stamp) < 250_000_000) < 3:
                raise ValueError("Unmatched hand feedback")
        idx = int(np.argmin(abs(ns-stamps[1])))
        state = q[idx].reshape(20)
        boards = [detect(paths[0], half=side), detect(paths[1])]
        row = dict(tag=folder.name, side=side, camera_ns=stamps, feedback_ns=int(ns[idx]),
                   hand_state=state.tolist(), samples=len(q), max_span_rad=float(np.ptp(q, axis=0).max()),
                   corners=[b["corners"] for b in boards],
                   sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
        for profile, base in (("library","wuji-hand-description"), ("retarget","wuji-description/hand/body")):
            spec = config[side][profile]
            row[profile+"_mm"] = model_spacing(models/base/"urdf"/spec["file"], side, state, spec, caps[side][profile])
        if min(row["corners"]) < 12:
            row["status"] = "insufficient_corners"
            return row, None
        if any(b["status"] != "single_view_only" or b["rms_px"] > 1.5 for b in boards):
            raise ValueError("Review board detection")
        tf = np.array(boards[0]["T_camera_board_m"]) @ np.linalg.inv(boards[1]["T_camera_board_m"])
        tf[:3, 3] *= 1000
        a, b = PIXELS[tag, side]
        row.update(status="paired", top_from_wrist_mm=tf.tolist(), top_px=a, wrist_px=b,
                   board_rms_px=[board["rms_px"] for board in boards],
                   top_rays=rays(top, a), wrist_rays=rays(wrist, b))
        row.update(measurement(row))
        tile = np.hstack([crop(top, a, True, side), crop(wrist, b, False, side)])
        cv2.putText(tile, f"{tag}    {side}", (14, 330), 0, .85, (255,255,255), 2, cv2.LINE_AA)
        return row, tile


def build(local, recent, models, out):
    hands = json.loads((local/"initial_pose.json").read_text())["hands"]
    cameras = json.loads((local/"camera-audit/profiles.json").read_text())["cameras"]
    limits = json.loads((out/"limits.json").read_text())
    caps = {}
    for side in ARM_SIDES:
        caps[side] = {}
        for profile, base in (("library","wuji-hand-description"), ("retarget","wuji-description/hand/body")):
            folder = models/base/"meshes"/side
            caps[side][profile] = [cap(folder/f"{side}_finger{i}_tip_link.STL") for i in range(2, 6)]
    rows, tiles = [], []
    for tag in STAMPS:
        folder = (recent if tag == "162415" else local/"calib/dual") / ("20261229-"+tag)
        for side in ARM_SIDES:
            ids = (cameras["top"]["serial"], cameras[side+"_wrist"]["serial"], hands[side]["serial_number"])
            row, tile = inspect(folder, side, ids, models, limits, caps)
            rows.append(row)
            if tile is not None:
                tiles.append(tile)
    result = dict(pairs=PAIRS, joints=JOINTS, hardware_enabled=False, caps=caps, records=rows)
    (out/"spacing.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    if not cv2.imwrite(str(out/"spacing.jpg"), np.vstack(tiles)):
        raise OSError("Failed to save observation sheet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("local", "recent", "models"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"grasp_templates")
    build(**vars(parser.parse_args()))
