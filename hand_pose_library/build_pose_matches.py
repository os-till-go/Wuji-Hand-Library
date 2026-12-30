"""Find close index and middle finger readings before looking at images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from right_finger_check import DATA
from right_tcp_projection import intrinsics, sdk_rays
from right_tcp_transfer import BASE, SERIALS

from .build_transfer import CUTS, contours, decode, read
from .extract import read_dataset, snapshot
from .recordings import TEMPLATES
from .transfer import separation


def measure(image, cam, site):
    boxes = ([(764, 370, 836, 435), (615, 413, 686, 479)] if site else
             [(352, 248, 408, 302), (300, 268, 337, 319)])
    if image.shape[:2] != cam["rgb"].shape[:2] or str(cam["serial"]) != SERIALS["right"][1]:
        raise ValueError("Check camera and resolution")
    it = intrinsics(cam["k"], cam["D"], image.shape)
    angles = []
    for cut in CUTS:
        uv = contours(image, boxes, cut, 4 if site else 2)
        rays = sdk_rays(it, uv)
        angles.append(separation(rays))
        if cut == 65:
            result = dict(uv=uv.tolist(), rays=rays.tolist(), angle_deg=angles[-1])
    result.update(sensitivity_deg=angles)
    return result


def crop(image, row, site, name):
    # Same nominal pixels per radian to aid visual comparison of the two resolutions.
    x, y, width, height = (550, 325, 332, 199) if site else (250, 225, 200, 120)
    view = cv2.resize(image[y:y+height, x:x+width], (600, 360))
    u, v = np.rint((np.array(row["uv"])-[x, y]+.5)*600/width-.5).astype(int)
    cv2.line(view, u, v, (0, 165, 255), 2, cv2.LINE_AA)
    for p in (u, v):
        cv2.drawMarker(view, p, (80, 255, 150), cv2.MARKER_DIAMOND, 20, 2, cv2.LINE_AA)
    title = np.full((56, 600, 3), 30, "uint8")
    cv2.putText(title, f"{name}    {row['angle_deg']:.2f} deg", (15, 36),
                0, .74, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([title, view])


def receive_times(root, episode):
    keys = ["observation.source_receive_monotonic_ns", "observation.camera_receive_monotonic_ns"]
    features = read(root/"meta/info.json")["features"]
    table = pq.read_table(sorted((root/"data").glob("*/*.parquet")), columns=[*keys, "frame_index"],
                          filters=[("episode_index", "=", episode)])
    if not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table))):
        raise ValueError("Check receive timestamp ordering")
    return [np.stack(table[k].to_numpy())[:, features[k]["names"].index(source)]
            for k, source in zip(keys, ["right.hand_state", "observation.images.right"], strict=True)]


def build(base):
    rows, tiles = [], []
    ref = read(TEMPLATES/"right_review.json")["records"]
    for r in ref:
        if r["pose"] != "home":
            continue
        with np.load(BASE/r["tag"]/"right_wrist.npz") as cam:
            image = cam["rgb"][:, :, ::-1]
            row = measure(image, cam, True)
            row.update(tag=r["tag"], q_rad=r["wrist_median_rad"][4:12])
            rows.append(row)
            tiles.append(crop(image, row, True, r["tag"]))
    ref_q = np.array([r["q_rad"] for r in rows])
    matches, panels, counts = [], [], {}
    with np.load(DATA/"105702/wrist.npz") as cam:
        for group in range(1, 17):
            root = base/f"classify_liquid_bottle_{group}"
            identity = read(root/"meta/wuji_vr_recording.json")["cameras"]["observation.images.right"]
            if identity["sdk_serial"] != SERIALS["right"][1]:
                raise ValueError("Recheck historical camera")
            counts[group] = 0
            for side, ep, q, cmd, _ in read_dataset(root):
                if side != "right":
                    continue
                counts[group] += len(q)
                distance = np.max(abs(q[:, None, 4:12]-ref_q), axis=2)
                ids = np.flatnonzero(distance.min(axis=1) <= .01)
                if not len(ids):
                    continue
                video = snapshot(root, ep, side, q, cmd, 0)["videos"]["right"]
                frames = ids + video["frame"]
                hand_ns, camera_ns = receive_times(root, ep["episode_index"])
                best = None
                for n, frame, im in zip(ids, frames, decode(root/video["path"], frames), strict=True):
                    i = int(np.argmin(distance[n]))
                    row = measure(im, cam, False)
                    row.update(dataset=group, episode=ep["episode_index"], frame=int(n),
                               video_frame=int(frame), q_rad=q[n, 4:12].tolist(),
                               reference=rows[i]["tag"], max_delta_rad=distance[n, i])
                    near = int(np.argmin(abs(hand_ns-camera_ns[n])))
                    row.update(receive_delta_ms=(int(hand_ns[n])-int(camera_ns[n]))/1e6,
                               nearest_frame=near, nearest_q_rad=q[near, 4:12].tolist(),
                               nearest_delta_rad=float(np.max(abs(q[near, 4:12]-ref_q[i]))))
                    matches.append(row)
                    if best is None or distance[n, i] < best[0]:
                        label = f"Group {group}   EP {ep['episode_index']}   #{n}"
                        best = (distance[n, i], np.hstack([crop(im, row, False, label), tiles[i]]))
                panels.append(best[1])
    report = dict(hardware_enabled=False, matched_fingers=[2, 3], tolerance_rad=.01, counts=counts,
                  thresholds=CUTS, references=rows, matches=matches)
    (TEMPLATES/"pose_matches.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    if not cv2.imwrite(str(TEMPLATES/"pose_matches.jpg"), np.vstack(panels)):
        raise OSError("Cannot write matched observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    build(parser.parse_args().data)
