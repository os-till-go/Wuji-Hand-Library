"""Offline frozen-bias evaluation on separate recordings. Never alters stored poses."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from right_finger_check import DATA, FRAMES, sample
from right_tcp_review import MODEL, load_model, points
from right_tcp_transfer import SERIALS, projected_apexes

from . import JOINTS
from .build_right_review import read
from .recordings import TEMPLATES
from .transfer import horizontal, pixel_summary, robust_margin

# Four distal contours visible against the floor after release. No contact-frame guesses.
WINDOWS = {"right_01": (1878, 1900), "r03_ep06": (2244, 2284)}
CUTS = (50, 65, 80)


def decode(path, frames):
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        pts = sorted(p.pts for p in movie.demux(stream) if p.pts is not None)
        if len(pts) != len(set(pts)) or len(pts) != stream.frames:
            raise ValueError("Ambiguous movie timestamps")
        movie.seek(pts[frames[0]], stream=stream)
        decoded = (f for f in movie.decode(stream) if f.pts >= pts[frames[0]])
        for i in frames:
            frame = next(decoded)
            while frame.pts < pts[i]:
                frame = next(decoded)
            if frame.pts != pts[i] or (frame.width, frame.height) != (640, 480):
                raise ValueError("Check wrist stream")
            yield frame.to_ndarray(format="bgr24")


def observe(image, frame, cut):
    # Windows fixed by visual inspection of the source clips, independent of FK.
    # In the last r03 frames the thumb enters the upper right of the index window.
    boxes = [(356, 234, 400 if frame >= 2268 else 430, 323), (304, 268, 350, 352),
             (254, 291, 299, 359), (206, 304, 248, 368)]
    return contours(image, boxes, cut, 2)


def contours(image, boxes, cut, band):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    out = []
    for x, y, right, bottom in boxes:
        dark = (gray[y:bottom, x:right] < cut).astype("uint8")
        mask = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), "uint8"))
        mask -= np.minimum.accumulate(mask, axis=0)
        v, u = np.where(mask)
        if len(v) < 40 or v.min() < 2 or v.min() > len(mask)-6:
            raise ValueError(f"Inspect wrist contour at {x}, {y}")
        out.append([x+np.median(u[v <= v.min()+band]), y+v.min()])
    return np.array(out)


def projection(q, offsets, mesh, fw, cam, z):
    visual = np.array(q, dtype=float, copy=True).reshape(5, 4)
    visual[1:, 1] += offsets
    # projected_apexes already adds 41 mm along flange Z.
    change = np.eye(4)
    change[2, 3] = z-41
    return projected_apexes(points(mesh, visual), np.linalg.inv(fw) @ change, cam, -1)


def match_log(root, meta, recording):
    features = read(root/"meta/info.json")["features"]
    config = read(root/"meta/wuji_vr_recording.json")
    camera = "observation.images.right"
    if config["cameras"][camera]["sdk_serial"] != SERIALS["right"][1]:
        raise ValueError("Different wrist camera")
    arm = "observation.source_receive_monotonic_ns"
    eye = "observation.camera_receive_monotonic_ns"
    fid = "observation.camera_frame_id"
    state = "observation.state"
    table = pq.read_table(sorted((root/"data").glob("*/*.parquet")),
                          columns=["frame_index", state, arm, eye, fid],
                          filters=[("episode_index", "=", meta["episode"])])
    frames = recording["frame_index"]

    def field(key, names):
        return np.stack(table[key].to_numpy())[frames][:, [features[key]["names"].index(n) for n in names]]

    if (not np.array_equal(table["frame_index"].to_numpy()[frames], frames)
            or not np.array_equal(field(state, ["right_hand_"+j for j in JOINTS]), recording["hand_state"])
            or not np.array_equal(field(fid, [camera]).ravel(), recording["camera_frame_id"][:, 1])):
        raise ValueError("Original recording disagrees with archived rows")
    return field(arm, ["right.hand_state"]).ravel(), field(eye, [camera]).ravel()


def tile(image, label, row):
    view = cv2.resize(image[186:396, 160:500], (680, 420))
    for uv, color, symbol in [(row["observed_px"], (70, 255, 130), cv2.MARKER_DIAMOND),
                              (row["projections_px"]["raw"], (0, 166, 255), cv2.MARKER_CROSS),
                              (row["projections_px"]["joint_fit"], (255, 210, 0), cv2.MARKER_TILTED_CROSS)]:
        for point in np.asarray(uv):
            pos = tuple(np.rint((point-[160, 186])*2+.5).astype(int))
            cv2.drawMarker(view, pos, color, symbol, 17, 2, cv2.LINE_AA)
    banner = np.full((56, 680, 3), 30, "uint8")
    a, b, c = [horizontal(uv)[0] for uv in (row["observed_px"], row["projections_px"]["raw"],
                                          row["projections_px"]["joint_fit"])]
    cv2.putText(banner, f"{label}   F2-F3 px   {a:.1f}  /  {b:.1f}  /  {c:.1f}",
                (14, 36), 0, .61, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([banner, view])


def history(data, key, biases, mesh, fw, cam):
    folder = TEMPLATES/"right"/key
    meta = read(folder/"metadata.json")
    root = data/f"classify_liquid_bottle_{meta['dataset']}"
    first, last = WINDOWS[key]
    rows, images = [], []
    with np.load(folder/"recording.npz") as d:
        ns, stamps = match_log(root, meta, d)
        ids = d["frame_index"]
        selected = np.flatnonzero((ids >= first) & (ids <= last))
        frames = d["right_video_frame"][selected]
        if (not np.array_equal(ids[selected], np.arange(first, last+1))
                or not np.array_equal(frames, ids[selected]+meta["video"]["right"]["offset"])
                or first <= meta["landmarks"]["release"]):
            raise ValueError("Review clip alignment")
        path = root/meta["video"]["right"]["path"]
        cache = {}

        def predict(i, model, z):
            if (i, model, z) not in cache:
                cache[i, model, z] = projection(d["hand_state"][i], biases[model], mesh, fw, cam, z)
            return cache[i, model, z]

        for i, im in zip(selected, decode(path, frames), strict=True):
            n = int(ids[i])
            obs = [observe(im, n, cut) for cut in CUTS]
            nearest = int(np.argmin(abs(ns-stamps[i])))
            checks = []
            # Include adjacent real feedback samples to check a possible video lag.
            for j in sorted({nearest, *range(max(0, i-2), min(len(ids), i+3))}):
                for z in (39, 41):
                    checks.append(dict(frame=int(ids[j]), z_mm=z,
                                       raw=horizontal(predict(j, "raw", z))[0],
                                       joint_fit=horizontal(predict(j, "joint_fit", z))[0]))
            row = dict(frame=n, video_frame=int(d["right_video_frame"][i]),
                       camera_frame_id=int(d["camera_frame_id"][i, 1]),
                       receive_delta_ms=(int(ns[i])-int(stamps[i]))/1e6,
                       nearest_frame=int(ids[nearest]), nearest_ms=(int(ns[nearest])-int(stamps[i]))/1e6,
                       observed_px=obs[1].tolist(), threshold_gaps_px=[horizontal(p)[0] for p in obs],
                       projections_px={k: predict(i, k, 41).tolist() for k in biases},
                       index_checks_px=checks)
            rows.append(row)
            if n in (first, last):
                images.append(tile(im, f"{key} #{n}", row))
    return dict(rows=rows, summary=pixel_summary(rows),
                min_index_penalty_px=min(robust_margin(r) for r in rows)), images


def control(biases, mesh, fw, cam):
    rows, tiles = [], []
    for tag, log in FRAMES[:5]:
        q, uv, k, d, dt = sample(tag, log)
        if not np.allclose(k, cam["k"]) or not np.allclose(d, cam["D"]):
            raise ValueError("Inconsistent 640x480 intrinsics")
        row = dict(tag="20261225-"+tag, feedback_log=log, wrist_median_rad=q.ravel().tolist(),
                   nearest_ms=dt, observed_px=uv.tolist(),
                   projections_px={k: projection(q, v, mesh, fw, cam, 41).tolist() for k, v in biases.items()})
        if tag != "120416":  # last view has dark equipment behind the tips
            with np.load(DATA/tag/"wrist.npz") as w:
                row["rgb_px"] = observe(w["rgb"][:, :, ::-1], 0, 65).tolist()
        if tag in ("105702", "105817"):
            with np.load(DATA/tag/"wrist.npz") as w:
                tiles.append(tile(w["rgb"][:, :, ::-1], f"Dec 25 {tag}", row))
        rows.append(row)
    return dict(rows=rows, summary=pixel_summary(rows)), tiles


def build(data):
    source = TEMPLATES/"bias_review.json"
    base = read(source)
    biases = {k: base["total_bias_rad"][k] for k in ("raw", "index_only", "joint_fit")}
    fw = np.array(base["flange_from_wrist_mm"])
    mesh = load_model(MODEL)
    with np.load(DATA/"105702/wrist.npz") as w:
        cam = {k: w[k] for k in ("k", "D")}
    report = dict(hardware_enabled=False, historical_extrinsics_verified=False,
                  bias_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  k=cam["k"].tolist(), distortion=cam["D"].tolist(), thresholds=CUTS)
    report["control"], images = control(biases, mesh, fw, cam)
    for key in WINDOWS:
        report[key], pair = history(data, key, biases, mesh, fw, cam)
        images.extend(pair)
    mosaic = np.vstack([np.hstack(images[i:i+2]) for i in range(0, len(images), 2)])
    legend = np.full((66, mosaic.shape[1], 3), 20, np.uint8)
    for x, text, color, mark in [(55, "Observed contour", (70, 255, 130), cv2.MARKER_DIAMOND),
                                  (490, "Raw feedback FK", (0, 166, 255), cv2.MARKER_CROSS),
                                  (910, "Site bias FK", (255, 210, 0), cv2.MARKER_TILTED_CROSS)]:
        cv2.drawMarker(legend, (x, 33), color, mark, 22, 2, cv2.LINE_AA)
        cv2.putText(legend, text, (x+28, 42), 0, .82, color, 2, cv2.LINE_AA)
    mosaic = np.vstack([legend, mosaic])
    if not cv2.imwrite(str(TEMPLATES/"transfer.jpg"), mosaic):
        raise OSError("Cannot save wrist review")
    (TEMPLATES/"transfer.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    build(parser.parse_args().data)
