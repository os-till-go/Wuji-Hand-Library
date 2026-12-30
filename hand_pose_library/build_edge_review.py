"""Compare facing index/middle silhouettes in the archived, feedback-matched wrist images."""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from .build_transfer import CUTS, decode
from .recordings import TEMPLATES


# Fixed image rows in the common 640 × 480 view, selected on the visible shafts.
BANDS = ((306, 366), (306, 346), (326, 366))
PRIMARY = (65, BANDS[0])


def facing_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    rows = np.arange(BANDS[0][0], BANDS[0][1] + 1)
    # The same seed line lies in the bright gap in both views, without using tip detections.
    seeds = np.rint(360 + .35 * (rows - 300)).astype(int)
    fits = {}
    for cut in CUTS:
        edges = []
        for y, seed in zip(rows, seeds, strict=True):
            line = gray[y]
            left = np.flatnonzero(line[:seed] < cut)
            right = np.flatnonzero(line[seed:] < cut) + seed
            if not len(left) or not len(right) or line[seed] < cut:
                raise ValueError(f"Gap not visible at row {y}, cut {cut}")
            lo, hi = left[-1], right[0]
            if min(seed - lo, hi - seed) <= 5 or max(seed - lo, hi - seed) > 85:
                raise ValueError(f"Inspect gap boundaries at row {y}, cut {cut}")
            edges.append((lo, hi))  # middle right edge, index left edge
        edges = np.asarray(edges)
        for band in BANDS:
            use = (rows >= band[0]) & (rows <= band[1])
            y, x = rows[use], edges[use]
            slope, intercept = np.polyfit(y, x, 1)
            residual = x - (y[:, None] * slope + intercept)
            rms = np.sqrt(np.mean(residual ** 2, axis=0)).max()
            if rms > 2:
                raise ValueError(f"Inspect contour fit for cut {cut}, band {band}")
            angles = np.rad2deg(np.arctan(slope))
            fits[cut, band] = dict(middle=angles[0], index=angles[1],
                                   opening=angles[0] - angles[1], rms=rms,
                                   points=np.column_stack((y, x)))
    return fits


def references(site, rows):
    views = {}
    wrist = json.loads((site / "local/cameras.json").read_text())["cameras"]["right_wrist"]
    cam = wrist["intrinsics_640x480"]
    for row in rows:
        tag = row["tag"]
        with np.load(site / "local/calib/dual" / tag / "right_wrist.npz") as frame:
            if (str(frame["serial"]) != wrist["serial"] or not np.array_equal(frame["D"], cam["D"])
                    or str(frame["model"]) != cam["distortion_model"]):
                raise ValueError(f"Check the lens model of {tag}")
            warp = np.asarray(cam["K"]) @ np.linalg.inv(frame["k"])
            image = cv2.warpPerspective(frame["rgb"][:, :, ::-1], warp, (640, 480))
            views[tag] = image, facing_edges(image)
    return views


def video_frames(folder, episode, rows):
    key = "videos/observation.images.right"
    cameras = json.loads((folder / "meta/wuji_vr_recording.json").read_text())["cameras"]
    if cameras["observation.images.right"]["sdk_serial"] != "260322279398":
        raise ValueError(f"Different wrist camera at {folder}")
    parts = sorted((folder / "meta/episodes").glob("*/*.parquet"))
    ep, = pq.read_table(parts, filters=[("episode_index", "=", episode)]).to_pylist()
    path = folder / key / f"chunk-{ep[key+'/chunk_index']:03d}" / f"file-{ep[key+'/file_index']:03d}.mp4"
    frames = [r["video_frame"] for r in rows]
    offset = round(ep[key + "/from_timestamp"] * 30)
    if frames != [offset + r["frame"] for r in rows] or frames != sorted(set(frames)):
        raise ValueError(f"Check paired video indices for {folder.name} EP{episode}")
    return decode(path, frames)


def panel(image, fit, title):
    view = image.copy()
    for y, middle, index in fit["points"][::3]:
        cv2.circle(view, (middle, y), 2, (40, 215, 255), -1)
        cv2.circle(view, (index, y), 2, (255, 220, 40), -1)
    header = np.full((42, view.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(header, f"{title}    {fit['opening']:.2f} deg", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (250, 250, 250), 1, cv2.LINE_AA)
    return np.vstack((header, view))


def build(data, site):
    matches = json.loads((TEMPLATES / "pose_matches.json").read_text())
    sites = references(site, matches["references"])
    results, panels = [], []
    for (group, episode), items in groupby(matches["matches"], key=lambda r: (r["dataset"], r["episode"])):
        rows = list(items)
        best = min(rows, key=lambda r: r["max_delta_rad"])
        folder = data / f"classify_liquid_bottle_{group}"
        for row, image in zip(rows, video_frames(folder, episode, rows), strict=True):
            history = facing_edges(image)
            tag = row["reference"]
            current_image, current = sites[tag]
            old, new = history[PRIMARY], current[PRIMARY]
            # Vary the two views' cutoffs independently, keeping the paired band fixed.
            deltas = [current[b, band]["opening"] - history[a, band]["opening"]
                      for band in BANDS for a in CUTS for b in CUTS]
            results.append(dict(dataset=group, episode=episode, frame=row["frame"], reference=tag,
                                old_middle_deg=old["middle"], new_middle_deg=new["middle"],
                                old_index_deg=old["index"], new_index_deg=new["index"],
                                opening_change_deg=new["opening"] - old["opening"],
                                sensitivity_min_deg=min(deltas), sensitivity_max_deg=max(deltas),
                                max_fit_rms_px=max(v["rms"] for fits in (history, current)
                                                   for v in fits.values())))
            if row is best:
                label = f"G{group} EP{episode} frame {row['frame']}"
                panels.append(np.hstack((panel(image, old, label), panel(current_image, new, tag))))
    with (TEMPLATES / "edge_review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow({k: round(v, 6) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})
    if not cv2.imwrite(str(TEMPLATES / "edge_review.jpg"), np.vstack(panels)):
        raise OSError("Could not write the edge comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("site", type=Path)
    args = parser.parse_args()
    build(args.data, args.site)
