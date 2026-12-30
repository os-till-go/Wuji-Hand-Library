"""Fit on three archived Home captures. Check Open on other dates. Offline only."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from calibration_audit import ROOT as SITE
from right_open_review import apexes
from right_tcp_projection import intrinsics, sdk_rays
from right_tcp_review import MODEL, load_model, points
from right_tcp_stereo import match_board
from right_tcp_transfer import SERIALS, centres, projected_apexes

from .bias_review import errors, score, triangulate
from .build_right_review import open_sensitivity, read
from .recordings import TEMPLATES
from .right_review import gaps, scope


def visual_fk(q, bias):
    # Only used inside this offline study. FK receives a private copy of the feedback.
    v = np.array(q, dtype=float, copy=True).reshape(5, 4)
    v[1:, 1] += bias
    return centres(v)


def fit(train, z, index_only, ring_only=False):
    def params(x):
        if ring_only:
            return index_only + np.array([0., 0., x[0], 0.])
        return x

    def residual(x):
        parts = []
        for q, xyz in train:
            diff, gap = errors(visual_fk(q, params(x)), xyz, z)
            parts.append(gap[1:] if ring_only else np.r_[diff.ravel(), gap])
        return np.hstack(parts)

    start = np.zeros(1) if ring_only else index_only
    result = least_squares(residual, start, bounds=(-.3, .3))
    if not result.success or result.active_mask.any() or np.linalg.matrix_rank(result.jac) < len(start):
        raise ValueError("Unresolved fit")
    return params(result.x)


def read_pair(folder, h, refs, fw):
    cameras = read(SITE/"local/camera-audit/profiles.json")["cameras"]
    tw, board = match_board(folder, "right", 0)
    with np.load(folder/"top.npz") as t, np.load(folder/"right_wrist.npz") as w:
        pair = dict(board=board, top_from_wrist_mm=tw.tolist())
        for key, camera in [("top", t), ("right_wrist", w)]:
            if str(camera["serial"]) != cameras[key]["serial"]:
                raise ValueError("Incorrect camera")
            stamp = int(camera["host_ns"])
            dt = h["ns"]-stamp
            mask = abs(dt) < 250_000_000
            if not dt.min() < 0 < dt.max() or mask.sum() < 3 or min(abs(dt)) > 100_000_000:
                raise ValueError("Insufficient nearby readings")
            q = np.median(h["q"][mask], axis=0).ravel()
            if scope([q], refs)["open"]["matches"] != 1:
                raise ValueError("Outside archived Open scope")
            pair[key] = dict(host_ns=stamp, samples=int(mask.sum()), median_rad=q.tolist(),
                             nearest_ms=float(min(abs(dt))/1e6), k=camera["k"].tolist(),
                             distortion=camera["D"].tolist(), model=str(camera["model"]))
        if (np.any(t["D"]) or "inverse_brown" not in str(w["model"])
                or abs(int(t["host_ns"])-int(w["host_ns"])) > 100_000_000
                or np.max(abs(q-pair["top"]["median_rad"])) > .01):
            raise ValueError("Review camera model, frame times or hand motion")
        a, b = apexes(t["rgb"].mean(2), w["rgb"].mean(2), w["depth"], 50, 70)
        rt = (np.c_[a, np.ones(len(a))] @ np.linalg.inv(t["k"]).T)[:, :2]
        rw = sdk_rays(intrinsics(w["k"], w["D"], w["depth"].shape), b)
        pair.update(top_uv=a.tolist(), wrist_uv=b.tolist(), top_rays=rt.tolist(),
                    wrist_rays=rw.tolist(), sensitivity_mm=open_sensitivity(folder, w, t))
        xyz, miss = triangulate(pair, fw)
        pair["ray_miss_mm"] = miss.tolist()
        return pair, q, xyz


def evaluate(tag, q, xyz, models):
    return dict(tag=tag, observed_flange_mm=np.asarray(xyz).tolist(), gap_mm=gaps(xyz).tolist(),
                scores={k: score(visual_fk(q, v)[:len(xyz)], xyz) for k, v in models.items()})


def panel(folder, pair, record, fw, models, mesh):
    # Use the board for top-from-wrist, not the previous day's arm pose.
    tiles = []
    tw = np.asarray(pair["top_from_wrist_mm"])
    for key, sign, image_from_flange, uv, box in (
            ("top", 1, tw @ np.linalg.inv(fw), "top_uv", (1040, 4, 240, 126)),
            ("right_wrist", -1, np.linalg.inv(fw), "wrist_uv", (420, 347, 480, 252))):
        with np.load(folder/(key+".npz")) as camera:
            x, y, width, height = box
            tile = cv2.resize(camera["rgb"][y:y+height, x:x+width, ::-1], (640, 336))
            def mark(pixels, color, symbol):
                for p in pixels:
                    pos = np.rint((p-[x, y]+.5)*640/width-.5).astype(int)
                    cv2.drawMarker(tile, tuple(pos), color, symbol, 17, 2, cv2.LINE_AA)

            mark(np.array(pair[uv]), (100, 255, 120), cv2.MARKER_DIAMOND)
            for name, color, symbol in (("index_only", (0, 155, 255), cv2.MARKER_CROSS),
                                        ("joint_fit", (255, 215, 0), cv2.MARKER_TILTED_CROSS)):
                q = np.array(pair[key]["median_rad"]).reshape(5, 4)
                q[1:, 1] += models[name]
                pred = projected_apexes(points(mesh, q), image_from_flange, camera, sign)[:3]
                pair[key][name+"_apex_uv"] = pred.tolist()
                mark(pred, color, symbol)
            tiles.append(tile)
    text = np.full((54, 1280, 3), 28, np.uint8)
    old, new = [record["scores"][k]["gap_error_mm"][1] for k in ("index_only", "joint_fit")]
    label = (f"Pair {int(folder.name)+1}     Top / right wrist     "
             f"F3-F4 observed {record['gap_mm'][1]:.2f} mm     Gap error {old:+.2f} to {new:+.2f} mm")
    cv2.putText(text, label, (20, 35), 0, .8, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([text, np.hstack(tiles)])


def build(root):
    archive = read(TEMPLATES/"right_review.json")
    home = [r for r in archive["records"] if r["pose"] == "home"]
    opened = [r for r in archive["records"] if r["pose"] == "open"]
    if len(home) != 3 or len(opened) != 2 or root.name != "20261230-093025":
        raise ValueError("Check capture selection and image windows")
    train = [(r["wrist_median_rad"], r["comparison"]["observed_flange_mm"]) for r in home]
    # Repeat the fit with Home landmarks transformed via the board and top camera.
    # Always evaluate the resulting offsets against the same wrist-based observations.
    alternative = []
    for r, (q, xyz) in zip(home, train, strict=True):
        if scope([q], archive["references"])["home"]["matches"] != 1:
            raise ValueError("Unexpected Home feedback")
        change = (np.linalg.inv(r["top_from_flange_mm"]) @ r["top_from_wrist_mm"]
                  @ np.linalg.inv(r["flange_from_wrist_mm"]))
        alternative.append((q, np.asarray(xyz) @ change[:3, :3].T + change[:3, 3]))
    old = np.array([archive["visual_index_j2_rad"], 0., 0., 0.])
    models = dict(raw=np.zeros(4), index_only=old, ring_only_added=fit(train, 41, old, True),
                  joint_fit=fit(train, 41, old), board_chain_fit=fit(alternative, 41, old))
    fw = np.array(opened[-1]["flange_from_wrist_mm"])
    report = dict(hardware_enabled=False, visual_study_only=True,
                  bias_order=["F2J2", "F3J2", "F4J2", "F5J2"],
                  total_bias_rad={k: v.tolist() for k, v in models.items()},
                  fit_z39_rad=fit(train, 39, old).tolist(),
                  fit_tags=[r["tag"] for r in home], flange_from_wrist_mm=fw.tolist(),
                  wrist_calibration_reference=opened[-1]["tag"], records=[])
    for r in home+opened:
        xyz = r["comparison"]["observed_flange_mm"]
        row = evaluate(r["tag"], r["wrist_median_rad"], xyz, models)
        if not np.allclose(row["scores"]["raw"]["palm_mm"], r["fk_palm_mm"]["raw"]):
            raise ValueError("FK changed")
        report["records"].append(row)
    panels = []
    mesh = load_model(MODEL)
    with np.load(root/"right_hand.npz") as h:
        if (str(h["serial"]) != SERIALS["right"][0] or h["errors"].any()
                or not np.isfinite(h["q"]).all() or np.ptp(h["q"], axis=0).max() > .05
                or np.any(np.diff(h["ticks"].astype(float)) <= 0) or np.any(np.diff(h["ns"]) <= 0)):
            raise ValueError("Check hand feedback")
        report["session"] = dict(tag=root.name, samples=len(h["q"]), faults=int(h["errors"].sum()),
                                 max_span_rad=float(np.ptp(h["q"], axis=0).max()))
        for i in range(3):
            folder = root/str(i)
            pair, q, xyz = read_pair(folder, h, archive["references"], fw)
            row = evaluate(f"{root.name}/{i}", q, xyz, models)
            row["pair"] = pair
            panels.append(panel(folder, pair, row, fw, models, mesh))
            report["records"].append(row)
        np.savez_compressed(TEMPLATES/"right_feedback.npz",
                            **{k: h[k] for k in ("ns", "q", "errors", "ticks", "duration_ns")})
    (TEMPLATES/"bias_review.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if not cv2.imwrite(str(TEMPLATES/"bias_review.jpg"), np.vstack(panels)):
        raise OSError("Cannot write diagnostic image")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    build(parser.parse_args().capture)
