"""Evaluate fixed J2 hypotheses on archived, nearly straight right-hand observations."""
import hashlib
import json

import cv2
import numpy as np

from calibration_audit import ROOT as SITE
from dual_board import detect
from right_tcp_projection import intrinsics, sdk_rays
from right_tcp_stereo import match_board, top_pixels, wrist_pixels
from right_tcp_transfer import BASE, SERIALS, feedback, rig

from .bias_review import score
from .build_bias_review import visual_fk
from .build_right_review import read
from .recordings import TEMPLATES
from .right_review import gaps
from .transfer import stereo_points, stereo_summary


def contours(tag, top, wrist, depth, top_cut, wrist_cut):
    # A thin cable runs below F5. Reject disconnected dark pixels in its window.
    image = top.copy()
    crop = image[:75, 1244:1273]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((crop < top_cut).astype("uint8"))
    crop[stats[labels, cv2.CC_STAT_AREA] < 40] = 255
    return (top_pixels(tag, "right", image, top_cut),
            wrist_pixels(tag, "right", wrist, depth, wrist_cut))


def evaluate(row, fw, models):
    wrist, miss = stereo_points(row)
    xyz = wrist @ fw[:3, :3].T + fw[:3, 3]
    row.update(gap_mm=gaps(xyz).tolist(), ray_miss_mm=miss.tolist(),
               predictions={k: score(visual_fk(row["feedback_rad"], v), xyz) for k, v in models.items()})


def capture(folder, fw, models, top_serial):
    tag = folder.name
    with np.load(folder/"right_wrist.npz") as w, np.load(folder/"top.npz") as t:
        if (str(w["serial"]) != SERIALS["right"][1] or str(t["serial"]) != top_serial
                or np.any(t["D"]) or "inverse_brown" not in str(w["model"])):
            raise ValueError("Recheck camera identity and lens model")
        q, qt = feedback(folder, w), feedback(folder, t)
        row = dict(tag=tag, feedback_rad=q.ravel().tolist(),
                   host_skew_ms=abs(int(w["host_ns"])-int(t["host_ns"]))/1e6,
                   pose_change_rad=float(np.max(abs(q-qt))))
        if (not np.isfinite([q, qt]).all() or np.max(abs(np.stack([q, qt])[:, 1:])) > .10
                or row["pose_change_rad"] > .01):
            raise ValueError("Not a stable near-straight capture")
        pair = match_board(folder, "right", 0)
        if pair is None:
            row.update(excluded="board", corners=[detect(folder/"top.npz", half="right")["corners"],
                                                   detect(folder/"right_wrist.npz")["corners"]])
            return row
        if not all((folder/f"right_{when}.json").exists() for when in ("before", "after")):
            return dict(row, excluded="no_arm_stability_record")
        if not np.allclose(rig(folder)[0], fw):
            raise ValueError("Changed wrist mount reference")
        tw, board = pair
        row.update(board=board, top_from_wrist_mm=tw.tolist())
        it = intrinsics(w["k"], w["D"], w["depth"].shape)
        top, wrist, depth = t["rgb"].mean(2), w["rgb"].mean(2), w["depth"]
        sensitivity = []
        for a, b in ((50, 70), (44, 65), (56, 80)):
            u, v = contours(tag, top, wrist, depth, a, b)
            rt = (np.c_[u, np.ones(4)] @ np.linalg.inv(t["k"]).T)[:, :2]
            rays = dict(top_rays=rt.tolist(), wrist_rays=sdk_rays(it, v).tolist())
            if a == 50:
                row.update(top_uv=u.tolist(), wrist_uv=v.tolist(), **rays)
                evaluate(row, fw, models)
            else:
                sensitivity.append(gaps(stereo_points(dict(row, **rays))[0]).tolist())
        row["sensitivity_gap_mm"] = sensitivity
        return row


def build():
    source = TEMPLATES/"bias_review.json"
    frozen = read(source)
    fw = np.array(frozen["flange_from_wrist_mm"])
    models = {k: frozen["total_bias_rad"][k] for k in ("raw", "index_only", "joint_fit")}
    serial = read(SITE/"local/camera-audit/profiles.json")["cameras"]["top"]["serial"]
    folders = sorted(f for f in BASE.glob("20*") if "20261228-105816" <= f.name <= "20261229-142703"
                     and (f/"right_hand.npz").exists())
    rows = [capture(f, fw, models, serial) for f in folders]
    valid = [r for r in rows if "excluded" not in r]
    if not valid or any(r["tag"] in frozen["fit_tags"] for r in rows):
        raise ValueError("Recheck holdout selection")
    report = dict(hardware_enabled=False, bias_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  top_wrist_cuts=[[50, 70], [44, 65], [56, 80]],
                  included=len(valid), records=rows, summary=stereo_summary(valid))
    (TEMPLATES/"straight_review.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    build()
