"""Read archived Gen1 observations with the site's offline image/FK tools."""
import json

import cv2
import numpy as np

from hand_targets import CLIENT, literal, references
from right_open_review import TAGS, apexes
from right_tcp_projection import intrinsics, sdk_rays
from right_tcp_review import MODEL, load_model, points
from right_tcp_stereo import SCENARIOS, match_board
from right_tcp_transfer import (BASE, EARLY, SERIALS, centres, early_frame, feedback,
                                projected_apexes, rig)
from calibration_audit import ROOT as SITE
from wuji_geometry import model_angles

from . import JOINTS
from .recordings import TEMPLATES
from .right_review import compare, gaps, scope
from .spacing import centre


def read(path):
    return json.loads(path.read_text())


def crop(cam, obs, predictions):
    im = cam["rgb"][:, :, ::-1].copy()
    for pts, symbol, color in zip([obs, *predictions], [cv2.MARKER_DIAMOND, cv2.MARKER_CROSS,
                                                       cv2.MARKER_TILTED_CROSS],
                                  [(95, 255, 80), (0, 145, 255), (255, 205, 0)]):
        for p in pts:
            cv2.drawMarker(im, tuple(np.rint(p).astype(int)), color, symbol, 9, 1, cv2.LINE_AA)
    x, y = np.rint(np.mean(obs, axis=0)).astype(int)
    x = min(max(x-245, 0), im.shape[1]-490)
    y = min(max(y-110, 0), im.shape[0]-220)
    return im[y:y+220, x:x+490]


def open_sensitivity(folder, w, t):
    """Vary silhouette thresholds, board refinement and cap radius independently."""
    it = intrinsics(w["k"], w["D"], w["depth"].shape)
    boards = {k: match_board(folder, "right", k) for k in (0, 3)}
    tg, wg = t["rgb"].mean(2), w["rgb"].mean(2)
    result = {}
    for name, (radius, tc, wc, refine) in SCENARIOS.items():
        tw, board = boards[refine]
        if min(board["corners"]) < 12 or max(board["rms_px"]) > 1.5:
            raise ValueError("Review refined board pose")
        a, b = apexes(tg, wg, w["depth"], tc, wc)
        rt = (np.c_[a, np.ones(len(a))] @ np.linalg.inv(t["k"]).T)[:, :2]
        xyz = [centre(x, y, tw, radius)[0] for x, y in zip(rt, sdk_rays(it, b), strict=True)]
        result[name] = gaps(xyz).tolist()
    return result


def capture(tag, refs, bias, model, top_serial):
    folder = BASE/tag
    fw, tf = rig(folder)
    tw, board = match_board(folder, "right", 0)
    if min(board["corners"]) < 12 or max(board["rms_px"]) > 1.5:
        raise ValueError("Review board detection")
    pose = "home" if tag in EARLY else "open"
    with np.load(folder/"right_wrist.npz") as w, np.load(folder/"top.npz") as t:
        if (str(w["serial"]) != SERIALS["right"][1] or "inverse_brown" not in str(w["model"])
                or str(t["serial"]) != top_serial or np.any(t["D"])):
            raise ValueError("Recheck camera identity and distortion")
        qw, qt = feedback(folder, w), feedback(folder, t)
        observed = scope(np.stack([qw, qt]).reshape(2, 20), refs)
        if observed[pose]["matches"] != 2 or abs(qw-qt).max() > .01:
            raise ValueError("Pose outside visual calibration or unstable between views")
        if tag in EARLY:
            old = early_frame(folder, w, t)
            a, b = np.array(old["top_uv"]), np.array(old["wrist_uv"])
        else:
            a, b = apexes(t["rgb"].mean(2), w["rgb"].mean(2), w["depth"], 50, 70)
        rt = (np.c_[a, np.ones(len(a))] @ np.linalg.inv(t["k"]).T)[:, :2]
        rw = sdk_rays(intrinsics(w["k"], w["D"], w["depth"].shape), b)
        row = dict(tag=tag, pose=pose, role="fit" if tag == TAGS[0] else "check",
                   fingers=list(range(2, 2+len(a))), board=board, scope=observed,
                   wrist_minus_top_ms=(int(w["host_ns"])-int(t["host_ns"]))/1e6,
                   wrist_median_rad=qw.ravel().tolist(), top_median_rad=qt.ravel().tolist(),
                   top_from_wrist_mm=tw.tolist(), flange_from_wrist_mm=fw.tolist(),
                   top_from_flange_mm=tf.tolist(), top_uv=a.tolist(), wrist_uv=b.tolist(),
                   top_rays=rt.tolist(), wrist_rays=rw.tolist(),
                   fk_palm_mm=dict(raw=centres(qw)[:len(a)].tolist(),
                                   visual=centres(model_angles(qw, bias))[:len(a)].tolist()))
        row["comparison"] = compare(row)
        if pose == "open":
            row["sensitivity_gap_mm"] = open_sensitivity(folder, w, t)
        panels = []
        for cam, obs, cf, sign, q in ((t, a, tf, 1, qt), (w, b, np.linalg.inv(fw), -1, qw)):
            raw = projected_apexes(points(model, q), cf, cam, sign)[:len(a)]
            visual = projected_apexes(points(model, model_angles(q, bias)), cf, cam, sign)
            panels.append(crop(cam, obs, (raw, visual[:1])))
        return row, panels


def historical(refs):
    manifest = read(TEMPLATES/"manifest.json")
    if manifest["joints"] != JOINTS:
        raise ValueError("Joint order changed")
    clips = {}
    for item in manifest["templates"]:
        side, key = item["side"], item["id"]
        with np.load(TEMPLATES/side/key/"recording.npz") as data:
            q = data["hand_state"]
            clips[key] = dict(side=side, frames=len(q),
                              scope=scope(q, refs) if side == "right" else None)
    root = TEMPLATES/"right"
    static = {k: scope(np.load(root/(k+".npy"))[None], refs) for k in ("home", "open")}
    key = manifest["poses"]["right"]["open"]["template"]
    marks = read(root/key/"metadata.json")["landmarks"]
    with np.load(root/key/"recording.npz") as data:
        ids, q = data["frame_index"], data["hand_state"]
        first = manifest["poses"]["right"]["open"]["frame"]
        if not np.array_equal(q[ids == first], np.load(root/"open.npy")[None]):
            raise ValueError("Recheck Open reference")
        wrap = list(range(marks["pregrasp"], marks["closed"]+1))
        rows = []
        for frame in [first, *wrap, marks["grasp"]]:
            sample, = q[ids == frame]
            rows.append(dict(frame=frame, raw_fk_gap_mm=gaps(centres(sample.reshape(5, 4))).tolist()))
        return dict(clips=clips, library_poses=static, template=key, wrap=[wrap[0], wrap[-1]],
                    wrap_scope=scope(q[np.isin(ids, wrap)], refs), frames=rows,
                    observed_gap_mm=None, observed_flange_mm=None)


def opening_log(refs):
    # A separate, later run. A valid angle check cannot verify fingertip geometry.
    tag = "20261230T011009Z-380244"
    check = SITE/"runs"/("real-check-"+tag)
    grasp = SITE/"runs"/("real-grasp-"+tag)
    before, after = [read(path/"00-preflight.json") for path in
                     (check, check.with_name(check.name+"-opened"))]
    if any(x["hand_serial"] != SERIALS["right"][0] for x in (before, after)):
        raise ValueError("Check archived hand identity")
    log = [json.loads(x) for x in (check/"open-steps.jsonl").read_text().splitlines()]
    start = read(grasp/"00-hold-open-start.json")
    states = dict(before=before["state"]["hand_joints_rad"], released=log[-1]["released_rad"],
                  after=after["state"]["hand_joints_rad"], hold_start=start["hand_joints_rad"])
    align = log[:-1]
    if any(r["segment"] != "align" for r in align):
        raise ValueError("Unexpected archive steps")
    return dict(run=tag, steps=max(x["step"] for x in align),
                ring_j2=[dict(step=r["step"], sample=r["sample"],
                              target_rad=r["target_rad"][3][1], actual_rad=r["actual_rad"][3][1])
                         for r in align],
                peak_error_to_open_rad={
                    k: scope(np.reshape(q, (1, 20)), refs)["open"]["nearest_rad"]
                    for k, q in states.items()},
                hold_feedback_rows=len((grasp/"hold-open.jsonl").read_text().splitlines()),
                stopped=read(grasp/"00-hold-open-error.json")["reason"])


def main():
    config = read(SITE/"config/franka_wuji.rig.json")
    geom = config["right_hand_geometry"]
    bias = geom["index_j2_bias_rad"]
    if geom["hand_serial"] != SERIALS["right"][0] or bias != .196182:
        raise ValueError("Recheck calibration and fit source")
    refs = dict(home=dict(target_rad=references(CLIENT)[0]["handhome"].ravel().tolist(),
                          tolerance_rad=literal(SITE/"tools/right_handhome.py", "TOLERANCE")),
                open=dict(target_rad=np.ravel(config["profile"]["opened"]).tolist(),
                          tolerance_rad=config["profile"]["stall_rad"]))
    top_serial = read(SITE/"local/camera-audit/profiles.json")["cameras"]["top"]["serial"]
    model = load_model(MODEL)
    records, images = [], []
    for tag in [*EARLY, *TAGS]:
        row, panels = capture(tag, refs, bias, model, top_serial)
        records.append(row)
        top = cv2.resize(panels[0][:, -245:], (490, 440))
        stack = np.hstack([top[20:320], cv2.copyMakeBorder(panels[1], 40, 40, 0, 0, 0)])
        cv2.putText(stack, tag+"  "+row["pose"]+"  "+row["role"], (500, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        err = row["comparison"]["visual"]["gap_error_mm"]
        label = "Err mm  " + "  ".join(
            f"{i}-{i+1} {x:+.2f}" for i, x in enumerate(err, 2))
        cv2.putText(stack, label, (500, 285), cv2.FONT_HERSHEY_SIMPLEX, .53,
                    (255, 255, 255), 1, cv2.LINE_AA)
        images.append(stack)
    passive = read(SITE/"runs/right-hand-passive-20261230-0906.json")
    q = np.array(passive["actual_rad"]).reshape(-1, 20)
    if passive["hardware_commands"] != 0 or len(q) != 80:
        raise ValueError("Unexpected passive recording")
    ring = q[:, 13]-refs["open"]["target_rad"][13]
    report = dict(hardware_enabled=False, side="right", joints=JOINTS, references=refs,
                  visual_index_j2_rad=bias, records=records, historical=historical(refs),
                  sensitivity_radius_mm_top_cut_wrist_cut_refine_px=SCENARIOS,
                  opening=opening_log(refs),
                  passive_20261230_0906=dict(samples=len(q), scope=scope(q, refs),
                                             ring_j2_delta_rad=[ring.min(), ring.max()]))
    (TEMPLATES/"right_review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    if not cv2.imwrite(str(TEMPLATES/"right_review.jpg"), np.vstack(images)):
        raise OSError("Cannot write diagnostic image")


if __name__ == "__main__":
    main()
