"""Pinocchio worker for screen.py. No connection to motors or cameras."""
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

from . import ARM_SIDES
from .geometry import hand_model, pin
from .screen import FIELDS, snapshot, violations


def ranges(frames):
    result = []
    for frame in frames:
        if result and result[-1][1] + 1 == frame:
            result[-1][1] = frame
        else:
            result.append([frame, frame])
    return result


def check(args):
    models, folder, tmp, side, profile, part, count = args
    limits = json.loads((folder / "limits.json").read_text())[side][profile]
    path = models / ("wuji-hand-description/urdf" if profile == "library"
                     else "wuji-description/hand/body/urdf") / limits["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != limits["sha256"]:
        raise ValueError("Hand model changed")
    model, meshes = hand_model(path.resolve(), side)
    hd, gd = model.createData(), pin.GeometryData(meshes)
    objects = meshes.geometryObjects
    pairs = [f"{objects[p.first].name}/{objects[p.second].name}" for p in meshes.collisionPairs]
    mesh_hash = hashlib.sha256()
    for obj in objects:
        mesh_hash.update(Path(obj.meshPath).read_bytes())

    def collisions(q, stop):
        return pin.computeCollisions(model, hd, meshes, gd, q, stop)

    def detail(frames, poses):
        hits, contacts = [], {}
        for f, q in zip(frames, poses, strict=True):
            if collisions(q, False):
                hits.append(int(f))
                for pair, result in zip(pairs, gd.collisionResults):
                    if result.isCollision():
                        contacts.setdefault(pair, []).append(int(f))
        return dict(frames=len(hits), intervals=ranges(hits),
                    pairs={k: ranges(v) for k, v in contacts.items()})

    details = None
    if part == 0:
        clips = {}
        for path in sorted((folder / side).glob("*/recording.npz")):
            with np.load(path) as clip:
                clips[path.parent.name] = {k: detail(clip["frame_index"], clip["hand_"+k])
                                           for k in FIELDS}
        points = {k: np.load(folder / side / (k+".npy")) for k in ("open", "home")}
        points["snapshot"] = np.asarray(snapshot(folder)[side]["first_state"])
        poses = {k: list(detail([0], [q])["pairs"]) for k, q in points.items()}
        details = dict(mesh_sha256=mesh_hash.hexdigest(), pair_count=len(pairs),
                       clips=clips, poses=poses)
    windows = {}
    for i in json.loads((tmp / f"{side}.json").read_text())[part::count]:
        # Check every pose until a first intersection. These are flags, not counts.
        window = np.load(tmp / f"{i}.npy")
        order = np.random.default_rng(55).permutation(window.shape[1])
        windows[i] = {f"{profile}_{field}_intersection": int(any(collisions(q, True) for q in series[order]))
                      for field, series in zip(FIELDS, window)}
    return side, profile, details, windows


def main(models, folder, tmp):
    report = dict(pinocchio=pin.__version__, windows={})
    for side, device in snapshot(folder).items():
        clips = {}
        for path in sorted((folder / side).glob("*/recording.npz")):
            with np.load(path) as clip:
                preview = path.with_name("preview.json")
                item = {"preview_sha256": hashlib.sha256(preview.read_bytes()).hexdigest()}
                for k in FIELDS:
                    q = clip["hand_"+k]
                    item[k] = violations(q, device)
                    bad = np.any((q < device["lower"]) | (q > device["upper"]), axis=1)
                    item[k]["intervals"] = ranges(clip["frame_index"][bad].tolist())
                clips[path.parent.name] = item
        poses = {k: violations(np.load(folder / side / (k+".npy"))[None], device)
                 for k in ("open", "home")}
        poses["snapshot"] = violations(np.array([device["first_state"]]), device)
        report[side] = dict(device=dict(clips=clips, poses=poses, read_at=device["read_at"]))
    jobs = [(models, folder, tmp, s, p, i, n)
            for s, n in (("left", 8), ("right", 4))
            for p in ("library", "retarget") for i in range(n)]
    with Pool(10) as pool:
        for side, profile, result, windows in pool.imap_unordered(check, jobs):
            if result:
                report[side][profile] = result
            for i, row in windows.items():
                report["windows"].setdefault(i, {}).update(row)
    (tmp / "review.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
