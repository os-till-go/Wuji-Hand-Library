"""Integrity checks and direction-only grasp references from immutable Gen1 records."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from . import ARM_SIDES, ROOT, load_poses
from .recordings import GraspLibrary


TEMPLATES = {"left": "l02_ep22", "right": "r03_ep06"}
INVENTORY = ROOT / "gen1.json"


def verify_archive(root=ROOT):
    """Compare every bundled source file with the original catalogue commit."""
    root = Path(root)
    frozen = json.loads(INVENTORY.read_text())
    paths = {str(p.relative_to(root)): p for folder in ("poses", "grasp_templates")
             for p in (root / folder).rglob("*") if p.is_file()}
    expected = frozen["sha256"]
    if set(paths) != set(expected):
        raise ValueError(f"Archive file list changed: {sorted(set(paths) ^ set(expected))}")
    for name, digest in expected.items():
        if sha256(paths[name].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive digest mismatch: {name}")
    poses = {side: len(load_poses(side, root)) for side in ARM_SIDES}
    library = GraspLibrary(root / "grasp_templates")
    count = 0
    for (side, name), entry in library.entries.items():
        with np.load(library.folder(side, name) / "recording.npz") as data:
            n = len(data["frame_index"])
            if entry["frames"] != n or entry["hardware_enabled"] is not False:
                raise ValueError(f"Unexpected recording: {side}/{name}")
            count += n
    if (sum(poses.values()), len(library.entries), count) != (35, 6, 2530):
        raise ValueError("Gen1 archive counts changed")
    return dict(revision=frozen["revision"], inventory_sha256=sha256(INVENTORY.read_bytes()).hexdigest(),
                files=len(paths), poses=poses, recordings=len(library.entries), frames=count)


def _direction(xyz, start, stop):
    delta = xyz[stop-start] - xyz[0]
    length = math.hypot(*delta)
    if not math.isfinite(length) or length <= 1e-9:
        raise ValueError("Undefined flange displacement")
    return dict(direction_frames=[start, stop], approach_delta_m=delta.tolist(),
                approach_unit=(delta / length).tolist(),
                angle_from_down_rad=math.atan2(math.hypot(*delta[:2]), -delta[2]))


def _phase(data, side, i):
    # The archived xyzw quaternion is base <- flange. Its third column is flange +Z.
    x, y, z, w = data["eef_quaternion"][i]
    if not np.isclose(math.hypot(x, y, z, w), 1.):
        raise ValueError("Invalid archived flange quaternion")
    axis = [2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)]
    return dict(frame=int(data["frame_index"][i]), evidence_frame=i,
                source_video_frames={camera: int(data[camera+"_video_frame"][i])
                                     for camera in ("top", side)},
                tip_distances_m=data["tip_distances_m"][i].tolist(), flange_z=axis)


def _reference(lib, side, template):
    folder = lib.folder(side, template)
    m = json.loads((folder / "metadata.json").read_text())
    if (m["side"], m["id"], m["offline_checks"]) != (side, template, "pass"):
        raise ValueError("Unreviewed or mismatched demonstration")
    marks = m["landmarks"]
    start = marks["start"]
    phases = {k: marks[k] for k in ("pregrasp", "closed", "grasp", "release_start", "release")}
    phases["close_mid"] = lib.sample(side, template, "close", .5)["frame"]
    with np.load(folder / "recording.npz") as data:
        xyz = data["eef_position"]
        direction = _direction(xyz, *m["direction_frames"])
        approach = _direction(xyz, start, marks["pregrasp"])
        samples = {key: _phase(data, side, f-start) for key, f in phases.items()}
        if not (np.allclose(direction["approach_delta_m"], m["approach_delta_m"])
                and np.isclose(math.degrees(direction["angle_from_down_rad"]), m["angle_from_down_deg"])
                and np.allclose(samples["pregrasp"]["flange_z"], m["flange_z_at_pregrasp"])):
            raise ValueError("Archived direction mismatch")
        for key, sample in samples.items():
            for camera, frame in sample["source_video_frames"].items():
                if frame != phases[key] + m["video"][camera]["offset"]:
                    raise ValueError("Archived frame reference mismatch")
    return dict(side=side, template=template, generation=1, source="archive",
                base=side+"_fr3_link0", dataset=m["dataset"], episode=m["episode"],
                object=m["object"], model=m["model"], phases=samples,
                **direction, approach_only=approach,
                T_object_palm=None, bottle_diameter_m=None, grasp_height_m=None,
                pad_normals=None, sync_error_s=None, hardware_enabled=False)


def bundle(root=ROOT):
    inventory = verify_archive(root)
    lib = GraspLibrary(Path(root) / "grasp_templates")
    return dict(schema="wuji.gen1-reference/1", archive=inventory,
                tip_distance_order=["thumb_index", "thumb_middle"],
                references={side: _reference(lib, side, key) for side, key in TEMPLATES.items()},
                executable=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Only print archive counts and revision")
    summary = parser.parse_args().summary
    print(json.dumps(verify_archive() if summary else bundle(), allow_nan=False,
                     ensure_ascii=False, indent=2))
