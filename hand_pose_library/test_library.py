"""Catalogue integrity tests, with optional independent checks against Parquet."""

import json
import os
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import ARM_SIDES, JOINTS, ROOT, get_pose, load_poses, violations


class PoseTests(unittest.TestCase):
    def test_catalogue(self):
        expected_images = set()
        for side in ARM_SIDES:
            poses = load_poses(side)
            self.assertEqual(poses["home"]["frame"], 0)
            for name, pose in poses.items():
                with self.subTest(side=side, name=name):
                    self.assertEqual(set(pose["videos"]), {"top", side})
                    for camera in pose["videos"]:
                        expected_images.add(f"{side}_{name}_{camera}.jpg")
                    for field in ("state", "action"):
                        q = pose[field]
                        bad = violations(side, q)
                        self.assertEqual(bad, pose["violations"][field])
                        if bad:
                            with self.assertRaises(ValueError):
                                get_pose(side, name, field=field)
                        else:
                            np.testing.assert_array_equal(get_pose(side, name, field=field), q)
                    if pose["phase"] == "grasp":
                        group = name.split("_")[1]
                        before, after = poses[f"pregrasp_{group}"], poses[f"release_{group}"]
                        for k in ("dataset", "episode"):
                            self.assertEqual(before[k], pose[k])
                            self.assertEqual(after[k], pose[k])
                        self.assertLess(before["frame"], pose["frame"])
                        self.assertLess(pose["frame"], after["frame"])
        self.assertEqual(expected_images, {p.name for p in (ROOT / "previews").glob("*.jpg")})

    @unittest.skipUnless(os.environ.get("WUJI_DATA"), "Set WUJI_DATA to the LeRobot parent directory")
    def test_original_frames(self):
        import pyarrow.parquet as pq

        by_dataset = defaultdict(list)
        for side in ARM_SIDES:
            for pose in load_poses(side).values():
                by_dataset[pose["dataset"]].append((side, pose))
        for dataset, entries in by_dataset.items():
            root = Path(os.environ["WUJI_DATA"]) / dataset
            features = json.loads((root / "meta/info.json").read_text())["features"]
            meta = pq.read_table(sorted((root / "meta/episodes").glob("*/*.parquet"))).to_pylist()
            table = pq.read_table(sorted((root / "data").glob("*/*.parquet")),
                                  columns=["episode_index", "frame_index", "observation.state", "action"])
            episodes, frames = (table[k].to_numpy() for k in ("episode_index", "frame_index"))
            for side, p in entries:
                row, = np.flatnonzero((episodes == p["episode"]) & (frames == p["frame"]))
                for k, field, prefix in [("observation.state", "state", "hand_"),
                                         ("action", "action", "hand_cmd_")]:
                    values = dict(zip(features[k]["names"], table[k][int(row)].as_py()))
                    self.assertEqual(p[field], [values[f"{side}_{prefix}{joint}"] for joint in JOINTS])
                for camera, video in p["videos"].items():
                    key = f"videos/observation.images.{camera}"
                    ep, = [e for e in meta if e["episode_index"] == p["episode"]]
                    file_id = (ep[key + "/chunk_index"], ep[key + "/file_index"])
                    self.assertEqual(video["path"], f"{key}/chunk-{file_id[0]:03d}/file-{file_id[1]:03d}.mp4")
                    offset = sum(e["length"] for e in meta if e["episode_index"] < p["episode"]
                                 and (e[key + "/chunk_index"], e[key + "/file_index"]) == file_id)
                    self.assertEqual(video["frame"], offset + p["frame"])


if __name__ == "__main__":
    unittest.main()
