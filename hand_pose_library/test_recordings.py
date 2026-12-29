"""Verify exported original frames and browser progress indices offline."""
import csv
import json
import os
from pathlib import Path
import unittest

import numpy as np

from . import ARM_SIDES, JOINTS, load_poses, violations
from .recordings import GraspLibrary, TEMPLATES, progress, lookup


class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = GraspLibrary()

    def test_samples(self):
        for (side, name), item in self.lib.entries.items():
            folder = self.lib.folder(side, name)
            index = json.loads((folder/"preview.json").read_text())
            marks = index["landmarks"]
            self.assertFalse(item["hardware_enabled"])
            with np.load(folder/"recording.npz") as raw:
                n = item["frames"]
                self.assertEqual(raw["hand_state"].shape, (n, 20))
                self.assertEqual(raw["hand_action"].shape, (n, 20))
                self.assertEqual(raw["arm_state"].shape, (n, 7))
                self.assertEqual(raw["arm_action"].shape, (n, 7))
                self.assertTrue(np.isfinite(raw["arm_action"]).all())
                np.testing.assert_array_equal(raw["frame_index"], np.arange(marks["start"], marks["end"]+1))
                np.testing.assert_allclose(np.linalg.norm(raw["eef_quaternion"], axis=1), 1)
                self.assertTrue(np.all(np.diff(raw["sample_time_ns"]) > 0))
                self.assertEqual(np.count_nonzero(raw["collision_pairs"]), item["flags"]["collision"])
                for field in ["state", "action"]:
                    self.assertEqual(sum(bool(violations(side, q)) for q in raw["hand_"+field]),
                                     item["flags"][field])
                for k in ("pregrasp", "grasp", "release"):
                    np.testing.assert_array_equal(np.load(folder/(k+".npy")),
                                                  raw["hand_state"][marks[k]-marks["start"]])
                for phase in ("close", "release"):
                    with np.load(folder/(phase+"_trajectory.npz")) as part:
                        positions = part["frame_index"] - marks["start"]
                        for key in raw.files:
                            np.testing.assert_array_equal(part[key], raw[key][positions])
                        p = part["progress"]
                        self.assertEqual((p[0], p[-1]), (0., 1.))
                        self.assertTrue(np.all(np.diff(p) >= 0))
                        for percent, frame in enumerate(index[phase]["index"]):
                            self.assertEqual(frame, positions[lookup(p, percent/100)])
                    for percent in (0, 25, 50, 75, 100):
                        sample = self.lib.sample(side, name, phase, percent/100)
                        frame = index[phase]["index"][percent]
                        self.assertEqual(sample["frame"], int(raw["frame_index"][frame]))
                        np.testing.assert_array_equal(sample["state"], raw["hand_state"][frame])

    def test_home_open(self):
        for side in ARM_SIDES:
            base = TEMPLATES/side
            np.testing.assert_array_equal(np.load(base/"home.npy"), load_poses(side)["home"]["state"])
            meta = self.lib.manifest["poses"][side]["open"]
            with np.load(base/meta["template"]/"recording.npz") as clip:
                i, = np.flatnonzero(clip["frame_index"] == meta["frame"])
                np.testing.assert_array_equal(np.load(base/"open.npy"), clip["hand_state"][i])
                self.assertFalse(clip["collision_pairs"][i])
                self.assertFalse(violations(side, clip["hand_state"][i]))

    def test_lookup_bounds(self):
        with self.assertRaises(KeyError):
            self.lib.sample("left", "right_01", "close", 0.5)
        q = np.asarray(load_poses("right")["home"]["state"])
        with self.assertRaises(ValueError):
            progress([q, q])
        for f in (np.nan, -.01, 1.01):
            with self.assertRaises(ValueError):
                lookup(np.array([0., 1.]), f)
        self.assertEqual(lookup(np.array([0., .5, .5, 1.]), .5), 1)

    def test_audit(self):
        with (TEMPLATES/"candidates.csv").open() as f:
            rows = list(csv.DictReader(f))
        audit = json.loads((TEMPLATES/"audit.json").read_text())
        for side in ARM_SIDES:
            subset = [r for r in rows if r["side"] == side]
            self.assertEqual(len(subset), audit[side]["cycles"])
            for profile in ("library", "retarget"):
                count = sum(r[profile+"_state"] == r[profile+"_action"] == "0" for r in subset)
                self.assertEqual(count, audit[side][profile+"_both_pass"])

    @unittest.skipUnless(os.environ.get("WUJI_DATA"), "Set WUJI_DATA for original files")
    def test_source(self):
        import av
        import pyarrow.parquet as pq
        for (side, name), item in self.lib.entries.items():
            folder = self.lib.folder(side, name)
            root = Path(os.environ["WUJI_DATA"])/f"classify_liquid_bottle_{item['dataset']}"
            info = json.loads((root/"meta/info.json").read_text())
            meta = json.loads((folder/"metadata.json").read_text())
            data = pq.read_table(sorted((root/"data").glob("*/*.parquet")),
                                 filters=[("episode_index", "=", item["episode"])],
                                 columns=["frame_index", "observation.state", "action", "timestamp",
                                          "observation.sample_time_ns"])
            with np.load(folder/"recording.npz") as raw:
                frames = raw["frame_index"]
                for k in ["frame_index", "timestamp"]:
                    np.testing.assert_array_equal(raw[k], data[k].to_numpy()[frames])
                np.testing.assert_array_equal(raw["sample_time_ns"],
                    np.stack(data["observation.sample_time_ns"].to_numpy())[frames].reshape(-1))
                for key, source, names in [
                    ("hand_state", "observation.state", ["hand_"+j for j in JOINTS]),
                    ("hand_action", "action", ["hand_cmd_"+j for j in JOINTS]),
                    ("arm_action", "action", [f"fr3_joint{i}" for i in range(1, 8)]),
                    ("arm_state", "observation.state", [f"fr3_joint{i}" for i in range(1, 8)])]:
                    idx = [info["features"][source]["names"].index(side+"_"+k) for k in names]
                    np.testing.assert_array_equal(raw[key], np.stack(data[source].to_numpy())[frames][:, idx])
                for view in (side, "top"):
                    np.testing.assert_array_equal(raw[view+"_video_frame"], frames+meta["video"][view]["offset"])
            with av.open(str(folder/"evidence.mp4")) as video:
                self.assertEqual(sum(1 for _ in video.decode(video=0)), item["frames"])
