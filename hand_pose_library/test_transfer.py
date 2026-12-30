import hashlib
import json
import unittest

import numpy as np

from .bias_review import score
from .recordings import TEMPLATES
from .transfer import horizontal, pixel_summary, robust_margin, separation, stereo_points, stereo_summary


def report(name):
    return json.loads((TEMPLATES/(name+".json")).read_text())


class Transfer(unittest.TestCase):
    def test_wrist_frame_mapping_and_sensitivity(self):
        data = report("transfer")
        self.assertFalse(data["hardware_enabled"])
        self.assertFalse(data["historical_extrinsics_verified"])
        self.assertEqual(data["bias_sha256"], hashlib.sha256((TEMPLATES/"bias_review.json").read_bytes()).hexdigest())
        control = data["control"]
        self.assertEqual(control["summary"], pixel_summary(control["rows"]))
        for tag, bounds in (("right_01", (1878, 1900)), ("r03_ep06", (2244, 2284))):
            rows = data[tag]["rows"]
            self.assertEqual([r["frame"] for r in rows], list(range(bounds[0], bounds[1]+1)))
            with np.load(TEMPLATES/"right"/tag/"recording.npz") as d:
                for r in rows:
                    i, = np.flatnonzero(d["frame_index"] == r["frame"])
                    self.assertEqual(r["camera_frame_id"], d["camera_frame_id"][i, 1])
                    self.assertEqual(r["video_frame"], d["right_video_frame"][i])
                    self.assertEqual(r["nearest_frame"], r["frame"])
                    self.assertLess(abs(r["receive_delta_ms"]), 12)
                    self.assertGreater(robust_margin(r), 35)
                    nominal, = [c for c in r["index_checks_px"]
                                if (c["frame"], c["z_mm"]) == (r["frame"], 41)]
                    for key in ("raw", "joint_fit"):
                        self.assertAlmostEqual(nominal[key], horizontal(r["projections_px"][key])[0])
            self.assertEqual(data[tag]["summary"], pixel_summary(rows))

    def test_straight_holdout(self):
        data = report("straight_review")
        self.assertFalse(data["hardware_enabled"])
        frozen = report("bias_review")
        fw = np.asarray(frozen["flange_from_wrist_mm"])
        rows = [r for r in data["records"] if "excluded" not in r]
        self.assertEqual(len(rows), data["included"])
        self.assertEqual(len(rows), 34)
        for r in rows:
            self.assertNotIn(r["tag"], frozen["fit_tags"])
            self.assertLess(np.max(abs(np.reshape(r["feedback_rad"], (5, 4))[1:])), .10)
            wrist, miss = stereo_points(r)
            xyz = wrist @ fw[:3, :3].T + fw[:3, 3]
            np.testing.assert_allclose(r["ray_miss_mm"], miss)
            for model in r["predictions"].values():
                check = score(model["palm_mm"], xyz)
                for key in ("gap_error_mm", "tip_error_z41_mm", "tip_error_z39_mm"):
                    np.testing.assert_allclose(check[key], model[key])
        self.assertEqual(stereo_summary(rows), data["summary"])
        self.assertEqual(data["summary"]["joint_fit"]["all_tips_within_5mm"], 2)

    def test_angles_of_matched_fingers(self):
        data = report("pose_matches")
        refs = {r["tag"]: r for r in data["references"]}
        self.assertFalse(data["hardware_enabled"])
        self.assertEqual(sum(data["counts"].values()), 569558)
        self.assertEqual(len(data["matches"]), 134)
        for r in [*refs.values(), *data["matches"]]:
            self.assertAlmostEqual(separation(r["rays"]), r["angle_deg"])
        self.assertEqual(sum(r["nearest_delta_rad"] <= data["tolerance_rad"] for r in data["matches"]), 114)
        for r in data["matches"]:
            ref = refs[r["reference"]]
            delta = max(abs(np.array(r["q_rad"])-ref["q_rad"]))
            self.assertAlmostEqual(max(abs(np.array(r["nearest_q_rad"])-ref["q_rad"])), r["nearest_delta_rad"])
            self.assertAlmostEqual(delta, r["max_delta_rad"])
            self.assertLessEqual(delta, data["tolerance_rad"])
            self.assertGreater(min(ref["sensitivity_deg"])-max(r["sensitivity_deg"]), 2.9)
