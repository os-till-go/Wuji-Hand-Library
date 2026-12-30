import json
import unittest

import numpy as np

from .bias_review import score, triangulate
from .recordings import TEMPLATES
from .right_review import gaps, scope


class BiasReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads((TEMPLATES/"right_review.json").read_text())
        cls.report = json.loads((TEMPLATES/"bias_review.json").read_text())
        cls.live = [r for r in cls.report["records"] if "pair" in r]

    def test_feedback_and_camera_pairs(self):
        self.assertEqual(len(self.live), 3)
        fw = self.report["flange_from_wrist_mm"]
        with np.load(TEMPLATES/"right_feedback.npz") as h:
            self.assertEqual(h["q"].shape, (68, 5, 4))
            self.assertFalse(h["errors"].any())
            self.assertTrue(np.all(np.diff(h["ns"]) > 0))
            self.assertLess(np.ptp(h["q"], axis=0).max(), .05)
            for row in self.live:
                p = row["pair"]
                self.assertLess(abs(p["top"]["host_ns"]-p["right_wrist"]["host_ns"]), 100_000_000)
                for camera in ("top", "right_wrist"):
                    mask = abs(h["ns"]-p[camera]["host_ns"]) < 250_000_000
                    self.assertEqual(mask.sum(), p[camera]["samples"])
                    q = np.median(h["q"][mask], axis=0).ravel()
                    np.testing.assert_allclose(q, p[camera]["median_rad"])
                    self.assertEqual(scope([q], self.archive["references"])["open"]["matches"], 1)
                xyz, miss = triangulate(p, fw)
                np.testing.assert_allclose(xyz, row["observed_flange_mm"])
                np.testing.assert_allclose(miss, p["ray_miss_mm"])
                np.testing.assert_allclose(gaps(xyz), p["sensitivity_mm"]["nominal"])
                with self.assertRaises(ValueError):
                    triangulate(dict(p, wrist_rays=p["wrist_rays"][:-1]), fw)

    def test_separate_calibration_and_evaluation(self):
        self.assertFalse(self.report["hardware_enabled"])
        self.assertTrue(self.report["visual_study_only"])
        home = [r["tag"] for r in self.archive["records"] if r["pose"] == "home"]
        self.assertEqual(self.report["fit_tags"], home)
        self.assertFalse(set(home).intersection(r["tag"] for r in self.live))
        for r in self.report["records"]:
            np.testing.assert_allclose(gaps(r["observed_flange_mm"]), r["gap_mm"])
            for result in r["scores"].values():
                replay = score(result["palm_mm"], r["observed_flange_mm"])
                for key, value in replay.items():
                    np.testing.assert_allclose(result[key], value)
        for old, row in zip(self.archive["records"], self.report["records"][:5], strict=True):
            self.assertEqual(old["tag"], row["tag"])
            np.testing.assert_allclose(old["fk_palm_mm"]["visual"], row["scores"]["index_only"]["palm_mm"])

    def test_bias_tradeoffs(self):
        def metric(model, key):
            return np.abs([r["scores"][model][key] for r in self.live])

        before = metric("index_only", "gap_error_mm").mean(axis=0)
        after = metric("joint_fit", "gap_error_mm").mean(axis=0)
        self.assertLess(after[1], before[1])
        self.assertGreater(after[0], before[0])
        self.assertLess(metric("joint_fit", "gap_error_mm").max(), 3)
        self.assertLess(metric("joint_fit", "tip_error_z41_mm").max(), 5)
        for alternate in ("ring_only_added", "board_chain_fit"):
            self.assertGreater(metric(alternate, "tip_error_z41_mm").max(), 5)
        self.assertGreater(max(self.report["records"][0]["scores"]["joint_fit"]["tip_error_z41_mm"]), 5)
