import json
import unittest

import numpy as np

from . import JOINTS
from .recordings import TEMPLATES
from .right_review import compare, scope


class RightReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((TEMPLATES/"right_review.json").read_text())
        cls.refs = cls.report["references"]

    def test_stereo(self):
        self.assertFalse(self.report["hardware_enabled"])
        self.assertEqual(self.report["joints"], JOINTS)
        rows = self.report["records"]
        self.assertEqual([r["tag"] for r in rows if r["role"] == "fit"], ["20261229-164244"])
        self.assertEqual([r["pose"] for r in rows], ["home"]*3+["open"]*2)
        for r in rows:
            self.assertEqual(r["fingers"], [2, 3, 4, 5] if r["pose"] == "home" else [2, 3, 4])
            observed = scope([r["wrist_median_rad"], r["top_median_rad"]], self.refs)
            self.assertEqual(observed, r["scope"])
            self.assertEqual(observed[r["pose"]]["matches"], 2)
            c = compare(r)
            for key in ("observed_gap_mm", "ray_miss_mm", "chain_difference_mm"):
                np.testing.assert_allclose(c[key], r["comparison"][key])
            for model in ("raw", "visual"):
                for z in ("z39", "z41"):
                    np.testing.assert_allclose(c[model][z]["tip_error_mm"],
                                               r["comparison"][model][z]["tip_error_mm"])
                np.testing.assert_allclose(c[model]["gap_error_mm"],
                                           r["comparison"][model]["gap_error_mm"])
            np.testing.assert_allclose(r["fk_palm_mm"]["raw"][1:], r["fk_palm_mm"]["visual"][1:])
            if r["role"] == "check":
                self.assertLess(abs(c["visual"]["gap_error_mm"][0]), 3)
                self.assertLess(c["visual"]["gap_error_mm"][1], -3)
                for z in ("z39", "z41"):
                    self.assertGreater(max(c["visual"][z]["tip_error_mm"]), 5)
        c = compare(rows[-1])
        self.assertAlmostEqual(c["visual"]["gap_error_mm"][0], .59, places=2)
        tests = rows[-1]["sensitivity_gap_mm"]
        np.testing.assert_allclose(tests["nominal"], c["observed_gap_mm"])
        model = np.array(c["observed_gap_mm"])+c["visual"]["gap_error_mm"]
        self.assertGreater(min(x[1] for x in tests.values())-model[1], 3)
        with self.assertRaises(ValueError):
            compare(dict(rows[-1], top_from_wrist_mm=rows[-1]["top_from_wrist_mm"][:3]))

    def test_recorded_scope(self):
        h = self.report["historical"]
        self.assertIsNone(h["observed_gap_mm"])
        self.assertIsNone(h["observed_flange_mm"])
        self.assertEqual(len(h["clips"]), 6)
        total = 0
        for key, clip in h["clips"].items():
            if clip["side"] != "right":
                self.assertIsNone(clip["scope"])
                continue
            with np.load(TEMPLATES/"right"/key/"recording.npz") as data:
                q = data["hand_state"]
                total += len(q)
                self.assertEqual(scope(q, self.refs), clip["scope"])
                for v in clip["scope"].values():
                    self.assertEqual(v["matches"], 0)
                if key == h["template"]:
                    ids = data["frame_index"]
                    wrap = (ids >= h["wrap"][0]) & (ids <= h["wrap"][1])
                    self.assertEqual(scope(q[wrap], self.refs), h["wrap_scope"])
                    self.assertEqual([x["frame"] for x in h["frames"]], [1970, *range(1991, 2047), 2099])
        self.assertEqual(total, 620)
        for key in ("home", "open"):
            q = np.load(TEMPLATES/"right"/(key+".npy"))[None]
            self.assertEqual(scope(q, self.refs), h["library_poses"][key])
            self.assertEqual(scope(q, self.refs)[key]["matches"], 0)
            with self.assertRaises(ValueError):
                scope(q[:, :-1], self.refs)

    def test_opening_records(self):
        early = self.report["passive_20261230_0906"]
        self.assertEqual(early["scope"]["open"]["matches"], 0)
        log = self.report["opening"]
        self.assertEqual(log["steps"], 9)
        self.assertEqual(log["hold_feedback_rows"], 0)
        self.assertLess(log["peak_error_to_open_rad"]["after"], self.refs["open"]["tolerance_rad"])
        for key in ("target_rad", "actual_rad"):
            self.assertTrue(np.all(np.diff([x[key] for x in log["ring_j2"]]) <= 0))

    def test_installation_unverified(self):
        data = json.loads((TEMPLATES/"mount_review.json").read_text())
        self.assertIsNone(data["verified_flange_from_palm"])
        self.assertFalse(data["hardware_enabled"])
        self.assertAlmostEqual(data["cad"]["pitch_mm"], 22, places=2)
        self.assertAlmostEqual(data["cad"]["adapter_to_palm_z_mm"], 30, places=2)
        for key in ("top", "wrist"):
            for z in ("z39", "z41"):
                rows = data["chains"][key][z]
                self.assertEqual([r["view"] for r in rows], [1, 2, 3, 4])
                nominal, fitted = [np.abs(np.concatenate([r[k] for r in rows]))
                                   for k in ("nominal_px", "fitted_px")]
                self.assertGreater(fitted.mean(), nominal.mean())
