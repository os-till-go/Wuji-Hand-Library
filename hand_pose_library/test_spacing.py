import json
import unittest

import numpy as np

from . import JOINTS
from .recordings import TEMPLATES
from .spacing import PAIRS, measurement


class Spacing(unittest.TestCase):
    def test_static_pairs(self):
        data = json.loads((TEMPLATES/"spacing.json").read_text())
        self.assertFalse(data["hardware_enabled"])
        self.assertEqual(data["joints"], JOINTS)
        self.assertEqual(data["pairs"], list(PAIRS))
        self.assertEqual(len(data["records"]), 6)
        accepted = []
        for row in data["records"]:
            self.assertEqual(len(row["hand_state"]), 20)
            self.assertTrue(np.isfinite(row["hand_state"]).all())
            self.assertLess(abs(row["feedback_ns"]-row["camera_ns"][1]), 250_000_000)
            self.assertLess(row["max_span_rad"], .05)
            if row["status"] != "paired":
                self.assertEqual(row["corners"], [20, 10])
                self.assertNotIn("camera_mm", row)
                with self.assertRaises(ValueError):
                    measurement(row)
                continue
            accepted.append(row)
            for key, values in measurement(row).items():
                np.testing.assert_allclose(values, row[key], atol=1e-6)
            for source in ("library_mm", "retarget_mm"):
                self.assertTrue(np.isfinite(row[source]).all())
                if row["side"] == "right":
                    self.assertGreater(row["sensitivity_min_mm"][1], row[source][1])
                    self.assertLess(row["sensitivity_max_mm"][2], row[source][2])
        self.assertEqual(len(accepted), 5)
        latest = accepted[-1]
        self.assertAlmostEqual(latest["camera_mm"][1], 24.57, places=2)
        self.assertAlmostEqual(latest["library_mm"][1], 18.80, places=2)
