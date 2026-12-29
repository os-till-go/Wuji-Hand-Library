import json
import unittest

import numpy as np

from .recordings import TEMPLATES
from .transitions import compare, rates


class Transitions(unittest.TestCase):
    def test_original_intervals(self):
        result = json.loads((TEMPLATES/"transitions.json").read_text())
        self.assertFalse(result["hardware_enabled"])
        self.assertEqual(compare(), result)
        count = 0
        for side, clips in result["clips"].items():
            for key, clip in clips.items():
                base = TEMPLATES/side/key
                preview = json.loads((base/"preview.json").read_text())
                with np.load(base/"recording.npz") as raw:
                    q, stamps = raw["hand_state"], raw["state_stamp_ns"][:, 1]
                    for phase in ("close", "release"):
                        for i, step in enumerate(clip[phase]):
                            a, b = preview[phase]["index"][10*i:10*i+11:10]
                            self.assertEqual(step["frames"], raw["frame_index"][[a, b]].tolist())
                            self.assertAlmostEqual(step["rad"], abs(q[b]-q[a]).max())
                            self.assertAlmostEqual(step["elapsed_ms"], (stamps[b]-stamps[a])/1e6)
                            count += 1
        self.assertEqual(count, 120)

    def test_repeated_arm_stamp(self):
        with np.load(TEMPLATES/"left/l02_ep22/recording.npz") as raw:
            q = raw["arm_state"]
            t = raw["state_stamp_ns"][:, 0]
            f = raw["frame_index"]
            report = rates(q, t, f, list(range(7)))
            self.assertEqual(report["repeated_stamps"], 43)
            with self.assertRaises(ValueError):
                rates(q, t[::-1], f, list(range(7)))
