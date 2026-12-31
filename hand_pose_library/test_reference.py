import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import ROOT
from .history import columns, compare_sources, decode
from .recordings import GraspLibrary
from .reference import bundle, verify_archive


class Archive(unittest.TestCase):
    def test_roundtrip(self):
        result = bundle()
        self.assertFalse(result["executable"])
        self.assertEqual(result["archive"]["files"], 93)
        lib = GraspLibrary()
        for side, ref in result["references"].items():
            self.assertIsNone(ref["T_object_palm"])
            template = ref["template"]
            with np.load(lib.folder(side, template) / "recording.npz") as data:
                for key, phase, progress in [("close_mid", "close", .5), ("release", "release", 1.)]:
                    sample = lib.sample(side, template, phase, progress)
                    phase = ref["phases"][key]
                    i = phase["evidence_frame"]
                    self.assertEqual(sample["frame"], phase["frame"])
                    self.assertEqual(data["frame_index"][i], phase["frame"])
                    for field in ("state", "action"):
                        np.testing.assert_array_equal(sample[field], data["hand_"+field][i])
                    for camera, frame in phase["source_video_frames"].items():
                        self.assertEqual(data[camera+"_video_frame"][i], frame)

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "poses").mkdir()
            (root / "grasp_templates").symlink_to(ROOT / "grasp_templates")
            with self.assertRaisesRegex(ValueError, "file list"):
                verify_archive(root)
            for original in (ROOT / "poses").glob("*.json"):
                (root / "poses" / original.name).write_bytes(original.read_bytes())
            (root / "poses" / "left.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                verify_archive(root)

    def test_old_layout(self):
        features = {k: {"names": columns(k)} for k in ("observation.state", "action")}
        state = np.arange(54, dtype=float)
        for side, i in (("left", 0), ("right", 27)):
            row = decode(features, state, -state, side=side, generation=1)
            np.testing.assert_array_equal(row["arm_state"], state[i:i+7])
            np.testing.assert_array_equal(row["hand_action"], -state[i+7:i+27])
            self.assertFalse(row["hardware_enabled"])
        for side, generation in (("both", 1), ("right", 2), ("left", True)):
            with self.assertRaises(ValueError):
                decode(features, state, state, side=side, generation=generation)
        for bad in (state[:-1], state.reshape(2, 27), np.full(54, np.nan)):
            with self.assertRaises(ValueError):
                decode(features, state, bad, side="right", generation=1)
        for key in features:
            for i, j in ((0, 27), (7, 8), (34, 35)):
                names = columns(key)
                names[i], names[j] = names[j], names[i]
                with self.assertRaises(ValueError):
                    decode({**features, key: {"names": names}}, state, state, side="left", generation=1)

    @unittest.skipUnless(os.environ.get("WUJI_DATA"), "Set WUJI_DATA for original files")
    def test_actual_sources(self):
        before = verify_archive()
        totals = compare_sources(os.environ["WUJI_DATA"])
        self.assertEqual(sum(totals.values()), 862)
        self.assertEqual(before, verify_archive())
