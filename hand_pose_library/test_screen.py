"""Cross-check the dated limit and mesh reports using the packaged real recordings."""
import csv
import hashlib
import json
import unittest

import numpy as np

from .recordings import GraspLibrary, TEMPLATES
from .screen import ARM_SIDES, FIELDS, catalogue, snapshot, violations


def expand(intervals):
    return [i for a, b in intervals for i in range(a, b + 1)]


class Screen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((TEMPLATES / "review.json").read_text())
        cls.devices = snapshot(TEMPLATES)

    def test_snapshot(self):
        for side, limits in self.devices.items():
            self.assertEqual(self.report[side]["device"]["read_at"], limits["read_at"])
            self.assertEqual(catalogue(limits, side),
                             self.report["primary"][side]["catalogue_outside_device"])
            for key in ("home", "open", "snapshot"):
                q = (np.array(limits["first_state"]) if key == "snapshot"
                     else np.load(TEMPLATES / side / (key+".npy")))
                self.assertEqual(violations(q[None], limits), self.report[side]["device"]["poses"][key])
            for source in ("library", "retarget"):
                model = self.report[side][source]
                self.assertEqual(model["pair_count"], 295)
                self.assertFalse(model["poses"]["open"])
                self.assertEqual(bool(model["poses"]["home"]), side == "right")

    def test_clips(self):
        library = GraspLibrary()
        for side, name in library.entries:
            folder = library.folder(side, name)
            device = self.devices[side]
            stats = self.report[side]["device"]["clips"][name]
            self.assertEqual(hashlib.sha256((folder/"preview.json").read_bytes()).hexdigest(),
                             stats["preview_sha256"])
            with np.load(folder / "recording.npz") as data:
                frames = data["frame_index"]
                for field in FIELDS:
                    q = data["hand_"+field]
                    bad = np.any((q < device["lower"]) | (q > device["upper"]), axis=1)
                    self.assertEqual(expand(stats[field]["intervals"]), frames[bad].tolist())
                    self.assertEqual(stats[field]["frames"], sum(bad))
                    for source in ("library", "retarget"):
                        report = self.report[side][source]["clips"][name][field]
                        hits = expand(report["intervals"])
                        self.assertEqual(len(hits), report["frames"])
                        self.assertTrue(set(hits).issubset(frames))
                        pairs = {i for intervals in report["pairs"].values() for i in expand(intervals)}
                        self.assertEqual(hits, sorted(pairs))
                        if source == "library" and field == "state":
                            self.assertEqual(hits, frames[data["collision_pairs"] != ""].tolist())
                        if name == "right_01":
                            self.assertEqual(len(hits), 204 if field == "state" else 87)

    def test_windows(self):
        with (TEMPLATES / "screen.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (TEMPLATES / "candidates.csv").open() as f:
            originals = list(csv.DictReader(f))
        primary = [r for r in rows if r["dataset"].isdecimal()]
        self.assertEqual(len(primary), len(originals))
        for old, new in zip(originals, primary):
            for key in old.keys() & new.keys():
                self.assertEqual(old[key], new[key])
        for side in ARM_SIDES:
            for group in ("primary", "supplementary"):
                stats = self.report[group][side]
                subset = [r for r in rows if r["side"] == side
                          and r["dataset"].isdecimal() == (group == "primary")]
                self.assertEqual(len(subset), stats["windows"])
                for source in ("library", "retarget", "device"):
                    self.assertEqual(sum(all(int(r[source+"_"+f]) == 0 for f in FIELDS)
                                         for r in subset), stats[source+"_pass"])
                passed = [r for r in subset if all(int(v) == 0 for k, v in r.items()
                          if k.endswith(("_state", "_action", "_intersection")))]
                self.assertEqual(len(passed), stats["all_pass"])
