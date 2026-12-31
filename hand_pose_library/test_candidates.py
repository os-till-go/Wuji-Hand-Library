"""Optional integration with the bottle project's pinned HandSpec models."""
from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("pinocchio") and find_spec("hand_profiles"),
                     "Add the bottle repository to PYTHONPATH in the Pinocchio environment")
class VersionedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hand_profiles import HandSpec, example
        from .candidates import PoseReview

        cls.rows = []
        for side in ("left", "right"):
            for spec in (HandSpec(side, 1), *(HandSpec(side, 2, c) for c in ("bare", "cover", "glove"))):
                reviewer = PoseReview(spec, "offline-fixture")
                row = example(spec)
                pose = dict(schema="wuji.offline-pose/1", hardware_enabled=False,
                            profile=reviewer.profile, angles_rad=row["observation"]["feedback_rad"],
                            source=dict(kind="synthetic" if spec.generation == 2 else "robot",
                                        side=side, clip=row["observation"]["id"], frame=0),
                            retarget=dict(version="identity-fixture", parameters={}),
                            bottle_diameter_m=.06)
                cls.rows.append((reviewer, pose))

    def test_profiles_and_collisions(self):
        for reviewer, pose in self.rows:
            spec = reviewer.spec
            covered = spec.cover != "bare"
            expected = (26, 295) if spec.generation == 1 else (48, 927) if covered else (27, 315)
            self.assertEqual((reviewer.meshes.ngeoms, len(reviewer.meshes.collisionPairs)), expected)
            result = reviewer.review(pose)
            self.assertFalse(result["hardware_enabled"] or result["offline_planning"])
            self.assertEqual(len(result["collisions"]), 2 if covered else 0)
            pad = dict(pose_sha256=result["pose_sha256"], evidence_id="synthetic-test", passed=True)
            self.assertEqual(reviewer.review(pose, pad_review=pad)["offline_planning"], not covered)
            changed = {**pose, "bottle_diameter_m": .065}
            self.assertFalse(reviewer.review(changed, pad_review=pad)["pad_reviewed"])
            collision = {**pose, "angles_rad": {k: high for k, (_, high) in reviewer.bounds.items()}}
            hit = reviewer.review(collision)
            self.assertTrue(hit["collisions"])
            pad.update(pose_sha256=hit["pose_sha256"])
            self.assertFalse(reviewer.review(collision, pad_review=pad)["offline_planning"])

    def test_names(self):
        for reviewer, pose in self.rows:
            angles = pose["angles_rad"]
            q = reviewer._q(list(reversed(angles.items())))
            for i, name in enumerate(reviewer.model.names[1:]):
                self.assertEqual(q[i], angles[name])
            pairs = list(angles.items())
            joint = pairs[0][0]
            for bad in [pairs[:-1], pairs + [pairs[0]], list(angles.values()),
                        *({**angles, joint: val} for val in (None, True, np.nan, 8.))]:
                with self.assertRaises(ValueError):
                    reviewer.review({**pose, "angles_rad": bad})

    def test_cross_profile(self):
        for reviewer, pose in self.rows:
            for other, _ in self.rows:
                if other is not reviewer:
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        other.review(pose)
            for change in (dict(calibration="new"), dict(joint_order=list(reversed(reviewer.spec.names))),
                           dict(mesh_sha256="unreviewed"), dict(model_sha256="unreviewed")):
                with self.assertRaises(ValueError):
                    reviewer.review({**pose, "profile": {**pose["profile"], **change}})
            for invalid in (dict(hardware_enabled=True), dict(retarget={}), dict(source={}),
                            dict(bottle_diameter_m=0), dict(bottle_diameter_m=None)):
                with self.assertRaises(ValueError):
                    reviewer.review({**pose, **invalid})

    def test_old_vector_guard(self):
        from .geometry import hand_model
        for reviewer, pose in self.rows:
            spec = reviewer.spec
            if spec.generation == 2:
                with self.assertRaisesRegex(ValueError, "Gen1"):
                    hand_model(spec.urdf, spec.side)
            else:
                model, geometry = hand_model(spec.urdf, spec.side)
                self.assertEqual(geometry.ngeoms, 26)
                np.testing.assert_array_equal(reviewer._q(pose["angles_rad"]),
                                              [pose["angles_rad"][key] for key in model.names[1:]])
