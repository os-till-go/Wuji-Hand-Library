"""Versioned offline hand-shape review, separate from original Gen1 recordings."""
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from .geometry import hand_model, pin


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def _pinned_meshes(spec, meshes):
    base = spec.urdf.parents[2]
    files = {name: sha for sha, name in
             (line.split(maxsplit=1) for line in (base / "SHA256SUMS").read_text().splitlines())}
    ordered = []
    for path in [spec.urdf, *(Path(g.meshPath) for g in meshes.geometryObjects)]:
        relative = path.resolve().relative_to(base).as_posix()
        actual = sha256(path.read_bytes()).hexdigest()
        if files.get(relative) != actual:
            raise ValueError(f"Unexpected model file: {relative}")
        ordered.append((relative, actual))
    return digest(ordered[1:])


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class PoseReview:
    """Load a HandSpec-compatible model once. No control or device API."""

    def __init__(self, spec, calibration):
        if not _nonempty(calibration):
            raise ValueError("Missing calibration version")
        self.spec = spec
        self.bounds = spec.limits()
        self.model, self.meshes = hand_model(spec.urdf, spec.side, named_joints=spec.names)
        self.indices = {name: self.model.joints[self.model.getJointId(name)].idx_q
                        for name in spec.names}
        if set(self.indices.values()) != set(range(20)):
            raise ValueError("Invalid joint mapping")
        self._profile = dict(generation=spec.generation, side=spec.side, revision=spec.revision,
                            cover=spec.cover, calibration=calibration, model_sha256=spec.model_id,
                            mesh_sha256=_pinned_meshes(spec, self.meshes),
                            joint_order=list(spec.names), mapping_sha256=digest(self.indices))

    @property
    def profile(self):
        return deepcopy(self._profile)

    def _q(self, angles):
        pairs = angles.items() if isinstance(angles, Mapping) else angles
        values = {}
        try:
            for name, q in pairs:
                if name not in self.indices or name in values or not _number(q):
                    raise ValueError(f"Unexpected or duplicate angle: {name}")
                lower, upper = self.bounds[name]
                if not lower <= q <= upper:
                    raise ValueError(f"Out of model limits: {name}")
                values[name] = float(q)
        except TypeError as exc:
            raise ValueError("Expected named radians") from exc
        if len(values) != 20:
            raise ValueError("Incomplete pose")
        vector = np.empty(20)
        for name, index in self.indices.items():
            vector[index] = values[name]
        return vector

    def review(self, candidate, *, pad_review=None):
        """Review an offline proposal. External pad checks must bind the exact proposal."""
        if candidate.get("schema") != "wuji.offline-pose/1" or candidate.get("hardware_enabled") is not False:
            raise ValueError("Only offline pose records accepted")
        if digest(candidate.get("profile")) != digest(self._profile):
            raise ValueError("Model, mapping or calibration mismatch")
        source = candidate.get("source", {})
        if not (isinstance(source, dict) and _nonempty(source.get("clip"))
                and source.get("side") == self.spec.side
                and source.get("kind") in ("synthetic", "robot", "human")
                and type(source.get("frame")) is int and source["frame"] >= 0):
            raise ValueError("Missing or mismatched source")
        retarget = candidate.get("retarget")
        if not (isinstance(retarget, dict) and _nonempty(retarget.get("version"))
                and isinstance(retarget.get("parameters"), dict)):
            raise ValueError("Missing retargeting parameters")
        diameter = candidate.get("bottle_diameter_m")
        if not _number(diameter) or diameter <= 0:
            raise ValueError("A positive bottle diameter is required")
        q = self._q(candidate.get("angles_rad"))
        data, geometry = self.model.createData(), pin.GeometryData(self.meshes)
        pin.computeCollisions(self.model, data, self.meshes, geometry, q, False)
        names = self.meshes.geometryObjects
        hits = [[names[p.first].name, names[p.second].name]
                for p, contact in zip(self.meshes.collisionPairs, geometry.collisionResults, strict=True)
                if contact.isCollision()]
        key = digest(candidate)
        approved = (isinstance(pad_review, dict) and pad_review.get("pose_sha256") == key
                    and pad_review.get("passed") is True and _nonempty(pad_review.get("evidence_id")))
        return dict(pose_sha256=key, collisions=hits, pad_reviewed=approved,
                    offline_planning=approved and not hits, hardware_enabled=False)
