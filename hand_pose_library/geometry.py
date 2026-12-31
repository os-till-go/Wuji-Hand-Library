"""Run with the ROS Python interpreter. Only local URDF and arrays are read."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin


def hand_model(path, side, *, named_joints=None):
    """Legacy vectors require Gen1 order. New profiles bind q by URDF joint name."""
    path = Path(path).resolve()
    model = pin.buildModelFromUrdf(str(path))
    names = [f"{side}_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)]
    if named_joints is None:
        if list(model.names)[1:] != names:
            raise ValueError("Wrong Gen1 Wuji joint order")
    elif model.nq != 20 or set(model.names[1:]) != set(named_joints):
        raise ValueError("Wrong model joint names")
    root = ET.parse(path).getroot()
    package = path.parents[1]
    for mesh in root.iter("mesh"):
        name = mesh.attrib["filename"]
        for prefix in ("package://wuji_hand_description/", f"package://{package.name}/", "../"):
            if name.startswith(prefix):
                mesh.set("filename", str(package / name[len(prefix):]))
                break
    xml = ET.tostring(root, encoding="unicode")
    meshes = pin.buildGeomFromUrdfString(model, xml, pin.GeometryType.COLLISION)
    expected = len(root.findall("link/collision"))
    if not expected or meshes.ngeoms != expected:
        raise ValueError("Incomplete URDF collision geometry")
    # The URDF has intersecting hinge surfaces on directly connected links.
    # Check all pairs of non-adjacent rigid bodies, including palm vs distal links.
    for i, first in enumerate(meshes.geometryObjects):
        a = first.parentJoint
        for j in range(i + 1, meshes.ngeoms):
            b = meshes.geometryObjects[j].parentJoint
            if a != b and model.parents[a] != b and model.parents[b] != a:
                meshes.addCollisionPair(pin.CollisionPair(i, j))
    return model, meshes


def compute(path, side, fr3, hand):
    arm = pin.buildModelFromUrdf(str(fr3))
    if list(arm.names)[1:] != [f"fr3_joint{i}" for i in range(1, 8)]:
        raise ValueError("Expected 7 FR3 joints")
    root, flange = [arm.getFrameId(f"fr3_link{i}") for i in (0, 8)]
    ad = arm.createData()
    model, meshes = hand_model(hand, side)
    hd, gd = model.createData(), pin.GeometryData(meshes)
    xyz, quat, pairs, aperture = [], [], [], []
    with np.load(path) as source:
        for qarm, qhand in zip(source["arm_state"], source["hand_state"], strict=True):
            pin.framesForwardKinematics(arm, ad, qarm)
            pose = ad.oMf[root].inverse() * ad.oMf[flange]
            xyz.append(pose.translation.copy())
            quat.append(pin.Quaternion(pose.rotation).coeffs().copy())
            pin.computeCollisions(model, hd, meshes, gd, qhand, False)
            pairs.append([f"{meshes.geometryObjects[p.first].name}/{meshes.geometryObjects[p.second].name}"
                          for p, r in zip(meshes.collisionPairs, gd.collisionResults) if r.isCollision()])
            pin.updateFramePlacements(model, hd)
            tips = [hd.oMf[model.getFrameId(f"{side}_finger{j}_tip_link")].translation
                    for j in (1, 2, 3)]
            aperture.append([np.linalg.norm(t - tips[0]) for t in tips[1:]])
    np.savez(path, eef_position=xyz, eef_quaternion=quat, tip_distances_m=aperture,
             collision_pairs=[";".join(p) for p in pairs], pair_count=len(meshes.collisionPairs),
             pinocchio=pin.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("fr3", type=Path)
    parser.add_argument("hand", type=Path)
    args = parser.parse_args()
    compute(args.path, args.side, args.fr3, args.hand.resolve())
