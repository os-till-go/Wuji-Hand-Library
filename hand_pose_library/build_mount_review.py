"""Offline palm mounting study. No fingertip observations or fitted joint angles."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from calibration_audit import ROOT as SITE, transform
from right_photo_fit import VIEWS, fit_camera
from right_tcp_adapter import HAND, adapter, palm_holes
from right_tcp_photos import AFTER, ANCHORS, EDGES, boards, detect_photo, outline, section
from right_tcp_review import MODEL, load_model

from .recordings import TEMPLATES


def stack(palm):
    spec = adapter(HAND/"attachment/step/Direct-Adapter-Mount.step")
    holes = palm_holes(palm)
    pitch = holes[1, 1]-holes[0, 1]
    height = np.mean(spec["hole_origins_mm"], axis=0)[2]-holes[:, 2].mean()
    if abs(pitch-22) > .01 or abs(height-spec["z_range_mm"][1]) > .01:
        raise ValueError("Recheck CAD and palm axes")
    photos = {}
    for view, (left, right, seam, silver, *_) in VIEWS.items():
        # Perturb each half-resolution annotation by at most two pixels.
        length, width = silver-seam, right-left
        z = [height + 63*(length+delta)/(width-delta) for delta in (-4, 0, 4)]
        photos[view] = dict(half_px=[left, right, seam, silver], z_mm=z[1],
                            sensitivity_mm=[z[0], z[2]])
    return dict(step=spec, palm_holes_mm=holes.tolist(), pitch_mm=pitch,
                adapter_to_palm_z_mm=height, photos=photos)


def holdout(cameras, palm, z, omit):
    """Compare the nominal mount with a three-view XY and yaw fit on the fourth."""
    def residual(params, i):
        x, y, yaw = params
        rot = Rotation.from_euler("z", 180+yaw, degrees=True).as_matrix()
        hull = outline(cameras[i], palm @ rot.T+[x, y, z], i)
        # EDGES is annotated at half size. Report original camera pixels.
        return 2*np.array([section(hull, row)[side]-col for side, row, col in EDGES[i]])

    def train(params):
        return np.hstack([residual(params, i) for i in range(4) if i != omit])

    def jac(params):
        # Finite increments in mm and degrees resolve float32 convex hulls.
        return np.column_stack([(train(params+d)-train(params-d))/.1 for d in .05*np.eye(3)])

    sol = least_squares(train, np.zeros(3), jac=jac, loss="soft_l1", f_scale=8)
    if not sol.success or np.linalg.matrix_rank(jac(sol.x)) != 3:
        raise ValueError("Underconstrained palm fit")
    return dict(view=omit+1, xy_mm=sol.x[:2].tolist(), yaw_delta_deg=sol.x[2],
                nominal_px=residual(np.zeros(3), omit).tolist(),
                fitted_px=residual(sol.x, omit).tolist())


def main():
    stl = Path("meshes/right/right_palm_link.STL")
    if (HAND/"body"/stl).read_bytes() != (MODEL/stl).read_bytes():
        raise ValueError("Recheck Gen1 mesh")
    palm = load_model(MODEL)[0]["right_palm_link"]*1000
    config = json.loads((SITE/"config/franka_wuji.rig.json").read_text())
    report = dict(hardware_enabled=False, verified_flange_from_palm=None, cad=stack(palm),
                  flange_from_grasp_m=config["transforms"]["t_flange_grasp"],
                  board_reference=AFTER.name, chains={})
    palm = palm[ConvexHull(palm).vertices]
    images = [detect_photo(i)[1:] for i in range(4)]
    for name, fb in boards(AFTER).items():
        fits = [fit_camera(transform(fb, xyz), uv, ANCHORS[i])
                for i, (xyz, uv) in enumerate(images)]
        cameras, diagnostics = zip(*fits)
        chain = dict(camera_fits=diagnostics)
        for z in (39, 41):
            rows = [holdout(cameras, palm, z, i) for i in range(4)]
            chain[f"z{z}"] = rows
        report["chains"][name] = chain
    (TEMPLATES/"mount_review.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
