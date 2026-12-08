"""One-shot diagnostic for cabinet pose, tag geometry, tilt, and ZED depth agreement.

    python scripts/vision/diagnose_scene.py

Keep the drawer CLOSED and the arm out of view.  Captures 15 frames and compares:
  * 4-DoF upright fits: all tags vs drawer-only (3,4,5) vs cabinet-only (6,7)
  * 6-DoF free fit (reveals roll/pitch between cabinet and robot base frame)
  * ZED depth plane of the drawer front (position x, yaw, pitch in base frame)
  * ZED-depth backprojected 3D tag centres & spacings (independent of markers.yaml!)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/vision"))
from _common import base_parser, load_cfg  # noqa: E402

from drawer_vision.estimation.scene_model import (  # noqa: E402
    CabinetModel, backproject, fit_cabinet_frame, front_plane_from_depth, project, robust_plane, sample_depth, upright,
    yaw_of,
)
from drawer_vision.geometry import Transform  # noqa: E402
from drawer_vision.pipeline import VisionPipeline  # noqa: E402


def _report_fit(label: str, fit, model: CabinetModel):
    if fit.T_base_cab is None:
        print(f"  {label:28s}: FAILED ({fit.message})")
        return
    T = fit.T_base_cab
    h = T @ model.handle(0.0)
    face_x = (T @ np.array([-model.ft, 0.0, model.handle_closed[2]]))[0]
    yaw = math.degrees(yaw_of(T))
    dy = f" depth_yaw={fit.depth_yaw_deg:+.2f}deg" if fit.depth_yaw_deg is not None else ""
    print(f"  {label:28s}: handle={np.round(h, 4).tolist()} (r={np.hypot(h[0],h[1])*100:5.2f}cm, "
          f"h_tbl={(h[2]+0.05)*100:5.2f}cm, face_x={face_x*100:5.2f}cm) | yaw={yaw:+5.2f}deg | rms={fit.rms_px:.2f}px{dy}")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--frames", type=int, default=15)
    args = ap.parse_args()
    vcfg = load_cfg(args)
    pipe = VisionPipeline(vcfg)
    if pipe.T_base_cam is None:
        sys.exit("no extrinsics: run calibrate_extrinsics.py first")
    T_bc = pipe.T_base_cam
    T_cb = T_bc.inv()
    model = CabinetModel(pipe.layout, vcfg["env"]["drawer"])

    # Capture frames & collect averaged corners per tag + median depth
    corner_acc: dict[int, list[np.ndarray]] = {}
    depths = []
    last_dets = []
    intr = None
    with pipe:
        for _ in range(5):
            pipe.camera.read()
        for _ in range(args.frames):
            f = pipe.camera.read()
            if f is None:
                continue
            intr = f.intrinsics
            dets = pipe.detector.detect_and_estimate(f.image, intr)
            last_dets = dets
            for d in dets:
                corner_acc.setdefault(d.id, []).append(np.asarray(d.corners, float))
            if f.depth is not None:
                depths.append(f.depth)
    if intr is None or not last_dets:
        sys.exit("no frames or tags captured")

    # Build averaged TagDetection list
    avg_dets = []
    for d in last_dets:
        if d.id in corner_acc:
            d.corners = np.median(corner_acc[d.id], axis=0)
            pipe.detector.estimate_pose(d, intr)
            avg_dets.append(d)
    depth = np.nanmedian(np.stack(depths, axis=0), axis=0) if depths else None

    print(f"\n=== Intrinsics: {intr.width}x{intr.height} fx={intr.fx:.2f} fy={intr.fy:.2f} cx={intr.cx:.2f} cy={intr.cy:.2f} ===")
    print(f"=== Extrinsics: {pipe.extrinsics_result.method}, cam={np.round(T_bc.t, 4).tolist()} ===")

    print("\n1) Upright 4-DoF fits (tags only vs with depth yaw):")
    f_all = fit_cabinet_frame(avg_dets, intr, T_bc, model, 0.0, depth=depth)
    f_all_nd = fit_cabinet_frame(avg_dets, intr, T_bc, model, 0.0, depth=None)
    dets_drw = [d for d in avg_dets if d.id in model.specs]
    dets_cab = [d for d in avg_dets if d.id in model.cab_specs]
    f_drw = fit_cabinet_frame(dets_drw, intr, T_bc, model, 0.0, depth=None)
    f_cab = fit_cabinet_frame(dets_cab, intr, T_bc, model, 0.0, depth=None)
    _report_fit("all 5 tags + depth yaw", f_all, model)
    _report_fit("all 5 tags (no depth)", f_all_nd, model)
    _report_fit("drawer tags ONLY (3,4,5)", f_drw, model)
    _report_fit("cabinet tags ONLY (6,7)", f_cab, model)

    # 2) Free 6-DoF fit on all 5 tags (checks roll/pitch between cabinet and robot base!)
    X, U, ids = model.correspondences(avg_dets, 0.0, drawer=True, cabinet=True)
    if f_all_nd.T_base_cab is not None and len(X) >= 8:
        T0 = f_all_nd.T_base_cab
        x0 = np.concatenate([Rotation.from_matrix(T0.R).as_rotvec(), T0.t])
        def _res6(x):
            R = Rotation.from_rotvec(x[:3]).as_matrix()
            P = (R @ X.T).T + x[3:6]
            return (project(intr, T_cb @ P) - U).ravel()
        sol6 = least_squares(_res6, x0, loss="soft_l1", f_scale=3.0)
        R6 = Rotation.from_rotvec(sol6.x[:3]).as_matrix()
        T6 = Transform(R6, sol6.x[3:6])
        eul6 = Rotation.from_matrix(R6).as_euler("xyz", degrees=True)
        h6 = T6 @ model.handle(0.0)
        rms6 = float(np.sqrt(np.mean(_res6(sol6.x) ** 2)))
        print(f"\n2) Free 6-DoF fit (all 5 tags, allows cabinet roll/pitch):")
        print(f"  handle={np.round(h6, 4).tolist()} (r={np.hypot(h6[0],h6[1])*100:5.2f}cm, h_tbl={(h6[2]+0.05)*100:5.2f}cm) "
              f"| rpy_deg={np.round(eul6, 2).tolist()} | rms={rms6:.2f}px")

    # 3) Direct ZED depth plane of the drawer front in robot base frame (no depth_scale applied!)
    if depth is not None and f_all.T_base_cab is not None:
        dp = front_plane_from_depth(depth, intr, T_bc, f_all.T_base_cab, model, 0.0, max_dev=0.06)
        if dp is not None:
            T_cab = f_all.T_base_cab
            n_base = T_cab.R @ dp["n_cab"]
            yaw_d = math.degrees(math.atan2(-n_base[1], -n_base[0]))
            pitch_d = math.degrees(math.asin(np.clip(-n_base[2], -1, 1)))  # + = face tilted back (top further +x)
            # Plane point on front face at handle height:
            p_face_base = T_cab @ np.array([dp["x_cab"], 0.0, model.handle_closed[2]])
            p_handle_depth = p_face_base + n_base * (model.standoff - 0.0055)
            print(f"\n3) Raw ZED depth plane of drawer front (scale=1.0):")
            print(f"  face x_cab={dp['x_cab']*100:.2f}cm (model {-model.ft*100:.2f}cm, diff {(dp['x_cab']+model.ft)*100:+.2f}cm) | rms={dp['rms']*1000:.1f}mm (n={dp['n']})")
            print(f"  normal_base={np.round(n_base, 4).tolist()} -> yaw={yaw_d:+.2f}deg, face_pitch={pitch_d:+.2f}deg")
            print(f"  face_x_base={p_face_base[0]*100:.2f}cm -> implied handle={np.round(p_handle_depth, 4).tolist()} (r={np.hypot(p_handle_depth[0],p_handle_depth[1])*100:.2f}cm)")

        # 4) Backproject each tag centre with raw ZED depth -> 3D positions in base frame + inter-tag distances!
        print("\n4) Tag centres backprojected with raw ZED depth (base frame):")
        pts_base = {}
        for d in sorted(avg_dets, key=lambda x: x.id):
            uv_c = d.corners.mean(0).reshape(1, 2)
            z = sample_depth(depth, intr, uv_c, win=3)[0]
            if np.isfinite(z):
                pc = backproject(intr, uv_c, np.array([z]))[0]
                pb = T_bc @ pc
                pts_base[d.id] = pb
                # Also corner distances using planar ZED depth at corners
                zc = sample_depth(depth, intr, d.corners, win=2)
                side_str = ""
                if np.all(np.isfinite(zc)):
                    pc4 = backproject(intr, d.corners, zc)
                    side_mm = np.mean([np.linalg.norm(pc4[i] - pc4[(i+1)%4]) for i in range(4)]) * 1000
                    side_str = f" | zed_side={side_mm:.1f}mm"
                print(f"  tag {d.id:2d}: z_zed={z:.3f}m (pnp={d.distance_m:.3f}m) | base={np.round(pb,4).tolist()} (h_tbl={(pb[2]+0.05)*100:.2f}cm){side_str}")
        pairs = [(3, 4), (4, 5), (3, 5), (6, 7), (3, 6), (5, 7)]
        print("  Inter-tag 3D distances from raw ZED depth:")
        for a, b in pairs:
            if a in pts_base and b in pts_base:
                d_zed = np.linalg.norm(pts_base[a] - pts_base[b]) * 100
                # model distance
                sa = model.specs.get(a) or model.cab_specs.get(a)
                sb = model.specs.get(b) or model.cab_specs.get(b)
                if sa and sb:
                    pa = model.tag_corners(sa, 0.0).mean(0)
                    pb_m = model.tag_corners(sb, 0.0).mean(0)
                    d_mod = np.linalg.norm(pa - pb_m) * 100
                    dz_zed = (pts_base[b][2] - pts_base[a][2]) * 100
                    dz_mod = (pb_m[2] - pa[2]) * 100
                    print(f"    tag {a}->{b}: zed={d_zed:5.2f}cm vs model={d_mod:5.2f}cm (diff {d_zed-d_mod:+.2f}cm) | dz: zed={dz_zed:+5.2f}cm vs model={dz_mod:+5.2f}cm")


if __name__ == "__main__":
    main()
