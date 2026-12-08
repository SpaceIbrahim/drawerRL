"""Reinstall quick check: is the saved camera calibration (calibration/extrinsics.yaml) still valid?

    python scripts/vision/quick_check.py            # 6 poses, ~2 min
    python scripts/vision/quick_check.py --n 10

Run it BEFORE placing the cabinet (the arm visits hand-eye poses, some near the drawer area).
The arm goes to N poses from the calibration dataset (same joint angles as on calibration day), and at each one:
  A) "FK"   : tag 20 predicted from robot FK @ T_tool_tag through the saved extrinsics, projected into the image,
              vs where the camera actually sees it  -> tests the extrinsics end to end.
  B) "same" : where tag 20 was seen in the image on calibration day at the same joints vs now
              -> tests "did the camera move?" without any model at all.
Pixel errors use the tag centre only (rays), so PnP depth bias does not matter.  mm = lateral error at the tag.
Verdict: PASS (<= 4 mm median)  /  MARGINAL (4-8 mm)  /  RECALIBRATE (> 8 mm).
Keep a hand on the e-stop.
"""
import argparse
import sys
import time

sys.path.insert(0, "scripts/vision")
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from _common import base_parser, load_cfg  # noqa: E402

import sim2real.mirror as M  # noqa: E402
from sim2real.real_arm import KortexArm  # noqa: E402
from sim2real.sim_arm import SimArm, wrap  # noqa: E402
from drawer_vision.calibration.sampling import average_tag_pose  # noqa: E402
from drawer_vision.calibration.storage import ExtrinsicsResult  # noqa: E402
from drawer_vision.camera.factory import make_camera  # noqa: E402
from drawer_vision.geometry import Transform  # noqa: E402
from drawer_vision.markers.detector import ArucoDetector  # noqa: E402
from drawer_vision.markers.layout import MarkerLayout  # noqa: E402
from drawer_vision.robot.kortex import kortex_pose_to_transform  # noqa: E402

DEFAULT_DATASET = "calibration/datasets/hand_eye_20261201_combined37"


def proj(intr, p):
    return np.array([intr.fx * p[0] / p[2] + intr.cx, intr.fy * p[1] / p[2] + intr.cy])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6, help="number of poses to visit")
    ap.add_argument("--dataset", default=None, help="default: the dataset the current extrinsics were solved from")
    ap.add_argument("--extrinsics", default=None, help="default: pipeline.extrinsics_file")
    args = ap.parse_args()

    vcfg = load_cfg(base_parser("").parse_args([]))
    pc, cal = vcfg["pipeline"], vcfg["calibration"]
    ext = ExtrinsicsResult.load(args.extrinsics or pc["extrinsics_file"])
    if "T_tool_tag" not in ext.extra:
        sys.exit("extrinsics file has no T_tool_tag (not a hand-eye result)")
    T_bc = ext.T_base_cam
    T_cb = T_bc.inv()
    T_tool_tag = Transform.from_dict(ext.extra["T_tool_tag"])
    dataset = args.dataset or ext.extra.get("dataset") or DEFAULT_DATASET
    print(f"extrinsics: {ext.method} ({ext.created}), camera at {np.round(T_bc.t, 4).tolist()} m | poses from {dataset}")

    samples = [s for s in yaml.safe_load(open(f"{dataset}/samples.yaml"))["samples"] if s.get("joints_deg")]
    idx = np.unique(np.linspace(0, len(samples) - 1, args.n).round().astype(int))
    L = MarkerLayout.from_config(vcfg)
    det = ArucoDetector(L.dictionary, vcfg["markers"].get("detector"), L.by_id, {**pc["pose"], "ambiguity_ratio": 1.01},
                        pc["quality"])
    mcfg = M.load_cfg([])
    sim = SimArm(mcfg["sim"]["overrides"], mcfg["sim"]["cabinet"])
    nf = cal["extrinsics"]["frames_per_sample"]

    rows = []
    with make_camera(vcfg) as cam, KortexArm(cal["robot"]["ip"]) as arm:
        arm.check_control()
        for k in list(idx) + [None]:
            q_cur = arm.read().q
            q_t = sim.q_home if k is None else np.radians(samples[k]["joints_deg"])
            probs = M._check_joint_path(sim, q_cur, wrap(q_cur + wrap(q_t - q_cur)), mcfg)
            if probs:
                print(f"pose {k}: REFUSED by the sim check: {probs}")
                continue
            ok = arm.move_home() if k is None else arm.move_to(q_t)
            if k is None or not ok:
                print("Home" if k is None else f"pose {k}: NOT reached")
                continue
            time.sleep(1.5)
            T_tag, dets = average_tag_pose(cam, det, L.gripper.id, nf)
            T_tool = kortex_pose_to_transform(*arm.read().tool_pose)
            if T_tag is None:
                print(f"pose {k:2d}: tag 20 not visible -- skipped (camera aimed differently?)")
                continue
            intr = cam.intrinsics
            uv_meas = np.median([np.asarray(d.corners, float).mean(0) for d in dets], axis=0)
            p_pred_cam = T_cb @ (T_base_tag := (T_tool @ T_tool_tag)).t
            uv_fk = proj(intr, p_pred_cam)
            uv_old = proj(intr, Transform.from_dict({"matrix": samples[k]["T_cam_tag"]}).t)
            mm_per_px = p_pred_cam[2] / intr.fx * 1000
            e_fk, e_old = np.linalg.norm(uv_meas - uv_fk), np.linalg.norm(uv_meas - uv_old)
            dq = np.degrees(np.abs(wrap(arm.read().q - q_t))).max()
            rows.append((e_fk * mm_per_px, e_old * mm_per_px, uv_meas - uv_fk))
            print(f"pose {k:2d}: FK err {e_fk:5.1f}px = {e_fk * mm_per_px:4.1f}mm | vs calib day {e_old:5.1f}px = "
                  f"{e_old * mm_per_px:4.1f}mm | tag {np.round(T_base_tag.t, 3).tolist()} | joint err {dq:.2f}deg")

    if not rows:
        sys.exit("\nRECALIBRATE: tag 20 never seen. Check the camera is on, aimed at the arm, tag 20 attached.")
    fk = np.array([r[0] for r in rows])
    old = np.array([r[1] for r in rows])
    shift = np.median([r[2] for r in rows], axis=0)
    med = float(np.median(fk))
    print(f"\n{len(rows)} poses | FK error median {med:.1f} mm, max {fk.max():.1f} mm | "
          f"vs calibration day median {np.median(old):.1f} mm | mean image shift {np.round(shift, 1).tolist()} px")
    if med <= 4.0:
        print("PASS: extrinsics still valid. Next: place cabinet -> setup_scene.py -> run_real.py stages.")
    elif med <= 8.0:
        print("MARGINAL: camera ~moved a bit. Nudge it back (watch the 'image shift' go to ~0 by re-running), "
              "or recalibrate if you have 10 min.")
    else:
        print("RECALIBRATE: camera pose changed. Run the auto hand-eye (see docs/REINSTALL_CHECKLIST.md step 4).")


if __name__ == "__main__":
    main()
