"""Automated hand-eye capture: drive the real arm through planned poses, capture tag 20 + tool pose, solve, save.

Each move is checked first with the sim2real straight-joint-path check (table / self contact) and refused if unsafe.
Usage (2026-11-25 run):
    .venv/bin/python scripts/vision/auto_hand_eye.py calibration/datasets/hand_eye_20261125_161440/planned_poses_deg.json calibration/extrinsics.yaml
POSES.json: list of 6 joint angles (deg) per pose, e.g. from plan_hand_eye_poses.py.  Ends at the arm Home action.
Logs in with $KINOVA_USERNAME / $KINOVA_PASSWORD (else the Kinova factory default).  Keep a hand on the e-stop.
"""
import json
import os
import sys
import time

sys.path.insert(0, "scripts/vision")
sys.path.insert(0, ".")
import numpy as np  # noqa: E402
from _common import base_parser, load_cfg  # noqa: E402

import sim2real.mirror as M  # noqa: E402
from sim2real.real_arm import KortexArm  # noqa: E402
from sim2real.sim_arm import SimArm, wrap  # noqa: E402
from drawer_vision.calibration import procedures as P  # noqa: E402
from drawer_vision.calibration.sampling import average_tag_pose, pose_spread  # noqa: E402
from drawer_vision.camera.factory import make_camera  # noqa: E402
from drawer_vision.markers.detector import ArucoDetector  # noqa: E402
from drawer_vision.markers.layout import MarkerLayout  # noqa: E402
from drawer_vision.robot.kortex import kortex_pose_to_transform  # noqa: E402
from pathlib import Path  # noqa: E402
from drawer_vision.config import load_yaml, save_yaml  # noqa: E402

with open(sys.argv[1]) as fh:
    poses = json.load(fh)      # each: [6 deg] (capture) or {"deg": [...], "capture": false} (move only)
out = sys.argv[2]
prev = sys.argv[3] if len(sys.argv) > 3 else None   # optional earlier dataset folder: its samples are solved together
vcfg = load_cfg(base_parser("").parse_args([]))
pc, cal = vcfg["pipeline"], vcfg["calibration"]
use_depth = bool(pc["pose"].get("use_depth_refinement", False))
depth_shrink = float(pc["pose"].get("depth_patch_shrink", 0.7))
if prev is not None:
    prev_depth = P.hand_eye_dataset_depth(prev)
    if prev_depth is not None and prev_depth != use_depth:
        sys.exit(f"refusing to merge {prev} (depth_refined={prev_depth}) with current use_depth_refinement={use_depth}")
L = MarkerLayout.from_config(vcfg)
det = ArucoDetector(L.dictionary, vcfg["markers"].get("detector"), L.by_id, {**pc["pose"], "ambiguity_ratio": 1.01},
                    pc["quality"])
mcfg = M.load_cfg([])
sim = SimArm(mcfg["sim"]["overrides"], mcfg["sim"]["cabinet"])
nf = cal["extrinsics"]["frames_per_sample"]
d = P._dataset_dir(pc["calibration_dir"], "hand_eye")
A, B, samples = [], [], []

# login from $KINOVA_USERNAME / $KINOVA_PASSWORD (else the Kinova factory default), as run_real.py and sim2real.mirror do
with make_camera(vcfg) as cam, KortexArm(cal["robot"]["ip"], os.environ.get("KINOVA_USERNAME", "admin"),
                                         os.environ.get("KINOVA_PASSWORD", "admin")) as arm:
    arm.check_control()
    serial = None
    try:
        serial = cam.intrinsics.meta.get("serial")
    except Exception:
        pass
    for k, entry in enumerate(poses + [None], 1):
        capture = not (isinstance(entry, dict) and not entry.get("capture", True))
        qd = entry["deg"] if isinstance(entry, dict) else entry
        q_cur = arm.read().q
        q_t = sim.q_home if qd is None else np.radians(qd)
        probs = M._check_joint_path(sim, q_cur, wrap(q_cur + wrap(q_t - q_cur)), mcfg)
        if probs:
            print(f"pose {k}: REFUSED by the sim check: {probs}")
            continue
        name = "Home" if qd is None else f"pose {k}"
        ok = arm.move_home() if qd is None else arm.move_to(q_t)
        print(f"{name}: {'reached' if ok else 'NOT reached'}", flush=True)
        if qd is None or not ok or not capture:
            continue
        time.sleep(1.5)
        T1 = kortex_pose_to_transform(*arm.read().tool_pose)
        T_tag, dets = average_tag_pose(cam, det, L.gripper.id, nf, use_depth=use_depth, depth_shrink=depth_shrink)
        T2 = kortex_pose_to_transform(*arm.read().tool_pose)
        if T_tag is None:
            print("  tag 20 not reliably visible -- skipped")
            continue
        if np.linalg.norm(T1.t - T2.t) > 0.002:
            print("  arm moved during capture -- skipped")
            continue
        smm, _ = pose_spread([x.T_cam_tag for x in dets])
        A.append(T2)
        B.append(T_tag)
        samples.append({"T_base_tool": T2.to_dict()["matrix"], "T_cam_tag": T_tag.to_dict()["matrix"],
                        "tag_spread_mm": smm, "joints_deg": qd})
        save_yaml({"samples": samples, "depth_refined": use_depth}, d / "samples.yaml")
        print(f"  sample {len(A)}: tag {np.round(T_tag.t, 3).tolist()} m, noise {smm:.1f} mm", flush=True)

print(f"\n{len(A)} new samples")
if prev:
    A0, B0 = P.load_hand_eye_dataset(prev)
    prev_path = Path(prev) / "samples.yaml" if Path(prev).is_dir() else Path(prev)
    prev_samples = load_yaml(prev_path).get("samples", [])
    print(f"+ {len(A0)} samples from {prev}")
    A, B = A0 + A, B0 + B
    save_yaml({"samples": prev_samples + samples, "depth_refined": use_depth, "merged_from": str(prev)},
              d / "samples.yaml")
# where the handle was at the last setup_scene.py (approximate after a camera move, good enough to say where the
# calibration has to be accurate)
handle, axis = P.recorded_handle(vcfg, L)
res = P.solve_hand_eye_dataset(A, B, cal["extrinsics"]["hand_eye"], d, handle=handle)
res.extra["depth_refined"] = use_depth
res.camera_serial = serial
with make_camera(vcfg) as cam:
    for line in P.verify_extrinsics(res, cam, det, L):
        print("  verify:", line)
    base_check = P.base_tag_handle_check(res, cam, det, L, handle, axis)
print("camera position in base frame:", res.T_base_cam.t.round(4).tolist())
verdict, lines = P.hand_eye_verdict(res, base_check, handle is not None)
res.extra["verdict"] = verdict
res.extra["base_tag_handle_check"] = base_check
res.save(out)
print("saved", out, "| dataset", d)
print("\n" + "=" * 100 + "\nIs this calibration good?")
print("\n".join(lines))
print("=" * 100)
