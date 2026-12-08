"""Calibrate the camera pose in the robot base frame (T_base_camera).

    python scripts/vision/calibrate_extrinsics.py --method hand_eye        # tag on gripper, jog ~15 poses
    python scripts/vision/calibrate_extrinsics.py --method base_markers    # tags at measured table spots
    python scripts/vision/calibrate_extrinsics.py --method touch_points    # touch tag centres with the TCP
    python scripts/vision/calibrate_extrinsics.py --solve calibration/datasets/hand_eye_20261115_220000
    python scripts/vision/calibrate_extrinsics.py --method base_markers --source mujoco   # dry run in sim

Re-run whenever the camera stand is moved.  Result -> pipeline.extrinsics_file.

Depth: hand-eye tag poses are depth-corrected only if the RUN-TIME pipeline does the same
(pipeline.yaml pose.use_depth_refinement, default off).  A calibration solved with different tag distances from those
used at run time was a likely cause of the 2026-11-19 offsets (lab problem 11, audit C4).  --depth on/off overrides;
the setting is stored in the result and the run-time pipeline refuses a mismatch.
"""
from _common import base_parser, load_cfg

from drawer_vision.calibration import procedures as P
from drawer_vision.calibration.storage import ExtrinsicsResult
from drawer_vision.camera.factory import make_camera
from drawer_vision.markers.detector import ArucoDetector
from drawer_vision.markers.layout import MarkerLayout
from drawer_vision.robot.base import make_robot
from drawer_vision.ui import Window, confirm


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--method", default=None, choices=["base_markers", "hand_eye", "touch_points"])
    ap.add_argument("--solve", default=None, help="re-solve a saved hand-eye dataset folder (no camera needed)")
    ap.add_argument("--points", default="center", choices=["center", "corners"], help="touch_points targets")
    ap.add_argument("--out", default=None, help="output file (default: pipeline.extrinsics_file)")
    ap.add_argument("--yes", action="store_true", help="save without asking")
    ap.add_argument("--depth", default="auto", choices=["auto", "on", "off"],
                    help="depth-correct hand-eye tag poses (auto: as pipeline.pose.use_depth_refinement)")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    cal = vcfg["calibration"]
    pcfg = vcfg["pipeline"]
    out = args.out or pcfg["extrinsics_file"]
    method = args.method or cal["extrinsics"]["method"]
    layout = MarkerLayout.from_config(vcfg)

    if args.solve:
        A, B = P.load_hand_eye_dataset(args.solve)
        handle, _ = P.recorded_handle(vcfg, layout)
        res = P.solve_hand_eye_dataset(A, B, cal["extrinsics"]["hand_eye"], args.solve, handle=handle)
        res.extra["depth_refined"] = P.hand_eye_dataset_depth(args.solve)
        # no camera here: the tag-10 check at the handle needs one (auto_hand_eye.py / setup_scene.py step [6] do it)
        _, lines = P.hand_eye_verdict(res, None, False)
        print("\nIs this calibration good? (offline: without the tag-10 check)\n" + "\n".join(lines))
    else:
        det = ArucoDetector(layout.dictionary, vcfg["markers"].get("detector"), layout.by_id,
                            {**pcfg["pose"], "ambiguity_ratio": 1.01}, pcfg["quality"])
        win = Window(f"extrinsics: {method}", not args.no_gui)
        camera = make_camera(vcfg)
        with camera:
            if method == "base_markers":
                res = P.calibrate_base_markers(camera, det, layout, cal, pcfg["calibration_dir"], win=win)
            else:
                with make_robot(cal) as robot:
                    if method == "hand_eye":
                        want = {"on": True, "off": False}.get(args.depth,
                                                               bool(pcfg["pose"].get("use_depth_refinement", False)))
                        use_depth = want and camera.has_depth
                        print(f"tag poses depth-corrected: {'yes' if use_depth else 'no'} (run time: "
                              f"{'yes' if pcfg['pose'].get('use_depth_refinement') else 'no'})")
                        res = P.calibrate_hand_eye(camera, det, layout, robot, cal, pcfg["calibration_dir"], win,
                                                   use_depth=use_depth)
                        res.extra["depth_refined"] = use_depth
                    else:
                        res = P.calibrate_touch_points(camera, det, layout, robot, cal, pcfg["calibration_dir"],
                                                       args.points, win)
            res.extra.setdefault("depth_refined", False)
            try:
                res.camera_serial = camera.intrinsics.meta.get("serial")
            except RuntimeError:
                pass
            for line in P.verify_extrinsics(res, camera, det, layout):
                print("  verify:", line)
            if vcfg["camera"]["source"] == "mujoco":
                import numpy as np

                from drawer_vision.geometry import rotation_angle_deg
                T = camera.ground_truth()["T_base_cam"]
                print(f"  [sim] error vs ground truth: {np.linalg.norm(T.t - res.T_base_cam.t) * 1000:.1f} mm, "
                      f"{rotation_angle_deg(T.R, res.T_base_cam.R):.2f} deg")
        win.close()

    print(f"\nT_base_camera: {res.T_base_cam}")
    print(f"camera position in robot base frame: {res.T_base_cam.t.round(3).tolist()} m")
    try:
        old = ExtrinsicsResult.load(out)
        import numpy as np
        print(f"previous calibration ({old.created}) differs by {np.linalg.norm(old.T_base_cam.t - res.T_base_cam.t) * 1000:.1f} mm")
    except FileNotFoundError:
        pass
    if args.yes or confirm(f"save to {out}?"):
        res.save(out)
        print("saved", out, "-- now run scripts/vision/setup_scene.py")


if __name__ == "__main__":
    main()
