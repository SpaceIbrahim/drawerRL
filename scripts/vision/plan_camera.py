"""Find a good spot for the camera stand BEFORE mounting it (runs in simulation).

    # one drawer placement (v9: bearing deg, handle distance m, drawer yaw deg, height m), search a ring of poses
    python scripts/vision/plan_camera.py --placement 20 0.58 10 0.0 --top 5 --images
    # score one specific camera pose for that drawer
    python scripts/vision/plan_camera.py --placement 20 0.58 10 0.0 --pos -0.15 -0.6 0.85
    # ONE tripod position for many drawer placements: how often does it see the drawer well enough?
    python scripts/vision/plan_camera.py --coverage 12 --pos -0.35 0.0 1.25 --lookat 0.45 0.1 0.3

Each pose is scored with the arm out of the way AND grasping the handle at several drawer openings, using the real
detection / estimation code (configs/vision/pipeline.yaml estimator).  Positions are in the robot base frame (heights
above the table).  Without --placement the v8 nominal drawer (scene.drawer_placement) is used.

Moving the camera means re-calibrating it (calibrate_extrinsics.py, ~10 min), so if the drawer will be moved around,
use --coverage to pick a stand position that sees most placements.
"""
import math

import cv2
import numpy as np
from _common import ROOT, base_parser, load_cfg

from drawer_rl.placement import placement_from_cabinet
from drawer_vision.scene.camera_planner import CameraPlanner


def nominal_placement(env_cfg) -> dict:
    """The v8 nominal drawer (scene.drawer_placement) as a v9 placement."""
    dp, mount = env_cfg["scene"]["drawer_placement"], env_cfg["scene"]["table"].get("robot_mount_height", 0.0)
    return placement_from_cabinet(np.array([dp["x"], dp["y"], dp["z"] - mount]), dp["yaw_deg"], env_cfg["drawer"],
                                  env_cfg["scene"])


def handle_of(planner) -> np.ndarray:
    return planner.cam.ground_truth()["handle_pos"]


def coverage(args, vcfg):
    from drawer_rl.config import apply_overrides
    from drawer_rl.env import DrawerEnv
    env = DrawerEnv(cfg=apply_overrides(vcfg["env"], ["task.randomization.validate_reachability=false"]))
    if env.sampler is None:
        raise SystemExit("--coverage needs the v9 placement mode (configs/task.yaml placement.mode: table)")
    rng = np.random.default_rng(args.seed)
    places = [env.sampler.sample(rng) for _ in range(args.coverage)]
    planner = CameraPlanner(vcfg)
    lookat = args.lookat
    if lookat is None:
        hs = []
        for p in places:
            planner.set_placement(p)
            hs.append(handle_of(planner))
        lookat = np.mean(hs, axis=0).round(3).tolist()
    print(f"camera at {args.pos} looking at {lookat}: {len(places)} random training placements")
    ok, rows = 0, []
    for i, p in enumerate(places):
        planner.set_placement(p)
        s = planner.evaluate(args.pos, lookat)
        good = s.visible_frac >= 0.75 and s.handle_err_mm < 10
        ok += good
        rows.append((p, s))
        print(f"  [{i + 1:2d}] bearing {p['theta_deg']:+5.0f} r {p['r']:.2f} yaw {p['delta_deg']:+5.1f} "
              f"dz {p['dz'] * 100:+4.1f}cm: visible {s.visible_frac:4.0%}  handle err {s.handle_err_mm:5.1f} mm  "
              f"min tag {s.min_tag_px:4.0f}px  max angle {s.max_view_angle:3.0f}deg  {'OK' if good else 'POOR'}")
    print(f"\nthis camera pose works for {ok}/{len(places)} placements ({ok / len(places):.0%})")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--placement", type=float, nargs=4, default=None, metavar=("THETA", "R", "DELTA", "DZ"))
    ap.add_argument("--pos", type=float, nargs=3, default=None)
    ap.add_argument("--lookat", type=float, nargs=3, default=None)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--images", action="store_true", help="save a preview image for the best poses")
    ap.add_argument("--coverage", type=int, default=0, help="score --pos over this many random drawer placements")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-base-dist", type=float, default=0.5,
                    help="skip stand positions closer than this (m, horizontal) to the robot base -- the arm could hit it")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    if args.coverage:
        if args.pos is None:
            raise SystemExit("--coverage needs --pos (the tripod position to score)")
        coverage(args, vcfg)
        return
    planner = CameraPlanner(vcfg)
    p = (dict(zip(("theta_deg", "r", "delta_deg", "dz"), args.placement)) if args.placement
         else nominal_placement(vcfg["env"]))
    planner.set_placement(p)
    handle = handle_of(planner)
    if args.pos:
        cands = [(args.pos, args.lookat or handle.tolist())]
    else:
        cands = [c for c in CameraPlanner.candidate_ring(handle, facing_deg=planner.facing)
                 if math.hypot(c[0][0], c[0][1]) >= args.min_base_dist]
    print(f"evaluating {len(cands)} camera poses (drawer: bearing {p['theta_deg']:+.0f} deg, handle "
          f"{np.round(handle, 3).tolist()})...")
    scores = []
    for i, (pos, look) in enumerate(cands):
        s = planner.evaluate(pos, look)
        scores.append(s)
        print(f"  [{i + 1:3d}/{len(cands)}] {s.summary()}")
    scores.sort(key=lambda s: -s.score)
    print("\nBest placements:")
    for s in scores[: args.top]:
        print("  " + s.summary())
        hidden = [f"{d['opening']:.2f}m/{d['arm']}" for d in s.details if not d["visible"]]
        if hidden:
            print("      drawer state lost at: " + ", ".join(hidden))
    best = scores[0]
    print(f"\nTo use the best pose in the simulated camera:\n  --set camera.mujoco.pos={np.round(best.pos, 3).tolist()} "
          f"camera.mujoco.lookat={np.round(best.lookat, 3).tolist()}")
    if args.images:
        out = ROOT / "generated" / "camera_plan"
        out.mkdir(parents=True, exist_ok=True)
        for k, s in enumerate(scores[: args.top]):
            planner.cam.set_camera_pose(s.pos, s.lookat)
            planner.cam.set_drawer_opening(0.1)
            planner.cam.open()
            cv2.imwrite(str(out / f"rank{k + 1}.png"), planner.cam.read().image)
            planner.cam.close()
        print("preview images in", out)


if __name__ == "__main__":
    main()
