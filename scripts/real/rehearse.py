"""Dress rehearsal: run the REAL deploy loop against the simulator and score it.

Everything the real robot will use is exercised -- kinematic twin, shared controller, safety
monitor, finishing routine and (with --vision) the camera pipeline looking at simulated ArUco
tags through a deliberately mis-calibrated camera.  Only the last hop (Kortex) is replaced.

    python scripts/real/rehearse.py --agent runs/sac_real_v8 --episodes 20
    python scripts/real/rehearse.py --agent runs/sac_real_v8 --vision --episodes 10
    python scripts/real/rehearse.py --agent scripted --vision --stage grasp
    python scripts/real/rehearse.py --agent runs/sac_real_v8 --world-set task.randomization.slide_friction_scale=[3,3]
    python scripts/real/rehearse.py --agent runs/sac_v10 --vision --calib-err-ray-mm 15 \
        --vision-set pipeline.estimator=scene_model_gripper       # the gripper-tag pipeline vs a 15 mm range error

--world-set changes only the simulated "real world" (not what the agent believes), to
rehearse sim-to-real mismatches.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drawer_deploy.agents import PolicyAgent, ProbeAgent, ScriptedAgent, load_run_env_cfg  # noqa: E402
from drawer_deploy.backends.sim import SimBackend  # noqa: E402
from drawer_deploy.drawer_source import GroundTruthDrawerSource, VisionDrawerSource  # noqa: E402
from drawer_deploy.runner import STAGES, DeployRunner  # noqa: E402
from drawer_deploy.twin import Twin  # noqa: E402
from drawer_rl.config import PROJECT_ROOT, apply_overrides, load_env_config, load_yaml  # noqa: E402
from drawer_deploy.placement import load_placement_map  # noqa: E402


def make_agent(spec: str, overrides=None):
    """'scripted', 'probe' or a run directory.  Returns (agent, env_cfg the agent was built for)."""
    if spec in ("scripted", "probe"):
        cfg = load_env_config(overrides=overrides)
        return (ScriptedAgent(cfg) if spec == "scripted" else ProbeAgent(cfg)), cfg
    agent = PolicyAgent(spec, overrides=overrides)
    return agent, agent.env_cfg


def build_vision(env_cfg, backend_factory, calib_err_mm=3.0, calib_err_deg=0.3, seed=0, vision_set=(),
                 calib_err_ray_mm=0.0):
    """Simulated camera + the real vision pipeline, with a calibration error on the extrinsics: ``calib_err_mm`` /
    ``calib_err_deg`` in a random direction, plus ``calib_err_ray_mm`` along the camera's line of sight (the camera
    believes it is that much further forward: objects then seem farther away, as on 2026-11-25)."""
    from scipy.spatial.transform import Rotation

    from drawer_vision.camera.mujoco_sim import MujocoCamera, add_vision_assets, sim_gripper_tag_offset
    from drawer_vision.config import load_vision_config
    from drawer_vision.geometry import Transform
    from drawer_vision.pipeline import VisionPipeline
    vcfg = load_vision_config(overrides=list(vision_set))
    vcfg["env"] = env_cfg
    gt = vcfg["pipeline"].setdefault("gripper_tag", {})
    if vcfg["pipeline"].get("estimator") == "scene_model_gripper" and gt.get("T_tcp_tag") is None:
        T_off = sim_gripper_tag_offset(vcfg)        # the simulated tag's true place on the hand
        if T_off is not None:
            gt["T_tcp_tag"] = T_off.to_dict()
    backend = backend_factory(lambda spec: add_vision_assets(spec, vcfg))
    cam = MujocoCamera(vcfg, env=backend.env, seed=seed)
    rng = np.random.default_rng(seed)
    T = cam.T_base_cam_true
    d = rng.normal(size=3)
    d *= calib_err_mm / 1000 / np.linalg.norm(d)
    rv = rng.normal(size=3)
    rv *= np.radians(calib_err_deg) / np.linalg.norm(rv)
    d = d + T.R[:, 2] * calib_err_ray_mm / 1000           # OpenCV camera: z = viewing direction
    T_err = Transform(Rotation.from_rotvec(rv).as_matrix() @ T.R, T.t + d)
    pipe = VisionPipeline(vcfg, camera=cam, extrinsics=T_err, load_files=False)
    return backend, pipe


def record_closed_reference(pipe, n=5):
    """What scripts/vision/setup_scene.py does on the real cell: average the closed drawer pose."""
    from drawer_vision.scene.reference import record_closed_reference as rec
    if getattr(pipe, "scene_model", None):       # v9 estimator: the same reference setup_scene.py records
        state, _ = pipe.record_reference(max(n, 10))
        return state is not None
    pipe.set_scene_state(None)
    fronts = []
    for _ in range(n):
        out = pipe.step()
        T, _ = pipe.estimator.front_from_drawer_tags(out.detections, out.T_base_cam)
        if T is not None:
            fronts.append(T)
    if len(fronts) < max(2, n // 2):
        return False
    pipe.set_scene_state(rec(fronts, pipe.layout))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="scripted", help="'scripted', 'probe' or a run dir (runs/<name>)")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--stage", default="full", choices=STAGES)
    ap.add_argument("--speed-scale", type=float, default=None)
    ap.add_argument("--vision", action="store_true", help="drawer state from the simulated camera + real pipeline")
    ap.add_argument("--calib-err-mm", type=float, default=3.0)
    ap.add_argument("--calib-err-deg", type=float, default=0.3)
    ap.add_argument("--calib-err-ray-mm", type=float, default=0.0,
                    help="extra calibration error along the camera's line of sight (mm)")
    ap.add_argument("--vision-set", nargs="*", default=[],
                    help="overrides for configs/vision/*.yaml, e.g. pipeline.estimator=scene_model_gripper")
    ap.add_argument("--latency-steps", type=int, default=1, help="command latency of the simulated arm (control periods)")
    ap.add_argument("--world-set", nargs="*", default=[], help="overrides for the simulated world only")
    ap.add_argument("--set", nargs="*", default=[], dest="agent_set",
                    help="env config overrides for the deploy side AND the world, e.g. a trained run under new "
                         "controller rules: task.control.grasp_compliance.bar_half_length_m=0.0405")
    ap.add_argument("--deploy-set", nargs="*", default=[], help="overrides for configs/deploy.yaml")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--placement", type=float, nargs=4, default=None, metavar=("THETA", "R", "DELTA", "DZ"),
                    help="v9: rehearse one drawer placement (bearing deg, handle distance m, yaw deg, height m), e.g. "
                         "the one setup_scene.py measured; default: random placements as in training")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--video", default=None, help="save an mp4 of the first episodes")
    ap.add_argument("--json", default=None, help="write the summary to this file")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    agent, env_cfg = make_agent(args.agent, args.agent_set)
    env_cfg = apply_overrides(env_cfg, args.agent_set)
    dcfg = apply_overrides(load_yaml("configs/deploy.yaml"), args.deploy_set)
    world_cfg = apply_overrides(env_cfg, ["task.randomization.validate_reachability=false"] + args.world_set)

    def backend_factory(hook=None):
        return SimBackend(world_cfg, spec_hook=hook, latency_steps=args.latency_steps, joint_noise=0.0005,
                          seed=args.seed)
    pipe = None
    if args.vision:
        backend, pipe = build_vision(env_cfg, backend_factory, args.calib_err_mm, args.calib_err_deg, args.seed,
                                     args.vision_set, args.calib_err_ray_mm)
        pipe.camera.open()
        source = VisionDrawerSource(pipe, manage_camera=False)
    else:
        backend = backend_factory()
        source = GroundTruthDrawerSource(backend.env, noise_std=0.002, seed=args.seed)
    twin_ov = ["task.randomization.validate_reachability=false"]
    if dcfg["control"].get("compliance_max_dist_m"):
        twin_ov.append(f"task.control.grasp_compliance.max_dist_m={dcfg['control']['compliance_max_dist_m']}")
    twin = Twin(apply_overrides(env_cfg, twin_ov))
    pmap = load_placement_map(env_cfg)                  # v9: the arm map; v6-v8: the distance x yaw map
    target = env_cfg["task"]["episode"]["success_opening"]
    hold_steps = int(env_cfg["task"]["episode"].get("success_hold_steps", 5))

    frames, rows = [], []
    for ep in range(args.episodes):
        opts = None if args.placement is None else {"placement": dict(zip(("theta_deg", "r", "delta_deg", "dz"),
                                                                          args.placement))}
        backend.reset(seed=args.seed + ep, options=opts)
        if isinstance(source, GroundTruthDrawerSource):
            source.bias = np.random.default_rng(args.seed + ep).uniform(-0.004, 0.004, 3)
        elif not record_closed_reference(pipe):
            rows.append({"outcome": "no_reference", "true_success": False})
            continue
        if getattr(twin, "uses_pregrasp", False):      # v9c: the planner move to the pre-grasp pose, from the camera
            from drawer_deploy.placement import task_yaw_from_drawer
            drawer0 = source.get(backend.read().t)
            yaw0 = task_yaw_from_drawer(drawer0, twin)
            if yaw0 is not None:
                twin.set_task_yaw(yaw0)
                backend.move_to(twin.start_q(drawer0))
        truth = {"max_open": 0.0, "ok_ticks": 0, "success": False, "perp": [], "par": [], "tq": [], "bad": 0, "fbad": 0,
                 "margin": 180.0, "grasp_ticks": 0, "herr": []}

        def on_tick(runner, arm, state, a, verdict, mode, truth=truth, ep=ep):
            g = backend.truth()
            truth["max_open"] = max(truth["max_open"], g["opening"])
            truth["ok_ticks"] = truth["ok_ticks"] + 1 if (g["opening"] >= target and g["grasped"]) else 0
            truth["success"] |= truth["ok_ticks"] >= hold_steps
            truth["bad"] += g["bad_contact"]
            truth["fbad"] += g["finger_bad_contact"]
            truth["margin"] = min(truth["margin"], g["joint_margin_deg"])
            h_est = np.asarray(state.get("handle_pos", np.full(3, np.nan)), float)
            if (not g["grasped"] and np.all(np.isfinite(h_est))
                    and np.linalg.norm(np.asarray(state["tcp_pos"]) - g["handle_pos"]) < 0.06):
                truth["herr"].append(float((h_est - g["handle_pos"]) @ g["drawer_axis"]))   # + = estimate too close
            if g["grasped"]:
                truth["grasp_ticks"] += 1
                truth["perp"].append(g["handle_force_perp"])
                truth["par"].append(g["handle_force_par"])
                truth["tq"].append(g["max_torque_frac"])
            if args.video and ep < 3:
                frames.append(backend.env.render())
        if args.video:
            backend.env.render_mode = "rgb_array"
        runner = DeployRunner(backend, twin, agent, source, dcfg, stage=args.stage, speed_scale=args.speed_scale,
                              placement_map=pmap, log_dir=args.log_dir, verbose=not args.quiet, on_tick=on_tick)
        res = runner.run()
        res.update(true_success=bool(truth["success"]), true_max_opening=round(truth["max_open"], 3),
                   side_force_N=float(np.mean(truth["perp"])) if truth["perp"] else None,
                   torque_sat_frac=float(np.mean(np.array(truth["tq"]) > 0.98)) if truth["tq"] else None,
                   arm_contact_ticks=int(truth["bad"]), finger_contact_ticks=int(truth["fbad"]),
                   min_joint_margin_deg=round(truth["margin"], 1), grasp_ticks=int(truth["grasp_ticks"]),
                   handle_err_axis_mm=round(float(np.median(truth["herr"])) * 1000, 1) if truth["herr"] else None, offset_x=round(float(backend.env.drawer_offset[0]), 3),
                   yaw_deg=round(float(backend.env.drawer_yaw_deg), 1),
                   placement=None if backend.env.placement is None else
                   {k: round(v, 3) for k, v in backend.env.placement.items()})
        rows.append(res)
        if not args.quiet:
            print(f"  ep {ep:2d}: {res['outcome']:16s} true_success={res['true_success']!s:5} "
                  f"open={res['true_max_opening'] * 100:4.1f} cm  side force={res['side_force_N'] or 0:4.1f} N  "
                  f"relax={res['n_relax']:3d} hold={res['n_hold']:2d}  "
                  + (f"x={res['offset_x']:+.3f} yaw={res['yaw_deg']:+5.1f}" if res["placement"] is None else
                     f"bearing {res['placement']['theta_deg']:+4.0f} r {res['placement']['r']:.3f} "
                     f"yaw {res['placement']['delta_deg']:+5.1f} dz {res['placement']['dz'] * 100:+4.1f}cm")
                  + (f"  handle err {res['handle_err_axis_mm']:+5.1f} mm" if res.get("handle_err_axis_mm") is not None else "")
                  + (f"  [{'; '.join(res['reasons'])[:90]}]" if res["reasons"] else ""), flush=True)
    if pipe is not None:
        pipe.camera.close()

    def mean(k):
        v = [r_[k] for r_ in rows if r_.get(k) is not None]
        return float(np.mean(v)) if v else None
    n = len(rows)
    outcomes = {}
    for r_ in rows:
        outcomes[r_["outcome"]] = outcomes.get(r_["outcome"], 0) + 1
    summary = {"agent": args.agent, "stage": args.stage, "vision": args.vision, "episodes": n,
               "reported_success": float(np.mean([r_["outcome"] == "success" for r_ in rows])),
               "true_success": float(np.mean([r_["true_success"] for r_ in rows])),
               "outcomes": outcomes, "time_to_open_s": mean("time_to_open_s"), "side_force_N": mean("side_force_N"),
               "torque_sat_frac": mean("torque_sat_frac"), "relax_ticks": mean("n_relax"), "hold_ticks": mean("n_hold"),
               "arm_contact_ticks": mean("arm_contact_ticks"), "finger_contact_ticks": mean("finger_contact_ticks"),
               "min_joint_margin_deg": min([r_.get("min_joint_margin_deg", 180) for r_ in rows] or [0]),
               "world_set": args.world_set, "speed_scale": args.speed_scale, "vision_set": args.vision_set,
               "calib_err_ray_mm": args.calib_err_ray_mm,
               "handle_err_axis_abs_mm": (float(np.mean([abs(r_["handle_err_axis_mm"]) for r_ in rows
                                                         if r_.get("handle_err_axis_mm") is not None]))
                                          if any(r_.get("handle_err_axis_mm") is not None for r_ in rows) else None)}
    print(f"\n{args.agent} | stage {args.stage} | {'vision' if args.vision else 'ground-truth drawer state'} | {n} attempts")
    print(f"  outcomes: {outcomes}")
    print(f"  drawer really opened with a grasp: {summary['true_success'] * 100:.0f}%   "
          f"time to open: {summary['time_to_open_s'] or float('nan'):.1f} s")
    print(f"  handle side load: {summary['side_force_N'] or float('nan'):.1f} N   joints at torque limit: "
          f"{(summary['torque_sat_frac'] or 0) * 100:.0f}% of grasp time   safety relax/hold ticks: "
          f"{summary['relax_ticks']:.1f}/{summary['hold_ticks']:.1f}   min joint margin: {summary['min_joint_margin_deg']:.0f} deg")
    if summary["handle_err_axis_abs_mm"] is not None:
        print(f"  camera handle error along the drawer axis near the grasp: {summary['handle_err_axis_abs_mm']:.1f} mm "
              f"(mean |error|)   fingertip/face contact ticks: {summary['finger_contact_ticks'] or 0:.1f}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"summary": summary, "episodes": rows}, fh, indent=1,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if args.video and frames:
        import imageio
        imageio.mimsave(args.video, frames, fps=int(round(1 / backend.dt)))
        print("saved", args.video)
    return summary


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))
    main()
