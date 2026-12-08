"""Run a trained policy (or the probe / scripted agent) on the REAL Gen3 Lite with the ZED 2.

Same deploy loop as scripts/real/rehearse.py: kinematic twin, shared controller, safety monitor,
finishing routine.  Only the robot (Kortex) and the drawer state (real camera) are real.

Staged testing, slow first (docs/IN_PERSON_RUNBOOK.md):

    python scripts/real/run_real.py --stage probe --speed-scale 0.3          # free-space moves, no drawer
    python scripts/real/run_real.py --stage approach --speed-scale 0.3       # stops 5 cm in front of the handle
    python scripts/real/run_real.py --stage grasp --speed-scale 0.5          # grasps, holds, lets go, no pull
    python scripts/real/run_real.py --stage full --speed-scale 0.5
    python scripts/real/run_real.py --stage full --attempts 5                # full speed, 5 attempts

    python scripts/real/run_real.py --real fake --stage probe                # dry run: simulated arm, no camera

Keep a hand on the e-stop.  Ctrl+C stops the arm at once.  Logs go to logs/real/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")   # kortex_api 2.6 + protobuf >= 4

from drawer_deploy.agents import PolicyAgent, ProbeAgent, ScriptedAgent  # noqa: E402
from drawer_deploy.backends.kortex import KortexBackend  # noqa: E402
from drawer_deploy.runner import STAGES, DeployRunner  # noqa: E402
from drawer_deploy.twin import Twin  # noqa: E402
from drawer_rl.config import PROJECT_ROOT, apply_overrides, load_env_config, load_yaml  # noqa: E402
from drawer_deploy.placement import load_placement_map  # noqa: E402

DEFAULT_AGENT = "runs/sac_v10"


def make_agent(spec: str, policy_cfg: dict):
    if spec == "probe":
        return ProbeAgent(policy_cfg)
    if spec == "scripted":
        return ScriptedAgent(policy_cfg)
    return PolicyAgent(spec)


def make_source(args, env_cfg):
    from drawer_deploy.vision_source import make_vision_source
    source, _, problems = make_vision_source(env_cfg, args.vision_set)
    return source, problems


def confirm(args, text: str) -> bool:
    if args.yes or args.real == "fake":
        return True
    try:
        return input(f"{text} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default=DEFAULT_AGENT, help="run dir, 'probe' or 'scripted'")
    ap.add_argument("--stage", default="approach", choices=STAGES)
    ap.add_argument("--speed-scale", type=float, default=None, help="0.05..1 (default: deploy.yaml)")
    ap.add_argument("--attempts", type=int, default=1, help="attempts in a row (asks before each)")
    ap.add_argument("--real", choices=["kortex", "fake"], default="kortex",
                    help="'fake': simulated stand-in arm, no camera (probe stage only) -- a dry run of this script")
    ap.add_argument("--ip", default=None, help="arm IP (default: robot.ip in configs/vision/calibration.yaml)")
    ap.add_argument("-u", "--username", default=os.environ.get("KINOVA_USERNAME", "admin"),
                    help="arm login (default: $KINOVA_USERNAME, else the Kinova factory default)")
    ap.add_argument("-p", "--password", default=os.environ.get("KINOVA_PASSWORD", "admin"),
                    help="arm password (default: $KINOVA_PASSWORD, else the Kinova factory default)")
    ap.add_argument("--deploy-set", nargs="*", default=[], help="overrides for configs/deploy.yaml")
    ap.add_argument("--vision-set", nargs="*", default=[], help="overrides for configs/vision/*.yaml")
    ap.add_argument("--log-dir", default="logs/real")
    ap.add_argument("--yes", action="store_true", help="don't ask before moving (not recommended)")
    args = ap.parse_args(argv)

    dcfg = apply_overrides(load_yaml("configs/deploy.yaml"), args.deploy_set)
    if args.agent in ("probe", "scripted"):
        policy_cfg = load_env_config()
        agent = make_agent(args.agent, policy_cfg)
    else:
        agent = PolicyAgent(args.agent)
        policy_cfg = agent.env_cfg
    if args.stage == "probe" and args.agent != "probe":
        agent = ProbeAgent(policy_cfg)          # the probe stage always runs the probe pattern
    if args.agent == "probe":
        args.stage = "probe"
    over = ["task.randomization.validate_reachability=false"]
    if dcfg["control"].get("compliance_max_dist_m"):
        over.append(f"task.control.grasp_compliance.max_dist_m={dcfg['control']['compliance_max_dist_m']}")
    env_cfg = apply_overrides(policy_cfg, over)
    if env_cfg["task"]["control"].get("actuation") != "velocity":
        sys.exit("this policy was trained with position actuation; the real arm needs a v8 (velocity) policy")
    twin = Twin(env_cfg)
    pmap = load_placement_map(env_cfg)                  # v9: the arm map; v6-v8: the distance x yaw map

    source = None
    if args.stage != "probe":
        if args.real == "fake":
            sys.exit("--real fake has no drawer: use --stage probe (or scripts/real/rehearse.py for the full task)")
        source, problems = make_source(args, env_cfg)
        if problems:
            sys.exit("NOT READY:\n  " + "\n  ".join(problems))

    if args.real == "fake":
        from sim2real.real_arm import FakeArm
        arm = FakeArm(latency_steps=1, speed_gain=1.0, start_q=twin.q_start)
    else:
        arm = None
        if args.ip is None:
            args.ip = load_yaml("configs/vision/calibration.yaml")["robot"]["ip"]
    backend = KortexBackend(twin.dt, args.ip or "fake", args.username, args.password,
                            speed_gain=dcfg["control"]["speed_gain"],
                            torque_limits=dcfg["safety"].get("torque_limits") or twin.env.arm_torque_limit,
                            arm=arm)

    speed = dcfg["control"]["speed_scale"] if args.speed_scale is None else args.speed_scale
    print(f"agent {args.agent} | stage {args.stage} | speed scale {speed:.2f} | arm {args.real}"
          f"{'' if args.real == 'fake' else ' @ ' + args.ip} | control {1 / twin.dt:.0f} Hz")
    log_dir = PROJECT_ROOT / args.log_dir
    results = []
    try:
        backend.connect()
        for i in range(args.attempts):
            arm_state = backend.read()
            err = float(np.degrees(np.max(np.abs((arm_state.q - twin.q_start + np.pi) % (2 * np.pi) - np.pi))))
            print(f"\nattempt {i + 1}/{args.attempts}: arm is {err:.1f} deg from the start pose")
            if err > float(dcfg["preflight"]["start_pose_tol_deg"]):
                # 'goto rl_start' moves to configs/robot.yaml's start pose, which need not be this policy's
                # (v11 trains from Ready; runs/sac_v10 starts from Home)
                from drawer_deploy.placement import start_pose_command
                print(f"   NOT at {Path(args.agent).name}'s start pose -- the pre-check will refuse. Move it there with:\n"
                      f"     {start_pose_command(twin.q_start)}")
            if not confirm(args, "Hand on the e-stop. Start?"):
                print("skipped")
                break
            runner = DeployRunner(backend, twin, agent, source, dcfg, stage=args.stage, speed_scale=speed,
                                  placement_map=pmap, log_dir=log_dir)
            res = runner.run()
            res["timing"] = backend.timing_report()
            results.append(res)
            print(f"-> {res['outcome']}  ({res['timing']}; max torque {res['max_torque_frac'] * 100:.0f}%"
                  + (f"; opening {res['final_opening'] * 100:.1f} cm" if res.get("final_opening") is not None else "")
                  + ")" + (f"\n   {'; '.join(res['reasons'])}" if res["reasons"] else ""))
            g = res.get("vision_gripper")
            if g:                          # estimator scene_model_gripper: what the gripper tag measured
                print(f"   gripper tag: seen in {g.get('tag_seen', 0)}/{g.get('frames', 0)} frames, used {g.get('used', 0)}"
                      + (f"; camera error at the tag {g['gap_mm']} mm" if g.get("gap_mm") else "; no correction")
                      + (f"; handle moved {g['correction_mm']} mm ({g.get('mode')})" if g.get("correction_mm") else "")
                      + (f"; at the start pose {g['first_gap']['gap_mm']} mm" if g.get("first_gap") else "")
                      + (f"; skipped: {g['rejects']}" if g.get("rejects") else ""))
            if "log" in res:
                print(f"   log: {res['log']}")
            if res["outcome"] == "preflight_failed":
                break
            if i + 1 < args.attempts:
                from drawer_deploy.placement import start_pose_command
                print(f"Reset the drawer (closed) and the arm ({start_pose_command(twin.q_start)}) before the next attempt.")
                if not confirm(args, "Ready for the next attempt?"):
                    break
    except KeyboardInterrupt:
        print("\nSTOPPED by the operator")
    finally:
        backend.close()
        if source is not None:
            source.stop()
    if results:
        ok = sum(r_["outcome"] in ("success", "stage_done", "probe_done") for r_ in results)
        print(f"\n{ok}/{len(results)} attempts completed the stage ({args.stage})")
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
            json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
