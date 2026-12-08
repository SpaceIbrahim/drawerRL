"""Scene setup wizard: checks the camera, tags and calibration, records the
closed-drawer reference, verifies the opening estimate and compares the real
drawer pose with the training setup.

    python scripts/vision/setup_scene.py
    python scripts/vision/setup_scene.py --auto                       # no questions (CI / headless)
    python scripts/vision/setup_scene.py --source mujoco --sim-truth --auto   # dry run in simulation
"""
import sys

from _common import ROOT, base_parser, load_cfg

from drawer_rl.config import load_yaml

from drawer_vision.scene.wizard import SceneSetupWizard


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--auto", action="store_true", help="non-interactive")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--sim-truth", action="store_true", help="mujoco only: use the true camera pose")
    ap.add_argument("--agent", default=None,
                    help="policy run dir whose training range and arm map step [6] checks the placement against "
                         "(default: configs/deploy.yaml 'agent'; 'configs' = the current configs/)")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    agent = args.agent or (load_yaml(ROOT / "configs/deploy.yaml").get("agent") or "configs")
    check_env = None
    if agent != "configs":
        if not (ROOT / agent / "configs").is_dir():
            sys.exit(f"--agent {agent}: no configs/ folder in that run")
        from drawer_deploy.agents import load_run_env_cfg
        check_env = load_run_env_cfg(ROOT / agent)
    ok = SceneSetupWizard(vcfg, interactive=not args.auto, gui=not args.no_gui, n_frames=args.frames,
                          sim_truth=args.sim_truth, check_env=check_env, check_env_name=agent).run()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
