"""v9c: record scripted demonstrations for training (drawer_rl/demos.py).

    python scripts/make_demos.py                         # 400 episodes -> generated/demos/v9c_scripted.npz
    python scripts/make_demos.py --episodes 600 --workers 5 --out generated/demos/other.npz

Uses the training environment of configs/train.yaml (its env_configs + env_overrides): the same pre-grasp starts,
randomisation, observation noise and reward the policy trains with, placements drawn balanced over the (r, yaw) bins.
Only successful episodes are kept.  The scripted controller acts in the policy's action space and is run WITHOUT its
extra controller relax (compliant=False), so every recorded action is one the policy could take.
Re-make the demonstrations after changing the observation, the action space, the start or the reward.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_ENV = None


def _init(env_cfg):
    global _ENV
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from drawer_rl.env import DrawerEnv
    _ENV = DrawerEnv(cfg=env_cfg)


def _one(seed):
    from drawer_rl.demos import record_episode
    rows, info = record_episode(_ENV, seed=seed, compliant=False)
    return seed, bool(info.get("is_success")), rows, {k: info.get(k) for k in ("placement_r", "placement_delta_deg",
                                                                               "placement_dz", "pregrasp_start")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-config", default="configs/train.yaml")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=900_000)
    ap.add_argument("--out", default="generated/demos/v9c_scripted.npz")
    ap.add_argument("--set", nargs="*", default=[], help="env overrides key.path=value")
    args = ap.parse_args()

    from drawer_rl.config import apply_overrides, load_env_config, load_yaml
    from drawer_rl.demos import save_demos
    tcfg = load_yaml(args.train_config)
    env_cfg = load_env_config(tcfg["env_configs"], list(tcfg.get("env_overrides") or []) + list(args.set))
    env_cfg = apply_overrides(env_cfg, ["task.randomization.validate_reachability=false"])
    t0 = time.time()
    kept, n_ok, places = [], 0, []
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(env_cfg,)) as pool:
        for i, (seed, ok, rows, pl) in enumerate(pool.imap(_one, range(args.seed, args.seed + args.episodes))):
            if ok:
                kept.append(rows)
                places.append(pl)
            n_ok += ok
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{args.episodes} episodes, {n_ok} successful ({time.time() - t0:.0f} s)", flush=True)
    if not kept:
        sys.exit("no successful scripted episode -- check the environment")
    out = ROOT / args.out
    stats = save_demos(out, kept, {"train_config": args.train_config, "episodes_run": args.episodes,
                                   "success": n_ok, "seed": args.seed, "overrides": args.set})
    r = np.array([p["placement_r"] for p in places])
    print(f"\nscripted success {n_ok}/{args.episodes} ({n_ok / args.episodes:.0%}); kept {stats['episodes']} episodes, "
          f"{stats['transitions']} transitions -> {out.relative_to(ROOT)}")
    print("kept episodes by r: " + "  ".join(f"{a:.2f}-{b:.2f}: {int(((r >= a) & (r < b)).sum())}"
                                            for a, b in zip([0.40, 0.50, 0.55, 0.60, 0.65], [0.50, 0.55, 0.60, 0.65, 0.75])))


if __name__ == "__main__":
    main()
