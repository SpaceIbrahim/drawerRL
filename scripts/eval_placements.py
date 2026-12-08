"""v9: evaluate a policy over many drawer placements and break the result down by placement.

    python scripts/eval_placements.py runs/sac_v9b --which best --episodes 160
    python scripts/eval_placements.py runs/sac_v9b --model runs/sac_v9b/checkpoints/model_3000000_steps.zip \
        --vecnorm runs/sac_v9b/checkpoints/model_vecnormalize_3000000_steps.pkl
    python scripts/eval_placements.py runs/sac_v9 --which best --env-run runs/sac_v9b   # same placements as v9b
    python scripts/eval_placements.py runs/sac_v10 --base --episodes 500 --seed 80000      # the base controller alone
    python scripts/eval_placements.py runs/sac_v10 --episodes 500 --seed 80000 \
        --compare generated/eval/sac_v10_base.jsonl                                       # paired: policy vs base

Deterministic actions, normal starts, the full placement range of the environment configs (``--env-run``, default the
run itself).  Episode i uses seed ``--seed + i``, so two policies evaluated with the same env configs and seed see
the same drawers.  Writes one JSON line per episode to generated/eval/<name>.jsonl and prints success by r, drawer
yaw, height, bearing and handle length, plus how the failures failed.

``--base`` (residual runs, v9d+) runs the scripted base controller alone: a zero residual, which is the untrained
policy.  ``--compare FILE`` counts, on the seeds both evaluations share, the drawers this one opened and the other
did not (+) and the reverse (-), with a two-sided sign test (audit H7: on held-out drawers sac_v9d's residual was no
better than its base).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load(args):
    import warnings
    warnings.filterwarnings("ignore")
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from drawer_rl.config import load_env_config
    from drawer_rl.env import DrawerEnv
    er = Path(args.env_run or args.run_dir)
    cfg = load_env_config({k: er / f"configs/{k}.yaml" for k in ("robot", "drawer", "scene", "task")},
                          ["task.randomization.validate_reachability=false"] + list(args.set))
    env = DrawerEnv(cfg=cfg)
    if args.base:
        if not env.residual:
            raise SystemExit("--base needs a residual run (task.residual.enabled)")
        return env, None, None
    vn = VecNormalize.load(args.vecnorm, DummyVecEnv([lambda: DrawerEnv(cfg=cfg)]))
    vn.training = False
    model = SAC.load(args.model, device="cpu",
                     custom_objects={"buffer_size": 1, "learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
    return env, vn, model


_W = None


def _init(args):
    global _W
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    _W = _load(args)


def _episode(seed: int) -> dict:
    env, vn, model = _W
    obs, info = env.reset(seed=seed)
    target = env.tc["episode"]["success_opening"]
    max_open, grasp_steps, first_grasp, min_dist, steps = 0.0, 0, None, np.inf, 0
    max_side, max_impact, done = 0.0, 0.0, False
    while not done:
        if model is None:                # --base: zero residual = the base controller's own action
            a = np.zeros(env.action_space.shape, np.float32)
        else:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        steps += 1
        done = term or trunc
        max_open = max(max_open, info["opening"])
        min_dist = min(min_dist, info["dist"])
        max_side = max(max_side, info.get("handle_force_perp", 0.0))
        max_impact = max(max_impact, info.get("impact_force", 0.0))      # v10: robot vs cabinet / drawer front / table
        if info["grasped"]:
            grasp_steps += 1
            first_grasp = steps if first_grasp is None else first_grasp
    ok = bool(info["is_success"])
    if ok:
        mode = "success"
    elif info["joint_limit_abort"] or info["torque_abort"]:
        mode = "abort_joint" if info["joint_limit_abort"] else "abort_torque"
    elif grasp_steps == 0:
        mode = "never_grasped" if min_dist > 0.02 else "at_handle_no_grasp"
    elif max_open < 0.02:
        mode = "grasped_no_pull"
    elif max_open < target:
        mode = "pulled_partly"
    else:
        mode = "opened_lost_grasp"
    return {"seed": seed, "success": ok, "mode": mode, "max_opening": round(max_open, 4), "steps": steps,
            "grasp_steps": grasp_steps, "first_grasp": first_grasp, "min_dist": round(float(min_dist), 4),
            "max_side_force": round(float(max_side), 1), "max_impact_force": round(float(max_impact), 1),
            **{k: info.get(k) for k in ("placement_theta_deg", "placement_r", "placement_delta_deg", "placement_dz",
                                        "handle_length")}}


def _table(rows, key, edges, fmt):
    v = np.array([r[key] for r in rows], float)
    s = np.array([r["success"] for r in rows], float)
    out = []
    for a, b in zip(edges, edges[1:]):
        m = (v >= a) & (v < b)
        if m.sum():
            out.append(f"{fmt(a)}..{fmt(b)}: {s[m].mean():4.0%} ({int(m.sum())})")
    return "   ".join(out)


def report(rows, name):
    s = np.mean([r["success"] for r in rows])
    print(f"\n=== {name}: {s:.1%} success over {len(rows)} episodes ===")
    modes = {}
    for r in rows:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    print("outcomes:", ", ".join(f"{k} {v}" for k, v in sorted(modes.items(), key=lambda kv: -kv[1])))
    imp = [r["max_impact_force"] for r in rows if r.get("max_impact_force") is not None]
    if imp:
        print(f"contact peak per attempt (N, robot vs cabinet/drawer/table): median {np.median(imp):.0f}, "
              f"90th pct {np.percentile(imp, 90):.0f}, max {np.max(imp):.0f}")
    print("by r (m):        ", _table(rows, "placement_r", [0.40, 0.50, 0.55, 0.60, 0.65, 0.75], lambda x: f"{x:.2f}"))
    print("by yaw (deg):    ", _table(rows, "placement_delta_deg", [-31, -10, 0, 10, 20, 31], lambda x: f"{x:+.0f}"))
    print("by dz (cm):      ", _table([dict(r, placement_dz=r["placement_dz"] * 100) for r in rows], "placement_dz",
                                      [-4.01, -2.01, 0, 2.01, 4.01], lambda x: f"{x:+.0f}"))   # (v10: +-2 cm, edges included)
    print("by bearing (deg):", _table(rows, "placement_theta_deg", [-181, -60, -20, 20, 60, 181], lambda x: f"{x:+.0f}"))
    print("by handle (cm):  ", _table([dict(r, handle_length=r["handle_length"] * 100) for r in rows], "handle_length",
                                      [9.9, 12, 14, 17.1], lambda x: f"{x:.0f}"))


def compare(rows, path) -> None:
    """Paired comparison on the seeds both evaluations ran: + this one opened the drawer and the other did not."""
    other = {r["seed"]: r["success"] for r in map(json.loads, Path(path).read_text().splitlines()) if r}
    both = [(r["success"], other[r["seed"]]) for r in rows if r["seed"] in other]
    if not both:
        print(f"\nvs {Path(path).stem}: no shared seeds")
        return
    win = sum(a and not b for a, b in both)
    loss = sum(b and not a for a, b in both)
    n = win + loss              # exact two-sided sign test on the drawers where the two differ
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(win, loss) + 1)) / 2 ** n) if n else 1.0
    print(f"\nvs {Path(path).stem} on {len(both)} shared drawers: {np.mean([a for a, _ in both]):.1%} vs "
          f"{np.mean([b for _, b in both]):.1%}  (+{win} / -{loss}, sign test p = {p:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--vecnorm", default=None)
    ap.add_argument("--env-run", default=None, help="take the environment configs from this run (default: run_dir)")
    ap.add_argument("--episodes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--base", action="store_true", help="the base controller alone (zero residual), no model")
    ap.add_argument("--compare", default=None, help="paired comparison with another eval .jsonl (same seeds)")
    args = ap.parse_args()
    run = Path(args.run_dir)
    sub = "best/" if args.which == "best" else ""
    args.model = args.model or str(run / (f"{sub}best_model.zip" if args.which == "best" else "final_model.zip"))
    args.vecnorm = args.vecnorm or str(run / f"{sub}vecnormalize.pkl")
    name = args.name or (f"{run.name}_base" if args.base else f"{run.name}_{Path(args.model).stem}")
    seeds = [args.seed + i for i in range(args.episodes)]
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_episode, seeds)):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(seeds)}  success so far {np.mean([x['success'] for x in rows]):.0%}", flush=True)
    out = ROOT / "generated" / "eval" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report(rows, name)
    if args.compare:
        compare(rows, args.compare)
    print("episodes written to", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
