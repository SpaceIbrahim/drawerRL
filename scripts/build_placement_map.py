"""Build the v9 arm map: where the arm can open the drawer, by (r, delta, dz), and the table placement guide.

    python scripts/build_placement_map.py                    # full grid, all CPU cores but two (~5-10 min)
    python scripts/build_placement_map.py --workers 4
    python scripts/build_placement_map.py --guide-only       # redraw the pictures from configs/arm_map.yaml

r      distance from the robot base axis to the closed handle centre (m)
delta  drawer yaw relative to facing the robot (deg, + = counter-clockwise from above)
dz     cabinet height relative to standing on the table (m)

The arm is symmetric about joint 1, so every cell is checked at bearing 0 (drawer straight ahead): IK along the
approach from the start pose and the whole 18 cm pull, joint margins >= 5 deg, no singularity, no collision, start
pose clear of the cabinet, and a scripted grasp-and-pull in full physics (drawer_rl/reachability.py).  The bearings
a drawer can have on the real table are decided later, per sample (drawer_rl/placement.py).

Outputs: configs/arm_map.yaml, docs/media/v9_arm_map.png (the map), docs/media/v9_table_guide.png (where on the
table the drawer may stand).  Rebuild after changing the robot start pose, the controller, the drawer/cabinet
geometry or the mount height -- training refuses to start with a stale map.
"""
import argparse
import itertools
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from drawer_rl.config import PROJECT_ROOT  # noqa: E402

# Nominal physics, no noise: the map is about geometry, kinematics and what the real-arm actuation can do.
# v11: without the push guard -- the map is about where the arm can physically open the drawer; its scripted
# grasp-and-pull takes the bar deep into the gripper, which the guard forbids (563 of 2646 cells failed with it,
# 17 without).  The base controller + policy grasp under the guard in training (docs/v11.md).
DET = ["task.control.push_guard.enabled=false", "task.randomization.placement.arm_map=null", "task.randomization.validate_reachability=false",
       "task.observation.noise={}", "task.randomization.action_delay_steps=[0,0]", "robot.start_qpos_noise=0",
       "task.randomization.vision_delay_steps=[0,0]", "task.randomization.vision_dropout_prob=0",
       "task.randomization.handle_obs_bias_m=0", "task.randomization.handle_obs_bias_drawer_m=null",
       "task.randomization.vision_yaw_bias_deg=0",
       "task.randomization.placement.theta_noise_deg=0", "task.randomization.gripper_obs_offset=null",
       "task.randomization.handle_geometry={}", "task.randomization.slide_friction_scale=[1,1]",
       "task.randomization.slide_damping_scale=[1,1]", "task.randomization.side_load_friction=null",
       "task.randomization.drawer_mass_scale=null", "task.randomization.actuator_kp_scale=[1,1]",
       "task.randomization.gripper_force_scale=[1,1]", "task.randomization.handle_friction_scale=[1,1]",
       "task.randomization.initial_opening=[0,0]", "task.randomization.partial_open_prob=0",
       "task.randomization.start_near_handle_prob=0"]

_ENV = _CH = None


def _init_worker(overrides):
    global _ENV, _CH
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from drawer_rl.env import DrawerEnv
    from drawer_rl.reachability import ReachabilityChecker
    _ENV = DrawerEnv(overrides=overrides)
    _CH = ReachabilityChecker(_ENV)


def _check(cell):
    r, delta, dz = cell
    c = _CH.check_placement({"theta_deg": 0.0, "r": r, "delta_deg": delta, "dz": dz}, dynamic=True, seed=0)
    return (bool(c.feasible), float(c.min_joint_margin_deg), float(c.q1_range[0]), float(c.q1_range[1]),
            "; ".join(c.reasons)[:120])


def build(args, overrides):
    from drawer_rl.env import DrawerEnv
    from drawer_rl.placement import ArmMap
    rs = np.round(np.arange(args.r[0], args.r[1] + 1e-9, args.r[2]), 4)
    deltas = np.round(np.arange(args.delta[0], args.delta[1] + 1e-9, args.delta[2]), 3)
    dzs = np.round(np.arange(args.dz[0], args.dz[1] + 1e-9, args.dz[2]), 4)
    cells = list(itertools.product(rs, deltas, dzs))
    print(f"arm map: {len(rs)} r x {len(deltas)} delta x {len(dzs)} dz = {len(cells)} cells, {args.workers} workers",
          flush=True)
    t0 = time.time()
    out = []
    with mp.get_context("fork").Pool(args.workers, initializer=_init_worker, initargs=(overrides,)) as pool:
        for i, res in enumerate(pool.imap(_check, cells, chunksize=4)):
            out.append(res)
            if (i + 1) % 200 == 0 or i + 1 == len(cells):
                n_ok = sum(o[0] for o in out)
                print(f"  {i + 1}/{len(cells)} cells, {n_ok} feasible  ({time.time() - t0:.0f} s)", flush=True)
    shape = (len(rs), len(deltas), len(dzs))
    feas = np.array([o[0] for o in out]).reshape(shape)
    marg = np.array([o[1] for o in out]).reshape(shape)
    q1a = np.array([o[2] for o in out]).reshape(shape)
    q1b = np.array([o[3] for o in out]).reshape(shape)
    reasons = {}
    for (r, d, z), o in zip(cells, out):
        if not o[0]:
            key = o[4].split(" (")[0].split(" at ")[0][:60] or "?"
            reasons[key] = reasons.get(key, 0) + 1
    env = DrawerEnv(overrides=overrides)
    am = ArmMap(rs, deltas, dzs, feas, np.nan_to_num(q1a), np.nan_to_num(q1b), marg, erode=args.erode)
    am.save(args.out, env.cfg, extra={"build_seconds": round(time.time() - t0, 1),
                                      "failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))})
    print(f"saved {args.out}: {int(feas.sum())}/{feas.size} feasible, {int(am.safe.sum())} safe after the "
          f"{args.erode}-cell margin  ({(time.time() - t0) / 60:.1f} min)")
    print("most common reasons a cell is infeasible:")
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {v:5d}  {k}")
    return am, env


def plot_arm_map(am, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    n = len(am.dzs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.2 * rows), squeeze=False, sharex=True, sharey=True)
    dr, dd, _ = am.steps
    cmap = ListedColormap(["#f3c9c9", "#cfe8cf", "#4f9d55"])
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        img = am.feasible[:, :, k].astype(int) + am.safe[:, :, k].astype(int)
        ax.imshow(img.T, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=2,
                  extent=[am.rs[0] - dr / 2, am.rs[-1] + dr / 2, am.deltas[0] - dd / 2, am.deltas[-1] + dd / 2])
        ax.set_title(f"cabinet {am.dzs[k] * 100:+.0f} cm (handle {33.25 + am.dzs[k] * 100:.1f} cm above base)", fontsize=8)
        ax.axhline(0, color="k", lw=0.4)
    for ax in axes[-1]:
        ax.set_xlabel("handle distance r (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("drawer yaw (deg)")
    fig.suptitle("Where can the arm open the drawer?  red: no | light green: yes | dark green: yes with margin "
                 "(trained)", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


def plot_table_guide(am, env_cfg, pcfg, path, dz=0.0):
    """Top view of the measured table: where the drawer may stand (handle positions coloured by how many drawer yaws
    the arm can open there), with example cabinets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle

    from drawer_rl.placement import PlacementSampler, cabinet_pose, footprint_corners, table_bounds
    import math
    sc, dc = env_cfg["scene"], env_cfg["drawer"]
    q1_lim = (-math.radians(153.6), math.radians(153.6))
    samp = PlacementSampler(am, pcfg, dc, sc, q1_lim)
    x0, x1, y0, y1 = table_bounds(sc)
    fig, ax = plt.subplots(figsize=(7.5, 8.3))
    ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fc="#efe3cf", ec="k", lw=1.2, zorder=0))
    oh = float(sc["table"].get("max_cabinet_overhang", 0.0))
    if oh > 0:
        ax.add_patch(Rectangle((y0 - oh, x0 - oh), y1 - y0 + 2 * oh, x1 - x0 + 2 * oh, fc="none", ec="#777", lw=0.8,
                               ls="--", zorder=1, label=f"cabinet may overhang the table by {oh * 100:.0f} cm"))
        ax.legend(loc="lower left", fontsize=8)
    ax.add_patch(Circle((0, 0), sc["table"].get("robot_mount_radius", 0.0525), fc="#c33", ec="k", zorder=5))
    # handle positions on a grid
    deltas = am.deltas[(am.deltas >= pcfg["delta_deg"][0] - 1e-9) & (am.deltas <= pcfg["delta_deg"][1] + 1e-9)]
    k = int(np.abs(am.dzs - dz).argmin())
    pts, vals = [], []
    for x in np.arange(-0.3, 0.9, 0.02):
        for y in np.arange(-0.6, 0.78, 0.02):
            r, th = math.hypot(x, y), math.degrees(math.atan2(y, x))
            if not (am.rs[0] <= r <= am.rs[-1]):
                continue
            n_ok = 0
            for d in deltas:
                if am.is_safe(r, d, am.dzs[k]):
                    ths = samp.bearings(r, d, am.dzs[k])
                    if len(ths) and np.min(np.abs(ths - th)) <= 1.0:
                        n_ok += 1
            if n_ok:
                pts.append((y, x))
                vals.append(n_ok * float(deltas[1] - deltas[0]) if len(deltas) > 1 else n_ok)
    if pts:
        pts = np.array(pts)
        s = ax.scatter(pts[:, 0], pts[:, 1], c=vals, s=30, marker="s", cmap="Greens", vmin=0, zorder=2, lw=0)
        cb = fig.colorbar(s, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label("range of drawer yaws the arm can open there (deg)")
    # example cabinets
    rng = np.random.default_rng(3)
    for i in range(7):
        try:
            p = samp.sample(rng)
        except RuntimeError:
            break
        pos, yaw = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], dc, sc)
        cor = footprint_corners(pos, yaw, dc)[[0, 2, 3, 1]]
        ax.add_patch(Polygon(cor[:, ::-1], closed=True, fc="none", ec="#35618f", lw=1.0, zorder=3))
        th = math.radians(p["theta_deg"])
        ax.plot([p["r"] * math.sin(th)], [p["r"] * math.cos(th)], "o", ms=3, color="#35618f", zorder=4)
    ax.set_xlim(y1 + 0.17, y0 - 0.17)            # robot's left (+y) on the left, as in the sketch seen from above
    ax.set_ylim(x0 - 0.17, x1 + 0.17)
    ax.set_aspect("equal")
    ax.set_xlabel("y: robot's left (+) / right (-)  [m]")
    ax.set_ylabel("x: robot's front  [m]")
    ax.set_title("Where the drawer may stand on the lab table (handle centre, drawer facing the robot)\n"
                 f"cabinet on the table (dz {am.dzs[k] * 100:+.0f} cm); blue: example training placements", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r", type=float, nargs=3, default=[0.36, 0.76, 0.02], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--delta", type=float, nargs=3, default=[-40.0, 45.0, 5.0], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--dz", type=float, nargs=3, default=[-0.06, 0.06, 0.02], metavar=("MIN", "MAX", "STEP"))
    ap.add_argument("--erode", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--out", default="configs/arm_map.yaml")
    ap.add_argument("--plot", default=str(PROJECT_ROOT / "docs/media/v9_arm_map.png"))
    ap.add_argument("--guide", default=str(PROJECT_ROOT / "docs/media/v9_table_guide.png"))
    ap.add_argument("--guide-only", action="store_true", help="only redraw the pictures from --out")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    overrides = DET + args.set
    from drawer_rl.config import load_env_config
    from drawer_rl.placement import ArmMap
    if args.guide_only:
        am = ArmMap.load(args.out)
        cfg = load_env_config(overrides=overrides)
    else:
        am, env = build(args, overrides)
        cfg = env.cfg
    pcfg = load_env_config()["task"]["randomization"]["placement"]
    plot_arm_map(am, args.plot)
    plot_table_guide(am, cfg, pcfg, args.guide)
    from drawer_rl.placement import PlacementSampler
    import math
    cov = PlacementSampler(am, pcfg, cfg["drawer"], cfg["scene"], (-math.radians(153.6), math.radians(153.6))).coverage()
    print(f"training box r {pcfg['r']} x delta {pcfg['delta_deg']} x dz {pcfg['dz']}: {cov['box_cells']} cells, "
          f"{cov['safe_cells']} safe, {cov['usable_cells']} also fit on the table at some bearing")


if __name__ == "__main__":
    main()
