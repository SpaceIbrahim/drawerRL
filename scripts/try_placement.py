"""Put the drawer where you like and watch the trained policy try to open it (simulation).

    .venv/bin/python scripts/try_placement.py                       # runs/sac_v9d, final model
    .venv/bin/python scripts/try_placement.py runs/sac_v9d --which best --nominal
    .venv/bin/python scripts/try_placement.py --selftest            # no windows: a few placements, printed results
    .venv/bin/python scripts/try_placement.py --live                # current configs (v10), base controller only

Two windows open:
  * the MuJoCo viewer (3D scene; drag to orbit, right-drag to pan, scroll to zoom);
  * a control panel with sliders for the drawer placement and buttons.

Placement (the parameters training uses, drawer_rl/placement.py):
  sideways  handle offset to the side of the robot's front axis, cm (+ = to the robot's left)
  distance  handle distance from the arm base's vertical axis, m
  turn      drawer rotated away from facing the robot, deg (+ = counter-clockwise seen from above)
  height    drawer height relative to the nominal table setup, cm

Moving a slider moves the drawer and puts the arm at the run's start pose: v10 runs start at Home whatever the
drawer, v9c/v9d runs at a pre-grasp pose in front of the (camera-measured) handle.
"Run policy" plays one attempt in real time; "Base controller only" runs the scripted controller without the
policy's correction, for comparison.  The panel says whether the placement is inside the trained range.

Each attempt uses the same randomised conditions (camera error, drawer friction, handle size, ...) until you press
"New conditions"; --nominal switches the sensor noise and camera errors off.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PHASE = {"approach": "approach", "insert": "move in", "grasp": "close gripper", "pull": "pull"}
NOMINAL = ["task.observation.noise={}", "task.randomization.handle_obs_bias_m=0.0",
           "task.randomization.handle_obs_bias_drawer_m=null",
           "task.randomization.vision_yaw_bias_deg=0.0", "task.randomization.vision_dropout_prob=0.0",
           "task.randomization.vision_delay_steps=[0,0]", "task.randomization.action_delay_steps=[0,0]",
           "task.randomization.pregrasp.jitter_m=0.0", "task.randomization.pregrasp.yaw_noise_deg=0.0",
           "task.randomization.placement.theta_noise_deg=0.0"]


class Session:
    """The simulation side: environment, policy, placement checks.  No GUI."""

    def __init__(self, run_dir: Path | None, which: str = "final", nominal: bool = False, max_steps: int = 450):
        """``run_dir`` None: the current configs/ with no policy (the base controller only)."""
        import warnings
        warnings.filterwarnings("ignore")
        from stable_baselines3 import SAC

        from drawer_deploy.agents import load_run_env_cfg
        from drawer_rl.config import load_env_config
        from drawer_rl.env import DrawerEnv
        ov = ["task.randomization.validate_reachability=false", f"task.episode.max_steps={max_steps}"]
        ov += NOMINAL if nominal else []
        self.env_cfg = load_env_config(overrides=ov) if run_dir is None else load_run_env_cfg(run_dir, ov)
        self.env = DrawerEnv(cfg=self.env_cfg)
        self.model = None
        if run_dir is not None:
            sub = "" if which == "final" else "best/"
            self.model = SAC.load(str(run_dir / ("final_model.zip" if which == "final" else "best/best_model.zip")),
                                  device="cpu", custom_objects={"buffer_size": 1, "learning_rate": 0.0,
                                                                "lr_schedule": lambda _: 0.0})
            with open(run_dir / f"{sub}vecnormalize.pkl", "rb") as f:
                vn = pickle.load(f)
            self.obs_mean, self.obs_var, self.clip, self.eps = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs, vn.epsilon
        self.residual = bool(getattr(self.env, "residual", False))
        self.pcfg = self.env_cfg["task"]["randomization"]["placement"]
        self.seed = 1
        self.placement = None
        self.obs = None
        self.done = True
        self.info = {}
        self.t, self.t_open = 0, None

    # ------------------------------------------------------------------ placement
    def training_ranges(self) -> dict:
        return {"theta_deg": tuple(self.pcfg.get("theta_deg", [-180, 180])), "r": tuple(self.pcfg["r"]),
                "delta_deg": tuple(self.pcfg["delta_deg"]), "dz": tuple(self.pcfg["dz"]),
                "lateral_m": self.pcfg.get("lateral_m")}

    def check(self, p: dict) -> tuple[str, str]:
        """(level, message): level 'ok' (inside the trained range), 'warn' (reachable, outside it), 'bad'."""
        from drawer_rl.placement import cabinet_pose, fits_table, footprint_corners, table_bounds
        e, d, s = self.env, self.env_cfg["drawer"], self.env_cfg["scene"]
        pos, yaw = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], d, s)
        corners = footprint_corners(pos, yaw, d)
        table_note = ""
        if not bool(fits_table(corners, s)):
            if self.pcfg.get("require_table_fit", True):
                return "bad", "Cabinet does not fit on the table here (beyond the allowed overhang)."
            # v10 trains without the table check: say what it means for the real table
            x0, x1, y0, y1 = table_bounds(s)
            over = max(corners[:, 0].max() - x1, x0 - corners[:, 0].min(), corners[:, 1].max() - y1,
                       y0 - corners[:, 1].min())
            ctr = corners.mean(axis=0)
            on = x0 <= ctr[0] <= x1 and y0 <= ctr[1] <= y1
            table_note = (f" Real table: the cabinet hangs {over * 100:.0f} cm over the edge"
                          + ("." if on else " and its centre is past the edge (needs support)."))
        am, sm = e.arm_map, e.sampler
        if am is None:
            return "warn", "No arm map in this run: reachability not checked."
        r, dl, dz, th = p["r"], p["delta_deg"], p["dz"], p["theta_deg"]
        if not am.is_feasible(r, dl, dz):
            return "bad", "Outside what the arm can reach and pull (arm map): expect it to fail." + table_note
        rng_ = self.training_ranges()
        lat = self.pcfg.get("lateral_m")
        in_box = (rng_["r"][0] <= r <= rng_["r"][1] and rng_["delta_deg"][0] <= dl <= rng_["delta_deg"][1]
                  and rng_["dz"][0] <= dz <= rng_["dz"][1]
                  and (lat is None or abs(r * math.sin(math.radians(th))) <= float(lat) + 1e-6))
        i, j, k = am.index(r, dl, dz)
        bearings = sm.bearings(am.rs[i], am.deltas[j], am.dzs[k]) if sm is not None else np.array([])
        bearing_ok = bool(len(bearings) and np.min(np.abs(bearings - th)) <= 1.5)
        if am.is_safe(r, dl, dz) and in_box and bearing_ok:
            return "ok", "Inside the trained range." + table_note
        why = []
        if not in_box:
            why.append("distance / sideways / turn / height outside the trained ranges")
        if not am.is_safe(r, dl, dz):
            why.append("close to the edge of what the arm can reach (or < 10 deg joint margin)")
        if not bearing_ok:
            why.append("this bearing is not used in training for this distance / turn (joint 1 or table)")
        return "warn", "Reachable, but outside the trained range: " + "; ".join(why) + "." + table_note

    def place(self, p: dict) -> None:
        """Move the drawer and reset the arm to its start for placement ``p`` (same conditions as before)."""
        self.placement = {k: float(p[k]) for k in ("theta_deg", "r", "delta_deg", "dz")}
        self.obs, self.info = self.env.reset(seed=self.seed, options={"placement": dict(self.placement)})
        self.done, self.t, self.t_open = False, 0, None

    def random_training_placement(self) -> dict:
        return self.env.sampler.sample(np.random.default_rng())

    def new_conditions(self) -> None:
        self.seed = int(np.random.default_rng().integers(1, 1_000_000))

    # ------------------------------------------------------------------ running
    def policy_action(self) -> np.ndarray:
        o = np.clip((self.obs - self.obs_mean) / np.sqrt(self.obs_var + self.eps), -self.clip, self.clip)
        a, _ = self.model.predict(o.astype(np.float32)[None], deterministic=True)
        return a[0]

    def step(self, base_only: bool = False) -> dict:
        base_only = base_only or self.model is None
        a = np.zeros(self.env.action_space.shape, np.float32) if base_only else self.policy_action()
        self.obs, _, te, tr, self.info = self.env.step(a)
        self.t += 1
        if self.info.get("is_success") and self.t_open is None:
            self.t_open = self.t
        # stop 1.5 s after the drawer counts as opened (the episode itself would keep holding it)
        self.done = bool(te or tr) or (self.t_open is not None and self.t - self.t_open >= int(1.5 / self.env.dt))
        return self.info

    def status(self) -> str:
        e, i = self.env, self.info
        tf = np.abs(e.data.qfrc_actuator[e.arm_dadr]) / e.arm_torque_limit
        j = int(tf.argmax())
        ph = PHASE.get(getattr(e.base, "phase", ""), "") if self.residual else ""
        return (f"t {self.t * e.dt:4.1f} s   {ph}\n"
                f"drawer open {i.get('opening', 0) * 100:4.1f} / {e.tc['episode']['success_opening'] * 100:.0f} cm   "
                f"holding the bar: {'yes' if i.get('grasped') else 'no'}\n"
                f"highest joint torque: joint {j + 1} at {tf[j] * 100:3.0f} %")

    def outcome(self) -> str:
        i = self.info
        if i.get("is_success"):
            return f"OPENED in {self.t_open * self.env.dt:.1f} s"
        if i.get("torque_abort"):
            return "FAILED: torque abort (a joint at its torque limit for 1 s)"
        if i.get("joint_limit_abort"):
            return "FAILED: joint-limit abort"
        return "FAILED: time is up, drawer not opened (and held)"


# ---------------------------------------------------------------------- GUI
def run_gui(sess: Session, start: dict | None = None) -> None:
    import tkinter as tk

    import mujoco
    import mujoco.viewer

    env = sess.env
    viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    rng_ = sess.training_ranges()

    root = tk.Tk()
    root.title("Drawer placement")
    root.geometry("+40+40")
    vars_, state = {}, {"running": False, "base_only": False, "pending": None}

    def slider(row, key, label, lo, hi, res, scale=1.0, fmt="{:.2f}"):
        tk.Label(root, text=label, anchor="w").grid(row=row, column=0, sticky="w", padx=8)
        v = tk.DoubleVar()
        s = tk.Scale(root, variable=v, from_=lo, to=hi, resolution=res, orient="horizontal", length=320,
                     command=lambda _v: schedule_place())
        s.grid(row=row, column=1, padx=8)
        vars_[key] = (v, scale)
        return s

    tr = rng_
    slider(0, "y", "sideways (cm, + = robot's left)", -40, 40, 0.5, scale=0.01)
    slider(1, "r", "distance to handle (m)", 0.38, 0.80, 0.0025)
    slider(2, "delta_deg", "turn (deg)", -40, 40, 1)
    slider(3, "dz", "height (cm)", -6, 6, 0.25, scale=0.01)
    side = (f"sideways +-{tr['lateral_m'] * 100:.0f} cm, " if tr.get("lateral_m") is not None
            else f"bearing {tr['theta_deg'][0]:+.0f}..{tr['theta_deg'][1]:+.0f} deg, ")
    tk.Label(root, text=(f"trained: distance {tr['r'][0]:.2f}-{tr['r'][1]:.2f} m (reachable part), " + side +
                         f"turn {tr['delta_deg'][0]:+.0f}..{tr['delta_deg'][1]:+.0f} deg, height "
                         f"{tr['dz'][0] * 100:+.0f}..{tr['dz'][1] * 100:+.0f} cm"),
             fg="#555").grid(row=4, column=0, columnspan=2, sticky="w", padx=8)
    check_lbl = tk.Label(root, text="", wraplength=470, justify="left", anchor="w")
    check_lbl.grid(row=5, column=0, columnspan=2, sticky="we", padx=8, pady=(6, 2))
    status_lbl = tk.Label(root, text="", justify="left", anchor="w", font=("TkFixedFont", 10))
    status_lbl.grid(row=6, column=0, columnspan=2, sticky="we", padx=8)
    result_lbl = tk.Label(root, text="", anchor="w", font=("TkDefaultFont", 12, "bold"))
    result_lbl.grid(row=7, column=0, columnspan=2, sticky="we", padx=8, pady=(2, 6))
    btns = tk.Frame(root)
    btns.grid(row=8, column=0, columnspan=2, pady=(0, 8))

    def current() -> dict:
        p = {k: v.get() * sc for k, (v, sc) in vars_.items()}
        y = p.pop("y")              # sideways offset of the handle -> its bearing from the base
        p["theta_deg"] = math.degrees(math.asin(max(-1.0, min(1.0, y / p["r"]))))
        return p

    def set_sliders(p: dict) -> None:
        p = dict(p, y=p["r"] * math.sin(math.radians(p["theta_deg"])))
        for k, (v, sc) in vars_.items():
            v.set(round(p[k] / sc, 3))

    def show_check(p):
        level, msg = sess.check(p)
        check_lbl.config(text=msg, fg={"ok": "#1a7f37", "warn": "#9a6700", "bad": "#cf222e"}[level])

    def do_place():
        state["pending"] = None
        p = current()
        show_check(p)
        with viewer.lock():
            sess.place(p)
            look_at_drawer()
        viewer.sync()
        status_lbl.config(text=sess.status())
        result_lbl.config(text="")

    def schedule_place():
        if state["running"]:
            return
        if state["pending"] is not None:
            root.after_cancel(state["pending"])
        state["pending"] = root.after(120, do_place)

    def look_at_drawer():
        h = env.data.site_xpos[env.handle_site]
        b = env.base_pos
        viewer.cam.lookat[:] = 0.5 * (h + b) + np.array([0, 0, 0.08])
        viewer.cam.distance = 1.5
        viewer.cam.azimuth = math.degrees(math.atan2(h[1] - b[1], h[0] - b[0])) - 70
        viewer.cam.elevation = -25

    def tick():
        if not state["running"]:
            return
        t0 = time.perf_counter()
        with viewer.lock():
            sess.step(base_only=state["base_only"])
        viewer.sync()
        status_lbl.config(text=sess.status())
        if sess.done or not viewer.is_running():
            state["running"] = False
            out = sess.outcome()
            result_lbl.config(text=out, fg="#1a7f37" if out.startswith("OPENED") else "#cf222e")
            return
        root.after(max(1, int((env.dt - (time.perf_counter() - t0)) * 1000)), tick)

    def run(base_only=False):
        if state["running"]:
            return
        do_place()                                     # always start from the start pose
        state.update(running=True, base_only=base_only)
        result_lbl.config(text="running" + (" (base controller only)" if base_only else " (policy)"), fg="#333")
        tick()

    def stop():
        state["running"] = False
        result_lbl.config(text="stopped", fg="#333")

    def randomise():
        if not state["running"]:
            set_sliders(sess.random_training_placement())
            do_place()

    def new_cond():
        if not state["running"]:
            sess.new_conditions()
            do_place()

    b1 = tk.Button(btns, text="Run policy", width=14, command=lambda: run(False))
    b1.grid(row=0, column=0, padx=3)
    if sess.model is None:                      # --live: no trained policy for these configs yet
        b1.config(state="disabled")
    b2 = tk.Button(btns, text="Base controller only", width=18, command=lambda: run(True))
    b2.grid(row=0, column=1, padx=3)
    if not sess.residual:
        b2.config(state="disabled")
    tk.Button(btns, text="Stop", width=8, command=stop).grid(row=0, column=2, padx=3)
    tk.Button(btns, text="Random trained placement", width=22, command=randomise).grid(row=1, column=0, columnspan=2,
                                                                                       pady=4)
    tk.Button(btns, text="New conditions", width=14, command=new_cond).grid(row=1, column=2, pady=4)

    def watch_viewer():
        if not viewer.is_running():
            root.destroy()
            return
        root.after(300, watch_viewer)

    set_sliders(start or {"theta_deg": 0.0, "r": 0.62, "delta_deg": 0.0, "dz": 0.0})
    do_place()
    root.protocol("WM_DELETE_WINDOW", lambda: (viewer.close(), root.destroy()))
    watch_viewer()
    root.mainloop()


def selftest(sess: Session) -> None:
    tests = [{"theta_deg": 0, "r": 0.62, "delta_deg": 0, "dz": 0.0},
             {"theta_deg": 15, "r": 0.62, "delta_deg": 10, "dz": 0.02},
             {"theta_deg": -15, "r": 0.66, "delta_deg": -5, "dz": -0.02},
             {"theta_deg": 0, "r": 0.78, "delta_deg": 0, "dz": 0.0},
             {"theta_deg": 0, "r": 0.48, "delta_deg": 0, "dz": 0.0}]
    print("policy:", "none (base controller only)" if sess.model is None else "trained")
    for p in tests:
        level, msg = sess.check(p)
        sess.place(p)
        while not sess.done:
            sess.step()
        print(f"{p}  [{level}] {msg}\n    -> {sess.outcome()} after {sess.t * sess.env.dt:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", default="runs/sac_v9d")
    ap.add_argument("--which", choices=["final", "best"], default="final")
    ap.add_argument("--nominal", action="store_true", help="no sensor noise / camera errors")
    ap.add_argument("--max-steps", type=int, default=450, help="attempt length in 50 ms steps (450 = 22.5 s)")
    ap.add_argument("--selftest", action="store_true", help="no windows: run a few placements and print results")
    ap.add_argument("--live", action="store_true",
                    help="the current configs/ (v10 until it is trained) with the base controller only")
    ap.add_argument("--place", nargs=4, type=float, metavar=("SIDEWAYS_CM", "FORWARD_CM", "YAW_DEG", "HEIGHT_CM"),
                    help="start placement as measured in the lab: handle-bar centre sideways (+ = robot's left) and "
                         "forward of the base axis (cm), cabinet yaw in the base frame (0 = front square to the "
                         "robot), handle-centre height above the table top (cm)")
    a = ap.parse_args()
    run = None if a.live else Path(a.run_dir)
    if run is not None and not run.is_absolute():
        run = ROOT / run
    sess = Session(run, a.which, a.nominal, a.max_steps)
    start = None
    if a.place:
        y, x, yaw, h = a.place[0] / 100, a.place[1] / 100, a.place[2], a.place[3] / 100
        from drawer_rl.placement import handle_center_local
        th = math.degrees(math.atan2(y, x))
        hz = float(handle_center_local(sess.env_cfg["drawer"])[2])
        start = {"theta_deg": th, "r": math.hypot(x, y), "delta_deg": yaw - th, "dz": h - hz}
        print("start placement:", {k: round(v, 4) for k, v in start.items()}, "->", sess.check(start)[1])
    selftest(sess) if a.selftest else run_gui(sess, start)


if __name__ == "__main__":
    main()
