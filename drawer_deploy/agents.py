"""Things that decide the next action: the trained policy, a scripted fallback, a probe.

All agents see the same *state dict* (robot base frame; built by the deploy loop from
measured joints + the vision pipeline) and return a normalised action in [-1, 1] with the
layout the controller expects:  [dx, dy, dz, (yaw rate), gripper]  (gripper: +1 open, -1 close).
"""
from __future__ import annotations

import abc
import pickle
from pathlib import Path

import numpy as np

from drawer_rl.config import load_env_config, load_yaml
from drawer_rl.base_controller import ScriptedBase
from drawer_rl.env import build_observation

STATE_KEYS = ("joint_pos", "joint_vel", "gripper_pos", "tcp_pos", "tcp_rot", "handle_pos", "drawer_axis",
              "drawer_opening", "target_lead", "target_yaw")


def load_run_env_cfg(run_dir, overrides=None) -> dict:
    """The frozen environment configs a run was trained with."""
    run = Path(run_dir)
    return load_env_config({k: run / f"configs/{k}.yaml" for k in ("robot", "drawer", "scene", "task")}, overrides)


class Agent(abc.ABC):
    name = "agent"

    def reset(self) -> None: ...

    @abc.abstractmethod
    def act(self, state: dict) -> np.ndarray: ...

    def status(self) -> str:
        return ""


# --------------------------------------------------------------------------- policy
class PolicyAgent(Agent):
    """A policy trained by scripts/train.py (model + observation normalisation + frozen configs)."""
    name = "policy"

    def __init__(self, run_dir, which: str = "best", device: str = "cpu", overrides=None):
        from stable_baselines3 import PPO, SAC, TD3
        run = Path(run_dir)
        self.run_dir = run
        self.env_cfg = load_run_env_cfg(run, overrides)
        algo = {"SAC": SAC, "PPO": PPO, "TD3": TD3}[load_yaml(run / "configs/train.yaml")["algorithm"]]
        sub = "" if which == "final" else "best/"
        model_path = run / ("final_model.zip" if which == "final" else "best/best_model.zip")
        # (v9 runs store a wall-clock learning-rate schedule; it is not needed to act, so don't unpickle it)
        self.model = algo.load(str(model_path), device=device,
                               custom_objects={"buffer_size": 1, "learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
        self.include = list(self.env_cfg["task"]["observation"]["include"])
        self.n_act = self.model.action_space.shape[0]
        self.obs_rms, self.clip, self.eps = None, 10.0, 1e-8
        vn = run / f"{sub}vecnormalize.pkl"
        if vn.exists():
            with open(vn, "rb") as f:
                v = pickle.load(f)
            self.obs_rms, self.clip, self.eps = v.obs_rms, v.clip_obs, v.epsilon
        elif self.env_cfg and load_yaml(run / "configs/train.yaml").get("normalize_obs"):
            raise FileNotFoundError(f"{vn} missing: the policy was trained with observation normalisation")
        self.last_action = np.zeros(self.n_act, np.float32)
        # v9d residual policies: the action sent is base controller + scale x policy output, the base reading the
        # same state dict (drawer_rl/base_controller.py), exactly as in training (DrawerEnv.compose_action)
        rcfg = self.env_cfg["task"].get("residual") or {}
        self.base = ScriptedBase(self.env_cfg["task"], rcfg.get("base")) if rcfg.get("enabled") else None
        if self.base is None:
            self.include = [k for k in self.include if k not in ("base_action", "base_phase")]
        self.residual_scale = float(rcfg.get("scale", 0.5))

    def set_speed_scale(self, scale: float) -> None:
        if self.base is not None:
            self.base.set_speed_scale(scale)

    def reset(self) -> None:
        self.last_action = np.zeros(self.n_act, np.float32)
        if self.base is not None:
            self.base.reset()

    def status(self) -> str:
        return f"base:{self.base.phase}" if self.base is not None else ""

    def observation(self, state: dict) -> np.ndarray:
        obs = build_observation(state, self.include, self.last_action)
        expected = self.model.observation_space.shape[0]
        if obs.shape[0] != expected:
            raise ValueError(f"observation has {obs.shape[0]} values, the policy expects {expected}")
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        if self.obs_rms is not None:
            obs = np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps), -self.clip, self.clip)
        return obs.astype(np.float32)

    def act(self, state: dict) -> np.ndarray:
        if self.base is None:
            a, _ = self.model.predict(self.observation(state), deterministic=True)
            self.last_action = np.clip(np.asarray(a, np.float32), -1.0, 1.0)
            return self.last_action.copy()
        s = dict(state)
        base = self.base.act(s)                        # once per control step, like the training env
        s["base_action"], s["base_phase"] = base, self.base.phase_onehot()
        a, _ = self.model.predict(self.observation(s), deterministic=True)
        self.last_action = np.clip(np.asarray(a, np.float32), -1.0, 1.0)
        return np.clip(base + self.residual_scale * self.last_action, -1.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------- scripted
class ScriptedAgent(Agent):
    """Hand-written, vision-guided fallback: approach -> insert -> grasp -> pull -> hold.

    It is the contingency if the learned policy does not transfer, and the baseline to compare
    it against.  It is deliberately *compliant*: once the fingers are on the handle it only
    commands motion along the drawer axis and keeps pulling its own target back onto the hand
    in every other direction, so it does not load the handle sideways.
    """
    name = "scripted"

    def __init__(self, env_cfg: dict, cfg: dict | None = None):
        c = {"standoff": 0.06, "approach_tol": 0.008, "yaw_tol_deg": 2.5, "insert_speed": 0.5, "insert_tol": 0.004,
             "insert_timeout_s": 3.0, "grasp_depth": 0.0, "grasp_wait_s": 1.2, "pull_speed": 0.7,
             "extra_opening": 0.02, "lost_grasp_below": 0.015, "max_retries": 2}
        cc = env_cfg["task"]["control"]
        # v8 velocity actuation: every action is a SPEED command (feedforward), so the agent steers with a
        # proportional gain instead of "reach the goal in one step", waits for the slower real gripper and
        # relaxes with zero net speed (see _relax_action).
        self.velocity = cc.get("actuation", "position") == "velocity"
        if self.velocity:       # v8 defaults; explicit cfg values still win
            gms = cc.get("gripper_max_speed")
            c.update({"speed_gain": 3.0, "pull_speed": 0.4, "grasp_wait_s": (1.0 / gms + 0.3) if gms else 2.5,
                      "insert_timeout_s": 4.0})
        c.update(cfg or {})
        self.c = c
        self._speed_scale = 1.0
        self.kp = float(cc.get("velocity_kp", 2.0))
        self.step, self.rot_step = cc["ee_max_step"], cc.get("ee_max_rot_step", 0.05)
        self.has_yaw = cc["ee_rotation_actions"] == "yaw"
        self.n_act = 3 + (1 if self.has_yaw else 0) + 1
        self.dt = 1.0 / cc["frequency_hz"]
        self.target_opening = env_cfg["task"]["episode"]["success_opening"]
        self.reset()

    def set_speed_scale(self, scale: float) -> None:
        self._speed_scale = max(0.05, float(scale))

    def reset(self) -> None:
        self.phase, self.t_phase, self.retries = "approach", 0, 0
        self._blocked, self._last_dist = 0, np.inf

    def status(self) -> str:
        return self.phase

    def _go(self, phase):
        self.phase, self.t_phase = phase, 0
        self._blocked, self._last_dist = 0, np.inf

    def act(self, s: dict) -> np.ndarray:
        c = self.c
        tcp, handle = np.asarray(s["tcp_pos"], float), np.asarray(s["handle_pos"], float)
        axis = np.asarray(s["drawer_axis"], float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        lead = np.asarray(s["target_lead"], float)
        a = np.zeros(self.n_act, np.float32)
        grip = 1.0
        self.t_phase += 1
        task_yaw = float(s.get("task_yaw", 0.0) or 0.0)         # v9: actions and the gripper yaw are task-frame
        want_yaw = float(np.arctan2(-axis[1], -axis[0])) - task_yaw   # gripper points into the drawer
        want_yaw = (want_yaw + np.pi) % (2 * np.pi) - np.pi
        yaw_err = want_yaw - float(s["target_yaw"])
        if self.velocity:
            # zero net speed: the controller's feedback (kp x lead) is cancelled and the lead decays
            relax = -self.kp * self.dt * lead / self.step
            k = c["speed_gain"] * self.dt
        else:
            relax = -lead / self.step                           # action that pulls the target back onto the hand
            k = 1.0

        def toward(goal, speed=1.0):
            v = (k * (goal - tcp) / self.step + relax) if self.velocity else (k * (goal - tcp) / self.step)
            n = float(np.max(np.abs(v)))
            return v * (speed / n) if n > speed else v

        if self.phase == "approach":                            # line up in front of the handle
            goal = handle + axis * c["standoff"]
            a[:3] = toward(goal)
            if np.linalg.norm(goal - tcp) < c["approach_tol"] and abs(np.degrees(yaw_err)) < c["yaw_tol_deg"]:
                self._go("insert")
        elif self.phase == "insert":                            # straight in along the drawer axis
            goal = handle + axis * c["grasp_depth"]
            a[:3] = toward(goal, c["insert_speed"])
            # blocked (fingertips on the drawer face) = the hand stops getting closer.  Position actuation:
            # the target runs ahead of the hand.  Velocity actuation: the distance stops shrinking.
            dist = float(np.linalg.norm(goal - tcp))
            if self.velocity:
                self._blocked = self._blocked + 1 if dist > self._last_dist - 0.0005 else 0
                self._last_dist = dist
            else:
                self._blocked = self._blocked + 1 if float(lead @ -axis) > 0.6 * 1.5 * self.step else 0
            if np.linalg.norm(goal - tcp) < c["insert_tol"] or self._blocked > 4 \
                    or self.t_phase * self.dt > c["insert_timeout_s"] / self._speed_scale:
                self._go("grasp")
        elif self.phase == "grasp":                             # close; stay limp so the fingers centre the hand
            grip, a[:3] = -1.0, np.clip(relax, -1, 1)
            if self.t_phase * self.dt > c["grasp_wait_s"] / self._speed_scale:
                self._go("pull")
        elif self.phase in ("pull", "hold"):
            grip = -1.0
            if s["gripper_pos"] < c["lost_grasp_below"] and s["drawer_opening"] < self.target_opening:
                # fully closed fingers = nothing between them: the handle slipped out
                if self.retries < c["max_retries"]:
                    self.retries += 1
                    self._go("approach")
                    grip = 1.0
                else:
                    self._go("failed")
            else:
                along = c["pull_speed"] if (self.phase == "pull" and
                                            s["drawer_opening"] < self.target_opening + c["extra_opening"]) else 0.0
                if self.phase == "pull" and along == 0.0:
                    self._go("hold")
                # motion only along the drawer axis; everything across it is relaxed
                relax_perp = relax - axis * float(relax @ axis)
                a[:3] = relax_perp + axis * along
        else:                                                   # failed: stand still, gripper open
            a[:3] = relax
        if self.has_yaw:
            holding = self.velocity and self.phase in ("grasp", "pull", "hold")
            a[3] = 0.0 if holding else float(np.clip(k * yaw_err / self.rot_step, -1, 1))
        if task_yaw:                                            # base-frame motion -> task-frame action
            cs, sn = np.cos(task_yaw), np.sin(task_yaw)
            a[:3] = np.array([[cs, sn, 0.0], [-sn, cs, 0.0], [0.0, 0.0, 1.0]]) @ a[:3]
        a[:3] = np.clip(a[:3], -1.0, 1.0)
        a[-1] = grip
        return a


# ---------------------------------------------------------------------------- probe
class ProbeAgent(Agent):
    """Open-loop test pattern in free space (small back-and-forth moves on each axis, a yaw
    wiggle, one gripper cycle).  Run it on the real arm, then compare the log with the
    simulator (scripts/real/compare_log.py) to tune the command gain and latency."""
    name = "probe"

    def __init__(self, env_cfg: dict, amplitude: float = 0.6, seconds_per_move: float = 0.6):
        cc = env_cfg["task"]["control"]
        self.has_yaw = cc["ee_rotation_actions"] == "yaw"
        self.n_act = 3 + (1 if self.has_yaw else 0) + 1
        n = max(1, int(round(seconds_per_move * cc["frequency_hz"])))
        seq = []
        rest = [np.zeros(self.n_act)] * n
        axes = [0, 1, 2] + ([3] if self.has_yaw else [])
        for ax in axes:
            for sign in (+1, -1, -1, +1):                       # out, back, back, out -> returns to the start
                a = np.zeros(self.n_act)
                a[ax] = sign * amplitude
                seq += [a] * n
            seq += rest
        for g in (-1.0, 1.0):                                   # close, then open
            a = np.zeros(self.n_act)
            a[-1] = g
            seq += [a] * (2 * n)
        for a in seq:
            if a[-1] == 0:
                a[-1] = 1.0                                     # keep the gripper open during arm moves
        self.seq = [np.asarray(a, np.float32) for a in seq]
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    @property
    def done(self) -> bool:
        return self.i >= len(self.seq)

    def act(self, state: dict) -> np.ndarray:
        a = self.seq[min(self.i, len(self.seq) - 1)].copy()
        if self.done:
            a[:-1] = 0
        self.i += 1
        return a
