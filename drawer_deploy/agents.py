"""Things that decide the next action: the trained policy, or a probe that tests the arm and controller.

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

    def __init__(self, run_dir, which: str = "best", device: str = "cpu"):
        from stable_baselines3 import PPO, SAC, TD3
        run = Path(run_dir)
        self.run_dir = run
        self.env_cfg = load_run_env_cfg(run)
        algo = {"SAC": SAC, "PPO": PPO, "TD3": TD3}[load_yaml(run / "configs/train.yaml")["algorithm"]]
        sub = "" if which == "final" else "best/"
        model_path = run / ("final_model.zip" if which == "final" else "best/best_model.zip")
        # (v9 runs store a wall-clock learning-rate schedule; it is not needed to act, so don't unpickle it)
        self.model = algo.load(str(model_path), device=device,
                               custom_objects={"buffer_size": 1, "learning_rate": 0.0, "lr_schedule": lambda _: 0.0})
        self.include = self.env_cfg["task"]["observation"]["include"]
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

    def reset(self) -> None:
        self.last_action = np.zeros(self.n_act, np.float32)

    def observation(self, state: dict) -> np.ndarray:
        obs = build_observation(state, self.include, self.last_action)
        expected = self.model.observation_space.shape[0]
        if obs.shape[0] != expected:
            raise ValueError(f"observation has {obs.shape[0]} values, the policy expects {expected}")
        if self.obs_rms is not None:
            obs = np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps), -self.clip, self.clip)
        return obs.astype(np.float32)

    def act(self, state: dict) -> np.ndarray:
        a, _ = self.model.predict(self.observation(state), deterministic=True)
        self.last_action = np.asarray(a, np.float32)
        return self.last_action.copy()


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
