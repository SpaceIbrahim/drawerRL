"""v9c: scripted demonstrations for SAC, mixed into every training batch (RLPD-style, Ball et al. 2023).

The scripted controller (drawer_rl/scripted.py) opens the drawer across the whole v9 placement range, acting in the
policy's own action space (task-frame Cartesian steps, gripper yaw, gripper).  Its episodes are recorded as ordinary
transitions -- the observation the POLICY gets (noise, vision bias / delay), the action, the reward -- and a fixed
share of every SAC batch is drawn from them.  sac_v9 / sac_v9b each learned one end of the placement range and never
saw the other succeed; with demonstrations the critic sees successful grasps and pulls everywhere from the first
update.

    python scripts/make_demos.py --episodes 400            # -> generated/demos/v9c_scripted.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples


class _Recorder:
    """Wraps a DrawerEnv: records (obs, action, reward, next_obs, terminated) of every step, forwards everything
    else, so run_scripted can drive it unchanged."""

    def __init__(self, env):
        self._env = env
        self.rows = []
        self._obs = None

    def __getattr__(self, k):
        return getattr(self._env, k)

    def reset(self, **kw):
        obs, info = self._env.reset(**kw)
        self._obs, self.rows = obs, []
        return obs, info

    def step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1.0, 1.0)
        obs, r, term, trunc, info = self._env.step(a)
        self.rows.append((self._obs, a, float(r), obs, bool(term)))
        self._obs = obs
        return obs, r, term, trunc, info


def record_episode(env, seed: int, options=None, **scripted_kw):
    """One scripted episode on ``env``.  Returns (rows, final info)."""
    from .scripted import run_scripted
    rec = _Recorder(env)
    _, info, _ = run_scripted(rec, seed=seed, options=options, **scripted_kw)
    return rec.rows, info


def save_demos(path, episodes: list[list], meta: dict) -> dict:
    """Stack recorded episodes into one npz (obs, actions, rewards, next_obs, dones)."""
    rows = [r for ep in episodes for r in ep]
    obs = np.stack([r[0] for r in rows]).astype(np.float32)
    out = {"obs": obs, "actions": np.stack([r[1] for r in rows]).astype(np.float32),
           "rewards": np.array([r[2] for r in rows], np.float32), "next_obs": np.stack([r[3] for r in rows]).astype(np.float32),
           "dones": np.array([r[4] for r in rows], np.float32),
           "episode_starts": np.cumsum([0] + [len(e) for e in episodes[:-1]]).astype(np.int64)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out, meta=np.array(repr(meta)))
    return {"transitions": len(rows), "episodes": len(episodes)}


class DemoMixReplayBuffer(ReplayBuffer):
    """SB3 replay buffer whose ``sample`` draws ``demo_fraction`` of every batch from a fixed demonstration set and
    the rest from the agent's own experience (RLPD's symmetric sampling at 0.5).  Observations are stored raw and
    normalised at sampling time exactly like the online ones (VecNormalize).  ``demo_fraction`` can be changed while
    training (scripts/train.py ScheduleCallback, schedule.demo_fraction)."""

    def __init__(self, *args, demo_path: str | None = None, demo_fraction: float = 0.5, **kw):
        super().__init__(*args, **kw)
        self.demo_fraction = float(demo_fraction)
        self.demo = None
        if demo_path:
            d = np.load(demo_path, allow_pickle=False)
            n_obs = int(np.prod(self.obs_shape))
            if d["obs"].shape[1] != n_obs or d["actions"].shape[1] != self.action_dim:
                raise ValueError(f"demonstrations {demo_path} have obs {d['obs'].shape[1]} / action "
                                 f"{d['actions'].shape[1]} dims, the env {n_obs} / {self.action_dim}: regenerate them")
            self.demo = {k: d[k] for k in ("obs", "actions", "rewards", "next_obs", "dones")}

    @property
    def n_demo(self) -> int:
        return 0 if self.demo is None else len(self.demo["rewards"])

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        k = int(round(batch_size * self.demo_fraction)) if self.n_demo else 0
        online = super().sample(batch_size - k, env=env) if batch_size - k > 0 else None
        if k == 0:
            return online
        i = np.random.randint(0, self.n_demo, size=k)
        dm = self.demo
        demo = ReplayBufferSamples(
            self.to_torch(self._normalize_obs(dm["obs"][i], env)),
            self.to_torch(dm["actions"][i]),
            self.to_torch(self._normalize_obs(dm["next_obs"][i], env)),
            self.to_torch(dm["dones"][i].reshape(-1, 1)),
            self.to_torch(self._normalize_reward(dm["rewards"][i].reshape(-1, 1), env)),
        )
        if online is None:
            return demo
        return ReplayBufferSamples(*(th.cat([a, b], 0) for a, b in zip(online[:5], demo[:5])))
