"""v9d: residual RL on the scripted base controller (docs/v9d.md)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch as th

from drawer_rl.base_controller import PHASES, ScriptedBase
from drawer_rl.config import load_env_config
from drawer_rl.env import DrawerEnv, build_observation
from drawer_rl.rewards import DrawerReward

# the deploy loop's state dict: what the base controller may read (drawer_deploy/agents.py STATE_KEYS + task yaw)
DEPLOY_KEYS = ("joint_pos", "joint_vel", "gripper_pos", "tcp_pos", "tcp_rot", "handle_pos", "drawer_axis",
               "drawer_opening", "target_lead", "target_yaw", "task_yaw")


@pytest.fixture(scope="module")
def env():
    return DrawerEnv(overrides=["task.randomization.validate_reachability=false"])


def test_residual_config_and_observation(env):
    assert env.residual and env.base is not None
    n = env.action_space.shape[0]
    assert env.observation_space.shape[0] == 47 + n + len(PHASES)
    obs, _ = env.reset(seed=3)
    s = env.measured_state
    assert np.allclose(obs[-(n + len(PHASES)):-len(PHASES)], env.base_action)
    assert obs[-len(PHASES):].sum() == pytest.approx(1.0)
    assert np.allclose(obs, np.nan_to_num(build_observation(s, env.obs_include, env.last_action)))


def test_action_is_base_plus_scaled_residual(env):
    env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(20):
        base = env.base_action.copy()
        a = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
        env.step(a)
        assert np.allclose(env.executed_action, np.clip(base + env.residual_scale * a, -1, 1))
        assert np.allclose(env.last_action, a)           # the policy observes its own residual


def test_raw_actions_bypass(env):
    env.reset(seed=5)
    a = np.array([0.3, -0.2, 0.1, 0.0, 1.0], np.float32)
    with env.raw_actions():
        env.step(a)
        assert np.allclose(env.executed_action, a)
    assert env.residual


def test_residual_off_drops_base_observations():
    e = DrawerEnv(overrides=["task.residual.enabled=false", "task.randomization.validate_reachability=false"])
    assert not e.residual and "base_action" not in e.obs_include
    assert e.observation_space.shape[0] == 47


def test_base_reads_only_the_deploy_state_dict(env):
    """Replaying the env's measured state, restricted to the deploy loop's keys, into a fresh ScriptedBase gives the
    same actions: the deploy PolicyAgent's base sees what the training base saw."""
    env.reset(seed=6)
    states, actions = [dict(env.measured_state)], [env.base_action.copy()]
    for _ in range(120):
        env.step(np.zeros(env.action_space.shape))
        states.append(dict(env.measured_state))
        actions.append(env.base_action.copy())
    b = ScriptedBase(env.tc, (env.tc.get("residual") or {}).get("base"))
    for s, a in zip(states, actions):
        assert np.allclose(b.act({k: s[k] for k in DEPLOY_KEYS}), a)


def test_base_alone_opens_most_drawers(env):
    ok = 0
    for seed in range(50000, 50008):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, te, tr, info = env.step(np.zeros(env.action_space.shape))
            done = te or tr
        ok += info["is_success"]
    assert ok >= 4        # 155 / 200 (77.5 %) over the evaluation seeds


def test_joint_guard_blocks_motion_toward_a_limit(env):
    c = env.controller
    assert c.jguard_enabled
    hi = c.q_limits[:, 1]
    q = np.array(c.q_limits.mean(axis=1))
    v = np.full(6, 0.3)
    q[2] = hi[2] - math.radians(6.0)              # inside stop_deg (7): no motion toward the limit at all
    q[3] = hi[3] - math.radians(9.5)              # half way between stop and start
    c.guard_correction = 0.0
    out = c.joint_guard(q, v)
    assert out[2] == 0.0
    assert 0.0 < out[3] < 0.3
    assert out[0] == pytest.approx(0.3)            # joints far from their limits untouched
    assert c.joint_guard(q, -v)[2] == pytest.approx(-0.3)   # moving away is always allowed
    assert c.guard_correction > 0


def test_servo_target_stays_out_of_the_guard_stop_zone(env):
    """The integrated servo target may lead the joint by up to servo_max_lag (5.7 deg); with the joint guard on it must
    not lead it into the stop zone (it carried the elbow into the 5 deg abort after long pulls)."""
    c = env.controller
    hi_s = c.q_limits[:, 1] - c.jguard_stop

    def both(q_cmd, q):
        c.jguard_enabled = False
        free = c.limit_servo_target(q_cmd.copy(), q, np.zeros(6))
        c.jguard_enabled = True
        return free, c.limit_servo_target(q_cmd.copy(), q, np.zeros(6))

    q = np.array(c.q_limits.mean(axis=1))
    q[2] = hi_s[2] - math.radians(0.5)                 # just outside the stop zone, target asks for more
    free, guarded = both(q + np.radians(5.0), q)
    assert free[2] > hi_s[2] and guarded[2] == pytest.approx(hi_s[2])
    assert np.allclose(free[[0, 1, 3, 4, 5]], guarded[[0, 1, 3, 4, 5]])   # joints far from a limit unchanged
    q[2] = hi_s[2] + math.radians(1.0)                 # already inside: no further toward the limit ...
    free, guarded = both(q + np.radians(5.0), q)
    assert guarded[2] == pytest.approx(q[2])
    free, guarded = both(q - np.radians(1.0), q)       # ... but moving away is unchanged
    assert guarded[2] == pytest.approx(free[2])


def test_grasp_progress_is_potential_based():
    cfg = load_env_config()["task"]
    r = DrawerReward(cfg["reward"], cfg["episode"]["success_opening"])
    g = r.shaping_gamma

    def st(enclosed, grip):
        return {"bar_enclosed": enclosed, "gripper_pos_true": grip, "grasped": False, "opening": 0.0,
                "prev_opening": 0.0, "tcp_vel": np.zeros(3), "open_axis": np.array([1.0, 0, 0]),
                "approach_axis": np.array([-1.0, 0, 0]), "tcp_to_handle_dist": 0.0, "bad_contact": False,
                "finger_bad_contact": False, "action": np.zeros(5), "prev_action": np.zeros(5),
                "joint_vel": np.zeros(6), "dt": 0.05}
    r.reset(st(False, 1.0))
    seq = [st(True, 1.0), st(True, 0.6), st(True, 0.2), st(True, 0.2), st(False, 1.0)]
    vals = [r(s)[1]["grasp_progress"] for s in seq]
    assert vals[1] > 0 and vals[2] > 0                 # closing on the bar pays
    assert vals[3] == pytest.approx((g - 1) * 0.8)     # holding still: only the discount leak
    assert vals[4] < 0                                 # opening / leaving gives it back
    # telescoping: sum_t g^t F_t = g^T phi_T - phi_0
    phis = [0.0, 0.0, 0.4, 0.8, 0.8, 0.0]
    assert sum(g ** t * v for t, v in enumerate(vals)) == pytest.approx(g ** 5 * phis[-1] - phis[0], abs=1e-9)


def test_closing_penalty_scale_only_while_closing_on_the_bar():
    cfg = load_env_config()["task"]
    r = DrawerReward(cfg["reward"], cfg["episode"]["success_opening"])
    base = {"gripper_pos_true": 0.5, "opening": 0.0, "prev_opening": 0.0, "tcp_vel": np.zeros(3),
            "open_axis": np.array([1.0, 0, 0]), "approach_axis": np.array([-1.0, 0, 0]), "tcp_to_handle_dist": 0.0,
            "bad_contact": False, "finger_bad_contact": True, "action": np.zeros(5), "prev_action": np.zeros(5),
            "joint_vel": np.zeros(6), "dt": 0.05, "handle_force_perp": 25.0, "torque_frac": np.full(6, 0.95)}
    closing = r({**base, "bar_enclosed": True, "grasped": False})[1]
    grasped = r({**base, "bar_enclosed": True, "grasped": True})[1]
    outside = r({**base, "bar_enclosed": False, "grasped": False})[1]
    for k in ("handle_side_force", "torque_saturation", "finger_contact"):
        assert closing[k] == pytest.approx(r.closing_scale * outside[k])
        assert grasped[k] == pytest.approx(outside[k])


def _tiny_sac(**kw):
    import gymnasium as gym
    from drawer_rl.sac_variants import SACv9d
    m = SACv9d("MlpPolicy", gym.make("Pendulum-v1"), learning_starts=0, batch_size=32, seed=0, device="cpu",
               policy_kwargs={"net_arch": [16, 16]}, **kw)
    m.learn(200)
    return m


def _critic_after_one_update(m, ent):
    import copy
    m = copy.deepcopy(m)
    with th.no_grad():
        m.log_ent_coef.fill_(math.log(ent))
    m.actor_warmup_steps = m.num_timesteps + 1        # isolate the critic update
    np.random.seed(1)
    th.manual_seed(1)
    m.train(gradient_steps=1, batch_size=32)
    return th.cat([p.flatten() for p in m.critic.parameters()])


def test_sac_lite_drops_entropy_from_the_target():
    lite = _tiny_sac(entropy_in_target=False)
    assert th.allclose(_critic_after_one_update(lite, 0.01), _critic_after_one_update(lite, 5.0))
    full = _tiny_sac(entropy_in_target=True)
    assert not th.allclose(_critic_after_one_update(full, 0.01), _critic_after_one_update(full, 5.0))


def test_actor_warmup_and_ent_coef_cap():
    m = _tiny_sac(entropy_in_target=False, actor_warmup_steps=10_000, ent_coef_max=0.3)
    actor0 = [p.detach().clone() for p in m.actor.parameters()]
    critic0 = [p.detach().clone() for p in m.critic.parameters()]
    m.train(gradient_steps=3, batch_size=32)
    assert all(th.equal(a, b) for a, b in zip(actor0, m.actor.parameters()))
    assert not all(th.equal(a, b) for a, b in zip(critic0, m.critic.parameters()))
    m.actor_warmup_steps = 0
    with th.no_grad():
        m.log_ent_coef.fill_(math.log(2.0))
    m.train(gradient_steps=2, batch_size=32)
    assert float(m.log_ent_coef.exp()) <= 0.3 + 1e-6
    assert not all(th.equal(a, b) for a, b in zip(actor0, m.actor.parameters()))


def test_residual_l2_pulls_actions_toward_zero():
    m = _tiny_sac(entropy_in_target=False, residual_l2=50.0)
    obs = np.random.default_rng(0).normal(size=(64, 3)).astype(np.float32)
    with th.no_grad():
        m.actor.mu.bias.fill_(1.0)                     # start far from zero
    before = np.abs(m.predict(obs, deterministic=True)[0]).mean()
    m.train(gradient_steps=40, batch_size=32)
    assert np.abs(m.predict(obs, deterministic=True)[0]).mean() < before


def test_zero_init_actor_gives_zero_residual(tmp_path):
    m = _tiny_sac(entropy_in_target=False)
    m.zero_init_actor_mean()
    obs = np.random.default_rng(0).normal(size=(8, 3)).astype(np.float32)
    a, _ = m.predict(obs, deterministic=True)
    assert np.allclose(a, 0.0, atol=1e-6)
    m.save(tmp_path / "m")
    from stable_baselines3 import SAC
    SAC.load(tmp_path / "m", device="cpu")             # evaluation / deployment load it as plain SAC
