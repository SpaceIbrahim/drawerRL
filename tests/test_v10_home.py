"""v10: every episode starts at the Kinova Home pose (not turned toward the drawer), the drawer in front of the robot
(handle 55-70 cm out, +-20 cm sideways, yaw +-30 deg, height +-2 cm), and the base controller's straight, braked
approach from there."""
import math

import numpy as np
import pytest

from drawer_rl.base_controller import ScriptedBase
from drawer_rl.config import apply_overrides, load_env_config
from drawer_rl.env import DrawerEnv
from drawer_rl.placement import ArmMap

# v11 changed the live configs (docs/v11.md): these tests check the v10 world, frozen in runs/sac_v10/configs
V10 = {k: f"runs/sac_v10/configs/{k}.yaml" for k in ("robot", "drawer", "scene", "task")}
V10_SET = ["task.randomization.placement.arm_map=runs/sac_v10/configs/arm_map.yaml"]


HOME = np.array([0.0, -0.28, 1.31, 0.0, -1.05, 0.0])


@pytest.fixture(scope="module")
def cfg():
    return load_env_config(V10, V10_SET)


@pytest.fixture(scope="module")
def env():
    return DrawerEnv(config_paths=V10, overrides=V10_SET + ["robot.start_qpos_noise=0"])


def test_live_config_is_v10(cfg):
    pc = cfg["task"]["randomization"]["placement"]
    assert cfg["task"]["randomization"]["start_mode"] == "fixed"
    assert cfg["robot"]["start_turn_to_drawer"] is False
    assert np.allclose(cfg["robot"]["start_qpos"], HOME)
    assert pc["r"] == [0.55, 0.70] and pc["delta_deg"] == [-30.0, 30.0] and pc["dz"] == [-0.02, 0.02]
    assert pc["lateral_m"] == 0.20


def test_every_episode_starts_at_home_whatever_the_drawer(env):
    for seed in range(6):
        env.reset(seed=seed)
        q = env.data.qpos[env.arm_qadr]
        assert abs(q[0]) < 0.02, "joint 1 must not turn toward the drawer"
        assert np.allclose(q, HOME, atol=0.05)              # (the arm sags a little while settling)
        assert abs(env.controller.task_yaw) > 0 or abs(env.placement["theta_deg"]) < 1.0


def test_sampler_keeps_the_drawer_in_front(env):
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = env.sampler.sample(rng)
        assert 0.55 - 1e-9 <= p["r"] <= 0.70 + 1e-9
        assert abs(p["r"] * math.sin(math.radians(p["theta_deg"]))) <= 0.20 + 1e-9
        assert -30.0 - 1e-9 <= p["delta_deg"] <= 30.0 + 1e-9
        assert -0.02 - 1e-9 <= p["dz"] <= 0.02 + 1e-9


def test_arm_map_is_current_for_home(env, cfg):
    am = env.arm_map
    assert am.check_matches(cfg) == []
    assert env.sampler.coverage()["usable_cells"] >= 80
    # the fingerprint notices a start pose that turns toward the drawer
    assert "start_turn_to_drawer" in am.check_matches(apply_overrides(cfg, ["robot.start_turn_to_drawer=true"]))


def test_v9_map_is_unaffected_by_the_new_fingerprint_key():
    v9 = load_env_config(V10, V10_SET + ["robot.start_qpos=null", "robot.start_turn_to_drawer=true"])
    assert ArmMap.load("configs/arm_map_v9.yaml").check_matches(v9) == []


def test_twin_wants_the_arm_at_home(cfg):
    from drawer_deploy.twin import Twin
    tw = Twin(apply_overrides(cfg, ["task.randomization.validate_reachability=false"]))
    tw.set_task_yaw(math.radians(15.0))
    assert np.allclose(tw.start_q(), HOME)


def _base(**kw):
    tc = load_env_config(V10, V10_SET)["task"]
    return ScriptedBase(tc, kw)


def _state(tcp, h=(0.62, 0.0, 0.33)):
    return {"tcp_pos": np.array(tcp, float), "handle_pos": np.array(h, float), "drawer_axis": np.array([-1.0, 0, 0]),
            "drawer_opening": 0.0, "task_yaw": 0.0, "target_yaw": 0.0, "gripper_pos": 1.0}


def test_keep_direction_moves_straight_at_the_goal():
    far = _state([0.30, 0.20, 0.40])
    goal = np.array([0.62 - 0.06, 0.0, 0.33])
    a_old = _base(keep_direction=False).act(far)[:3]
    a_new = _base(keep_direction=True).act(far)[:3]
    d = (goal - far["tcp_pos"]) / np.linalg.norm(goal - far["tcp_pos"])
    assert np.max(np.abs(a_new)) == pytest.approx(1.0)
    assert np.dot(a_new / np.linalg.norm(a_new), d) == pytest.approx(1.0, abs=1e-6)
    assert np.dot(a_old / np.linalg.norm(a_old), d) < 0.99        # per-axis clipping bends the move


def test_approach_brake_slows_down_near_the_standoff_point():
    b = _base(keep_direction=True, approach_brake_m=0.25)
    near = np.max(np.abs(b.act(_state([0.62 - 0.06 - 0.05, 0.0, 0.33]))[:3]))
    assert near == pytest.approx(0.05 / 0.25, abs=1e-6)
    # the floor only limits the braking: close in, the ordinary proportional command (below it) is left alone
    s = _state([0.62 - 0.06 - 0.005, 0.0, 0.33])
    assert _base(keep_direction=True, approach_brake_m=0.25).act(s)[:3] == pytest.approx(
        _base(keep_direction=True).act(s)[:3])
    b0 = _base()                                                   # defaults = v9d's base, unchanged
    assert np.max(np.abs(b0.act(_state([0.62 - 0.06 - 0.05, 0.0, 0.33]))[:3])) > 2 * near


def test_base_opens_a_drawer_straight_ahead_from_home():
    e = DrawerEnv(config_paths=V10, overrides=V10_SET + ["robot.start_qpos_noise=0", "task.observation.noise={}",
                             "task.randomization.handle_obs_bias_m=0", "task.randomization.vision_yaw_bias_deg=0",
                             "task.randomization.placement.theta_noise_deg=0"])
    e.reset(seed=3, options={"placement": {"theta_deg": 0.0, "r": 0.62, "delta_deg": 5.0, "dz": 0.0}})
    a0 = np.zeros(e.action_space.shape, np.float32)
    for _ in range(e.tc["episode"]["max_steps"]):
        _, _, te, tr, info = e.step(a0)
        if info.get("is_success") or te or tr:
            break
    assert info.get("is_success")
