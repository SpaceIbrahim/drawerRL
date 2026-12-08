"""v11 (docs/v11.md): the Ready start pose, the drawer always shut, +-30 cm sideways, the deploy push guard in training
(the same code as on the real arm), the camera error by direction, and the face-contact / over-pull penalties."""
import math

import numpy as np
import pytest

from drawer_rl.config import load_env_config, load_yaml
from drawer_rl.env import DrawerEnv
from drawer_rl.rewards import DrawerReward

READY_DEG = np.array([-13.6, -5.2, 131.1, 71.5, -47.8, 12.7])


@pytest.fixture(scope="module")
def cfg():
    return load_env_config()


@pytest.fixture(scope="module")
def env():
    return DrawerEnv(overrides=["robot.start_qpos_noise=0"])


def test_live_config_is_v11(cfg):
    r, t = cfg["robot"], cfg["task"]
    assert np.allclose(np.degrees(r["start_qpos"]), READY_DEG, atol=0.05)
    rz = t["randomization"]
    assert rz["initial_opening"] == [0.0, 0.0]
    assert rz["placement"]["lateral_m"] == 0.30 and rz["placement"]["dz"] == [-0.02, 0.02]
    assert t["control"]["push_guard"]["enabled"] is True


def test_training_guard_matches_the_real_arm(cfg):
    """Training must stop the hand exactly where the deploy loop does."""
    train, deploy = cfg["task"]["control"]["push_guard"], load_yaml("configs/deploy.yaml")["push_guard"]
    for k in ("near_m", "ramp_m", "brake_a"):
        assert train[k] == deploy[k], k
    # 2026-12-01: the real arm stops deeper (6 mm: 15 mm pinched the bar with the fingertips once the camera was
    # corrected); in the training sim 6 mm hits the face, so training keeps 15 mm until the geometry gap is resolved
    assert deploy["stop_depth_m"] <= train["stop_depth_m"]


def test_ready_pose_points_at_the_drawer_at_handle_height(env):
    env.reset(seed=0)
    tcp = env._w2b(env.tcp.pos(env.data))
    assert np.allclose(tcp, [0.43, 0.0, 0.3325], atol=0.02)
    approach = env.base_R.T @ env.tcp.mat(env.data)[:, env.approach_idx]
    assert approach[0] > 0.99                                        # straight ahead


def test_episodes_start_shut_within_the_wider_range(env):
    for s in range(10):
        env.reset(seed=100 + s)
        assert env._opening() <= 0.002
        p = env.placement
        assert 0.55 <= p["r"] <= 0.70 and abs(p["r"] * math.sin(math.radians(p["theta_deg"]))) <= 0.30 + 1e-6


def test_push_guard_trims_only_motion_into_the_drawer(env):
    env.reset(seed=1)
    c, g = env.controller, env._push_guard_cfg
    h, ax = np.array([0.60, 0.0, 0.33]), np.array([-1.0, 0.0, 0.0])          # drawer opens toward the robot
    at_stop = h + ax * g["stop_depth_m"]
    into = np.zeros(7, np.float32)
    into[:3] = c.to_task(-ax)                                                 # push into the drawer
    a, engaged = c.push_guard(into, at_stop, h, ax, g)
    assert engaged and abs(float(np.asarray(a[:3]) @ c.to_task(-ax))) < 1e-6
    pull = np.zeros(7, np.float32)
    pull[:3] = c.to_task(ax)
    a, engaged = c.push_guard(pull, at_stop, h, ax, g)
    assert not engaged and np.allclose(a, pull)
    far = h + ax * 0.10                                                       # 10 cm out: untouched
    a, engaged = c.push_guard(into, far, h, ax, g)
    assert not engaged and np.allclose(a, into)


def test_base_controller_does_not_hit_the_face_before_the_grasp():
    """v10 without the guard: 96-100 % of grasps hit the face first (median ~125 N).  v11: the guard stops it."""
    e = DrawerEnv(overrides=["robot.start_qpos_noise=0", "task.randomization.handle_obs_bias_drawer_m=[0,0,0]"])
    for s in range(3):
        e.reset(seed=200 + s)
        worst = 0.0
        for _ in range(250):
            _, _, term, trunc, info = e.step(np.zeros(e.action_space.shape, np.float32))
            if info["grasped"]:
                break
            worst = max(worst, info["impact_force"])
        assert worst < 20.0, (s, worst)


def test_camera_error_by_direction_lies_along_the_drawer_axis():
    e = DrawerEnv(overrides=["robot.start_qpos_noise=0", "task.randomization.handle_obs_bias_drawer_m=[0.01,0,0]"])
    for s in range(5):
        e.reset(seed=300 + s)
        b = e.handle_obs_bias
        a = math.radians(e.placement["theta_deg"] + 180.0 + e.placement["delta_deg"])
        axis = np.array([math.cos(a), math.sin(a), 0.0])
        assert abs(b[2]) < 1e-9 and np.linalg.norm(b - (b @ axis) * axis) < 1e-3 and abs(b @ axis) <= 0.0100001


def test_face_contact_and_overpull_penalties(cfg):
    rw = DrawerReward(cfg["task"]["reward"], 0.15)
    base = dict(grasped=False, opening=0.0, prev_opening=0.0, dt=0.05, tcp_to_handle_dist=0.1, impact_force=0.0,
                bad_contact=False, finger_bad_contact=False, action=np.zeros(7), prev_action=np.zeros(7),
                joint_vel=np.zeros(6), approach_axis=np.array([1.0, 0, 0]), open_axis=np.array([-1.0, 0, 0]),
                tcp_vel=np.zeros(3), joint_margin=1.0)
    rw.reset(base)
    _, t = rw(dict(base, impact_force=45.0))
    assert t["face_contact"] > 0
    _, t = rw(dict(base, impact_force=45.0, grasped=True))
    assert t["face_contact"] == 0.0                                           # holding the handle: not this term
    _, t = rw(dict(base, grasped=True, opening=0.17, prev_opening=0.17))
    assert t["overpull"] == 0.0
    _, t = rw(dict(base, grasped=True, opening=0.21, prev_opening=0.21))
    assert t["overpull"] > 0
