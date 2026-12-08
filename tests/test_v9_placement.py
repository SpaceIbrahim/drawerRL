"""v9: the drawer anywhere on the table (placement model, arm map, task frame, randomisation), the time-capped
training schedules and the deploy preflight."""
import math
import time

import mujoco
import numpy as np
import pytest

from drawer_rl.config import load_env_config
from drawer_rl.env import DrawerEnv, build_observation
from drawer_rl.placement import (ArmMap, PlacementSampler, cabinet_pose, fits_table, footprint_corners,
                                 placement_from_cabinet, table_fit_mask)
from drawer_rl.schedules import SuccessGate, TimeBudget, WallClockSchedule, piecewise
from drawer_rl.scripted import run_scripted

# nominal physics, no noise (as scripts/build_placement_map.py)
DET = ["task.observation.noise={}", "task.randomization.action_delay_steps=[0,0]", "robot.start_qpos_noise=0",
       "task.randomization.vision_delay_steps=[0,0]", "task.randomization.vision_dropout_prob=0",
       "task.randomization.handle_obs_bias_m=0", "task.randomization.vision_yaw_bias_deg=0",
       "task.randomization.placement.theta_noise_deg=0", "task.randomization.gripper_obs_offset=null",
       "task.randomization.handle_geometry={}", "task.randomization.slide_friction_scale=[1,1]",
       "task.randomization.slide_damping_scale=[1,1]", "task.randomization.side_load_friction=null",
       "task.randomization.drawer_mass_scale=null", "task.randomization.actuator_kp_scale=[1,1]",
       "task.randomization.gripper_force_scale=[1,1]", "task.randomization.handle_friction_scale=[1,1]",
       "task.randomization.initial_opening=[0,0]",
       "task.randomization.start_mode=fixed"]       # v9-v9b start pose (the v9c pre-grasp start: tests at the end)
# v10 changed the live configs (Home start, drawer in front of the robot): these tests pin v9's start pose and ranges
# ... and v11 changed them again (docs/v11.md): pin v9's compliance window, no push guard, no v11 errors / penalties
V9 = ["robot.start_qpos=null", "robot.start_turn_to_drawer=true", "task.control.grasp_compliance.max_dist_m=0.02",
      "task.control.push_guard.enabled=false", "task.randomization.handle_obs_bias_drawer_m=null",
      "task.reward.weights.face_contact=0", "task.reward.weights.overpull=0",
      "task.randomization.placement.arm_map=configs/arm_map_v9.yaml", "task.randomization.placement.r=[0.46,0.74]",
      "task.randomization.placement.dz=[-0.04,0.04]", "task.randomization.placement.theta_deg=[-180.0,180.0]",
      "task.randomization.placement.lateral_m=null", "task.randomization.placement.require_table_fit=true",
      "task.randomization.placement.balance={r_edges: [0.40, 0.50, 0.55, 0.60, 0.65, 0.75], "
      "delta_edges: [-30.0, -10.0, 0.0, 10.0, 20.0, 30.0]}"]
DET = DET + V9
Q1_LIM = (-math.radians(153.6), math.radians(153.6))


@pytest.fixture(scope="module")
def env():
    return DrawerEnv(overrides=DET)


@pytest.fixture(scope="module")
def cfg():
    return load_env_config(overrides=V9)


def _p(theta, r, delta, dz):
    return {"theta_deg": theta, "r": r, "delta_deg": delta, "dz": dz}


# ------------------------------------------------------------------------------------------- placement maths
@pytest.mark.parametrize("p", [_p(0, 0.55, 0, 0), _p(47.5, 0.61, 17.0, 0.03), _p(-31, 0.5, -12, -0.04)])
def test_cabinet_pose_round_trip(cfg, p):
    pos, yaw = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], cfg["drawer"], cfg["scene"])
    back = placement_from_cabinet(pos, yaw, cfg["drawer"], cfg["scene"])
    for k in p:
        assert back[k] == pytest.approx(p[k], abs=1e-9)


def test_handle_lands_at_the_placement(env):
    """The handle bar centre is exactly at bearing theta, distance r; the drawer opens along theta + delta + 180."""
    p = _p(38.0, 0.58, 14.0, 0.02)
    env.reset(seed=0, options={"placement": p})
    s = env._task_state(env.last_action, env.last_action)
    h = s["handle_pos"]
    assert math.hypot(h[0], h[1]) == pytest.approx(p["r"], abs=1e-6)
    assert math.degrees(math.atan2(h[1], h[0])) == pytest.approx(p["theta_deg"], abs=1e-4)
    ax = s["drawer_axis"]
    assert math.degrees(math.atan2(-ax[1], -ax[0])) == pytest.approx(p["theta_deg"] + p["delta_deg"], abs=1e-4)
    assert h[2] == pytest.approx(0.3325 + p["dz"], abs=1e-6)


def test_table_mask_matches_scalar_check(cfg):
    thetas = np.arange(-180, 180, 7.5)
    for r, d in ((0.5, 0.0), (0.62, 20.0), (0.7, -10.0)):
        mask = table_fit_mask(thetas, r, d, cfg["drawer"], cfg["scene"])
        for th, m in zip(thetas, mask):
            pos, yaw = cabinet_pose(th, r, d, 0.0, cfg["drawer"], cfg["scene"])
            assert bool(fits_table(footprint_corners(pos, yaw, cfg["drawer"]), cfg["scene"])) == bool(m)


# ---------------------------------------------------------------------------------------------- the arm map
def test_arm_map_is_current_and_has_room(env, cfg):
    am = env.arm_map
    assert am.check_matches(cfg) == [], "configs/arm_map.yaml is stale: python scripts/build_placement_map.py"
    cov = env.sampler.coverage()
    assert cov["usable_cells"] >= 100
    # the physics the map encodes: facing the robot head-on works only far enough out (the elbow folds when the
    # opened handle comes close), clockwise yaw is limited by wrist joint 4
    assert am.is_safe(0.60, 0.0, 0.0)
    assert not am.is_feasible(0.46, 0.0, 0.0)
    assert not am.is_feasible(0.56, -30.0, 0.0)


def test_stale_arm_map_is_detected(cfg):
    from drawer_rl.config import apply_overrides
    am = ArmMap.load("configs/arm_map_v9.yaml")
    assert "start_tcp_pos" in am.check_matches(apply_overrides(cfg, ["robot.start_tcp_pos=[0.42,0.0,0.3325]"]))


def test_checker_rejects_clockwise_wrist_limit(env):
    from drawer_rl.reachability import ReachabilityChecker
    c = ReachabilityChecker(env).check_placement(_p(0, 0.56, -30.0, 0.0), dynamic=False)
    assert not c.feasible and c.limiting_joint == 4


def test_sampler_respects_every_constraint(env, cfg):
    s, am = env.sampler, env.arm_map
    pc = cfg["task"]["randomization"]["placement"]
    rng = np.random.default_rng(1)
    for _ in range(300):
        p = s.sample(rng)
        assert pc["r"][0] - 1e-9 <= p["r"] <= pc["r"][1] + 1e-9
        assert pc["delta_deg"][0] - 1e-9 <= p["delta_deg"] <= pc["delta_deg"][1] + 1e-9
        assert pc["dz"][0] - 1e-9 <= p["dz"] <= pc["dz"][1] + 1e-9
        assert am.is_feasible(p["r"], p["delta_deg"], p["dz"])
        pos, yaw = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], cfg["drawer"], cfg["scene"])
        assert fits_table(footprint_corners(pos, yaw, cfg["drawer"]), cfg["scene"])
        q1a, q1b = am.q1_range(p["r"], p["delta_deg"], p["dz"])
        th = math.radians(p["theta_deg"])
        assert Q1_LIM[0] + math.radians(9.9) <= q1a + th and q1b + th <= Q1_LIM[1] - math.radians(9.9)


def test_breadth_curriculum_shrinks_ranges(env):
    s = env.sampler
    rng = np.random.default_rng(2)
    try:
        s.breadth = 0.3
        rs = np.array([s.sample(rng)["r"] for _ in range(100)])
        lo, hi = s.r_range
        c, half = (lo + hi) / 2, 0.3 * (hi - lo) / 2
        assert rs.min() >= c - half - 1e-9 and rs.max() <= c + half + 1e-9
    finally:
        s.breadth = 1.0


# ---------------------------------------------------------------------------------------------- task frame
def test_problem_is_identical_at_every_bearing(env):
    """The arm is symmetric about joint 1: the same drawer at two bearings gives the same observations, step by step."""
    acts = np.random.default_rng(0).uniform(-1, 1, (40, env.action_space.shape[0]))
    traj = {}
    for th in (0.0, 75.0):
        o, _ = env.reset(seed=3, options={"placement": _p(th, 0.57, 12.0, 0.01)})
        traj[th] = [o] + [env.step(a)[0] for a in acts]
    assert np.abs(np.array(traj[75.0]) - np.array(traj[0.0])).max() < 1e-6


def test_actions_move_the_hand_in_the_task_frame(env):
    """Action +x moves the TCP toward the drawer's bearing, whatever the bearing."""
    for th in (-30.0, 60.0):
        env.reset(seed=1, options={"placement": _p(th, 0.62, 0.0, 0.0)})
        p0 = env.tcp.pos(env.data).copy()
        a = np.zeros(env.action_space.shape)
        a[0], a[-1] = 0.6, 1.0
        for _ in range(12):
            env.step(a)
        d = env.tcp.pos(env.data) - p0
        assert math.degrees(math.atan2(d[1], d[0])) == pytest.approx(th, abs=4.0)


def test_start_pose_turns_with_the_drawer(env):
    for th in (-40.0, 0.0, 70.0):
        env.reset(seed=0, options={"placement": _p(th, 0.6, 5.0, 0.0)})
        q = env.data.qpos[env.arm_qadr]
        assert q[0] - env.q_start[0] == pytest.approx(math.radians(th), abs=0.02)   # (settling moves it a little)
        np.testing.assert_allclose(q[1:], env.q_start[1:], atol=0.02)


def test_build_observation_turns_into_the_task_frame():
    yaw = math.radians(50)
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    st_task = {"joint_pos": np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "joint_vel": np.zeros(6), "gripper_pos": 0.5,
               "tcp_pos": np.array([0.4, 0.05, 0.33]), "tcp_rot": np.eye(3), "handle_pos": np.array([0.6, -0.02, 0.34]),
               "drawer_axis": np.array([-0.98, 0.2, 0.0]), "drawer_opening": 0.03, "target_lead": np.array([0.01, 0, 0]),
               "target_yaw": 0.1}
    st_base = dict(st_task, task_yaw=yaw, joint_pos=st_task["joint_pos"] + [yaw, 0, 0, 0, 0, 0],
                   tcp_pos=Rz @ st_task["tcp_pos"], tcp_rot=Rz @ st_task["tcp_rot"], handle_pos=Rz @ st_task["handle_pos"],
                   drawer_axis=Rz @ st_task["drawer_axis"], target_lead=Rz @ st_task["target_lead"])
    inc = ["joint_pos", "joint_vel", "gripper_pos", "tcp_pos", "tcp_rot6d", "handle_pos", "handle_to_tcp", "drawer_axis",
           "drawer_opening", "target_lead", "target_yaw", "handle_in_tcp", "axis_in_tcp", "last_action"]
    a = np.zeros(5)
    np.testing.assert_allclose(build_observation(st_base, inc, a), build_observation(st_task, inc, a), atol=1e-6)


# ------------------------------------------------------------------------------------------- randomisation
def test_handle_geometry_resizes_in_place(env):
    env.reset(seed=0, options={"placement": _p(0, 0.6, 0, 0), "handle": {"length": 0.155, "bar_diameter": 0.012,
                                                                          "clearance": 0.022}})
    m = env.model
    g = m.geom("handle_bar").id
    assert m.geom_size[g, 1] == pytest.approx(0.0775)
    assert m.geom_size[g, 0] == pytest.approx(0.006)
    hc = env.handle_center_local
    assert hc[0] == pytest.approx(-0.016 - 0.022 - 0.006)
    np.testing.assert_allclose(m.site_pos[env.handle_site], hc)
    assert env.controller.compliance_bar_half == pytest.approx(0.0775 - 0.012 - 0.001)
    # and it is a real, graspable handle: the scripted grasp-and-pull opens the drawer with it
    ep = env.tc["episode"]
    saved = {k: ep.get(k) for k in ("torque_abort", "joint_margin_abort_deg")}
    ep.update(torque_abort=None, joint_margin_abort_deg=None)
    try:
        _, info, _ = run_scripted(env, seed=0, options={"placement": _p(20, 0.6, 10, 0.0),
                                                        "handle": {"length": 0.155, "bar_diameter": 0.012,
                                                                   "clearance": 0.022}})
    finally:
        ep.update(saved)
    assert info["is_success"]


def test_scripted_opens_random_table_placements(env):
    """Physics sanity check over the training distribution (nominal physics): the drawer can be opened."""
    ep = env.tc["episode"]
    saved = {k: ep.get(k) for k in ("torque_abort", "joint_margin_abort_deg")}
    ep.update(torque_abort=None, joint_margin_abort_deg=None)
    try:
        ok = sum(run_scripted(env, seed=500 + i)[1]["is_success"] for i in range(8))
    finally:
        ep.update(saved)
    assert ok >= 7


def test_gripper_reading_offset():
    e = DrawerEnv(overrides=DET + ["task.randomization.gripper_obs_offset=[0.08,0.08]"])
    e.reset(seed=0)
    g = e.gripper_true()
    assert e.gripper_reading() == pytest.approx(max(0.0, (g - 0.08) / 0.92))
    e.data.qpos[e.grip_qadr] = e.grip_closed + 0.1 * (e.grip_open - e.grip_closed)    # "on the bar" in sim
    assert e.gripper_reading() == pytest.approx(0.02 / 0.92, abs=1e-6)                  # what the real one reads
    s = e._task_state(e.last_action, e.last_action)
    assert s["gripper_pos_true"] == pytest.approx(0.1) and s["gripper_pos"] == pytest.approx(0.02 / 0.92, abs=1e-6)


def test_vision_yaw_bias_turns_axis_and_handle():
    e = DrawerEnv(overrides=DET + ["task.randomization.vision_yaw_bias_deg=2.0"])
    e.reset(seed=4, options={"placement": _p(10, 0.6, 0, 0)})
    s = e._task_state(e.last_action, e.last_action)
    meas = e._vision_measurement(s)
    ang = math.degrees(math.atan2(meas["drawer_axis"][1], meas["drawer_axis"][0])
                       - math.atan2(s["drawer_axis"][1], s["drawer_axis"][0]))
    assert ang == pytest.approx(math.degrees(e.vision_yaw_bias), abs=1e-6)
    assert 0 < abs(ang) <= 2.0


def test_task_yaw_comes_from_the_measured_handle():
    e = DrawerEnv(overrides=DET + ["task.randomization.handle_obs_bias_m=0.01"])
    e.reset(seed=5, options={"placement": _p(25, 0.6, 0, 0)})
    h = e.closed_handle_pos() + e.handle_obs_bias
    assert e.controller.task_yaw == pytest.approx(math.atan2(h[1], h[0]), abs=1e-9)


# --------------------------------------------------------------------------------------------- schedules
def test_piecewise_schedule():
    pts = [[0.0, 0.0], [0.25, 0.0], [0.5, 3.0], [1.0, 3.0]]
    assert piecewise(pts, -1) == 0.0 and piecewise(pts, 0.1) == 0.0
    assert piecewise(pts, 0.375) == pytest.approx(1.5)
    assert piecewise(pts, 0.9) == 3.0 and piecewise(pts, 2.0) == 3.0


def test_time_budget_and_wall_clock_lr(tmp_path):
    b = TimeBudget(hours=1.0, offset_s=1800.0)                  # half already used (a resumed run)
    assert b.fraction() == pytest.approx(0.5, abs=1e-3)
    lr = WallClockSchedule([[0.0, 3e-4], [0.5, 3e-4], [1.0, 1e-5]], b)
    assert lr(1.0) == pytest.approx(3e-4, rel=1e-3)             # SB3's progress argument is ignored
    b.t0 = time.time() - 900                                    # 15 more minutes
    assert b.fraction() == pytest.approx(0.75, abs=1e-3)
    assert lr(0.123) == pytest.approx(3e-4 + (1e-5 - 3e-4) * 0.5, rel=1e-2)
    b.save(tmp_path, steps=42)
    assert TimeBudget.load_offset(tmp_path) == pytest.approx(2700.0, abs=1.0)


def test_curriculum_hook_changes_training_settings(env):
    env.set_curriculum(start_near_handle_prob=0.4, partial_open_prob=0.2, placement_breadth=0.6)
    try:
        assert env.tc["randomization"]["start_near_handle_prob"] == 0.4
        assert env.tc["randomization"]["partial_open_prob"] == 0.2
        assert env.sampler.breadth == 0.6
    finally:
        env.set_curriculum(start_near_handle_prob=0.0, partial_open_prob=0.0, placement_breadth=1.0)


# ------------------------------------------------------------------------------------------------ deploy
@pytest.fixture(scope="module")
def deploy_parts():
    from drawer_deploy.backends.sim import SimBackend
    from drawer_deploy.drawer_source import GroundTruthDrawerSource
    from drawer_deploy.placement import load_placement_map
    from drawer_deploy.twin import Twin
    from drawer_rl.config import apply_overrides
    cfg = apply_overrides(load_env_config(overrides=DET), ["task.randomization.validate_reachability=false"])
    backend = SimBackend(cfg, seed=0)
    return backend, GroundTruthDrawerSource(backend.env), Twin(cfg), load_placement_map(cfg)


def _preflight(deploy_parts, placement, q_offset=0.0):
    import yaml

    from drawer_deploy.placement import task_yaw_from_drawer
    from drawer_deploy.safety import preflight
    backend, source, twin, am = deploy_parts
    backend.reset(seed=0, options={"placement": placement})
    arm = backend.read()
    drawer = source.get(arm.t)
    twin.set_task_yaw(task_yaw_from_drawer(drawer, twin))
    arm.q = twin.start_q() + np.array([q_offset, 0, 0, 0, 0, 0])
    pcfg = yaml.safe_load(open("configs/deploy.yaml"))["preflight"]
    return preflight(pcfg, twin, arm, drawer, am), twin


def test_deploy_task_yaw_and_preflight_pass(deploy_parts):
    p = _p(35.0, 0.6, 8.0, 0.0)
    problems, twin = _preflight(deploy_parts, p)
    assert problems == []
    h = twin.env.handle_center_local
    assert math.degrees(twin.task_yaw) == pytest.approx(p["theta_deg"], abs=0.5)
    assert h.shape == (3,)


def test_deploy_preflight_wants_the_turned_start_pose(deploy_parts):
    problems, _ = _preflight(deploy_parts, _p(35.0, 0.6, 8.0, 0.0), q_offset=math.radians(25))
    assert any("start pose" in s and "mirror goto --deg" in s for s in problems)


def test_deploy_preflight_rejects_placements_the_arm_cannot_open(deploy_parts):
    problems, _ = _preflight(deploy_parts, _p(10.0, 0.5, 0.0, 0.0))        # head-on and close: elbow limit
    assert any("OUTSIDE the safe region" in s and "To fix:" in s for s in problems), problems


# ---------------------------------------------------------------------------------------------- v9b (sac_v9 collapse)
def test_arm_map_min_joint_margin_drops_tight_cells(cfg):
    pc = cfg["task"]["randomization"]["placement"]
    full = ArmMap.load(pc["arm_map"], pc.get("erode"))
    tight = ArmMap.load(pc["arm_map"], pc.get("erode"), 10.0)
    assert tight.feasible.sum() < full.feasible.sum() and tight.safe.sum() > 300
    m = np.nan_to_num(tight.margin_deg, nan=-1)
    assert (m[tight.feasible] >= 10.0).all()
    assert (tight.feasible <= full.feasible).all()


def test_total_penalty_cap_bounds_every_step(env):
    rf = env.reward_fn
    assert rf.total_cap == pytest.approx(float(env.cfg["task"]["reward"]["penalty_total_cap"]))
    s = env._task_state(np.ones(env.action_space.shape, np.float32), -np.ones(env.action_space.shape, np.float32))
    s = dict(s, bad_contact=True, finger_bad_contact=True, handle_force_perp=500.0, torque_frac=np.ones(6),
             joint_margin=0.0)
    r, terms = rf(s)
    pos = sum(rf.w[k] * v for k, v in terms.items() if rf.TERMS[k] > 0)
    assert pos - r <= rf.total_cap + 1e-9 and pos - r > 0.8 * rf.total_cap


def test_abort_costs_more_than_the_rest_of_an_episode(cfg):
    ep, rw = cfg["task"]["episode"], cfg["task"]["reward"]
    gamma = 0.99
    assert ep["abort_penalty"] >= rw["penalty_total_cap"] / (1 - gamma)


def test_joint_limit_abort_pays_the_penalty():
    e = DrawerEnv(overrides=DET + ["task.episode.joint_margin_abort_deg=200"])   # every pose "too close": aborts at once
    e.reset(seed=0)
    _, r, term, _, info = e.step(np.zeros(e.action_space.shape, np.float32))
    assert term and info["joint_limit_abort"] and r < -0.8 * e.tc["episode"]["abort_penalty"]


def test_success_gate_clock():
    g = SuccessGate(open_success=0.4, hold_success=0.3, max_lag=0.35, min_episodes=10)
    assert g.update(0.0, None, 0) == 0.0
    assert g.update(0.1, 0.9, 5) == 0.0                 # too few episodes to judge
    assert g.update(0.2, 0.35, 50) == 0.0               # below open
    g.update(0.3, 0.45, 50)                             # opens at 0.3
    assert g.update(0.4, 0.35, 50) == pytest.approx(0.1)   # held above hold: runs
    assert g.update(0.5, 0.2, 50) == pytest.approx(0.15)   # paused, but never lags f by > 0.35
    g2 = SuccessGate(**{"open_success": 0.4, "hold_success": 0.3, "max_lag": 0.35, "min_episodes": 10}, state=g.state())
    assert g2.update(0.6, 0.5, 50) == pytest.approx(0.25)  # resumes from saved state


# ---------------------------------------------------------------------------------------------- v9c
PG = ["task.randomization.start_mode=pregrasp", "task.randomization.start_near_handle_prob=0"]


def test_grasping_beats_hovering_at_any_penalty(cfg):
    w, rw = cfg["task"]["reward"]["weights"], cfg["task"]["reward"]
    assert w["grasp"] > rw["penalty_total_cap"]           # reach/align are paid in both; grasp minus max penalty > 0


def test_pregrasp_start_in_front_of_the_measured_handle():
    e = DrawerEnv(overrides=DET + PG + ["task.randomization.pregrasp={dist_m:[0.07,0.07],jitter_m:0,yaw_noise_deg:0}"])
    for seed in range(15):
        _, info = e.reset(seed=seed)
        assert info["pregrasp_start"]
        h, a = e.measured_handle()
        tcp = e._w2b(e.tcp.pos(e.data))
        a = np.array([a[0], a[1], 0.0]) / np.linalg.norm(a[:2])
        # after the 50 settling steps the simulated servos sag ~1-1.5 cm (inside the trained jitter)
        assert np.dot(tcp - h, a) == pytest.approx(0.07, abs=0.015)
        assert np.linalg.norm((tcp - h) - a * np.dot(tcp - h, a)) < 0.02
        assert abs(e.controller.measured_yaw(e.data) - e.controller.tcp_yaw) < 0.05


def test_pregrasp_start_works_across_the_placement_range():
    e = DrawerEnv(overrides=V9 + PG + ["task.randomization.validate_reachability=false"])
    ok = sum(e.reset(seed=s)[1]["pregrasp_start"] for s in range(60))
    assert ok >= 58


def test_twin_sends_the_arm_to_the_training_pregrasp_pose():
    from types import SimpleNamespace

    from drawer_deploy.twin import Twin
    from drawer_rl.config import apply_overrides
    cfg = apply_overrides(load_env_config(overrides=V9), PG + ["task.randomization.validate_reachability=false",
                                                   "task.randomization.pregrasp.deploy_dist_m=0.07"])
    e = DrawerEnv(cfg=apply_overrides(cfg, DET + ["task.randomization.pregrasp={dist_m:[0.07,0.07],jitter_m:0,"
                                                  "yaw_noise_deg:0,deploy_dist_m:0.07}"]))
    tw = Twin(cfg)
    assert tw.uses_pregrasp
    e.reset(seed=3)
    h, a = e.measured_handle()
    tw.set_task_yaw(e.controller.task_yaw)
    q = tw.start_q(SimpleNamespace(valid=True, handle_pos=h, drawer_axis=a))
    q_env = e.pregrasp_q(h, a, 0.07, q_seed=q)[0]
    assert np.degrees(np.max(np.abs(q - q_env))) < 2.0
    assert np.degrees(np.max(np.abs(q - tw.start_q(None)))) > 5.0         # not the far start pose


def test_balanced_bins_and_failure_weights(env):
    s = env.sampler
    assert s.n_bins == 25
    groups = s.bins()
    assert len(groups) >= 10
    rng = np.random.default_rng(0)
    w = np.full(s.n_bins, 0.0)
    target = max(groups, key=lambda b: len(groups[b]))
    w[target] = 1.0
    s.set_bin_weights(w)
    try:
        hits = [s.bin_index(p["r"], p["delta_deg"]) == target for p in (s.sample(rng) for _ in range(40))]
        assert np.mean(hits) >= 0.7          # cells on a bin edge are jittered by half a grid step
    finally:
        s.set_bin_weights(np.ones(s.n_bins))


def test_demo_mix_replay_buffer(tmp_path):
    import gymnasium as gym

    from drawer_rl.demos import DemoMixReplayBuffer, save_demos
    obs_sp, act_sp = gym.spaces.Box(-1, 1, (4,)), gym.spaces.Box(-1, 1, (2,))
    ep = [(np.full(4, 7.0, np.float32), np.ones(2, np.float32), 1.5, np.full(4, 7.0, np.float32), False)] * 10
    path = tmp_path / "d.npz"
    save_demos(path, [ep], {})
    rb = DemoMixReplayBuffer(100, obs_sp, act_sp, device="cpu", demo_path=str(path), demo_fraction=0.5)
    for _ in range(20):
        rb.add(np.zeros((1, 4)), np.zeros((1, 4)), np.zeros((1, 2)), np.zeros(1), np.zeros(1), [{}])
    b = rb.sample(64)
    assert b.observations.shape == (64, 4)
    assert int((b.observations[:, 0] == 7.0).sum()) == 32 and float(b.rewards.sum()) == pytest.approx(32 * 1.5)
    rb.demo_fraction = 0.0
    assert int((rb.sample(64).observations[:, 0] == 7.0).sum()) == 0
