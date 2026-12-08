"""Regression tests for fixes from the 2026-11-29 code audit (docs/AUDIT_2026-11-29.md)."""
from __future__ import annotations

import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from drawer_rl.base_controller import ScriptedBase
from drawer_rl.config import load_env_config
from drawer_rl.env import DrawerEnv
from drawer_rl.schedules import TimeBudget, WallClockSchedule


# ---------------------------------------------------------------------- controller & base controller
def test_joint_guard_braking_envelope_stops_velocity_arm():
    """R3: On a velocity-commanded arm (no servo_target clamp), joint_guard must brake within stop_deg."""
    env = DrawerEnv(overrides=["task.randomization.validate_reachability=false", "robot.start_qpos_noise=0"])
    c = env.controller
    c.jguard_enabled = True
    dt = c.dt
    hi = c.q_limits[:, 1]
    stop_line = hi[2] - c.jguard_stop

    q = c.q_limits.mean(axis=1).copy()
    q[2] = hi[2] - math.radians(95.0)
    c.v_cmd = np.zeros(6)
    c.v_cmd[2] = float(c.joint_max_speed[2])  # moving full speed toward the upper limit

    for _ in range(300):
        v_prev = c.v_cmd.copy()
        v_raw = np.zeros(6)
        v_raw[2] = float(c.joint_max_speed[2])
        v_g = c.joint_guard(q, v_raw)
        v_cmd = c._velocity_command(v_g)
        v_lo, v_hi = c._joint_brake_limit(q)
        room = c.joint_max_accel * dt
        v_cmd = np.where(v_cmd > v_hi, np.minimum(v_cmd, np.maximum(v_hi, v_prev - room)), v_cmd)
        v_cmd = np.where(v_cmd < -v_lo, np.maximum(v_cmd, np.minimum(-v_lo, v_prev + room)), v_cmd)
        c.v_cmd = v_cmd.copy()
        q = q + v_cmd * dt
        assert q[2] <= stop_line + math.radians(0.2), (
            f"joint 3 overshot guard stop zone: margin={math.degrees(hi[2] - q[2]):.2f} deg"
        )
    assert abs(c.v_cmd[2]) < 1e-3


def test_depth_limit_does_not_creep_during_compliance():
    """R2.4: depth_limit must not push tcp_target while comply_axis is engaged (the hold creep).  (R2.5, refreshing the
    old target after relax, was reverted: see docs/AUDIT_2026-11-29_FIXES.md section 6.)"""
    env = DrawerEnv(overrides=["task.randomization.validate_reachability=false", "robot.start_qpos_noise=0"])
    env.reset(seed=0)
    c = env.controller
    tcp0 = c.tcp.pos(env.data).copy()
    axis_w = np.array([-1.0, 0.0, 0.0])  # drawer opens along -x
    # Place the handle at tcp0 so depth = 0 < stop_depth_m (0.015)
    c.set_depth_limit(tcp0, axis_w, 0.015)
    c.comply_axis = axis_w.copy()

    t_before = c.tcp_target.copy()
    zero_a = np.zeros(env.action_space.shape[0], dtype=np.float32)
    c.step(zero_a, env.data)
    # tcp_target must not have been pushed forward to +15 mm while complying
    assert np.allclose(c.tcp_target, t_before, atol=1e-6)

    # Without compliance, when TCP is past d_min (depth < 0.015), relax() resets targets and avoids stale jump
    c.comply_axis = None
    c.tcp_target = tcp0 + np.array([0.05, 0.0, 0.0])
    c.step(zero_a, env.data)
    assert np.all(np.isfinite(c.v_cmd))
    assert np.linalg.norm(c.v_cmd) < 0.5


def test_scripted_base_insert_still_aims_at_the_bar_under_push_guard():
    """R2.2 reverted: the insert keeps aiming at the bar centre with the guard on, so it presses at the guard's stop
    (15 mm in front of the estimated bar) until insert_timeout.  Aiming AT the stop point closed the gripper ~5 mm
    shallower: 70.8 % vs 91.8 % of 500 held-out drawers (docs/AUDIT_2026-11-29_FIXES.md section 6)."""
    tc = load_env_config()["task"]
    assert tc["control"]["push_guard"]["enabled"]
    base = ScriptedBase(tc, (tc.get("residual") or {}).get("base"))
    ax = np.array([-1.0, 0.0, 0.0])
    h = np.array([0.6, 0.0, 0.3])
    s = {"tcp_pos": h + 0.015 * ax, "handle_pos": h, "drawer_axis": ax, "drawer_opening": 0.0, "gripper_pos": 1.0,
         "target_yaw": 0.0, "task_yaw": 0.0}
    base.reset()
    base._go("insert")
    a = base.act(s)
    assert base.phase == "insert"                       # 15 mm short of the bar is not "arrived"
    assert float(a[:3] @ ax) < 0                         # still moving in, toward the bar


def test_scripted_base_scales_timeouts_with_speed_scale():
    """D6: set_speed_scale scales grasp_wait and phase timeouts inversely with speed_scale."""
    tc = load_env_config()["task"]
    base = ScriptedBase(tc, (tc.get("residual") or {}).get("base"))
    gw0 = base.grasp_wait
    base.set_speed_scale(0.5)
    assert base.grasp_wait > gw0

    # At speed_scale=0.5, approach must NOT time out right after unscaled approach_timeout
    far_state = {
        "tcp_pos": np.array([0.3, 0.0, 0.3]),
        "handle_pos": np.array([0.6, 0.0, 0.3]),
        "drawer_axis": np.array([-1.0, 0.0, 0.0]),
        "drawer_opening": 0.0,
        "gripper_pos": 1.0,
        "target_yaw": 0.0,
        "task_yaw": 0.0,
    }
    base.reset()
    for _ in range(int(base.c["approach_timeout"]) + 5):
        base.act(far_state)
    assert base.phase == "approach"

    base.set_speed_scale(1.0)
    assert base.grasp_wait == gw0


def test_bar_enclosed_stays_12mm_under_push_guard():
    """R2.3 reverted: the closing reward must not pay for the shallow grasp at the guard stop (15 mm in front of the
    bar); 5 mm in front still counts, 15 mm past does not."""
    env = DrawerEnv(overrides=["task.randomization.validate_reachability=false", "robot.start_qpos_noise=0"])
    env.reset(seed=0)
    assert env._push_guard_cfg is not None
    orig_pos, orig_mat = env.tcp.pos, env.tcp.mat
    handle_w = env.data.site_xpos[env.handle_site].copy()
    open_axis_w = -env.data.xmat[env.drawer_body].reshape(3, 3)[:, 0]
    R_align = np.eye(3)
    R_align[:, env.approach_idx] = -open_axis_w
    side = np.cross(np.array([0.0, 0.0, 1.0]), -open_axis_w)
    side /= np.linalg.norm(side)
    R_align[:, env.side_idx] = side
    R_align[:, env.finger_idx] = np.cross(R_align[:, env.approach_idx], side)
    try:
        # 15 mm in front of handle along open_axis_w -> rel[approach] = +0.015
        env.tcp.pos = lambda d: handle_w + 0.015 * open_axis_w
        env.tcp.mat = lambda d: R_align
        st_front = env._task_state(np.zeros(env.action_space.shape), np.zeros(env.action_space.shape))
        assert st_front["bar_enclosed"] is False

        env.tcp.pos = lambda d: handle_w + 0.005 * open_axis_w
        st_in = env._task_state(np.zeros(env.action_space.shape), np.zeros(env.action_space.shape))
        assert st_in["bar_enclosed"] is True

        # 15 mm past handle into drawer front -> rel[approach] = -0.015
        env.tcp.pos = lambda d: handle_w - 0.015 * open_axis_w
        st_past = env._task_state(np.zeros(env.action_space.shape), np.zeros(env.action_space.shape))
        assert st_past["bar_enclosed"] is False
    finally:
        env.tcp.pos, env.tcp.mat = orig_pos, orig_mat


# ---------------------------------------------------------------------- deploy, safety & kortex
def test_kortex_action_abort_returns_false():
    """D4: check_for_end_or_abort must mark ACTION_ABORT as ok=False and ACTION_END as ok=True."""
    from sim2real.real_arm import check_for_end_or_abort

    names = {1: "ACTION_END", 2: "ACTION_ABORT"}
    Base_pb2 = SimpleNamespace(
        ACTION_END=1,
        ACTION_ABORT=2,
        ActionEvent=SimpleNamespace(Name=lambda v: names[v]),
    )

    ev_ok = threading.Event()
    out_ok = {"ok": False}
    cb_ok = check_for_end_or_abort(ev_ok, Base_pb2, out_ok)
    cb_ok(SimpleNamespace(action_event=Base_pb2.ACTION_END))
    assert ev_ok.is_set() and out_ok["ok"] is True

    ev_ab = threading.Event()
    out_ab = {"ok": False}
    cb_ab = check_for_end_or_abort(ev_ab, Base_pb2, out_ab)
    cb_ab(SimpleNamespace(action_event=Base_pb2.ACTION_ABORT))
    assert ev_ab.is_set() and out_ab["ok"] is False


def test_kortex_backend_guards_nan_and_watchdog(capsys):
    """D3 & KortexBackend edge cases: non-finite velocity rejected, transient NaN gripper held, watchdog calls arm.stop."""
    from drawer_deploy.backends.kortex import KortexBackend

    b = KortexBackend.__new__(KortexBackend)
    b.dt = 0.05
    b.q_limits = np.tile([-2.5, 2.5], (6, 1))
    b.torque_limits = np.full(6, 10.0)
    b.speed_gain = 1.0
    b.gripper_steps = 4
    b.gripper_poll_every = 1
    b._last_grip_sent = 0.5
    b._lock = threading.Lock()
    b._t_cmd = time.time() - 10.0
    b._moving = True
    b._stop_evt = threading.Event()
    b.watchdog_s = 0.05
    b.watchdog_trips = 0
    b._latest = None
    b._reader_error = None
    b.feedback_hz = 0.0
    b._fake = False
    b.verbose = True

    stopped_calls = []
    b.arm = SimpleNamespace(
        stop=lambda quiet=False: stopped_calls.append(("arm", quiet)),
        send_joint_speeds=lambda v: None,
        send_gripper=lambda g: None,
    )
    b._reader = SimpleNamespace(
        stop=lambda quiet=False: stopped_calls.append(("reader", quiet)),
    )

    # Non-finite velocity command must stop arm and raise ValueError
    with pytest.raises(ValueError, match="non-finite"):
        b.command(np.zeros(6), gripper_open=1.0, v=np.array([0.0, np.nan, 0.0, 0.0, 0.0, 0.0]))
    assert ("arm", False) in stopped_calls
    assert b._last_grip_sent is None

    # Watchdog calls both reader.stop(quiet=False) and arm.stop(quiet=False), and holds last valid grip on None
    stopped_calls.clear()
    b._moving = True
    b._t_cmd = time.time() - 10.0
    grip_seq = iter([0.6, None])  # Kortex 0.6 closed -> 0.4 open, then transient None -> must stay 0.4 open!

    def _fail(who):
        def _fn(quiet=False):
            stopped_calls.append((who, quiet))
            raise RuntimeError("not in control")
        return _fn

    ticks = [0]

    def _fake_read(gripper=False):
        ticks[0] += 1
        if ticks[0] >= 2:
            b._stop_evt.set()
        return SimpleNamespace(q=np.zeros(6), dq=np.zeros(6), torque=np.zeros(6), gripper=np.nan, t=time.time())

    b.arm = SimpleNamespace(stop=_fail("arm"))
    b._reader = SimpleNamespace(
        stop=_fail("reader"),
        read=_fake_read,
        get_gripper=lambda: next(grip_seq, None),
    )

    b._read_loop()
    out = capsys.readouterr().out
    assert "E-STOP" in out
    assert ("reader", False) in stopped_calls
    assert ("arm", False) in stopped_calls
    # Transient None on tick 2 must NOT have turned gripper_pos into 1.0
    assert b._latest is not None and b._latest.gripper_pos == pytest.approx(0.4, abs=1e-6)


def test_threaded_vision_source_multi_attempt_reset():
    """D5: ThreadedVisionDrawerSource resets estimator and cached frame cleanly between start/stop attempts."""
    from drawer_deploy.drawer_source import ThreadedVisionDrawerSource
    from drawer_vision.estimation.drawer_state import DrawerState

    reset_count = 0
    step_count = 0

    class FakePipe:
        pcfg = {"filter": {"stale_after_s": 0.5}}
        camera = SimpleNamespace(open=lambda: None, close=lambda: None)

        class estimator:
            @staticmethod
            def reset():
                nonlocal reset_count
                reset_count += 1

        def set_arm_occluders(self, boxes):
            pass

        def step(self):
            nonlocal step_count
            step_count += 1
            st = DrawerState(timestamp=time.time(), valid=True,
                             handle_pos=np.array([0.6, 0.0, 0.3]),
                             drawer_axis=np.array([-1.0, 0.0, 0.0]),
                             drawer_opening=0.01 * step_count,
                             opening_valid=True, age_s=0.0)
            return SimpleNamespace(state=st)

    src = ThreadedVisionDrawerSource(FakePipe(), max_age_s=0.5)
    src.start()
    s1 = src.get(time.time())
    assert s1.valid
    src.stop()
    first_steps = step_count

    # Attempt 2 must reset estimator and deliver fresh frames (not attempt 1's cached state)
    src.start()
    s2 = src.get(time.time())
    assert s2.valid
    assert reset_count == 2
    assert step_count > first_steps
    src.stop()


def test_safety_monitor_timeout_bypass_and_nonfinite():
    """SafetyMonitor checks finite drawer fields and honors check_timeout=False during finish."""
    from drawer_deploy.backends.base import ArmState
    from drawer_deploy.safety import ABORT, HOLD, OK, SafetyMonitor
    from drawer_rl.config import load_yaml
    from drawer_vision.estimation.drawer_state import DrawerState

    cfg = dict(load_yaml("configs/deploy.yaml")["safety"])
    cfg["max_duration_s"] = 1.0
    fake_twin = SimpleNamespace(
        joint_margin_deg=lambda: 30.0,
        tcp_pos=lambda: np.array([0.4, 0.0, 0.3]),
        torque_limits=np.full(6, 10.0),
        controller=SimpleNamespace(in_workspace=lambda p, m: True),
    )
    sm = SafetyMonitor(cfg, fake_twin, torque_limits=np.full(6, 10.0))
    drawer_ok = DrawerState(timestamp=0.0, valid=True, handle_pos=np.array([0.6, 0.0, 0.3]),
                            drawer_axis=np.array([-1.0, 0.0, 0.0]), drawer_opening=0.05,
                            opening_valid=True, age_s=0.0)
    arm0 = ArmState(q=np.zeros(6), dq=np.zeros(6), gripper_pos=0.5, torque=np.zeros(6), t=0.0)
    assert sm.assess(arm0, drawer_ok).level == OK

    arm2 = ArmState(q=np.zeros(6), dq=np.zeros(6), gripper_pos=0.5, torque=np.zeros(6), t=2.0)
    assert sm.assess(arm2, drawer_ok, check_timeout=True).level == ABORT
    assert sm.assess(arm2, drawer_ok, check_timeout=False).level == OK

    sm.reset()
    drawer_nan = DrawerState(timestamp=0.5, valid=True, handle_pos=np.array([0.6, 0.0, 0.3]),
                             drawer_axis=np.array([np.nan, 0.0, 0.0]), drawer_opening=0.05,
                             opening_valid=True, age_s=0.0)
    arm_mid = ArmState(q=np.zeros(6), dq=np.zeros(6), gripper_pos=0.5, torque=np.zeros(6), t=0.5)
    assert sm.assess(arm_mid, drawer_nan).level == HOLD


def test_placement_problems_checks_lateral_and_theta():
    """placement_problems must reject drawers exceeding lateral_m or theta_deg bounds."""
    from drawer_deploy.placement import load_placement_map, placement_problems
    from drawer_deploy.twin import Twin
    from drawer_rl.placement import cabinet_pose
    from drawer_vision.estimation.drawer_state import DrawerState
    from drawer_vision.geometry import Transform

    cfg = load_env_config()
    twin = Twin(cfg)
    am = load_placement_map(cfg)
    # r=0.65, theta=35 deg -> lateral = 0.65 * sin(35 deg) = 0.373 m > lateral_m (0.30 m)
    pos, yaw_deg = cabinet_pose(35.0, 0.65, 0.0, 0.0, cfg["drawer"], cfg["scene"])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    drawer = DrawerState(timestamp=0.0, valid=True, T_base_cabinet=Transform(R, pos))
    probs = placement_problems(drawer, twin, am)
    assert any("lateral_m" in p for p in probs), probs


def test_runner_release_waits_for_gripper_and_clears_guards():
    """D1 & D2: release waits for gripper >= release_min_open before retreating, and guards are cleared on finish."""
    from drawer_deploy.agents import ScriptedAgent
    from drawer_deploy.backends.sim import SimBackend
    from drawer_deploy.drawer_source import GroundTruthDrawerSource
    from drawer_deploy.runner import DeployRunner
    from drawer_deploy.twin import Twin
    from drawer_rl.config import load_yaml

    cfg = load_env_config(overrides=[
        "robot.start_qpos_noise=0",
        "task.randomization.validate_reachability=false",
        "task.randomization.handle_obs_bias_drawer_m=[0,0,0]",
        "task.randomization.handle_obs_bias_m=0",
        "task.randomization.vision_dropout_prob=0",
        "task.randomization.vision_delay_steps=[0,0]",
        "task.randomization.action_delay_steps=[0,0]",
    ])
    dcfg = load_yaml("configs/deploy.yaml")
    dcfg["finish"]["release_s"] = 0.2      # short timer; gate MUST wait on release_min_open instead
    dcfg["finish"]["release_min_open"] = 0.75
    dcfg["finish"]["release_max_s"] = 3.5
    dcfg["finish"]["grasp_hold_s"] = 0.3

    backend = SimBackend(cfg, seed=200)
    backend.connect()
    backend.reset(seed=200)
    try:
        twin = Twin(cfg)
        source = GroundTruthDrawerSource(backend.env)
        agent = ScriptedAgent(cfg)

        ticks = []

        def _on_tick(runner_obj, arm, state, a, verdict, mode):
            ticks.append((mode, arm.gripper_pos, twin.controller.depth_limit, twin.controller.comply_axis))

        runner = DeployRunner(backend, twin, agent, source, dcfg, stage="grasp", speed_scale=1.0,
                              verbose=False, on_tick=_on_tick, skip_preflight=True)
        res = runner.run()
    finally:
        backend.close()
    assert res["outcome"] == "stage_done", f"grasp stage failed: {res}"
    finish_ticks = [t for t in ticks if t[0] in ("grasp_hold", "release", "retreat", "done")]
    assert finish_ticks, "expected finish ticks"
    for m, _, dl, ca in finish_ticks:
        assert dl is None and ca is None, f"guards not cleared during {m}: depth_limit={dl}, comply_axis={ca}"
    retreat_ticks = [t for t in ticks if t[0] == "retreat"]
    assert retreat_ticks, "expected retreat phase after release"
    assert retreat_ticks[0][1] >= 0.75 - 1e-3, (
        f"retreat began with gripper={retreat_ticks[0][1]:.2f} < 0.75"
    )


# ---------------------------------------------------------------------- vision & calibration
def test_opening_kalman_rejected_update_does_not_mutate_state():
    """V1: Rejected readings must not mutate x, P, or t and must not defeat max_extrapolate_s."""
    from drawer_vision.estimation.scene_model import OpeningKalman

    kf = OpeningKalman(accel_sigma=0.5, gate=4.0, max_extrapolate_s=0.1)
    kf.update(0.00, 0.002, 0.00)
    kf.update(0.01, 0.002, 0.10)
    kf.update(0.02, 0.002, 0.20)
    assert kf.x[1] > 0.05  # moving ~0.1 m/s

    x_snap, P_snap, t_snap = kf.x.copy(), kf.P.copy(), kf.t
    for k in range(1, 11):
        ok = kf.update(0.30, 0.005, 0.20 + 0.05 * k, can_reset=False, max_innovation=0.05)
        assert not ok
        assert np.allclose(kf.x, x_snap)
        assert np.allclose(kf.P, P_snap)
        assert kf.t == t_snap

    v_at_01 = kf.value(t_snap + 0.10)
    v_at_05 = kf.value(t_snap + 0.50)
    assert v_at_05 == pytest.approx(v_at_01, abs=1e-9)


def test_opening_from_tags_drops_corrupted_tag_with_two_tags():
    """V2: With 2 visible drawer tags (e.g. middle tag occluded), one corrupted tag must be dropped."""
    from drawer_vision.camera.intrinsics import CameraIntrinsics
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.scene_model import CabinetModel, opening_from_tags, project, upright
    from drawer_vision.geometry import Transform
    from drawer_vision.markers.detector import TagDetection
    from drawer_vision.markers.layout import MarkerLayout

    vcfg = load_vision_config()
    layout = MarkerLayout.from_config(vcfg)
    model = CabinetModel(layout, vcfg["env"]["drawer"])
    K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(K, np.zeros(5), 1280, 720, "test")

    T_base_cab = upright(0.80, 0.0, 0.0, 0.0)
    cam_pos = np.array([0.0, -0.4, 0.55])
    z_cam = T_base_cab.t + np.array([-0.2, 0.0, 0.35]) - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T_base_cam = Transform(np.column_stack([x_cam, y_cam, z_cam]), cam_pos)
    T_cam_cab = T_base_cam.inv() @ T_base_cab

    s_true = 0.12
    tag_ids = sorted(model.specs)[:2]  # exactly 2 drawer tags
    dets = []
    for i, tid in enumerate(tag_ids):
        spec = model.specs[tid]
        X_cab = (layout.frames.T_cab_front(s_true) @ spec.T_parent_tag) @ spec.object_points()
        uv = project(intr, T_cam_cab @ X_cab)
        if i == 1:
            uv = uv + np.array([25.0, -18.0])  # corrupt second tag strongly
        dets.append(TagDetection(id=tid, corners=uv, side_px=60.0, valid=True))

    s_est, rms, n_corners = opening_from_tags(dets, intr, T_base_cam, T_base_cab, model, s0=0.10, min_side_px=15.0)
    assert s_est is not None
    assert n_corners == 4  # dropped the bad tag
    assert abs(s_est - s_true) < 0.002
    assert rms < 0.5


def test_fit_cabinet_frame_fix_z_3dof_solve():
    """R4: fit_cabinet_frame with fix_z solves cleanly in 3-DoF [x, y, yaw] and preserves exact z."""
    from drawer_vision.camera.intrinsics import CameraIntrinsics
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.scene_model import CabinetModel, fit_cabinet_frame, project, upright
    from drawer_vision.geometry import Transform
    from drawer_vision.markers.detector import TagDetection
    from drawer_vision.markers.layout import MarkerLayout

    vcfg = load_vision_config()
    layout = MarkerLayout.from_config(vcfg)
    model = CabinetModel(layout, vcfg["env"]["drawer"])
    K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(K, np.zeros(5), 1280, 720, "test")

    z_true = -0.05
    T_true = upright(0.82, -0.04, z_true, math.radians(12.0))
    cam_pos = np.array([0.0, -0.45, 0.55])
    z_cam = T_true.t + np.array([-0.2, 0.0, 0.35]) - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T_base_cam = Transform(np.column_stack([x_cam, y_cam, z_cam]), cam_pos)
    T_cam_cab = T_base_cam.inv() @ T_true

    dets = []
    for tid, spec in model.specs.items():
        T_cab_tag = layout.frames.T_cab_front(0.0) @ spec.T_parent_tag
        uv = project(intr, T_cam_cab @ (T_cab_tag @ spec.object_points()))
        dets.append(TagDetection(id=tid, corners=uv, side_px=60.0, valid=True,
                                 T_cam_tag=T_cam_cab @ T_cab_tag))

    p0 = [0.80, -0.02, -0.09, math.radians(8.0)]  # deliberately wrong z in p0
    fit = fit_cabinet_frame(dets, intr, T_base_cam, model, opening=0.0, p0=p0, fix_z=z_true)
    assert fit.ok and fit.T_base_cab is not None
    assert fit.T_base_cab.t[2] == pytest.approx(z_true, abs=1e-9)
    assert np.linalg.norm(fit.T_base_cab.t - T_true.t) < 0.002
    assert fit.rms_px < 0.1


def test_locate_handle_honors_depth_scale():
    """V4: locate_handle divides depth by depth_scale so ZED's ~3% short depth doesn't turn the face into a handle."""
    from drawer_vision.camera.intrinsics import CameraIntrinsics
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.handle_locator import locate_handle
    from drawer_vision.estimation.scene_model import CabinetModel, upright
    from drawer_vision.geometry import Transform
    from drawer_vision.markers.layout import MarkerLayout

    vcfg = load_vision_config()
    layout = MarkerLayout.from_config(vcfg)
    model = CabinetModel(layout, vcfg["env"]["drawer"])
    W, H = 640, 360
    K = np.array([[500.0, 0.0, W / 2], [0.0, 500.0, H / 2], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(K, np.zeros(5), W, H, "test")

    T_base_cab = upright(0.80, 0.0, 0.0, 0.0)
    R_bc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_base_cam = Transform(R_bc, np.array([0.0, 0.0, model.handle_closed[2]]))

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dx = (u - intr.cx) / intr.fx
    dy = (v - intr.cy) / intr.fy
    z_face = T_base_cab.t[0] - model.ft
    depth_true = np.full((H, W), z_face, dtype=np.float32)

    y_face = -dx * (z_face - 0.03)
    z_world = model.handle_closed[2] - dy * (z_face - 0.03)
    bar_mask = (np.abs(y_face) <= 0.05) & (np.abs(z_world - model.handle_closed[2]) <= 0.008)
    depth_true[bar_mask] = z_face - 0.03

    scale = 0.967  # ZED reads 3.3% short (~26 mm shift on the flat face!)
    depth_zed = depth_true * scale

    res_scaled = locate_handle(depth_zed, intr, T_base_cam, T_base_cab, model, scale=scale)
    assert res_scaled is not None
    assert abs(res_scaled["standoff"] - 0.03) < 0.005
    assert abs(res_scaled["center_cab"][1] - model.handle_closed[1]) < 0.005
    assert abs(res_scaled["center_cab"][2] - model.handle_closed[2]) < 0.005


def test_gated_ema_recovers_after_single_glitch():
    """V6: A single outlier before a real step change must not freeze GatedEMA."""
    from drawer_vision.estimation.filters import GatedEMA

    f = GatedEMA(alpha=0.5, max_jump=0.05, confirm=3)
    f.update(0.0)
    f.update(0.5)   # single glitch
    f.update(0.2)   # genuine new value
    f.update(0.2)
    out = f.update(0.2)
    assert float(out) == pytest.approx(0.2, abs=1e-6)


def test_single_base_marker_uses_t_init_and_handles_empty():
    """V6: Single base marker PnP uses T_init to pick the non-flipped IPPE pose and handles empty input."""
    from drawer_vision.calibration.base_markers import T_base_cam_from_base_markers
    from drawer_vision.camera.intrinsics import CameraIntrinsics
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.scene_model import project
    from drawer_vision.geometry import Transform, rotation_angle_deg
    from drawer_vision.markers.detector import TagDetection
    from drawer_vision.markers.layout import MarkerLayout

    vcfg = load_vision_config()
    layout = MarkerLayout.from_config(vcfg)
    K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(K, np.zeros(5), 1280, 720, "test")

    T0, rms0, used0 = T_base_cam_from_base_markers([], layout, intr)
    assert T0 is None and used0 == [] and not np.isfinite(rms0)

    if layout.base:
        spec = layout.base[0]
        cam_pos = np.array([0.0, -0.5, 0.65])
        z_cam = spec.T_parent_tag.t - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T_true = Transform(np.column_stack([x_cam, y_cam, z_cam]), cam_pos)
        T_cam_tag = T_true.inv() @ spec.T_parent_tag
        uv = project(intr, T_cam_tag @ spec.object_points())
        det = TagDetection(id=spec.id, corners=uv, side_px=60.0, valid=True)
        T_est, rms, used = T_base_cam_from_base_markers([det], layout, intr, T_init=T_true)
        assert T_est is not None and used == [spec.id] and rms < 1.0
        assert rotation_angle_deg(T_est.R, T_true.R) < 1.0
        assert np.linalg.norm(T_est.t - T_true.t) < 0.005


def test_load_zed_conf_raises_file_not_found(tmp_path):
    """load_zed_conf must raise FileNotFoundError for missing files so UvcCamera fallback works."""
    from drawer_vision.camera.zed_conf import load_zed_conf

    with pytest.raises(FileNotFoundError):
        load_zed_conf(tmp_path / "SN999999.conf")


def test_drawer_state_estimator_reset_clears_last():
    """DrawerStateEstimator.reset() clears _last so empty frames do not replay stale state."""
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.drawer_state import DrawerStateEstimator
    from drawer_vision.geometry import Transform
    from drawer_vision.markers.detector import TagDetection
    from drawer_vision.markers.layout import MarkerLayout

    vcfg = load_vision_config()
    layout = MarkerLayout.from_config(vcfg)
    est = DrawerStateEstimator(layout, vcfg["pipeline"])
    spec = layout.drawer_tags[0]
    det = TagDetection(id=spec.id, corners=np.zeros((4, 2)), side_px=50.0, valid=True,
                       T_cam_tag=Transform.identity(), reproj_px=0.2)
    s1 = est.update([det], Transform.identity(), timestamp=1.0)
    assert s1.valid
    est.reset()
    s2 = est.update([], Transform.identity(), timestamp=1.05)
    assert not s2.valid and np.all(np.isnan(s2.handle_pos))


def test_pipeline_roi_tracks_only_drawer_tags():
    """V3: _roi_expected must not include static cabinet tags 6/7 so full-frame fallback triggers if drawer tags vanish."""
    from drawer_vision.calibration.storage import SceneState
    from drawer_vision.camera.base import CameraSource, Frame
    from drawer_vision.camera.intrinsics import CameraIntrinsics
    from drawer_vision.config import load_vision_config
    from drawer_vision.estimation.scene_model import upright
    from drawer_vision.geometry import Transform
    from drawer_vision.markers.detector import TagDetection
    from drawer_vision.pipeline import VisionPipeline

    vcfg = load_vision_config()
    vcfg["pipeline"]["roi"] = {"enabled": True, "margin_m": 0.06, "full_frame_every": 15}
    K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics(K, np.zeros(5), 1280, 720, "test")
    blank = Frame(np.zeros((720, 1280, 3), np.uint8), 0.0, intr)

    class DummyCam(CameraSource):
        def open(self): pass
        def close(self): pass
        def read(self): return blank
        @property
        def intrinsics(self): return intr

    T_cab = upright(0.8, 0.0, 0.0, 0.0)
    cam_pos = np.array([0.0, -0.4, 0.55])
    z_cam = T_cab.t + np.array([-0.2, 0.0, 0.35]) - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0]))
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T_cam = Transform(np.column_stack([x_cam, y_cam, z_cam]), cam_pos)

    pipe = VisionPipeline(vcfg, camera=DummyCam(), extrinsics=T_cam, scene_state=SceneState(T_cab), load_files=False)
    pipe.estimator.kf.update(0.0, 0.002, 0.0)
    cab_ids = sorted(pipe.estimator.model.cab_specs)
    drawer_ids = sorted(pipe.estimator.model.specs)
    calls = []
    frame_idx = [0]

    def fake_detect(img, intr_arg, priors=None, roi=None):
        calls.append(roi)
        if frame_idx[0] == 0:
            # First frame: sees drawer tag + cabinet tag
            return [TagDetection(id=drawer_ids[0], corners=np.zeros((4, 2)), side_px=50.0, valid=True),
                    TagDetection(id=cab_ids[0], corners=np.zeros((4, 2)), side_px=50.0, valid=True)]
        if roi is not None:
            # Second frame ROI: drawer tag left ROI, only static cabinet tag remains!
            return [TagDetection(id=cab_ids[0], corners=np.zeros((4, 2)), side_px=50.0, valid=True)]
        # Full-frame fallback rediscovers drawer tag
        return [TagDetection(id=drawer_ids[0], corners=np.zeros((4, 2)), side_px=50.0, valid=True)]

    pipe.detector.detect_and_estimate = fake_detect
    pipe.process(blank)
    assert pipe._roi_expected == {drawer_ids[0]}
    assert pipe._roi_expected.isdisjoint(set(cab_ids))

    # Next frame uses ROI, sees only cabinet tag -> MUST fall back to full frame (roi=None)
    frame_idx[0] = 1
    calls.clear()
    out2 = pipe.process(Frame(np.zeros((720, 1280, 3), np.uint8), 0.05, intr))
    assert len(calls) == 2 and calls[0] is not None and calls[1] is None
    assert out2.roi is None


# ---------------------------------------------------------------------- training & schedules
def test_wall_clock_schedule_step_progress_fallback():
    """R4: WallClockSchedule with use_step_progress=True decays on step progress even if wall time has not elapsed."""
    b = TimeBudget(hours=6.0, offset_s=0.0)
    pts = [[0.0, 3e-4], [0.7, 3e-4], [1.0, 3e-5]]
    sched_steps = WallClockSchedule(pts, b, use_step_progress=True)
    assert sched_steps(0.5) == pytest.approx(3e-4, rel=1e-3)
    assert sched_steps(0.15) == pytest.approx(0.5 * (3e-4 + 3e-5), rel=1e-2)  # step_f = 0.85
    assert sched_steps(0.0) == pytest.approx(3e-5, rel=1e-3)

    # Default (use_step_progress=False) stays strictly wall-clock driven
    sched_wall = WallClockSchedule(pts, b, use_step_progress=False)
    assert sched_wall(0.0) == pytest.approx(3e-4, rel=1e-3)


def test_success_eval_callback_preserves_best_on_resume(tmp_path):
    """SuccessEvalCallback loads prior best.json so --resume does not overwrite a better best_model.zip."""
    import gymnasium as gym
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train import SuccessEvalCallback

    best_dir = tmp_path / "best"
    best_dir.mkdir()
    (best_dir / "best.json").write_text(json.dumps({"steps": 800000, "success": 0.92, "mean_return": 850.0}))

    cb = SuccessEvalCallback(gym.make("Pendulum-v1"), best_dir=best_dir, run_dir=tmp_path, eval_freq=100, resume=True)
    assert cb.best == pytest.approx((0.92, 850.0))
    # a NEW run under the same --name must not inherit the old run's best score (review 2026-11-29)
    cb = SuccessEvalCallback(gym.make("Pendulum-v1"), best_dir=best_dir, run_dir=tmp_path, eval_freq=100)
    assert cb.best == (-1.0, -np.inf)


# ---------------------------------------------------------------------- review 2026-11-29: push guard under compliance
_STOP = 0.015


def _guard_run(env, *, seed=0, gap=0.03, sign=-1.0, n=40, limit=True, comply=True, brake=None):
    """Drive the controller directly (no env push_guard / compliance update) with a constant action along the drawer
    axis, the bar ``gap`` m deeper than the hand's start.  ``sign`` -1: into the drawer, +1: pulling, 0: still.
    Returns the hand's depth in front of the bar (m) after each step."""
    env.reset(seed=seed)
    c, d = env.controller, env.data
    if brake is not None:
        if not hasattr(c, "depth_brake_comply"):
            pytest.skip("controller has no depth_brake_comply switch")
        c.depth_brake_comply = brake
    ax_b = env.base_R.T @ (-d.xmat[env.drawer_body].reshape(3, 3)[:, 0])     # opening direction, base frame
    ax_b = ax_b / np.linalg.norm(ax_b)
    bar_b = env._w2b(c.tcp.pos(d)) - ax_b * gap
    a = np.zeros(env.action_space.shape[0], np.float32)
    a[:3] = sign * c.to_task(ax_b)
    a[-1] = -1.0                                                               # gripper closed
    depths = []
    for _ in range(n):
        if limit:
            c.set_depth_limit(bar_b, ax_b, _STOP)
        else:
            c.set_depth_limit(None, None, None)
        c.comply_axis = (c.base_R @ ax_b) if comply else None
        q_t, g = c.step(a, d)
        assert (c.comply_axis is not None) == comply                         # step() leaves compliance as set
        d.ctrl[env.arm_act] = q_t
        d.ctrl[env.grip_act] = g
        env.advance_physics()
        depths.append(float((env._w2b(c.tcp.pos(d)) - bar_b) @ ax_b))
    return np.array(depths)


@pytest.fixture(scope="module")
def guard_env():
    return DrawerEnv(overrides=["task.randomization.validate_reachability=false", "robot.start_qpos_noise=0"])


@pytest.mark.parametrize("seed", [0, 3])
def test_push_guard_holds_closed_fingers_short_of_the_bar_under_compliance(guard_env, seed):
    """Review 2026-11-29, fix 1: fingers that closed on air 3 cm in front of the bar engage grasp compliance.  A full
    push INTO the drawer must still stop at the guard's stop (measured: the hand stops 17-19 mm in front of the bar,
    stop 15 mm).  Without any limit under compliance (the audit fix 1.1 as first kept) the same push drives the hand
    12-16 cm past the bar point (free space here; at a real drawer, into its face)."""
    guarded = _guard_run(guard_env, seed=seed, gap=0.03)
    assert guarded.min() >= _STOP - 0.003, f"hand {(_STOP - guarded.min()) * 1000:.1f} mm past the stop"
    unguarded = _guard_run(guard_env, seed=seed, gap=0.03, limit=False)
    assert unguarded.min() < _STOP - 0.05                                     # the test would catch the old behaviour


def test_push_guard_brakes_toward_the_stop_under_compliance(guard_env):
    """Fix 1 with braking under compliance (depth_brake_comply): from 4 cm (the compliance window's edge) the hand
    builds up speed before the stop.  With braking it stops 15-20 mm in front of the bar; without it, it coasted up to
    ~9 mm past the stop (measured 2026-11-29: min depth 5.7-8.8 mm)."""
    for seed in (0, 3):
        braked = _guard_run(guard_env, seed=seed, gap=0.04, n=60, brake=True)
        assert braked.min() >= _STOP - 0.003, f"seed {seed}: {(_STOP - braked.min()) * 1000:.1f} mm past the stop"


def test_push_guard_does_not_pull_a_held_bar_out_under_compliance(guard_env):
    """Fix 1, hold: the hand is at the bar (15 mm past the stop) with compliance on and a zero action.  The guard must
    not pull it back out to the stop (that dragged the drawer open during the hold: v11 base final opening p90 25 cm).
    Measured over 1.5 s: +1.6 mm (no limit at all: +1.0 mm, the arm's own drift).  Without compliance the same guard
    does back the hand out toward the stop (+11 mm), as it should before a grasp."""
    held = _guard_run(guard_env, gap=0.0, sign=0.0, n=30)
    assert held.max() < 0.003, f"held hand pulled out {held.max() * 1000:.1f} mm"
    free = _guard_run(guard_env, gap=0.0, sign=0.0, n=30, comply=False)
    assert free[-1] > 0.008                                                   # contrast: the clamp does act there


def test_push_guard_does_not_slow_the_pull_under_compliance(guard_env):
    """Fix 1, pull: pulling out of the drawer under compliance moves exactly as with no limit (measured: 68.7 mm in
    1 s both ways)."""
    guarded = _guard_run(guard_env, gap=0.0, sign=1.0, n=20)
    free = _guard_run(guard_env, gap=0.0, sign=1.0, n=20, limit=False)
    assert guarded[-1] > 0.03
    assert guarded[-1] == pytest.approx(free[-1], abs=1e-3)


# ---------------------------------------------------------------------- review 2026-11-29: stale check (fix 2)
def _drawer_state(t_img: float, age_s: float):
    from drawer_vision.estimation.drawer_state import DrawerState
    return DrawerState(timestamp=t_img, valid=True, handle_pos=np.array([0.6, 0.0, 0.3]),
                       drawer_axis=np.array([-1.0, 0.0, 0.0]), drawer_opening=0.05, opening_valid=True, age_s=age_s)


class _StalePipe:
    pcfg = {"filter": {"stale_after_s": 0.5}}
    camera = SimpleNamespace(open=lambda: None, close=lambda: None)

    def __init__(self):
        self.next = None

    def step(self):
        return SimpleNamespace(state=self.next)


@pytest.mark.parametrize("meas_age, valid", [(0.3, True), (0.6, False)])
def test_threaded_source_stale_check_ignores_the_camera_delay(meas_age, valid):
    """Fix 2: the estimate's measurement age (0.3 s: tags hidden by the gripper) plus a 0.25 s camera delay is 0.55 s,
    but only the measurement age counts against stale_after_s (0.5 s): the delay is capped by max_age_s on its own.
    Counting both made a briefly occluded estimate invalid mid-pull."""
    from drawer_deploy.drawer_source import ThreadedVisionDrawerSource

    src = ThreadedVisionDrawerSource(_StalePipe(), max_age_s=0.5)
    t_cap = time.time() - 0.25
    with src._lock:
        src._latest, src._t_capture = _drawer_state(t_cap, meas_age), t_cap
    st = src.get(time.time())
    assert st.age_s == pytest.approx(meas_age + 0.25, abs=0.05)              # the reported age still includes it
    assert st.valid is valid
    assert any("stale" in m for m in st.messages) is (not valid)


@pytest.mark.parametrize("meas_age, valid", [(0.3, True), (0.6, False)])
def test_vision_source_applies_the_same_stale_rule(meas_age, valid):
    """Fix 2: the rehearsal source (VisionDrawerSource) uses the same rule, so rehearsal shows what the real loop does."""
    from drawer_deploy.drawer_source import VisionDrawerSource

    pipe = _StalePipe()
    src = VisionDrawerSource(pipe, manage_camera=False)
    t = 100.0
    pipe.next = _drawer_state(t - 0.25, meas_age)
    st = src.get(t)
    assert st.age_s == pytest.approx(meas_age + 0.25, abs=1e-6)
    assert st.valid is valid
    assert any("stale" in m for m in st.messages) is (not valid)


# ---------------------------------------------------------------------- review 2026-11-29: check_opening (fix 3)
def test_check_opening_scene_model_measure_runs(monkeypatch):
    """Fix 3: _scene_model_measure read est.sm_cfg, which SceneModelEstimator doesn't have (AttributeError on the first
    tag reading).  It now uses the estimator's own rule (tags used up to sm.max_rms_drawer_px)."""
    import importlib.util
    from pathlib import Path

    import drawer_vision.estimation.scene_model as sm_mod
    from drawer_vision.estimation.drawer_state import DrawerState

    path = Path(__file__).resolve().parents[1] / "scripts" / "vision" / "check_opening.py"
    spec = importlib.util.spec_from_file_location("check_opening_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # per frame (opening, rms px): 1.0 px -> 10 cm; 3.0 px (above max_rms_px, within max_rms_drawer_px) -> 12 cm;
    # 9.0 px (rejected) -> 50 cm.  Median of the used frames: 11 cm.  (Rejecting the 3 px frames would give 10 cm,
    # using the 9 px ones 31 cm.)
    readings = iter([(0.10, 1.0, 8), (0.12, 3.0, 8), (0.50, 9.0, 8), (0.50, 9.0, 8)] * 3)
    monkeypatch.setattr(sm_mod, "opening_from_tags", lambda *a, **k: next(readings))
    monkeypatch.setattr(sm_mod, "opening_from_depth", lambda *a, **k: (0.102, {}))

    class Est:
        sm = {"max_rms_px": 2.5, "max_rms_drawer_px": 5.0}
        T_base_cab_ref = object()
        depth_bias, depth_scale = 0.0, 1.0
        model = object()
        n_reset = 0

        def reset(self):
            Est.n_reset += 1

        def update(self, dets, T_base_cam, timestamp, intr=None, depth=None):
            return DrawerState(timestamp=timestamp, valid=True, drawer_opening=0.101, opening_valid=True, age_s=0.0)

    frame = SimpleNamespace(image=None, intrinsics=None, timestamp=1.0, depth=np.zeros((4, 4)))
    pipe = SimpleNamespace(estimator=Est(), pcfg={"quality": {"min_side_px": 15.0}}, T_base_cam=None,
                           camera=SimpleNamespace(read=lambda: frame),
                           detector=SimpleNamespace(detect_and_estimate=lambda *a: []), _priors=lambda: None)
    out = mod._scene_model_measure(pipe, n=12)
    assert Est.n_reset == 1
    assert out == pytest.approx({"fused": 0.101, "tags": 0.11, "depth": 0.102})
