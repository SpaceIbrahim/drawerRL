"""The real-arm deploy backend (drawer_deploy/backends/kortex.py), without hardware."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from drawer_deploy.backends.kortex import KortexBackend


class MockKortexArm:
    """Stands in for sim2real.real_arm.KortexArm (same methods), records commands."""
    instances = []

    def __init__(self, *a, **k):
        self.speeds, self.grips, self.stops, self.connected = [], [], 0, False
        self.stall = False
        MockKortexArm.instances.append(self)

    def connect(self):
        self.connected = True

    def close(self):
        self.connected = False

    def check_control(self):
        pass

    def read(self, gripper=True):
        t = time.time()
        if self.stall:
            time.sleep(0.5)            # the reply arrives late: its data is 0.5 s old
        return SimpleNamespace(t=t, q=np.full(6, 0.1), dq=np.zeros(6), torque=np.array([1.0, -2, 0, 0, 0, 0]),
                               gripper=np.nan)

    def get_gripper(self):
        return 0.25            # Kortex: 0 open .. 1 closed

    def send_joint_speeds(self, v):
        self.speeds.append(np.asarray(v, float))

    def send_gripper(self, g):
        self.grips.append(g)

    def stop(self, quiet=False):
        self.stops += 1


@pytest.fixture
def backend(monkeypatch):
    MockKortexArm.instances = []
    b = KortexBackend(0.05, speed_gain=0.9, torque_limits=[10, 14, 10, 7, 7, 7], verbose=False)
    monkeypatch.setattr(b, "_new_arm", lambda: MockKortexArm())
    b.connect()
    yield b
    b.close()


def test_feedback_thread_converts_conventions(backend):
    s = backend.read()
    assert np.allclose(s.q, 0.1)
    assert np.allclose(s.torque[:2], [-1.0, 2.0])          # Kortex sign -> MuJoCo sign
    assert s.gripper_pos == pytest.approx(0.75)             # 0 closed .. 1 open
    assert len(MockKortexArm.instances) == 2                # command + feedback connections


def test_command_scales_speeds_and_sends_gripper_only_on_change(backend):
    cmd = MockKortexArm.instances[0]
    for g in (1.0, 1.0, 0.98, 0.9, 0.6, 0.1, 0.0, 0.0):
        backend.command(np.zeros(6), g, v=np.ones(6))
    assert np.allclose(cmd.speeds[-1], 0.9)
    assert cmd.grips == [1.0, 0.5, 0.0]                     # 1/4 steps; repeated values not re-sent
    with pytest.raises(ValueError):
        backend.command(np.zeros(6), 1.0, v=None)


def test_stale_feedback_reads_as_nan(backend):
    MockKortexArm.instances[1].stall = True
    time.sleep(0.6)
    s = backend.read()
    assert not np.all(np.isfinite(s.q))                     # the safety monitor aborts on this


def test_tick_keeps_the_period(backend):
    t0 = time.perf_counter()
    for _ in range(5):
        backend.tick()
    assert 0.18 < time.perf_counter() - t0 < 0.4
    assert backend.overruns == 0


def test_close_stops_the_arm(backend):
    cmd = MockKortexArm.instances[0]
    backend.close()
    assert cmd.stops >= 1 and not cmd.connected


def test_probe_stage_on_fake_arm_runs_the_deploy_loop():
    """run_real.py's dry-run path: the deploy loop drives the FakeArm stand-in through KortexBackend."""
    from drawer_deploy.agents import ProbeAgent
    from drawer_deploy.runner import DeployRunner
    from drawer_deploy.twin import Twin
    from drawer_rl.config import apply_overrides, load_env_config, load_yaml
    from sim2real.real_arm import FakeArm
    cfg = apply_overrides(load_env_config(), ["task.randomization.validate_reachability=false"])
    twin = Twin(cfg)
    b = KortexBackend(twin.dt, arm=FakeArm(latency_steps=1, speed_gain=1.0, start_q=twin.q_start),
                      torque_limits=twin.env.arm_torque_limit)
    b.connect()
    try:
        res = DeployRunner(b, twin, ProbeAgent(cfg, seconds_per_move=0.15), None, load_yaml("configs/deploy.yaml"), stage="probe",
                           speed_scale=0.5, verbose=False).run()
    finally:
        b.close()
    assert res["outcome"] == "probe_done"


def test_threaded_vision_source_reports_stale_and_errors():
    from drawer_deploy.drawer_source import ThreadedVisionDrawerSource
    from drawer_vision.estimation.drawer_state import DrawerState

    class Pipe:
        def __init__(self):
            self.camera = SimpleNamespace(open=lambda: None, close=lambda: None)
            self.fail = False

        def step(self):
            time.sleep(0.01)
            if self.fail:
                raise RuntimeError("camera unplugged")
            return SimpleNamespace(state=DrawerState(time.time(), valid=True, opening_valid=True,
                                                     handle_pos=np.zeros(3), drawer_opening=0.0))
    pipe = Pipe()
    src = ThreadedVisionDrawerSource(pipe, max_age_s=0.2)
    src.start()
    try:
        assert src.get(0.0).valid
        pipe.fail = True
        time.sleep(0.4)
        st = src.get(0.0)
        assert not st.valid and "camera unplugged" in st.messages[0]
    finally:
        src.stop()


def test_watchdog_stops_the_arm_when_commands_stop(backend):
    reader = MockKortexArm.instances[1]
    backend.command(np.zeros(6), 1.0, v=np.full(6, 0.1))
    time.sleep(0.6)                                         # the "control loop" hangs
    assert backend.watchdog_trips == 1 and reader.stops >= 1
    backend.command(np.zeros(6), 1.0, v=np.zeros(6))        # zero speeds: nothing to guard
    time.sleep(0.5)
    assert backend.watchdog_trips == 1


def test_runner_saves_the_log_when_the_arm_errors(tmp_path):
    """An e-stop makes Kortex calls fail mid-attempt: the attempt must end as 'error' and its log must be saved."""
    from drawer_deploy.agents import ProbeAgent
    from drawer_deploy.runner import DeployRunner
    from drawer_deploy.twin import Twin
    from drawer_rl.config import apply_overrides, load_env_config, load_yaml
    from sim2real.real_arm import FakeArm
    cfg = apply_overrides(load_env_config(), ["task.randomization.validate_reachability=false"])
    twin = Twin(cfg)
    arm = FakeArm(latency_steps=1, speed_gain=1.0, start_q=twin.q_start)
    b = KortexBackend(twin.dt, arm=arm, torque_limits=twin.env.arm_torque_limit)
    b.connect()
    calls = {"n": 0}
    orig = arm.send_joint_speeds

    def failing(v):
        calls["n"] += 1
        if calls["n"] > 10:
            raise RuntimeError("KServerException: robot in fault (e-stop)")
        orig(v)
    arm.send_joint_speeds = failing
    try:
        res = DeployRunner(b, twin, ProbeAgent(cfg, seconds_per_move=0.15), None, load_yaml("configs/deploy.yaml"),
                           stage="probe", speed_scale=0.5, verbose=False, log_dir=tmp_path).run()
    finally:
        b.close()
    assert res["outcome"] == "error" and "e-stop" in res["reasons"][0]
    assert Path(res["log"]).exists()
