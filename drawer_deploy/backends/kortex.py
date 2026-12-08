"""The real Kinova Gen3 Lite as a deploy-loop backend.

Built on ``sim2real.real_arm.KortexArm`` (the connection, joint-speed streaming, gripper and stop code
that ran on the lab arm on 2026-11-17).

Timing.  Every Kortex TCP call takes ~23 ms (lab, session 2): reading feedback + sending a command
used the whole 50 ms control period.  So the feedback is read in a background thread on its own
connection, and a control period only sends the joint-speed command (plus, a few times per attempt,
a gripper command).  ``read()`` returns the newest feedback; feedback older than ``max_feedback_age_s``
comes back as NaN joints, which makes the safety monitor abort.

A watchdog in the feedback thread stops the arm if no command arrives for ``watchdog_s`` while it is
moving (Kortex keeps executing the last joint speeds until it gets a new command).

Conventions (``ArmState``, lab-verified): joints in rad wrapped to [-pi, pi]; torque in the MuJoCo sign
(Kortex reports the opposite sign); gripper 0 closed .. 1 open.

For dry runs, ``arm`` can be ``sim2real.real_arm.FakeArm`` (a simulated stand-in with Kortex's speed
interface and acceleration limits); then nothing runs in a thread and ``tick()`` advances it.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .base import ArmState, RobotBackend


class KortexBackend(RobotBackend):
    def __init__(self, dt: float, ip: str = "192.168.1.10", username: str = "admin", password: str = "admin",
                 speed_gain: float = 1.0, torque_limits=None, arm=None, max_feedback_age_s: float = 0.2,
                 gripper_steps: int = 4, gripper_poll_every: int = 3, watchdog_s: float = 0.3, verbose: bool = True):
        self.dt = float(dt)
        self.ip, self.username, self.password = ip, username, password
        self.speed_gain = float(speed_gain)
        self.torque_limits = None if torque_limits is None else np.asarray(torque_limits, float)
        self.max_feedback_age_s = float(max_feedback_age_s)
        self.gripper_steps = int(gripper_steps)          # gripper targets are sent rounded to 1/steps
        self.gripper_poll_every = int(gripper_poll_every)
        self.watchdog_s = float(watchdog_s)            # no command for this long while moving -> stop
        self.verbose = verbose
        self._moving = False
        self._t_cmd = 0.0
        self.watchdog_trips = 0
        self._fake = arm is not None and hasattr(arm, "advance")
        self.arm = arm                                   # the commanding connection
        self._reader = None                              # the feedback connection (real arm only)
        self._latest = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread = None
        self._reader_error = None
        self._last_grip_sent = None
        self._t_next = None
        self.overruns = 0
        self.ticks = 0
        self.feedback_hz = 0.0

    # ------------------------------------------------------------ connection
    def _new_arm(self):
        from sim2real.real_arm import KortexArm
        return KortexArm(self.ip, self.username, self.password)

    def connect(self) -> None:
        if self.arm is None:
            self.arm = self._new_arm()
        if not self._fake:
            self.arm.connect()
        self.arm.check_control()               # raises ArmNotInControl now, not mid-attempt
        if self._fake:
            self._latest = self._convert(self.arm.read(gripper=True))
            return
        self._reader = self._new_arm()
        self._reader.connect()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._read_loop, name="kortex-feedback", daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._latest is None:
            if self._reader_error is not None:
                raise RuntimeError(f"Kortex feedback failed: {self._reader_error}")
            if time.time() - t0 > 3.0:
                raise RuntimeError("no Kortex feedback within 3 s")
            time.sleep(0.01)

    def _read_loop(self) -> None:
        n, grip, t_rate, n_rate = 0, np.nan, time.time(), 0
        while not self._stop_evt.is_set():
            try:
                s = self._reader.read(gripper=False)
                if n % self.gripper_poll_every == 0:
                    g = self._reader.get_gripper()
                    if g is not None and np.isfinite(g):
                        grip = 1.0 - float(g)                # hold last valid reading on transient missed polls
                n += 1
                n_rate += 1
                st = self._convert(s, grip)
                with self._lock:
                    self._latest = st
                if self._moving and time.time() - self._t_cmd > self.watchdog_s:
                    # The control loop stopped sending (hung / crashed) while the arm was moving: Kortex keeps
                    # the last joint speeds until told otherwise.  Try the commanding session (owns control) AND
                    # the reader session (in case self.arm's socket is wedged), and report loudly if neither succeeds.
                    self._moving = False
                    self.watchdog_trips += 1
                    stopped, errs = False, []
                    try:
                        self._reader.stop(quiet=False)
                        stopped = True
                    except Exception as ex:  # noqa: BLE001
                        errs.append(f"reader: {ex}")
                    if self.arm is not None:
                        arm_res = {"ok": False, "err": None}

                        def _stop_cmd():
                            try:
                                self.arm.stop(quiet=False)
                                arm_res["ok"] = True
                            except Exception as ex:  # noqa: BLE001
                                arm_res["err"] = str(ex)

                        th = threading.Thread(target=_stop_cmd, name="kortex-watchdog-stop", daemon=True)
                        th.start()
                        th.join(timeout=0.5)
                        if arm_res["ok"]:
                            stopped = True
                        elif arm_res["err"]:
                            errs.append(f"cmd: {arm_res['err']}")
                        else:
                            errs.append("cmd: stop timed out")
                    if stopped:
                        print(f"  ! WATCHDOG: no command for {self.watchdog_s:.1f} s -- arm stopped", flush=True)
                    else:
                        print(f"  ! WATCHDOG: FAILED to stop arm after {self.watchdog_s:.1f} s ({'; '.join(errs)}) "
                              "-- HIT E-STOP!", flush=True)
                if time.time() - t_rate >= 2.0:
                    self.feedback_hz, t_rate, n_rate = n_rate / (time.time() - t_rate), time.time(), 0
            except Exception as e:  # noqa: BLE001 - report it through read() / connect()
                self._reader_error = str(e).splitlines()[0][:200] if str(e) else type(e).__name__
                time.sleep(0.05)

    @staticmethod
    def _convert(s, grip=None) -> ArmState:
        g = s.gripper if grip is None else grip
        return ArmState(q=np.asarray(s.q, float), dq=np.asarray(s.dq, float),
                        gripper_pos=float(g) if np.isfinite(g) else 1.0,
                        torque=-np.asarray(s.torque, float),          # Kortex sign -> MuJoCo sign
                        t=float(s.t))

    # ----------------------------------------------------------------- loop
    def read(self) -> ArmState:
        if self._fake:
            self._latest = self._convert(self.arm.read(gripper=True))
            return self._latest
        with self._lock:
            st = self._latest
        age = time.time() - st.t
        if age > self.max_feedback_age_s:
            if self.verbose:
                print(f"  ! Kortex feedback is {age * 1000:.0f} ms old"
                      + (f" ({self._reader_error})" if self._reader_error else ""), flush=True)
            n = len(st.q)
            return ArmState(np.full(n, np.nan), np.full(n, np.nan), st.gripper_pos, None, time.time())
        return st

    def command(self, dq: np.ndarray, gripper_open: float, v: np.ndarray | None = None) -> None:
        if v is None:
            raise ValueError("the real arm is velocity-commanded: the controller must supply joint speeds v "
                             "(task.control.actuation: velocity)")
        v = np.asarray(v, float) * self.speed_gain
        if not np.all(np.isfinite(v)):
            self.stop()
            raise ValueError(f"non-finite joint speed command: {v}")
        self.arm.send_joint_speeds(v)
        self._t_cmd = time.time()
        self._moving = bool(np.any(v != 0))
        if np.isfinite(gripper_open):
            g = float(np.round(np.clip(gripper_open, 0, 1) * self.gripper_steps) / self.gripper_steps)
            if self._last_grip_sent is None or g != self._last_grip_sent:
                self.arm.send_gripper(g)
                self._last_grip_sent = g

    def tick(self) -> None:
        self.ticks += 1
        if self._fake:
            self.arm.advance(self.dt)
        now = time.perf_counter()
        if self._t_next is None:
            self._t_next = now + self.dt
        elif now > self._t_next + 0.25 * self.dt:
            self.overruns += 1
            self._t_next = now + self.dt               # don't try to catch up: that would bunch commands
            return
        time.sleep(max(0.0, self._t_next - now))
        self._t_next += self.dt

    def stop(self) -> None:
        self._t_next = None
        self._moving = False
        self._last_grip_sent = None                    # re-send gripper command on the next attempt
        if self.arm is None:
            return
        for attempt in range(3):
            try:
                self.arm.stop(quiet=attempt > 0)
                return
            except Exception as e:  # noqa: BLE001 - keep trying; the e-stop is the backstop
                print(f"  ! stop attempt {attempt + 1} failed: {e}", flush=True)

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._stop_evt.set()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
                self._thread = None
            for a in (self._reader, None if self._fake else self.arm):
                if a is not None:
                    try:
                        a.close()
                    except Exception as e:  # noqa: BLE001
                        print(f"  ! closing a Kortex connection: {e}", flush=True)
            self._reader = None

    def timing_report(self) -> str:
        return (f"{self.ticks} control periods, {self.overruns} overran"
                + (f", feedback {self.feedback_hz:.0f} Hz" if self.feedback_hz else ""))
