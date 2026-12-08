"""Where the deploy loop gets the drawer state (handle position, axis, opening) from."""
from __future__ import annotations

import abc

import numpy as np

from drawer_vision.estimation.drawer_state import DrawerState
from drawer_vision.geometry import Transform


class DrawerSource(abc.ABC):
    def start(self) -> None: ...

    @abc.abstractmethod
    def get(self, t: float) -> DrawerState: ...

    def stop(self) -> None: ...


def _latency_cfg(pipeline) -> dict:
    return dict((getattr(pipeline, "pcfg", None) or {}).get("latency") or {})


def _clip(pipeline):
    return ((getattr(pipeline, "pcfg", None) or {}).get("opening") or {}).get("clip", (-0.01, 0.35))


class VisionDrawerSource(DrawerSource):
    """The real thing: camera -> ArUco -> drawer state (drawer_vision.pipeline.VisionPipeline), run in the caller's
    thread (rehearsal with the simulated camera)."""

    def __init__(self, pipeline, manage_camera: bool = True):
        self.pipe = pipeline
        self.manage_camera = manage_camera       # False: the caller opens / closes the camera
        self.last_output = None
        lc = _latency_cfg(pipeline)
        self.predict = bool(lc.get("predict", True))
        self.max_predict_s = float(lc.get("max_predict_s", 0.3))

    def start(self) -> None:
        if self.manage_camera:
            self.pipe.camera.open()

    def set_arm_occluders(self, t: float, boxes) -> None:
        """Where the arm is (list of (8, 3) boxes, robot base frame), so its pixels are masked out."""
        if hasattr(self.pipe, "set_occluders"):
            self.pipe.set_occluders(boxes)

    def provenance(self) -> dict:
        return self.pipe.provenance() if hasattr(self.pipe, "provenance") else {}

    def get(self, t: float) -> DrawerState:
        out = self.pipe.step()
        self.last_output = out
        if out is None:
            return DrawerState(t, messages=["camera returned no frame"])
        st = out.state
        dt = t - st.timestamp
        if self.predict and 0.0 < dt < 2.0:          # same clock (sim time or wall time) and a sane gap
            st = st.predicted(dt, self.max_predict_s, _clip(self.pipe))
        return st

    def stop(self) -> None:
        if self.manage_camera:
            self.pipe.camera.close()


class ThreadedVisionDrawerSource(DrawerSource):
    """The real camera in a background thread; ``get()`` returns the newest estimate at once.

    One ZED 2 frame + tag processing takes ~50 ms (HD1080, NEURAL depth, measured 2026-11-19): the whole
    control period.  Run in the loop, it would halve the control rate.

    Latency (audit C3, ~250 ms image -> command on 2026-11-19, training covers 0-100 ms):
      * every estimate is stamped with its image's CAPTURE time (the ZED's image timestamp, wall clock), not the
        time processing finished;
      * ``get()`` predicts it forward to the control time along the drawer axis at the filtered opening rate
        (``pipeline.yaml latency.max_predict_s`` caps the horizon);
      * if the newest image is older than ``max_age_s`` (the camera stalled or the thread died), ``get()`` reports
        the drawer as not seen, so the safety monitor holds and then aborts;
      * ``latency_report()`` gives median / p95 of every stage and of the image age at the moment it is used.
    """

    def __init__(self, pipeline, max_age_s: float = 0.5, history: int = 600):
        import collections
        import threading
        self.pipe = pipeline
        self.max_age_s = float(max_age_s)
        lc = _latency_cfg(pipeline)
        self.predict = bool(lc.get("predict", True))
        self.max_predict_s = float(lc.get("max_predict_s", 0.3))
        self.last_output = None
        self._latest, self._t_capture, self._error = None, 0.0, None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.frames = 0
        self._stats = collections.defaultdict(lambda: collections.deque(maxlen=history))
        self._occl = collections.deque(maxlen=64)      # (wall time, arm boxes)
        self._t_prev_capture = None

    def start(self) -> None:
        import threading
        import time
        if self._thread is not None:
            return
        self.pipe.camera.open()
        try:
            serial = self.pipe.camera.intrinsics.meta.get("serial")
        except (RuntimeError, AttributeError):
            serial = None
        if serial is not None and hasattr(self.pipe, "check_provenance"):
            bad = [p for p in self.pipe.check_provenance(camera_serial=serial)[0] if "camera" in p and "this camera" in p]
            if bad:
                self.pipe.camera.close()
                raise RuntimeError(bad[0])
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="vision", daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._latest is None and time.time() - t0 < 5.0 and self._error is None:
            time.sleep(0.01)

    def set_arm_occluders(self, t: float, boxes) -> None:
        """Called from the control loop with the arm's boxes (robot base frame) at wall time ``t``; the vision thread
        masks the arm out of each image using the boxes closest to that image's capture time."""
        self._occl.append((float(t), boxes))

    def _occluders_at(self, t: float):
        best = None
        for tt, b in list(self._occl):
            if best is None or abs(tt - t) < abs(best[0] - t):
                best = (tt, b)
        return None if best is None or abs(best[0] - t) > 0.5 else best[1]

    @staticmethod
    def capture_time(frame_ts: float, t_read_start: float, t_now: float) -> float:
        """The image's capture time on the wall clock: the camera's own stamp when it is on the wall clock (the ZED SDK
        stamps images in epoch time), else the moment the read started (an upper bound on how fresh it is)."""
        if frame_ts and abs(frame_ts - t_now) < 5.0 and frame_ts <= t_now + 0.01:
            return float(frame_ts)
        return float(t_read_start)

    def _loop(self) -> None:
        import time
        while not self._stop.is_set():
            try:
                t_read = time.time()
                p0 = time.perf_counter()
                if not (hasattr(self.pipe, "process") and hasattr(self.pipe.camera, "read")):
                    out = self.pipe.step()            # a minimal pipeline (tests): no per-stage timing
                    if out is None:
                        continue
                    t_cap = self.capture_time(getattr(out.state, "timestamp", 0.0), t_read, time.time())
                else:
                    f = self.pipe.camera.read()
                    if f is None:
                        continue
                    t_cap = self.capture_time(f.timestamp, t_read, time.time())
                    if hasattr(self.pipe, "set_occluders"):
                        self.pipe.set_occluders(self._occluders_at(t_cap))
                    r = time.perf_counter() - p0
                    out = self.pipe.process(f)
                    out.timings["read"] = r
            except Exception as e:  # noqa: BLE001 - surfaced through get()
                self._error = str(e)[:200]
                time.sleep(0.05)
                continue
            t_done = time.time()
            # the estimator ran on the camera's clock; re-stamp the state with the wall-clock capture time
            out.state.timestamp = t_cap
            with self._lock:
                self._latest, self._t_capture, self.last_output = out.state, t_cap, out
                self.frames += 1
                st = self._stats
                for k, v in (getattr(out, "timings", None) or {}).items():
                    st[k].append(v)
                st["capture_to_estimate"].append(t_done - t_cap)
                if self._t_prev_capture is not None:
                    st["frame_interval"].append(t_cap - self._t_prev_capture)
                self._t_prev_capture = t_cap

    def get(self, t: float) -> DrawerState:
        import time
        now = time.time()
        with self._lock:
            st, t_cap = self._latest, self._t_capture
        if st is None:
            return DrawerState(t, messages=["no camera estimate yet" + (f" ({self._error})" if self._error else "")])
        age = now - t_cap
        with self._lock:
            self._stats["image_age_at_use"].append(age)
        if age > self.max_age_s:
            return DrawerState(t, messages=[f"camera image {age:.2f} s old"
                                            + (f" ({self._error})" if self._error else "")])
        if self.predict:
            st = st.predicted(age, self.max_predict_s, _clip(self.pipe))
        else:
            st = st.predicted(age, 0.0)          # age only
        return st

    def provenance(self) -> dict:
        return self.pipe.provenance() if hasattr(self.pipe, "provenance") else {}

    def latency_report(self) -> dict:
        """{stage: {"median_ms", "p95_ms", "n"}} over the recent history."""
        with self._lock:
            items = {k: list(v) for k, v in self._stats.items()}
        rep = {}
        for k, v in items.items():
            if v:
                a = np.asarray(v) * 1000
                rep[k] = {"median_ms": round(float(np.median(a)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1),
                          "n": len(a)}
        return rep

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.pipe.camera.close()


class GroundTruthDrawerSource(DrawerSource):
    """Simulation only: reads the drawer state straight from the physics (optionally with the
    same noise / bias the policy was trained with).  For fast tests without rendering."""

    def __init__(self, env, noise_std: float = 0.0, bias: np.ndarray | None = None, seed: int = 0):
        self.env = env
        self.noise_std = noise_std
        self.bias = np.zeros(3) if bias is None else np.asarray(bias, float)
        self.rng = np.random.default_rng(seed)
        self.blackout = False          # tests can switch the "camera" off

    def get(self, t: float) -> DrawerState:
        if self.blackout:
            return DrawerState(t, messages=["blackout (test)"])
        e = self.env
        s = e._task_state(e.last_action, e.last_action)
        cab = e.data.body(e.cabinet_body)
        T_world_cab = Transform(cab.xmat.reshape(3, 3).copy(), cab.xpos.copy())
        T_base_cab = Transform(e.base_R.T @ T_world_cab.R, e._w2b(T_world_cab.t))
        return DrawerState(t, valid=True, opening_valid=True, opening_source="ground_truth", age_s=0.0,
                           handle_pos=s["handle_pos"] + self.bias + self.rng.normal(0, self.noise_std, 3),
                           drawer_axis=s["drawer_axis"].copy(), drawer_opening=float(s["drawer_opening"]),
                           T_base_cabinet=T_base_cab)
