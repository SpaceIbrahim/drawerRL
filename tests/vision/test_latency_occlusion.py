"""2026-11-23 vision improvements: latency compensation, ROI detection, arm masking, depth scale, provenance."""
import time

import mujoco
import numpy as np
import pytest

from drawer_deploy.drawer_source import ThreadedVisionDrawerSource, VisionDrawerSource
from drawer_vision.estimation.drawer_state import DrawerState
from drawer_vision.estimation.scene_model import OpeningKalman, project
from drawer_vision.geometry import Transform

from .test_scene_model import _frames, _pipe, rendered  # noqa: F401  (module fixture)

AXIS = np.array([-1.0, 0.0, 0.0])


def _moving_state(t, opening=0.10, rate=0.10):
    return DrawerState(t, valid=True, opening_valid=True, drawer_opening=opening, opening_rate=rate,
                       handle_pos=np.array([0.5, 0.0, 0.3]), drawer_axis=AXIS, age_s=0.0)


# ------------------------------------------------------------------------------------------- latency
def test_predicted_moves_the_handle_along_the_axis_and_caps_the_horizon():
    s = _moving_state(0.0)
    p = s.predicted(0.25, max_dt=0.3)
    assert p.drawer_opening == pytest.approx(0.125)
    assert np.allclose(p.handle_pos, [0.5 - 0.025, 0.0, 0.3])
    assert p.age_s == pytest.approx(0.25) and p.predicted_s == pytest.approx(0.25)
    far = s.predicted(1.0, max_dt=0.3)                      # capped at 0.3 s, but the age is reported in full
    assert far.drawer_opening == pytest.approx(0.13) and far.age_s == pytest.approx(1.0)
    held = DrawerState(0.0, valid=True, opening_valid=True, drawer_opening=0.1, opening_rate=0.0,
                       handle_pos=np.zeros(3), drawer_axis=AXIS).predicted(0.2)
    assert held.drawer_opening == 0.1                        # nothing measured this frame: not driven forward
    assert s.drawer_opening == 0.10                          # the original is untouched


class _FakeCam:
    def __init__(self, lag):
        self.lag, self.n = lag, 0

    def open(self):
        pass

    def close(self):
        pass

    def read(self):
        from drawer_vision.camera.base import Frame
        time.sleep(0.01)
        self.n += 1
        return Frame(np.zeros((4, 4, 3), np.uint8), time.time() - self.lag, None, None, self.n)


class _FakePipe:
    """Estimates a drawer opening at 10 cm/s, exactly right at its image's time."""
    pcfg = {"opening": {"clip": [-0.01, 0.35]}, "latency": {"predict": True, "max_predict_s": 0.3}}

    def __init__(self, cam, t0):
        self.camera, self.t0 = cam, t0

    def process(self, f):
        from drawer_vision.pipeline import PipelineOutput
        st = _moving_state(f.timestamp, opening=0.10 * (f.timestamp - self.t0))
        return PipelineOutput(f, [], st, None, "fixed", [], {"detect": 0.001, "estimate": 0.001})

    def step(self):
        return self.process(self.camera.read())


def test_threaded_source_ages_from_capture_and_predicts_to_now():
    t0 = time.time()
    src = ThreadedVisionDrawerSource(_FakePipe(_FakeCam(lag=0.2), t0), max_age_s=0.5)
    src.start()
    try:
        time.sleep(0.15)
        now = time.time()
        st = src.get(now)
        true_now = 0.10 * (now - t0)
        assert st.age_s >= 0.2 - 1e-3                                  # measured from the image, not processing
        assert abs(st.drawer_opening - true_now) < 0.0015              # predicted to the control time
        src.predict = False
        assert abs(src.get(time.time()).drawer_opening - true_now) > 0.015     # without: ~2 cm behind
        rep = src.latency_report()
        assert rep["capture_to_estimate"]["median_ms"] >= 199 and "image_age_at_use" in rep
    finally:
        src.stop()


def test_threaded_source_rejects_a_stale_camera():
    src = ThreadedVisionDrawerSource(_FakePipe(_FakeCam(lag=0.8), time.time()), max_age_s=0.5)
    src.start()
    try:
        st = src.get(time.time())
        assert not st.valid and "old" in st.messages[0]
    finally:
        src.stop()


def test_capture_time_uses_the_camera_stamp_only_on_the_wall_clock():
    now = time.time()
    assert ThreadedVisionDrawerSource.capture_time(now - 0.1, now - 0.05, now) == pytest.approx(now - 0.1)
    assert ThreadedVisionDrawerSource.capture_time(12.3, now - 0.05, now) == pytest.approx(now - 0.05)   # sim clock


def test_sync_source_predicts_on_a_shared_clock_only():
    class P(_FakePipe):
        def step(self):
            return self.process(type("F", (), {"timestamp": 1.0})())
    src = VisionDrawerSource(P(None, 0.0), manage_camera=False)
    assert src.get(1.1).drawer_opening == pytest.approx(0.11)
    assert src.get(1e9).drawer_opening == pytest.approx(0.10)       # clocks disagree: no prediction


# ------------------------------------------------------------------------------- filter (audit H4)
def test_a_consistent_wrong_depth_reading_never_reseats_the_filter():
    kf = OpeningKalman(confirm=3)
    for i in range(10):
        kf.update(0.10, 0.0015, i * 0.05)
    for i in range(10, 20):                                   # the gripper, 8 cm in front, every frame
        assert not kf.update(0.18, 0.004, i * 0.05, can_reset=False, max_innovation=0.04)
    assert kf.value(19 * 0.05) == pytest.approx(0.10, abs=0.002)
    kf2 = OpeningKalman()
    assert kf2.update(0.12, 0.004, 0.0, can_reset=False)      # but depth may start an empty filter


# ----------------------------------------------------------------------------- rendered (sim camera)
def _closed(env):
    env.data.qpos[env.drawer_qadr] = 0.0
    mujoco.mj_forward(env.model, env.data)


def _open(env, s):
    env.data.qpos[env.drawer_qadr] = s
    mujoco.mj_forward(env.model, env.data)


def test_roi_detection_finds_the_same_tags_faster(rendered):  # noqa: F811
    vcfg, env, cam = rendered
    _closed(env)
    pipe = _pipe(rendered)
    pipe.record_reference(6)
    _open(env, 0.08)
    pipe.estimator.reset()
    pipe.pcfg["roi"] = {"enabled": True, "margin_px": 40, "full_frame_every": 1000, "opening_margin_m": 0.06}
    outs = [pipe.step() for _ in range(6)]
    full = [o for o in outs if o.roi is None]
    win = [o for o in outs if o.roi is not None]
    assert full and win, "the first frame searches the whole image, the next ones a window"
    ids = lambda o: sorted(d.id for d in o.detections if d.id in pipe.estimator.model.specs)  # noqa: E731
    assert all(ids(o) == ids(full[0]) for o in win)
    assert abs(win[-1].state.drawer_opening - 0.08) < 0.002
    x0, y0, x1, y1 = win[-1].roi
    H, W = outs[0].frame.image.shape[:2]
    assert (x1 - x0) * (y1 - y0) < 0.5 * W * H


def _face_region(pipe, cam, s):
    """Pixel box of the drawer front at opening s."""
    m = pipe.estimator.model
    hw = m.front_w / 2
    z0, z1 = m.front_z
    face = np.array([[-m.ft - s, -hw, z0], [-m.ft - s, hw, z0], [-m.ft - s, hw, z1], [-m.ft - s, -hw, z1]])
    uv = project(cam.intrinsics, (pipe.T_base_cam.inv() @ pipe.estimator.T_base_cab_ref) @ face)
    return np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)


def test_an_arm_in_front_of_the_drawer_does_not_capture_the_depth_opening(rendered):  # noqa: F811
    """Audit H4: tags hidden, the forearm covering ~75 % of the drawer front 8 cm in front of it.  It must neither
    pull the opening (window + no re-seat) nor be used once masked (min visible face)."""
    vcfg, env, cam = rendered
    _closed(env)
    pipe = _pipe(rendered)
    pipe.record_reference(6)
    s_true = 0.10
    _open(env, s_true)
    pipe.estimator.reset()
    _frames(env, pipe, 4)                                     # tracking with the tags visible
    (u0, v0), (u1, v1) = _face_region(pipe, cam, s_true)
    uc = int(u0 + 0.75 * (u1 - u0))
    read0 = cam.read
    hidden = {t.id for t in pipe.layout.drawer_tags}

    def read_with_arm():
        f = read0()
        d = f.depth.copy()
        d[v0:v1, u0:uc] = d[v0:v1, u0:uc] - 0.08            # a flat "forearm" 8 cm closer to the camera
        f.depth = d
        return f
    cam.read = read_with_arm
    try:
        s = _frames(env, pipe, 10, hide_ids=hidden).state
        assert abs(s.drawer_opening - s_true) < 0.006
        mask = np.zeros(cam.intrinsics.shape if hasattr(cam.intrinsics, "shape") else (1080, 1920), np.uint8)
        mask[max(0, v0 - 5):v1 + 5, max(0, u0 - 5):uc + 5] = 255
        pipe._arm_mask = lambda f: mask
        s = _frames(env, pipe, 6, hide_ids=hidden).state
        assert abs(s.drawer_opening - s_true) < 0.006
        assert pipe.estimator.last_info.get("depth_opening") is None or \
            abs(pipe.estimator.last_info["depth_opening"] - s_true) < 0.008
    finally:
        cam.read = read0
        pipe.__dict__.pop("_arm_mask", None)


def test_depth_scale_error_is_measured_and_undone(rendered):  # noqa: F811
    vcfg, env, cam = rendered
    k0 = cam._depth_scale
    cam._depth_scale = -0.03                                  # depth reads 3 % short
    try:
        hidden = None
        errs = {}
        for corr in (False, True):
            _closed(env)
            pipe = _pipe(rendered)
            pipe.pcfg["scene_model"]["depth_scale_correction"] = corr
            state, stats = pipe.record_reference(8)
            if corr:
                assert state.extra["depth_scale"] == pytest.approx(0.97, abs=0.006)
            hidden = {t.id for t in pipe.layout.drawer_tags}
            _open(env, 0.18)
            pipe.estimator.reset()
            s = _frames(env, pipe, 5, hide_ids=hidden).state
            assert s.opening_source == "depth"
            errs[corr] = abs(s.drawer_opening - 0.18)
        assert errs[True] < 0.003 and errs[True] < errs[False]
    finally:
        cam._depth_scale = k0


def test_arm_boxes_cover_the_gripper_in_the_image(rendered):  # noqa: F811
    from drawer_vision.estimation.occlusion import arm_boxes, occlusion_mask
    vcfg, env, cam = rendered
    boxes = arm_boxes(env)
    mask = occlusion_mask(boxes, cam.T_base_cam_true, cam.intrinsics, (1080, 1920))
    tcp = env._w2b(env.tcp.pos(env.data))
    uv = project(cam.intrinsics, cam.T_base_cam_true.inv() @ tcp[None])[0]
    u, v = np.round(uv).astype(int)
    if 0 <= u < 1920 and 0 <= v < 1080:
        assert mask is not None and mask[v, u] == 255


# ------------------------------------------------------------------------------------------ provenance
def test_provenance_flags_stale_or_mismatched_calibration(tmp_path):
    from drawer_vision.calibration.storage import ExtrinsicsResult, SceneState
    from drawer_vision.config import load_vision_config
    from drawer_vision.pipeline import VisionPipeline
    vcfg = load_vision_config()
    T = Transform(np.eye(3), np.zeros(3))
    ext = ExtrinsicsResult(T, "hand_eye:PARK", 2.0, 0.5, 15, 123, "2026-11-23T10:00:00", {"depth_refined": False})
    sc = SceneState(T, extrinsics_created="2026-11-23T10:00:00", extra={"estimator": "scene_model", "depth_scale": 0.98})
    pipe = VisionPipeline(vcfg, camera=object(), extrinsics=ext, scene_state=sc, load_files=False)
    pipe.pcfg["provenance"]["max_scene_age_h"] = None
    probs, warns = pipe.check_provenance(camera_serial=123)
    assert probs == []
    ext.extra["depth_refined"] = True                         # solved with depth, run time without
    sc.extrinsics_created = "2026-11-19T18:05:19"             # reference from an older calibration
    probs, _ = pipe.check_provenance(camera_serial=456)
    text = " ".join(probs)
    assert "depth-corrected" in text and "not the current one" in text and "this camera is 456" in text
    pipe.pcfg["provenance"]["enforce"] = False
    probs, warns = pipe.check_provenance()
    assert probs == [] and len(warns) >= 2
    prov = pipe.provenance()
    assert prov["extrinsics_depth_refined"] is True and prov["scene_estimator"] == "scene_model"
