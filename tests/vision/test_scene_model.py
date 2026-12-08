"""v9 vision: static cabinet model + one-number opening tracker (drawer_vision/estimation/scene_model.py)."""
import math

import mujoco
import numpy as np
import pytest

from drawer_vision.camera.intrinsics import CameraIntrinsics
from drawer_vision.config import load_vision_config
from drawer_vision.estimation.scene_model import (CabinetModel, OpeningKalman, fit_cabinet_frame, opening_from_tags,
                                                  project, upright, yaw_of)
from drawer_vision.geometry import look_at
from drawer_vision.markers.detector import ArucoDetector, TagDetection
from drawer_vision.markers.layout import MarkerLayout


# ------------------------------------------------------------------------------------------------ filter
def test_kalman_rejects_an_outlier_but_accepts_a_real_jump():
    kf = OpeningKalman(accel_sigma=2.0, gate=4.0, confirm=3)
    t = 0.0
    for _ in range(10):
        kf.update(0.10, 0.0015, t)
        t += 0.05
    assert not kf.update(0.30, 0.0015, t)                  # one wild reading: ignored
    assert kf.value(t) == pytest.approx(0.10, abs=0.002)
    for _ in range(3):                                     # ... but three consistent ones: the drawer really moved
        t += 0.05
        kf.update(0.22, 0.0015, t)
    assert kf.value(t) == pytest.approx(0.22, abs=0.003)


def test_kalman_tracks_a_moving_drawer_and_extrapolates_a_little():
    kf = OpeningKalman(max_extrapolate_s=0.1)
    for i in range(40):
        kf.update(0.10 * i * 0.05, 0.001, i * 0.05)        # 10 cm/s
    t = 39 * 0.05
    assert kf.value(t) == pytest.approx(0.195, abs=0.003)
    assert kf.value(t + 0.05) == pytest.approx(0.200, abs=0.003)
    assert kf.value(t + 5.0) == pytest.approx(kf.value(t + 0.1))      # never more than max_extrapolate_s ahead


# ------------------------------------------------------------------------------------- synthetic geometry
@pytest.fixture(scope="module")
def synth():
    vcfg = load_vision_config()
    L = MarkerLayout.from_config(vcfg)
    model = CabinetModel(L, vcfg["env"]["drawer"])
    det = ArucoDetector(L.dictionary, vcfg["markers"].get("detector"), L.by_id, vcfg["pipeline"]["pose"],
                        vcfg["pipeline"]["quality"])
    intr = CameraIntrinsics.from_fov(1920, 1080, 54.0)
    T_cab = upright(0.50, 0.30, -0.05, math.radians(52.0))      # a drawer to the robot's front-left
    handle = T_cab @ model.handle_closed
    T_base_cam = look_at(handle + np.array([-0.35, -0.55, 0.55]), handle)
    return vcfg, L, model, det, intr, T_cab, T_base_cam


def _detections(synth, opening, noise_px=0.0, rng=None, shift_tag=None):
    vcfg, L, model, det, intr, T_cab, T_base_cam = synth
    T_cam_base = T_base_cam.inv()
    out = []
    for spec in list(L.drawer_tags) + list(L.cabinet_tags):
        uv = project(intr, T_cam_base @ (T_cab @ model.tag_corners(spec, opening)))
        if noise_px:
            uv = uv + rng.normal(0, noise_px, uv.shape)
        if spec.id == shift_tag:
            uv = uv + 15.0                                         # a false / wrong detection
        d = TagDetection(spec.id, uv, spec)
        det.estimate_pose(d, intr)
        out.append(d)
    return out


def test_upright_fit_recovers_the_cabinet(synth):
    vcfg, L, model, det, intr, T_cab, T_base_cam = synth
    dets = _detections(synth, 0.0, noise_px=0.3, rng=np.random.default_rng(0))
    fit = fit_cabinet_frame(dets, intr, T_base_cam, model, 0.0)
    assert fit.ok and fit.rms_px < 1.0
    assert np.linalg.norm(fit.T_base_cab.t - T_cab.t) < 0.002
    assert abs(math.degrees(yaw_of(fit.T_base_cab) - yaw_of(T_cab))) < 0.15


def test_opening_from_tags_is_exact_and_ignores_one_bad_tag(synth):
    vcfg, L, model, det, intr, T_cab, T_base_cam = synth
    for opening in (0.0, 0.08, 0.17):
        s, rms, n = opening_from_tags(_detections(synth, opening), intr, T_base_cam, T_cab, model, 0.0)
        assert s == pytest.approx(opening, abs=2e-4) and rms < 0.1
    s, rms, n = opening_from_tags(_detections(synth, 0.12, shift_tag=L.drawer_tags[0].id), intr, T_base_cam, T_cab,
                                  model, 0.0)
    assert s == pytest.approx(0.12, abs=5e-4) and n == 4 * (len(L.drawer_tags) - 1)


# ----------------------------------------------------------------------------------- rendered, end to end
@pytest.fixture(scope="module")
def rendered():
    from drawer_rl.config import apply_overrides
    from drawer_rl.env import DrawerEnv
    from drawer_vision.camera.mujoco_sim import MujocoCamera, add_vision_assets
    vcfg = load_vision_config()
    vcfg["env"] = apply_overrides(vcfg["env"], ["task.randomization.validate_reachability=false",
                                                "task.randomization.handle_geometry={}"])
    env = DrawerEnv(cfg=vcfg["env"], spec_hook=lambda s: add_vision_assets(s, vcfg))
    env.reset(seed=0, options={"placement": {"theta_deg": 25.0, "r": 0.60, "delta_deg": 10.0, "dz": 0.0}})
    env.data.qpos[env.arm_qadr] = [0.0, -0.9, 2.3, 0.0, -0.6, 0.0]       # arm out of the way
    mujoco.mj_forward(env.model, env.data)
    cam = MujocoCamera(vcfg, env=env, seed=1)
    h = env.closed_handle_pos()
    cam.set_camera_pose(h + np.array([-0.55, -0.45, 0.55]), h)
    cam.open()
    yield vcfg, env, cam
    cam.close()


def _pipe(rendered, calib_err=True):
    from scipy.spatial.transform import Rotation

    from drawer_vision.geometry import Transform
    from drawer_vision.pipeline import VisionPipeline
    vcfg, env, cam = rendered
    T = cam.T_base_cam_true
    if calib_err:                                    # a camera calibrated 3 mm / 0.3 deg off, as in the lab
        T = Transform(Rotation.from_rotvec(np.radians([0.2, -0.2, 0.1])).as_matrix() @ T.R, T.t + [0.002, -0.002, 0.001])
    return VisionPipeline(vcfg, camera=cam, extrinsics=T, load_files=False)


def _frames(env, pipe, n, hide_ids=()):
    det = pipe.detector.detect_and_estimate
    if hide_ids:
        pipe.detector.detect_and_estimate = lambda *a, **k: [x for x in det(*a, **k) if x.id not in hide_ids]
    out = None
    try:
        for _ in range(n):
            env.data.time += 0.05
            out = pipe.step()
    finally:
        pipe.detector.detect_and_estimate = det
    return out


def test_scene_model_tracks_the_opening(rendered):
    vcfg, env, cam = rendered
    env.data.qpos[env.drawer_qadr] = 0.0
    mujoco.mj_forward(env.model, env.data)
    pipe = _pipe(rendered)
    state, stats = pipe.record_reference(8)
    assert state is not None and stats["n_inliers"] >= 6 and stats["spread_mm"] < 1.0
    for opening in (0.06, 0.14):
        env.data.qpos[env.drawer_qadr] = opening
        mujoco.mj_forward(env.model, env.data)
        pipe.estimator.reset()
        s = _frames(env, pipe, 4).state
        gt = cam.ground_truth()
        assert s.valid and s.opening_valid and "tags" in s.opening_source
        assert abs(s.drawer_opening - opening) < 0.0015
        assert np.degrees(np.arccos(np.clip(s.drawer_axis @ gt["drawer_axis"], -1, 1))) < 0.5
        assert np.linalg.norm(s.handle_pos - gt["handle_pos"]) < 0.010          # calibration error dominates


def test_depth_carries_the_opening_when_every_drawer_tag_is_hidden(rendered):
    vcfg, env, cam = rendered
    env.data.qpos[env.drawer_qadr] = 0.0
    mujoco.mj_forward(env.model, env.data)
    pipe = _pipe(rendered)
    pipe.record_reference(8)
    hidden = {t.id for t in pipe.layout.drawer_tags}
    env.data.qpos[env.drawer_qadr] = 0.11
    mujoco.mj_forward(env.model, env.data)
    pipe.estimator.reset()
    s = _frames(env, pipe, 5, hide_ids=hidden).state
    assert s.valid and s.opening_source == "depth"
    assert abs(s.drawer_opening - 0.11) < 0.006


def test_a_cabinet_that_slid_is_flagged(rendered):
    vcfg, env, cam = rendered
    env.data.qpos[env.drawer_qadr] = 0.0
    mujoco.mj_forward(env.model, env.data)
    pipe = _pipe(rendered, calib_err=False)
    pipe.record_reference(8)
    m = env.model
    pos0 = m.body_pos[env.cabinet_body].copy()
    try:
        m.body_pos[env.cabinet_body] = pos0 + [0.0, 0.02, 0.0]         # pushed 2 cm sideways (lab: 1.6-1.7 cm)
        mujoco.mj_forward(m, env.data)
        s = _frames(env, pipe, 8).state
        assert s.cabinet_moved and not s.valid
        assert any("MOVED" in msg for msg in s.messages)
    finally:
        m.body_pos[env.cabinet_body] = pos0
        mujoco.mj_forward(m, env.data)


def test_a_slightly_twisted_open_drawer_is_still_measured(rendered):
    """Lab 2026-11-25: a drawer pulled 10 cm out sat ~0.7-0.9 deg twisted in its runners; its tags were 3.4 px off a
    straight slide and the old rule called that "the cabinet MOVED" (no opening at all).  With the cabinet tags in view
    the drawer is still measured; without them, the strict old rule still flags it."""
    from scipy.spatial.transform import Rotation
    vcfg, env, cam = rendered
    m = env.model
    env.data.qpos[env.drawer_qadr] = 0.0
    mujoco.mj_forward(m, env.data)
    pipe = _pipe(rendered, calib_err=False)
    pipe.record_reference(8)
    db = env.drawer_body
    q0 = m.body_quat[db].copy()
    try:
        # 0.3 deg each way: ~3.9 px here (camera ~0.9 m away), like the lab's 3.4 px at 1 m
        tw = Rotation.from_euler("xyz", [0.3, -0.3, 0.3], degrees=True).as_quat()      # x, y, z, w
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, q0, np.array([tw[3], tw[0], tw[1], tw[2]]))
        m.body_quat[db] = q
        env.data.qpos[env.drawer_qadr] = 0.10
        mujoco.mj_forward(m, env.data)
        pipe.estimator.reset()
        s = _frames(env, pipe, 8).state
        rms = pipe.estimator.last_info.get("tag_rms_px")
        assert rms is not None and rms > float(vcfg["pipeline"]["scene_model"]["max_rms_px"])   # really misfits
        assert s.valid and not s.cabinet_moved and "tags" in s.opening_source
        assert abs(s.drawer_opening - 0.10) < 0.008
        pipe.estimator.reset()                       # the cabinet tags hidden: the old strict rule applies
        s = _frames(env, pipe, 8, hide_ids={t.id for t in pipe.layout.cabinet_tags}).state
        assert s.cabinet_moved and not s.valid
    finally:
        m.body_quat[db] = q0
        env.data.qpos[env.drawer_qadr] = 0.0
        mujoco.mj_forward(m, env.data)
