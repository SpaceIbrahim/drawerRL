"""The gripper-tag reference (estimator scene_model_gripper, drawer_vision/estimation/gripper_tag.py) and the arm-pose
history that feeds it (drawer_deploy/drawer_source.py ArmPoseHistory)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drawer_deploy.drawer_source import ArmPoseHistory
from drawer_vision.estimation.drawer_state import DrawerState
from drawer_vision.estimation.gripper_tag import GripperTagCorrector
from drawer_vision.geometry import Transform
from drawer_vision.markers.detector import TagDetection

AXIS = np.array([-1.0, 0.0, 0.0])                    # drawer opens toward the robot
HANDLE = np.array([0.60, -0.10, 0.33])
T_TCP_TAG = Transform(Rotation.from_euler("x", 90, degrees=True).as_matrix(), np.array([0.0, -0.035, -0.10]))
T_BASE_CAM = Transform(Rotation.from_euler("xyz", [-130, 0, -150], degrees=True).as_matrix(),
                       np.array([0.06, 0.50, 0.81]))


def _state(shift=None):
    """The camera's drawer estimate; a calibration error shifts it by ``shift`` (= -camera error)."""
    shift = np.zeros(3) if shift is None else shift
    return DrawerState(0.0, valid=True, handle_pos=HANDLE + shift, drawer_axis=AXIS.copy(), drawer_opening=0.0,
                       opening_valid=True)


def _tcp_near_handle(dx=0.05):
    """TCP dx in front of the handle (toward the robot), gripper pointing into the drawer."""
    R = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    return Transform(R, HANDLE + AXIS * dx)


def _seen(T_base_tcp, cam_err=None, flip=False, valid=True):
    """Tag 20 as a camera that is off by ``cam_err`` (robot base frame) would see it."""
    cam_err = np.zeros(3) if cam_err is None else cam_err
    T_tag = T_base_tcp @ T_TCP_TAG
    R = T_tag.R @ (Rotation.from_euler("y", 180, degrees=True).as_matrix() if flip else np.eye(3))
    T_seen_base = Transform(R, T_tag.t - cam_err)
    return TagDetection(20, np.zeros((4, 2)), None, T_BASE_CAM.inv() @ T_seen_base, valid=valid)


def _run(corr, n, T_tcp, cam_err, speed=0.02, shift_drawer=False, **kw):
    """``shift_drawer``: the error also moves the camera's drawer estimate (as a real calibration error does)."""
    out = None
    for _ in range(n):
        corr.set_arm_pose(T_tcp, speed)
        out = corr.apply([_seen(T_tcp, cam_err, **kw)], T_BASE_CAM, _state(-cam_err if shift_drawer else np.zeros(3)))
    return out


def _corr(**cfg):
    return GripperTagCorrector(cfg, T_TCP_TAG, 20, face_offset_m=0.0245)


def test_the_camera_error_along_the_drawer_axis_is_removed_from_the_handle():
    # a calibration error: the camera sees the tag AND the drawer 1 cm too far into the cabinet (+ a little sideways)
    err = np.array([0.010, 0.004, -0.003])           # seen = true - err
    corr = _corr()
    st = _run(corr, 4, _tcp_near_handle(), err, shift_drawer=True)
    assert np.allclose(st.handle_pos, HANDLE - err)  # nothing before min_samples (5)
    st = _run(corr, 3, _tcp_near_handle(), err, shift_drawer=True)
    # along the drawer axis the handle is now where it really is; sideways (axis mode) the camera's estimate stays
    assert (st.handle_pos - HANDLE) @ AXIS == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(st.handle_pos - HANDLE, -(err - (err @ AXIS) * AXIS), atol=1e-9)
    assert st.gripper["established"] and st.gripper["correction_axis_m"] == pytest.approx(err @ AXIS)
    # the face-to-tag distance seen in one image does not depend on the calibration error at all
    st0 = _run(_corr(), 1, _tcp_near_handle(), np.zeros(3), shift_drawer=True)
    assert st.gripper["tag_to_face_cam_m"] == pytest.approx(st0.gripper["tag_to_face_cam_m"])


def test_full_and_off_modes():
    err = np.array([-0.008, 0.005, 0.002])
    st = _run(_corr(correct="full"), 6, _tcp_near_handle(), err, shift_drawer=True)
    assert np.allclose(st.handle_pos, HANDLE)                                    # all three axes corrected
    corr = _corr(correct="off")
    st = _run(corr, 6, _tcp_near_handle(), err)
    assert np.allclose(st.handle_pos, HANDLE) and corr.report()["gap_mm"] == pytest.approx((err * 1000).tolist())


@pytest.mark.parametrize("case", ["far", "fast", "implausible", "flipped", "bad_detection"])
def test_unusable_frames_are_ignored(case):
    T = _tcp_near_handle(0.45 if case == "far" else 0.05)
    err = np.array([0.06, 0, 0]) if case == "implausible" else np.array([-0.01, 0, 0])
    st = _run(_corr(), 8, T, err, speed=0.3 if case == "fast" else 0.02, flip=case == "flipped",
              valid=case != "bad_detection")
    assert np.allclose(st.handle_pos, HANDLE) and not st.gripper["established"]


def test_the_correction_is_capped_and_held_when_the_tag_disappears():
    corr = _corr()
    st = _run(corr, 6, _tcp_near_handle(), np.array([-0.035, 0, 0]))
    assert np.linalg.norm(st.handle_pos - HANDLE) == pytest.approx(0.02)          # max_correction_m
    corr.set_arm_pose(_tcp_near_handle(), 0.02)
    st = corr.apply([], T_BASE_CAM, _state())                                    # tag hidden: keep the correction
    assert np.linalg.norm(st.handle_pos - HANDLE) == pytest.approx(0.02)
    corr.reset()
    assert np.allclose(corr.apply([], T_BASE_CAM, _state()).handle_pos, HANDLE)


def test_an_invalid_drawer_estimate_is_passed_through_unchanged():
    corr = _corr()
    _run(corr, 6, _tcp_near_handle(), np.array([-0.01, 0, 0]))
    bad = DrawerState(0.0, valid=False)
    out = corr.apply([], T_BASE_CAM, bad)
    assert not out.valid and np.all(np.isnan(out.handle_pos))


def test_arm_pose_history_interpolates_to_the_capture_time():
    h = ArmPoseHistory(max_gap_s=0.1)
    R = np.eye(3)
    h.add(1.00, [0.0, 0, 0], R)
    h.add(1.05, [0.01, 0, 0], R)
    T, v = h.at(1.02)
    assert T.t[0] == pytest.approx(0.004) and v == pytest.approx(0.2)
    T, _ = h.at(1.08)                                 # just after the newest tick: nearest
    assert T.t[0] == pytest.approx(0.01)
    assert h.at(1.5) == (None, None)                  # too far from any tick
