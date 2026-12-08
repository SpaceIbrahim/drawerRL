"""Calibration solvers on synthetic data with known ground truth."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drawer_vision.calibration.hand_eye import solve_best, solve_eye_to_hand
from drawer_vision.calibration.touch_points import solve_touch_points
from drawer_vision.geometry import Transform, look_at, rotation_angle_deg

T_BASE_CAM = look_at([0.0, -0.6, 0.8], [0.5, 0.0, 0.3])
T_EE_TAG = Transform.from_rpy([0.03, 0.0, 0.08], [0, -90, 0])


def make_hand_eye_samples(n=15, noise_mm=0.0, noise_deg=0.0, seed=0):
    rng = np.random.default_rng(seed)
    A, B = [], []
    for _ in range(n):
        R = Rotation.from_euler("xyz", rng.uniform(-45, 45, 3), degrees=True).as_matrix() @ \
            Rotation.from_euler("y", 90, degrees=True).as_matrix()
        T_base_ee = Transform(R, rng.uniform([0.3, -0.2, 0.2], [0.6, 0.2, 0.5]))
        T_cam_tag = T_BASE_CAM.inv() @ T_base_ee @ T_EE_TAG
        dR = Rotation.from_rotvec(np.radians(rng.normal(0, noise_deg, 3))).as_matrix()
        T_cam_tag = Transform(dR @ T_cam_tag.R, T_cam_tag.t + rng.normal(0, noise_mm / 1000, 3))
        A.append(T_base_ee)
        B.append(T_cam_tag)
    return A, B


@pytest.mark.parametrize("solver", ["TSAI", "PARK", "HORAUD", "DANIILIDIS", "SHAH", "LI", "RAY"])
def test_hand_eye_exact(solver):
    A, B = make_hand_eye_samples()
    r = solve_eye_to_hand(A, B, solver)
    assert np.linalg.norm(r.T_base_cam.t - T_BASE_CAM.t) < 1e-3
    assert rotation_angle_deg(r.T_base_cam.R, T_BASE_CAM.R) < 0.1
    assert np.linalg.norm(r.T_ee_tag.t - T_EE_TAG.t) < 1e-3
    assert r.residual_mm < 1.0


def test_hand_eye_noisy():
    A, B = make_hand_eye_samples(20, noise_mm=1.0, noise_deg=0.3, seed=1)
    r = solve_best(A, B)
    assert np.linalg.norm(r.T_base_cam.t - T_BASE_CAM.t) < 0.006
    assert rotation_angle_deg(r.T_base_cam.R, T_BASE_CAM.R) < 0.6


def test_hand_eye_ray_immune_to_pnp_depth_bias():
    """Systematic PnP distance overestimation (e.g. printed tag 3% small) biases PARK by >15 mm, but RAY is exact."""
    A, B = make_hand_eye_samples(20, noise_mm=0.0, noise_deg=0.0, seed=2)
    B_biased = [Transform(b.R, b.t * 1.03) for b in B]
    r_park = solve_eye_to_hand(A, B_biased, "PARK")
    r_ray = solve_eye_to_hand(A, B_biased, "RAY")
    assert np.linalg.norm(r_park.T_base_cam.t - T_BASE_CAM.t) > 0.015
    assert np.linalg.norm(r_ray.T_base_cam.t - T_BASE_CAM.t) < 1e-3
    assert rotation_angle_deg(r_ray.T_base_cam.R, T_BASE_CAM.R) < 0.05
    assert np.linalg.norm(r_ray.T_ee_tag.t - T_EE_TAG.t) < 1e-3
    assert r_ray.extra["pnp_depth_scale"] == pytest.approx(1.0 / 1.03, abs=1e-3)


def test_touch_points_with_outlier():
    rng = np.random.default_rng(3)
    p_base = rng.uniform([0.2, -0.3, 0.0], [0.7, 0.3, 0.4], (7, 3))
    p_cam = T_BASE_CAM.inv() @ p_base + rng.normal(0, 0.0005, (7, 3))
    p_base_meas = p_base.copy()
    p_base_meas[2] += [0.03, 0, 0]               # one badly touched point
    r = solve_touch_points(p_cam, p_base_meas)
    assert np.linalg.norm(r.T_base_cam.t - T_BASE_CAM.t) < 0.004
    assert r.per_point_mm[2] > 20


def test_touch_points_collinear_rejected():
    p = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], float)
    with pytest.raises(ValueError):
        solve_touch_points(p, p)
