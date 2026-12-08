"""Plain-language checks for the lab operator (2026-12-01): placement advice, the calibration check at the handle and
the hand-eye verdict."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drawer_deploy.agents import load_run_env_cfg
from drawer_deploy.placement import describe_placement, load_placement_map, placement_advice
from drawer_vision.calibration.base_markers import describe_handle_shift, handle_shift_from_base_tags
from drawer_vision.calibration.procedures import hand_eye_quality, hand_eye_verdict
from drawer_vision.calibration.storage import ExtrinsicsResult
from drawer_vision.geometry import Transform


@pytest.fixture(scope="module")
def v10():
    cfg = load_run_env_cfg("runs/sac_v10")
    return cfg["task"]["randomization"]["placement"], load_placement_map(cfg)


def P(theta, r, delta, dz=-0.004):
    return {"theta_deg": theta, "r": r, "delta_deg": delta, "dz": dz}


def test_placement_too_close_says_how_far_to_slide(v10):
    pc, m = v10
    ok, lines = placement_advice(P(-11.0, 0.606, -7.9), pc, m)       # 2026-12-01 09:23, refused by the arm map
    assert not ok
    assert "farther from the base" in lines[-1] and "cm" in lines[-1]


def test_placement_turned_too_far_says_which_way_to_turn(v10):
    pc, m = v10
    ok, lines = placement_advice(P(-12.0, 0.677, -17.5), pc, m)      # 2026-12-01 09:20
    assert not ok
    assert "counter-clockwise" in lines[-1]


def test_safe_placement_reports_its_margin(v10):
    pc, m = v10
    ok, lines = placement_advice(P(-11.9, 0.620, -4.9), pc, m)       # 2026-12-01 09:25, accepted
    assert ok
    assert lines[0].startswith("margin before it leaves the safe region")
    assert any("close to the edge" in ln for ln in lines)             # 0.8 cm from the near edge
    ok, lines = placement_advice(P(-11.9, 0.630, 0.0), pc, m)
    assert ok and not any("close to the edge" in ln for ln in lines)


def test_suggested_move_lands_inside(v10):
    pc, m = v10
    for p in (P(-11.0, 0.606, -7.9), P(-12.0, 0.677, -17.5), P(5.0, 0.69, 20.0)):
        ok, lines = placement_advice(p, pc, m)
        assert not ok
        txt = lines[-1]
        r1, d1 = p["r"], p["delta_deg"]
        if "->" in txt:
            import re
            for a, b, unit in re.findall(r"\(([-+\d.]+) -> ([-+\d.]+) (cm|deg)\)", txt):
                if unit == "cm":
                    r1 = float(b) / 100
                else:
                    d1 = float(b)
        assert m.is_safe(r1, d1, p["dz"]), txt


def test_height_out_of_range_is_reported_first(v10):
    pc, m = v10
    ok, lines = placement_advice(P(0.0, 0.63, 0.0, dz=0.05), pc, m)
    assert not ok and len(lines) == 1 and "too high" in lines[0]


def test_describe_placement_uses_left_right_and_turn_words():
    s = describe_placement(P(-12.0, 0.62, -5.0))
    assert "to the robot's right" in s and "clockwise" in s and "62.0 cm" in s


def _cam():
    return Transform(Rotation.from_euler("xyz", [-131, 0, -150], degrees=True).as_matrix(), np.array([0.07, 0.50, 0.81]))


def test_handle_shift_is_zero_when_tag10_agrees():
    T = _cam()
    c = handle_shift_from_base_tags(T, [T, T], np.array([0.6, -0.13, 0.33]), np.array([-0.96, 0.29, 0.0]))
    assert abs(c["along_mm"]) < 1e-6 and abs(c["cam_diff_deg"]) < 1e-6
    assert describe_handle_shift(c)[0] == "OK"


def test_a_few_degrees_of_camera_yaw_move_the_handle_centimetres():
    T = _cam()
    yaw = Transform(Rotation.from_euler("z", 2.95, degrees=True).as_matrix(), np.zeros(3))
    T10 = Transform(yaw.R @ T.R, T.t)                     # turned about the vertical through the camera
    h, ax = np.array([0.607, -0.128, 0.328]), np.array([-0.958, 0.288, 0.0])
    c = handle_shift_from_base_tags(T, [T10], h, ax)
    dist = np.linalg.norm((h - T.t)[:2])
    assert math.hypot(c["along_mm"], c["side_mm"]) == pytest.approx(dist * math.radians(2.95) * 1000, rel=0.05)
    assert abs(c["vert_mm"]) < 1.0                         # yaw leaves the height alone
    st, msg = describe_handle_shift(c)
    assert st == "FAIL" and "TAPE-MEASURE" in msg
    assert f"{c['r_cal_cm']:.1f} cm" in msg and f"{c['r_tag10_cm']:.1f} cm" in msg


def test_handle_shift_toward_robot_warns_about_the_face():
    T = _cam()
    h, ax = np.array([0.607, -0.128, 0.328]), np.array([-0.958, 0.288, 0.0])
    T10 = Transform(T.R, T.t + 0.012 * ax)                 # tag 10 sees the camera 12 mm toward the robot ...
    c = handle_shift_from_base_tags(T, [T10], h, ax)       # ... so the handle 12 mm closer to the robot
    assert c["along_mm"] == pytest.approx(12.0, abs=0.1)
    st, msg = describe_handle_shift(c)
    assert st == "WARN" and "too deep" in msg


def test_handle_check_without_tag10_asks_for_the_tape():
    st, msg = describe_handle_shift(None)
    assert st == "WARN" and "Tape-measure" in msg


def _synthetic_hand_eye(n=20, noise_mm=0.0, seed=0):
    rng = np.random.default_rng(seed)
    T_bc = _cam()
    T_et = Transform(Rotation.from_euler("xyz", [-30, 89, -109], degrees=True).as_matrix(), np.array([0.004, -0.036, -0.09]))
    A, B = [], []
    for _ in range(n):
        R = Rotation.from_euler("xyz", rng.uniform(-40, 40, 3), degrees=True) * Rotation.from_euler("y", 90, degrees=True)
        Ta = Transform(R.as_matrix(), np.array([rng.uniform(0.3, 0.55), rng.uniform(-0.3, 0.3), rng.uniform(0.25, 0.6)]))
        Tb = T_bc.inv() @ Ta @ T_et
        Tb = Transform(Tb.R, Tb.t + rng.normal(0, noise_mm / 1000, 3))
        A.append(Ta)
        B.append(Tb)
    return A, B


def test_hand_eye_quality_and_verdict_on_clean_data():
    A, B = _synthetic_hand_eye()
    q = hand_eye_quality(A, B, "PARK", handle=np.array([0.5, -0.1, 0.35]))
    assert q["loo_rms_mm"] < 0.5 and q["near_bias_mm"] < 0.5
    ext = ExtrinsicsResult(_cam(), "hand_eye:PARK", 0.3, 0.05, len(A), extra={"quality": q})
    verdict, lines = hand_eye_verdict(ext, None, handle_known=False)
    assert verdict == "GOOD" and lines[0].startswith("VERDICT: GOOD")


def test_hand_eye_verdict_flags_a_bad_tag10_check():
    A, B = _synthetic_hand_eye()
    q = hand_eye_quality(A, B, "PARK", handle=np.array([0.5, -0.1, 0.35]))
    ext = ExtrinsicsResult(_cam(), "hand_eye:PARK", 0.3, 0.05, len(A), extra={"quality": q})
    bad = {"cam_diff_mm": 13.6, "cam_diff_deg": 2.95, "along_mm": 27.0, "side_mm": 5.0, "vert_mm": 1.0,
           "r_cal_cm": 62.0, "r_tag10_cm": 59.4, "n": 10}
    verdict, lines = hand_eye_verdict(ext, bad, handle_known=True)
    assert verdict == "REDO" and any("TAPE-MEASURE" in ln for ln in lines)


def test_hand_eye_verdict_says_redo_for_a_large_residual():
    A, B = _synthetic_hand_eye(noise_mm=12.0)
    q = hand_eye_quality(A, B, "PARK")
    ext = ExtrinsicsResult(_cam(), "hand_eye:PARK", 12.0, 1.0, len(A), extra={"quality": q})
    verdict, lines = hand_eye_verdict(ext, None, handle_known=False)
    assert verdict == "REDO" and any(ln.strip().startswith("[REDO  ] consistency") for ln in lines)
