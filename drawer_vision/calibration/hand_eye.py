"""Eye-to-hand calibration: static camera, ArUco tag rigidly mounted on the gripper.

For each robot pose i we record
    T_base_ee[i]   from the robot controller (Kortex)
    T_cam_tag[i]   from the camera
and solve for the two unknown constant transforms
    T_base_cam  (what we want)   and   T_ee_tag (where the tag sits on the gripper)
with   T_base_ee[i] @ T_ee_tag == T_base_cam @ T_cam_tag[i].

Collect 12-25 poses with LARGE rotations about different axes (not just
translations) and the tag clearly visible -- rotation diversity is what makes
the problem well conditioned.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import Transform, average_transforms, rotation_angle_deg

_HE = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI, "PARK": cv2.CALIB_HAND_EYE_PARK, "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF, "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
_RWHE = {"SHAH": cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH, "LI": cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI}


@dataclass
class HandEyeResult:
    T_base_cam: Transform
    T_ee_tag: Transform
    residual_mm: float          # RMS of tag position disagreement across samples
    residual_deg: float
    per_sample_mm: np.ndarray
    solver: str


def _split(Ts):
    return [T.R for T in Ts], [T.t.reshape(3, 1) for T in Ts]


def residuals(T_base_ee: list[Transform], T_cam_tag: list[Transform], T_base_cam: Transform, T_ee_tag: Transform):
    """Disagreement between the two ways of computing the tag pose in the base frame."""
    mm, deg = [], []
    for A, B in zip(T_base_ee, T_cam_tag):
        via_robot = A @ T_ee_tag
        via_cam = T_base_cam @ B
        mm.append(np.linalg.norm(via_robot.t - via_cam.t) * 1000)
        deg.append(rotation_angle_deg(via_robot.R, via_cam.R))
    return np.array(mm), np.array(deg)


def solve_eye_to_hand(T_base_ee: list[Transform], T_cam_tag: list[Transform], solver: str = "TSAI") -> HandEyeResult:
    if len(T_base_ee) != len(T_cam_tag) or len(T_base_ee) < 3:
        raise ValueError("need >= 3 matching (robot pose, tag pose) samples")
    solver = solver.upper()
    if solver in _HE:
        # Classic trick for eye-to-hand: feed base->gripper instead of gripper->base;
        # OpenCV's "cam2gripper" output is then cam->base.
        T_ee_base = [T.inv() for T in T_base_ee]
        R_g, t_g = _split(T_ee_base)
        R_t, t_t = _split(T_cam_tag)
        R, t = cv2.calibrateHandEye(R_g, t_g, R_t, t_t, method=_HE[solver])
        T_base_cam = Transform(R, t.reshape(3))
        # tag-on-gripper: average over samples of  T_ee_base @ T_base_cam @ T_cam_tag
        T_ee_tag = average_transforms([Te @ T_base_cam @ Tc for Te, Tc in zip(T_ee_base, T_cam_tag)])
    elif solver in _RWHE:
        # OpenCV form: cTw * wTb = cTg * gTb.  Map c->tag, w->camera, g->ee, b->base:
        #   T_tag_cam * T_cam_base = T_tag_ee * T_ee_base
        R_w2c, t_w2c = _split([T.inv() for T in T_cam_tag])      # T_tag_cam
        R_b2g, t_b2g = _split([T.inv() for T in T_base_ee])      # T_ee_base
        R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(R_w2c, t_w2c, R_b2g, t_b2g, method=_RWHE[solver])
        T_cam_base = Transform(R_b2w, t_b2w.reshape(3))
        T_tag_ee = Transform(R_g2c, t_g2c.reshape(3))
        T_base_cam, T_ee_tag = T_cam_base.inv(), T_tag_ee.inv()
    else:
        raise ValueError(f"unknown hand-eye solver {solver}")
    mm, deg = residuals(T_base_ee, T_cam_tag, T_base_cam, T_ee_tag)
    return HandEyeResult(T_base_cam, T_ee_tag, float(np.sqrt(np.mean(mm ** 2))), float(np.sqrt(np.mean(deg ** 2))),
                         mm, solver)


def solve_best(T_base_ee, T_cam_tag, solvers=("TSAI", "PARK", "HORAUD", "DANIILIDIS", "SHAH")) -> HandEyeResult:
    """Run several solvers, return the one with the lowest residual."""
    results = []
    for s in solvers:
        try:
            r = solve_eye_to_hand(T_base_ee, T_cam_tag, s)
        except (cv2.error, ValueError):     # ValueError: a solver returned a mirrored "rotation" (det -1)
            continue
        if np.linalg.det(r.T_base_cam.R) > 0.99 and np.all(np.isfinite(r.T_base_cam.t)):
            results.append(r)
    if not results:
        raise RuntimeError("all hand-eye solvers failed")
    return min(results, key=lambda r: r.residual_mm)


def position_only_solve(T_base_ee: list[Transform], T_cam_tag: list[Transform], iters: int = 300):
    """Camera pose from tag POSITIONS only (ignores the camera's tag orientations).

    A small tag seen at an angle has two nearly equally good planar poses; the wrong one has the right
    position but a tilt flipped by 60-130 deg (lab 2026-11-19: 6 of 24 samples).  Positions are reliable, so
    solve  T_base_ee[i] @ p == R @ c_i + t  for R, t (camera in base) and p (tag centre in the tool frame) by
    alternating Kabsch / linear least squares.  Returns (T_base_cam, p, per-sample error mm)."""
    c = np.array([T.t for T in T_cam_tag])
    p = np.zeros(3)
    for _ in range(iters):
        P = np.array([A.R @ p + A.t for A in T_base_ee])
        mc, mp = c.mean(0), P.mean(0)
        U, _, Vt = np.linalg.svd((c - mc).T @ (P - mp))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        t = mp - R @ mc
        M = np.vstack([A.R for A in T_base_ee])
        y = np.concatenate([R @ ci + t - A.t for ci, A in zip(c, T_base_ee)])
        p = np.linalg.lstsq(M, y, rcond=None)[0]
    P = np.array([A.R @ p + A.t for A in T_base_ee])
    err = np.linalg.norm(c @ R.T + t - P, axis=1) * 1000
    return Transform(R, t), p, err


def consistent_samples(T_base_ee, T_cam_tag, max_flip_deg: float = 20.0, max_pos_mm: float = 30.0):
    """Indices of samples whose tag orientation and position agree with the position-only solution.
    Drops flipped (ambiguous) tag poses and gross position outliers.  Returns (keep, report lines)."""
    T_bc, _, err = position_only_solve(T_base_ee, T_cam_tag)
    Rs = [A.R.T @ T_bc.R @ B.R for A, B in zip(T_base_ee, T_cam_tag)]       # implied tag-on-tool rotation
    ref = Rs[int(np.argmin([sum(rotation_angle_deg(x, y) for y in Rs) for x in Rs]))]
    dis = np.array([rotation_angle_deg(ref, x) for x in Rs])
    keep = [i for i in range(len(Rs)) if dis[i] < max_flip_deg and err[i] < max_pos_mm]
    lines = [f"position-only solve: camera at {np.round(T_bc.t, 3).tolist()} m, rms {np.sqrt(np.mean(err ** 2)):.1f} mm"]
    flipped = [i + 1 for i in range(len(Rs)) if dis[i] >= max_flip_deg]
    far = [i + 1 for i in range(len(Rs)) if dis[i] < max_flip_deg and err[i] >= max_pos_mm]
    if flipped:
        lines.append(f"dropping samples {flipped}: tag tilt flipped (ambiguous pose; turn the tag more toward the camera)")
    if far:
        lines.append(f"dropping samples {far}: tag position off by > {max_pos_mm:.0f} mm")
    return keep, lines


def rotation_diversity_deg(T_base_ee: list[Transform]) -> float:
    """Largest relative rotation between any two samples (want > 60 deg)."""
    best = 0.0
    for i in range(len(T_base_ee)):
        for j in range(i + 1, len(T_base_ee)):
            best = max(best, rotation_angle_deg(T_base_ee[i].R, T_base_ee[j].R))
    return best
