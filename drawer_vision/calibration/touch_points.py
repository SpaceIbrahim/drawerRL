"""Extrinsics from touched points: jog the robot TCP onto points the camera can
also measure (tag centres or corners) and record both positions.

With >= 3 non-collinear point pairs a rigid transform is solved (Kabsch).
Use 4-8 points spread over the workspace, at different heights if possible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import Transform, kabsch


@dataclass
class TouchResult:
    T_base_cam: Transform
    residual_mm: float
    per_point_mm: np.ndarray


def solve_touch_points(p_cam: np.ndarray, p_base: np.ndarray, ransac_thresh_mm: float | None = 10.0) -> TouchResult:
    p_cam, p_base = np.asarray(p_cam, float), np.asarray(p_base, float)
    if len(p_cam) < 3:
        raise ValueError("need at least 3 touched points")
    if np.linalg.matrix_rank(p_cam - p_cam.mean(0), tol=1e-3) < 2:
        raise ValueError("touched points are (nearly) collinear")
    T = kabsch(p_cam, p_base)
    err = np.linalg.norm(T @ p_cam - p_base, axis=1) * 1000
    if ransac_thresh_mm and len(p_cam) >= 5 and err.max() > ransac_thresh_mm:
        keep = err < ransac_thresh_mm
        if keep.sum() >= 3:
            T = kabsch(p_cam[keep], p_base[keep])
            err = np.linalg.norm(T @ p_cam - p_base, axis=1) * 1000
    return TouchResult(T, float(np.sqrt(np.mean(err ** 2))), err)
