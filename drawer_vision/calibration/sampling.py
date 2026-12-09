"""Grab several frames and average tag poses (reduces pixel noise for calibration)."""
from __future__ import annotations

import numpy as np

from ..camera.base import CameraSource
from ..geometry import Transform, robust_average_transforms
from ..markers.detector import ArucoDetector, TagDetection


def average_tag_pose(camera: CameraSource, detector: ArucoDetector, tag_id: int, n_frames: int,
                     max_tries_factor: int = 4, use_depth: bool = False, depth_shrink: float = 0.7):
    """Returns (T_cam_tag averaged, list of per-frame detections) or (None, []) if not seen enough."""
    from ..estimation.depth import refine_with_depth
    dets: list[TagDetection] = []
    for _ in range(n_frames * max_tries_factor):
        if len(dets) >= n_frames:
            break
        f = camera.read()
        if f is None:
            break
        for d in detector.detect_and_estimate(f.image, f.intrinsics):
            if d.id == tag_id and d.valid:
                if use_depth and f.depth is not None:
                    refine_with_depth(d, f.depth, f.intrinsics, depth_shrink)
                dets.append(d)
    if len(dets) < max(1, n_frames // 2):
        return None, dets
    T, _ = robust_average_transforms([d.T_cam_tag for d in dets])
    return T, dets


def collect_frames(camera: CameraSource, detector: ArucoDetector, n_frames: int):
    """Raw (frame, detections) pairs."""
    out = []
    for _ in range(n_frames):
        f = camera.read()
        if f is None:
            break
        out.append((f, detector.detect_and_estimate(f.image, f.intrinsics)))
    return out


def pose_spread(Ts: list[Transform]) -> tuple[float, float]:
    """Std-dev of translation (mm) and rotation (deg) across samples -- a noise indicator."""
    if len(Ts) < 2:
        return 0.0, 0.0
    from ..geometry import average_transforms, rotation_angle_deg
    m = average_transforms(Ts)
    dt = np.array([np.linalg.norm(T.t - m.t) for T in Ts])
    dr = np.array([rotation_angle_deg(T.R, m.R) for T in Ts])
    return float(np.sqrt(np.mean(dt ** 2)) * 1000), float(np.sqrt(np.mean(dr ** 2)))
