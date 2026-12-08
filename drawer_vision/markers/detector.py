"""ArUco detection + per-tag 6-DoF pose with quality checks.

Planar tags have a well-known two-fold pose ambiguity (the tag can appear
tilted towards or away from the camera).  We solve with IPPE_SQUARE, which
returns BOTH solutions, and pick one using (1) reprojection error, (2) an
optional prior orientation (e.g. from the calibrated layout), (3) depth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera.intrinsics import CameraIntrinsics
from ..geometry import Transform, rotation_angle_deg
from .dictionary import get_dictionary, make_detector_params
from .layout import MarkerSpec


@dataclass
class TagDetection:
    id: int
    corners: np.ndarray                 # 4x2 pixel corners (TL, TR, BR, BL)
    spec: MarkerSpec | None = None
    T_cam_tag: Transform | None = None
    reproj_px: float = np.inf
    alt_T_cam_tag: Transform | None = None
    alt_reproj_px: float = np.inf
    ambiguous: bool = False
    side_px: float = 0.0
    view_angle_deg: float = 90.0
    distance_m: float = np.inf
    depth_refined: bool = False
    valid: bool = False
    reject_reason: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def center_px(self) -> np.ndarray:
        return self.corners.mean(0)


class ArucoDetector:
    def __init__(self, dictionary: str, detector_cfg: dict | None, specs: dict[int, MarkerSpec],
                 pose_cfg: dict, quality_cfg: dict):
        self.dictionary = get_dictionary(dictionary)
        self._det = cv2.aruco.ArucoDetector(self.dictionary, make_detector_params(detector_cfg))
        self.specs = specs
        self.pose_cfg = pose_cfg
        self.q = quality_cfg

    # -------------------------------------------------------------- detection
    def detect(self, image: np.ndarray, roi=None) -> list[TagDetection]:
        """``roi`` = (x0, y0, x1, y1) pixels: search only that window (much faster on HD1080); corners are returned
        in full-image pixels."""
        x0 = y0 = 0
        if roi is not None:
            x0, y0, x1, y1 = (int(v) for v in roi)
            image = image[y0:y1, x0:x1]
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._det.detectMarkers(gray)
        if ids is None:
            return []
        out = []
        off = np.array([x0, y0], np.float64)
        for c, i in zip(corners, ids.reshape(-1)):
            out.append(TagDetection(int(i), c.reshape(4, 2).astype(np.float64) + off, self.specs.get(int(i))))
        return out

    # ------------------------------------------------------------------- pose
    def estimate_pose(self, det: TagDetection, intr: CameraIntrinsics,
                      prior_R_cam_tag: np.ndarray | None = None) -> TagDetection:
        if det.spec is None:
            det.reject_reason = "unknown id"
            return det
        obj = det.spec.object_points()
        img = det.corners.reshape(-1, 1, 2)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if n == 0:
            det.reject_reason = "PnP failed"
            return det
        sols = []
        for rv, tv, e in zip(rvecs, tvecs, np.asarray(errs).reshape(-1)):
            rv, tv = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rv.copy(), tv.copy())
            proj, _ = cv2.projectPoints(obj, rv, tv, intr.K, intr.dist)
            err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - det.corners) ** 2, axis=1))))
            sols.append((err, Transform.from_rvec_tvec(rv, tv)))
        sols.sort(key=lambda s: s[0])
        best_err, best = sols[0]
        alt_err, alt = sols[1] if len(sols) > 1 else (np.inf, None)
        ratio = best_err / alt_err if np.isfinite(alt_err) and alt_err > 0 else 0.0
        det.ambiguous = ratio > self.pose_cfg.get("ambiguity_ratio", 0.6)
        if det.ambiguous and prior_R_cam_tag is not None and alt is not None:
            # pick the solution that agrees with what we expect
            if rotation_angle_deg(alt.R, prior_R_cam_tag) < rotation_angle_deg(best.R, prior_R_cam_tag):
                best, alt, best_err, alt_err = alt, best, alt_err, best_err
            det.ambiguous = False
        det.T_cam_tag, det.reproj_px = best, best_err
        det.alt_T_cam_tag, det.alt_reproj_px = alt, alt_err
        self._quality(det)
        return det

    def _quality(self, det: TagDetection) -> None:
        c = det.corners
        det.side_px = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
        t = det.T_cam_tag.t
        det.distance_m = float(np.linalg.norm(t))
        to_cam = -t / max(det.distance_m, 1e-9)
        det.view_angle_deg = float(np.degrees(np.arccos(np.clip(det.T_cam_tag.R[:, 2] @ to_cam, -1, 1))))
        q = self.q
        reasons = []
        if det.reproj_px > q["max_reprojection_px"]:
            reasons.append(f"reproj {det.reproj_px:.2f}px")
        if det.side_px < q["min_side_px"]:
            reasons.append(f"small {det.side_px:.0f}px")
        if det.view_angle_deg > q["max_view_angle_deg"]:
            reasons.append(f"oblique {det.view_angle_deg:.0f}deg")
        if det.distance_m > q["max_distance_m"]:
            reasons.append(f"far {det.distance_m:.2f}m")
        if det.ambiguous:
            reasons.append("pose ambiguous")
        det.valid = not reasons
        det.reject_reason = ", ".join(reasons)

    def detect_and_estimate(self, image, intr: CameraIntrinsics, priors: dict[int, np.ndarray] | None = None, roi=None):
        dets = self.detect(image, roi)
        for d in dets:
            self.estimate_pose(d, intr, (priors or {}).get(d.id))
        return dets
