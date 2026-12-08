"""ArUco detection + pose on images rendered by warping a tag into a virtual camera."""
import cv2
import numpy as np
import pytest

from drawer_vision.camera.intrinsics import CameraIntrinsics
from drawer_vision.geometry import Transform, look_at
from drawer_vision.markers.detector import ArucoDetector
from drawer_vision.markers.dictionary import get_dictionary
from drawer_vision.markers.layout import MarkerSpec

INTR = CameraIntrinsics.from_fov(1920, 1080, 70)
QUALITY = {"max_reprojection_px": 2.0, "min_side_px": 20, "max_view_angle_deg": 75, "max_distance_m": 3.0}
POSE = {"ambiguity_ratio": 0.6}


def render_tag(T_cam_tag: Transform, size=0.07, tag_id=0, dictionary="DICT_4X4_50"):
    d = get_dictionary(dictionary)
    px = 600
    tag = cv2.aruco.generateImageMarker(d, tag_id, px, borderBits=1)
    pad = px // 4
    tex = np.full((px + 2 * pad, px + 2 * pad), 255, np.uint8)
    tex[pad:pad + px, pad:pad + px] = tag
    s = size / 2 * (px + 2 * pad) / px
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
    uv, _ = cv2.projectPoints(T_cam_tag @ obj, np.zeros(3), np.zeros(3), INTR.K, None)
    src = np.float32([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]])
    H = cv2.getPerspectiveTransform(src, np.float32(uv.reshape(-1, 2)))
    bg = np.full((INTR.height, INTR.width), 90, np.uint8)
    warped = cv2.warpPerspective(tex, H, (INTR.width, INTR.height), borderValue=0)
    mask = cv2.warpPerspective(np.full_like(tex, 255), H, (INTR.width, INTR.height))
    img = np.where(mask > 0, warped, bg).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


@pytest.mark.parametrize("cam_pos,dist_tol_mm", [([0, 0, -0.6], 3), ([0.4, 0.2, -0.8], 6), ([0.6, -0.3, -0.7], 10)])
def test_pose_accuracy(cam_pos, dist_tol_mm):
    # tag at origin facing -z of world; camera somewhere in front looking at it
    T_cam_world = look_at(cam_pos, [0, 0, 0], up=(0, -1, 0)).inv()
    T_world_tag = Transform.from_rpy([0, 0, 0], [180, 0, 0])      # tag z towards -world z (towards cameras)
    T_cam_tag = T_cam_world @ T_world_tag
    img = render_tag(T_cam_tag)
    spec = MarkerSpec("t", 0, 0.07, "x", Transform.identity())
    det = ArucoDetector("DICT_4X4_50", {"corner_refinement": "SUBPIX"}, {0: spec}, POSE, QUALITY)
    dets = det.detect_and_estimate(img, INTR, priors={0: T_cam_tag.R})
    assert len(dets) == 1 and dets[0].valid, dets[0].reject_reason if dets else "not detected"
    err = np.linalg.norm(dets[0].T_cam_tag.t - T_cam_tag.t) * 1000
    assert err < dist_tol_mm, err


def test_unknown_id_is_rejected():
    T = look_at([0, 0, -0.5], [0, 0, 0], up=(0, -1, 0)).inv() @ Transform.from_rpy([0, 0, 0], [180, 0, 0])
    img = render_tag(T, tag_id=7)
    det = ArucoDetector("DICT_4X4_50", None, {}, POSE, QUALITY)
    d = det.detect_and_estimate(img, INTR)
    assert len(d) == 1 and not d[0].valid and d[0].reject_reason == "unknown id"


def test_filters_reject_single_outlier():
    from drawer_vision.estimation.filters import GatedEMA
    f = GatedEMA(alpha=1.0, max_jump=0.05, confirm=3)
    for _ in range(5):
        f.update([0, 0, 0])
    assert np.allclose(f.update([0.5, 0, 0]), 0)          # single jump ignored
    f.update([0.5, 0, 0])
    assert np.allclose(f.update([0.5, 0, 0]), [0.5, 0, 0])  # persistent jump accepted
