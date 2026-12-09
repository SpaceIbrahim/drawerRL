"""Drawing helpers for live views and saved debug images."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera.intrinsics import CameraIntrinsics
from ..geometry import Transform

GREEN, RED, YELLOW, CYAN, WHITE, MAGENTA = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 200, 0), (255, 255, 255), (255, 0, 255)


def project(points_cam: np.ndarray, intr: CameraIntrinsics):
    P = np.atleast_2d(points_cam).astype(float)
    if np.any(P[:, 2] <= 0.01):
        return None
    uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), intr.K, intr.dist)
    return uv.reshape(-1, 2)


def draw_frame_axes(img, T_cam_x: Transform, intr: CameraIntrinsics, length=0.05, thickness=2, label=None):
    pts = T_cam_x @ np.array([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]], float)
    uv = project(pts, intr)
    if uv is None:
        return
    o = tuple(np.int32(uv[0]))
    for k, col in zip(range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):   # x red, y green, z blue (BGR)
        cv2.line(img, o, tuple(np.int32(uv[k])), col, thickness, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (o[0] + 5, o[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)


def draw_detections(img, dets, intr: CameraIntrinsics, axis_len=0.04, show_text=True):
    for d in dets:
        col = GREEN if d.valid else RED
        cv2.polylines(img, [np.int32(d.corners)], True, col, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(d.corners[0])), 4, YELLOW, -1)      # top-left corner
        if d.T_cam_tag is not None:
            draw_frame_axes(img, d.T_cam_tag, intr, axis_len)
        if show_text:
            name = d.spec.name if d.spec else "?"
            txt = f"id{d.id} {name}"
            if d.T_cam_tag is not None:
                txt += f" {d.distance_m:.2f}m {d.view_angle_deg:.0f}deg {d.reproj_px:.2f}px"
            if not d.valid and d.reject_reason:
                txt += f" [{d.reject_reason}]"
            c = np.int32(d.corners.max(0))
            cv2.putText(img, txt, (int(d.corners[:, 0].min()), c[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        col, 1, cv2.LINE_AA)


def draw_drawer_state(img, state, T_base_cam: Transform | None, intr: CameraIntrinsics, show_base=True):
    if T_base_cam is None:
        return
    T_cam_base = T_base_cam.inv()
    if show_base:
        draw_frame_axes(img, T_cam_base, intr, 0.10, 2, "robot base")
    if state is not None and np.all(np.isfinite(state.handle_pos)):
        h = T_cam_base @ state.handle_pos
        tip = T_cam_base @ (state.handle_pos + 0.10 * state.drawer_axis)
        uv = project(np.vstack([h, tip]), intr)
        if uv is not None:
            col = MAGENTA if state.valid else (128, 128, 128)
            cv2.circle(img, tuple(np.int32(uv[0])), 6, col, -1)
            cv2.arrowedLine(img, tuple(np.int32(uv[0])), tuple(np.int32(uv[1])), col, 2, cv2.LINE_AA, tipLength=0.2)


def draw_hud(img, lines: list[str], origin=(10, 22), color=WHITE):
    x, y = origin
    for i, line in enumerate(lines):
        yy = y + 20 * i
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def state_lines(out) -> list[str]:
    s = out.state
    lines = [f"extrinsics: {out.extrinsics_source}"]
    if np.all(np.isfinite(s.handle_pos)):
        lines.append("handle (base) [m]: " + " ".join(f"{v:+.3f}" for v in s.handle_pos))
        lines.append("axis: " + " ".join(f"{v:+.2f}" for v in s.drawer_axis))
    if s.opening_valid:
        lines.append(f"opening: {s.drawer_opening * 100:.1f} cm  ({s.opening_source})")
    lines.append(f"state: {'VALID' if s.valid else 'INVALID'}  tags={s.tags_used}  age={s.age_s:.2f}s")
    tm = getattr(out, "timings", None) or {}
    if tm:
        lines.append("ms: " + "  ".join(f"{k} {v * 1000:.0f}" for k, v in tm.items())
                     + ("  (tag window)" if getattr(out, "roi", None) is not None else "  (whole image)"))
    lines += s.messages + out.notes
    return lines


def render_output(out, pcfg_display: dict) -> np.ndarray:
    img = out.frame.image.copy()
    intr = out.frame.intrinsics
    mask = getattr(out, "arm_mask", None)
    if mask is not None:                               # the arm, as masked out of the estimate: tinted
        m = mask > 0
        img[m] = (0.6 * img[m] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
    roi = getattr(out, "roi", None)
    if roi is not None:                                # where the tags were searched
        cv2.rectangle(img, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), (0, 200, 255), 1)
    draw_detections(img, out.detections, intr, pcfg_display.get("axis_length_m", 0.05),
                    pcfg_display.get("show_quality_text", True))
    draw_drawer_state(img, out.state, out.T_base_cam, intr, pcfg_display.get("show_base_frame", True))
    draw_hud(img, state_lines(out))
    return img
