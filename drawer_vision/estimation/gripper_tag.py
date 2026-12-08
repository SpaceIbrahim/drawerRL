"""The gripper tag (id 20) as a moving reference next to the handle (``estimator: scene_model_gripper``).

The arm knows where tag 20 is from its joint angles (forward kinematics plus the tag's fitted offset on the hand,
``calibration/gripper_tag.yaml`` from scripts/vision/fit_gripper_tag.py).  The camera sees the tag AND the drawer front
in the same image.  So, in every frame where the tag is seen near the handle:

    distance tag -> drawer face, seen by the camera:   d_cam = (p_tag_seen - p_face) . axis
    the face then lies d_cam behind where the ARM says the tag is, along the drawer axis
    correction of the face (and handle) along the axis = (p_tag_arm - p_tag_seen) . axis

i.e. the camera's own error at that spot ("gap" = arm minus camera) is measured on the tag and removed from the handle.
A calibration error moves the camera's picture of the tag and of the handle by nearly the same amount (they are
~10 cm apart, at the same distance from the camera), so the face-to-tag distance stays right even when both absolute
positions are off.  This is what made the fingertips touch the face on 2026-11-25 (handle estimate ~1 cm too far).

Safeguards: only frames where the tag is close to the handle (the error is local), the hand is slow (timing), the
seen orientation agrees with the arm (no flipped PnP solution) and the gap is plausible; the median of the last frames;
nothing before ``min_samples``; the correction is capped.  Once established it is held (the camera error does not
change during a run), also while the tag is hidden.
"""
from __future__ import annotations

import copy
from collections import Counter, deque

import numpy as np

from ..geometry import Transform

DEFAULTS = {"correct": "axis", "max_range_m": 0.30, "max_speed_mps": 0.10, "max_gap_m": 0.04, "max_rot_deg": 20.0,
            "window": 15, "min_samples": 5, "max_correction_m": 0.02}


def _rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class GripperTagCorrector:
    def __init__(self, cfg: dict | None, T_tcp_tag: Transform | None, tag_id: int, face_offset_m: float):
        """``face_offset_m``: how far the handle bar's centre sits in front of the drawer face (drawer.yaml)."""
        self.c = {**DEFAULTS, **(cfg or {})}
        if self.c["correct"] is False or self.c["correct"] is None:     # YAML reads a bare `off` (also on the command
            self.c["correct"] = "off"                                    # line: --vision-set ...correct=off) as False
        if self.c["correct"] not in ("axis", "full", "off"):
            raise ValueError(f"gripper_tag.correct must be axis | full | off, not {self.c['correct']!r}")
        self.T_tcp_tag = T_tcp_tag
        self.tag_id = int(tag_id)
        self.face_offset = float(face_offset_m)
        self.reset()

    def reset(self) -> None:
        self._gaps: deque = deque(maxlen=int(self.c["window"]))
        self.gap_est: np.ndarray | None = None
        self._T_base_tcp, self._speed = None, None
        self.n_frames = self.n_seen = self.n_used = 0
        self.rejects: Counter = Counter()
        self.first_gap = None            # the first gap seen anywhere (at the start pose: a calibration check)
        self.last: dict = {}

    # ------------------------------------------------------------------ inputs
    def set_arm_pose(self, T_base_tcp: Transform | None, speed: float | None = None) -> None:
        """The TCP pose (robot base frame) at the CAPTURE time of the next image, and the hand's speed (m/s)."""
        self._T_base_tcp, self._speed = T_base_tcp, speed

    def predicted_tag(self) -> Transform | None:
        if self._T_base_tcp is None or self.T_tcp_tag is None:
            return None
        return self._T_base_tcp @ self.T_tcp_tag

    # ------------------------------------------------------------------- step
    def apply(self, dets, T_base_cam: Transform, state):
        """Measure on this frame's tag 20 detection and return ``state`` with the handle corrected (a copy)."""
        self.n_frames += 1
        info = {"seen": False, "used": False, "reason": ""}
        pred = self.predicted_tag()
        det = next((d for d in dets if d.id == self.tag_id and d.T_cam_tag is not None), None)
        ok_state = bool(getattr(state, "valid", False)) and np.all(np.isfinite(state.handle_pos)) \
            and np.all(np.isfinite(state.drawer_axis))
        def why(cat: str, text: str) -> None:
            info["reason"], info["cat"] = text, cat

        if self.T_tcp_tag is None:
            why("no_offset", "no tag offset")
        elif pred is None:
            why("no_arm_pose", "no arm pose for this image")
        elif det is None:
            why("not_seen", "tag 20 not seen")
        elif not det.valid:
            why("bad_detection", f"tag 20 rejected: {det.reject_reason}")
        else:
            T_seen = T_base_cam @ det.T_cam_tag
            gap = pred.t - T_seen.t                               # the camera's error at the tag (arm minus camera)
            rot = _rot_deg(pred.R, T_seen.R)
            self.n_seen += 1
            info.update(seen=True, gap=gap, rot_deg=rot)
            if self.first_gap is None and rot <= self.c["max_rot_deg"]:
                self.first_gap = {"gap_mm": np.round(gap * 1000, 1).tolist(), "tcp": np.round(self._T_base_tcp.t, 3).tolist()}
            if not ok_state:
                why("no_drawer", "no valid drawer estimate")
            else:
                n = state.drawer_axis / np.linalg.norm(state.drawer_axis)
                face = state.handle_pos - self.face_offset * n
                info["tag_to_face_cam_m"] = float((T_seen.t - face) @ n)      # both seen in the same image
                info["tag_to_face_arm_m"] = float((pred.t - face) @ n)        # arm's tag vs camera's face
                dist = float(np.linalg.norm(pred.t - state.handle_pos))
                if dist > self.c["max_range_m"]:
                    why("far", f"tag {dist:.2f} m from the handle")
                elif self._speed is not None and self._speed > self.c["max_speed_mps"]:
                    why("fast", f"hand moving {self._speed:.2f} m/s")
                elif np.linalg.norm(gap) > self.c["max_gap_m"]:
                    why("gap", f"gap {np.linalg.norm(gap) * 1000:.0f} mm implausible")
                elif rot > self.c["max_rot_deg"]:
                    why("orientation", f"tag orientation off by {rot:.0f} deg")
                else:
                    self._gaps.append(gap)
                    self.n_used += 1
                    info["used"] = True
                    if len(self._gaps) >= int(self.c["min_samples"]):
                        self.gap_est = np.median(np.array(self._gaps), axis=0)
        if info["reason"]:
            self.rejects[info["cat"]] += 1
        out = self._corrected(state, info)
        self.last = info
        return out

    def _corrected(self, state, info: dict):
        st = copy.copy(state)
        st.messages = list(state.messages)
        delta = np.zeros(3)
        if self.gap_est is not None and self.c["correct"] != "off" and np.all(np.isfinite(state.drawer_axis)):
            if self.c["correct"] == "axis":
                n = state.drawer_axis / np.linalg.norm(state.drawer_axis)
                delta = float(self.gap_est @ n) * n
            else:
                delta = self.gap_est.copy()
            norm = float(np.linalg.norm(delta))
            if norm > self.c["max_correction_m"]:
                delta *= self.c["max_correction_m"] / norm
                info["capped"] = True
        if np.any(delta) and np.all(np.isfinite(state.handle_pos)):
            st.handle_pos = state.handle_pos + delta
            for k in ("T_base_front", "T_base_cabinet"):
                T = getattr(state, k, None)
                if T is not None:
                    setattr(st, k, Transform(T.R, T.t + delta))
        info["delta"] = delta
        st.gripper = {"correction_m": delta.tolist(),
                      "correction_axis_m": float(delta @ (state.drawer_axis / np.linalg.norm(state.drawer_axis)))
                      if np.all(np.isfinite(state.drawer_axis)) else 0.0,
                      "established": self.gap_est is not None, "n_used": self.n_used, "used_now": info["used"],
                      "tag_to_face_cam_m": info.get("tag_to_face_cam_m"), "reason": info["reason"]}
        return st

    # ----------------------------------------------------------------- report
    def report(self) -> dict:
        """Summary for the run log."""
        out = {"frames": self.n_frames, "tag_seen": self.n_seen, "used": self.n_used, "mode": self.c["correct"],
               "first_gap": self.first_gap, "rejects": dict(self.rejects.most_common(8))}
        if self.gap_est is not None:
            out["gap_mm"] = np.round(self.gap_est * 1000, 1).tolist()
            d = self.last.get("delta")
            if d is not None:
                out["correction_mm"] = np.round(np.asarray(d) * 1000, 1).tolist()
        return out


def load_tag_offset(path, extrinsics_created: str | None = None) -> tuple[Transform | None, dict, list[str]]:
    """(T_tcp_tag, file contents, problems) from calibration/gripper_tag.yaml."""
    from drawer_rl.config import load_yaml, resolve_path
    try:
        d = load_yaml(resolve_path(path))
    except FileNotFoundError:
        return None, {}, [f"no gripper tag offset ({path}): run scripts/vision/fit_gripper_tag.py"]
    probs = []
    if extrinsics_created is not None and d.get("extrinsics_created") != extrinsics_created:
        probs.append(f"the gripper tag offset was fitted with calibration '{d.get('extrinsics_created')}', not the "
                     f"current one ({extrinsics_created}): re-run scripts/vision/fit_gripper_tag.py")
    return Transform.from_dict(d["T_tcp_tag"]), d, probs
