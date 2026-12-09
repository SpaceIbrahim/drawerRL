"""Rigid-body transform utilities.

Naming convention used throughout the vision code:
    T_a_b  = pose of frame b expressed in frame a  (maps points from b into a)
    p_a    = T_a_b @ p_b
so chains read naturally:  T_base_tag = T_base_cam @ T_cam_tag
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Transform:
    R: np.ndarray  # 3x3
    t: np.ndarray  # 3

    # ------------------------------------------------------------ construction
    @staticmethod
    def identity() -> "Transform":
        return Transform(np.eye(3), np.zeros(3))

    @staticmethod
    def from_matrix(M: np.ndarray) -> "Transform":
        M = np.asarray(M, float)
        return Transform(M[:3, :3].copy(), M[:3, 3].copy())

    @staticmethod
    def from_rvec_tvec(rvec, tvec) -> "Transform":
        R, _ = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))
        return Transform(R, np.asarray(tvec, float).reshape(3))

    @staticmethod
    def from_rpy(xyz, rpy_deg) -> "Transform":
        """Fixed-axis roll-pitch-yaw (= intrinsic ZYX), degrees."""
        R = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
        return Transform(R, np.asarray(xyz, float))

    @staticmethod
    def from_quat(xyz, quat_xyzw) -> "Transform":
        return Transform(Rotation.from_quat(quat_xyzw).as_matrix(), np.asarray(xyz, float))

    @staticmethod
    def from_dict(d: dict) -> "Transform":
        if "matrix" in d:
            return Transform.from_matrix(np.array(d["matrix"]))
        if "quat_xyzw" in d:
            return Transform.from_quat(d["position"], d["quat_xyzw"])
        return Transform.from_rpy(d.get("position", [0, 0, 0]), d.get("rpy_deg", [0, 0, 0]))

    # ------------------------------------------------------------ conversion
    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.R, self.t
        return M

    def rvec_tvec(self):
        rvec, _ = cv2.Rodrigues(self.R)
        return rvec.reshape(3), self.t.copy()

    def quat_xyzw(self) -> np.ndarray:
        return Rotation.from_matrix(self.R).as_quat()

    def rpy_deg(self) -> np.ndarray:
        return Rotation.from_matrix(self.R).as_euler("xyz", degrees=True)

    def to_dict(self) -> dict:
        return {
            "position": [float(x) for x in self.t],
            "quat_xyzw": [float(x) for x in self.quat_xyzw()],
            "rpy_deg": [float(x) for x in self.rpy_deg()],
            "matrix": [[float(x) for x in row] for row in self.matrix()],
        }

    # ------------------------------------------------------------ algebra
    def inv(self) -> "Transform":
        return Transform(self.R.T, -self.R.T @ self.t)

    def __matmul__(self, other):
        if isinstance(other, Transform):
            return Transform(self.R @ other.R, self.R @ other.t + self.t)
        p = np.asarray(other, float)
        if p.ndim == 1:
            return self.R @ p + self.t
        return p @ self.R.T + self.t          # Nx3 points

    def apply_dir(self, v) -> np.ndarray:
        return np.asarray(v, float) @ self.R.T

    def __repr__(self) -> str:
        return f"Transform(t={np.round(self.t, 4).tolist()}, rpy_deg={np.round(self.rpy_deg(), 2).tolist()})"


# ---------------------------------------------------------------- utilities
def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle of the relative rotation between two rotation matrices."""
    c = (np.trace(R_a.T @ R_b) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def average_transforms(Ts: list[Transform], weights=None) -> Transform:
    """Weighted mean of poses (Markley quaternion average + mean translation)."""
    if not Ts:
        raise ValueError("no transforms to average")
    w = np.ones(len(Ts)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    Q = np.array([T.quat_xyzw() for T in Ts])
    Q[Q @ Q[0] < 0] *= -1                       # same hemisphere
    M = (Q * w[:, None]).T @ Q
    q = np.linalg.eigh(M)[1][:, -1]
    t = (np.array([T.t for T in Ts]) * w[:, None]).sum(0)
    return Transform(Rotation.from_quat(q).as_matrix(), t)


def robust_average_transforms(Ts: list[Transform], max_dev_m=0.01, max_dev_deg=3.0) -> tuple[Transform, np.ndarray]:
    """Average after discarding samples far from the median. Returns (mean, inlier mask)."""
    T0 = average_transforms(Ts)
    med_t = np.median([T.t for T in Ts], axis=0)
    mask = np.array([np.linalg.norm(T.t - med_t) < max_dev_m and rotation_angle_deg(T.R, T0.R) < max_dev_deg
                     for T in Ts])
    if mask.sum() == 0:
        return T0, np.ones(len(Ts), bool)
    return average_transforms([T for T, m in zip(Ts, mask) if m]), mask


def kabsch(P_src: np.ndarray, P_dst: np.ndarray) -> Transform:
    """Best rigid transform T with  P_dst ~= T @ P_src  (least squares, N>=3 points)."""
    P_src, P_dst = np.asarray(P_src, float), np.asarray(P_dst, float)
    if len(P_src) < 3:
        raise ValueError("kabsch needs at least 3 point pairs")
    cs, cd = P_src.mean(0), P_dst.mean(0)
    H = (P_src - cs).T @ (P_dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return Transform(R, cd - R @ cs)


def look_at(pos, target, up=(0, 0, 1)) -> Transform:
    """Pose of an OpenCV camera (x right, y down, z forward) at ``pos`` looking at ``target``."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return Transform(np.column_stack([x, y, z]), pos)


# Named tag orientations (rotation of the tag frame in its parent frame, see markers.yaml)
_TAG_ORIENTATIONS = {
    # x_tag, y_tag, z_tag as columns, expressed in the cabinet-style frame (+x in, +y left, +z up)
    "facing_out": np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
    "facing_up": np.column_stack([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
}


def tag_pose_from_cfg(cfg: dict) -> Transform:
    """Pose of a tag in its parent frame from a markers.yaml entry."""
    pos = np.asarray(cfg.get("position", [0, 0, 0]), float)
    if cfg.get("rpy_deg") is not None:
        return Transform.from_rpy(pos, cfg["rpy_deg"])
    o = cfg.get("orientation", "facing_out")
    if o not in _TAG_ORIENTATIONS:
        raise ValueError(f"unknown tag orientation '{o}' (use {list(_TAG_ORIENTATIONS)} or rpy_deg)")
    return Transform(_TAG_ORIENTATIONS[o].astype(float), pos)
