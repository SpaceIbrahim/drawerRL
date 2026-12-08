"""v9 drawer-state estimation: a STATIC cabinet model and a ONE-NUMBER opening tracker, fusing tags and depth.

Why (lab 2026-11-19): the v8 pipeline solved a full 6-DoF pose for every tag in every frame and averaged them.  A
7 cm tag 1 m away at 43 deg is a weak measurement: its tilt is ambiguous (two nearly equal planar solutions, flips of
86-133 deg in the hand-eye data), its distance is noisy, and a hidden tag or a gripper finger changes the estimate.
The handle position, drawer axis and opening all came out of that one noisy pose, so they jittered together and drifted
whenever the visible set of tags changed.

What is actually unknown is much less:
  * the cabinet pose: it stands upright on the table and does not move during an attempt (clamp it!) -> 4 numbers
    (x, y, z, yaw), estimated ONCE, before the attempt, from many frames;
  * the opening: ONE number that changes.
So this module estimates exactly that:

  CabinetModel        where every tag corner and the drawer-front face are in the cabinet frame, for any opening
  fit_cabinet_frame   one frame -> upright cabinet pose from ALL corners of ALL visible tags in one least-squares
                      problem (no per-tag ambiguity: the upright constraint picks the solution), plus the depth map's
                      plane normal of the drawer front (independent evidence for the yaw, immune to a depth offset)
  CabinetEstimator    many frames, drawer closed -> robust static pose + its spread          [scripts/vision/setup_scene.py]
  opening_from_tags   one frame -> opening: a 1-D fit of every visible drawer-tag corner along the known axis
  opening_from_depth  one frame -> opening from the drawer-front depth plane, relative to the closed reference (a
                      constant depth offset cancels); works while the gripper hides the tags
  OpeningKalman       constant-velocity filter over both, gating outliers, extrapolating at most ~0.1 s
  SceneModelEstimator the run-time estimator (pipeline.yaml estimator: scene_model)

The handle position is then always (cabinet pose) x (closed handle + opening x axis): it can only move along the drawer
axis, exactly like the real handle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from drawer_rl.drawer_builder import drawer_geometry

from ..geometry import Transform
from .drawer_state import DrawerState


# ------------------------------------------------------------------------------------------------ helpers
def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def upright(x, y, z, yaw) -> Transform:
    return Transform(rot_z(yaw), np.array([x, y, z], float))


def yaw_of(T: Transform) -> float:
    return math.atan2(T.R[1, 0], T.R[0, 0])


def project(intr, X_cam: np.ndarray) -> np.ndarray:
    """(N, 3) camera-frame points -> (N, 2) pixels (OpenCV model)."""
    X_cam = np.asarray(X_cam, float).reshape(-1, 3)
    if intr.dist is None or not np.any(np.abs(intr.dist) > 1e-12):
        z = np.maximum(X_cam[:, 2], 1e-6)
        return np.column_stack([intr.fx * X_cam[:, 0] / z + intr.cx, intr.fy * X_cam[:, 1] / z + intr.cy])
    uv, _ = cv2.projectPoints(X_cam, np.zeros(3), np.zeros(3), intr.K, intr.dist)
    return uv.reshape(-1, 2)


def backproject(intr, uv: np.ndarray, z: np.ndarray) -> np.ndarray:
    uv = np.asarray(uv, float).reshape(-1, 2)
    return np.column_stack([(uv[:, 0] - intr.cx) / intr.fx * z, (uv[:, 1] - intr.cy) / intr.fy * z, z])


def robust_plane(P: np.ndarray, iters: int = 3, k: float = 3.0):
    """Plane through (N, 3) points with iterative trimming.  Returns (centroid, unit normal, rms, inlier mask)."""
    mask = np.ones(len(P), bool)
    c = n = None
    rms = np.inf
    for _ in range(iters):
        Q = P[mask]
        if len(Q) < 10:
            break
        c = np.median(Q, axis=0)
        _, s, Vt = np.linalg.svd(Q - c, full_matrices=False)
        n = Vt[-1]
        d = (P - c) @ n
        mad = 1.4826 * np.median(np.abs(d[mask])) + 1e-6
        mask = np.abs(d) < k * mad
        rms = float(np.sqrt(np.mean(d[mask] ** 2))) if mask.any() else np.inf
    return c, n, rms, mask


# ------------------------------------------------------------------------------------------------- model
class CabinetModel:
    """Tag corners and drawer-front face in the cabinet frame (drawer.yaml frame: +x into the cabinet, origin at the
    bottom of the carcass front edge).  ``handle_offset``: correction of the closed handle centre (cabinet frame, m),
    e.g. measured from depth (locate_handle) and stored in the scene state."""

    def __init__(self, layout, dcfg: dict, handle_offset=None):
        self.L = layout
        geo = drawer_geometry(dcfg)
        td, h = dcfg["top_drawer"], dcfg["handle"]
        self.ft = float(td["front_thickness"])
        self.front_w = float(td["front_width"])
        self.front_z = (float(geo["front_bottom_z"]), float(geo["front_top_z"]))
        self.handle_closed = np.asarray(geo["handle_center_closed"], float) + (
            0.0 if handle_offset is None else np.asarray(handle_offset, float))
        self.handle_len = float(h["length"])
        self.standoff = float(h["standoff"])
        self.open_axis = np.array([-1.0, 0.0, 0.0])
        self.specs = {d.id: d for d in layout.drawer_tags}
        self.cab_specs = {c.id: c for c in (layout.cabinet_tags or ([layout.cabinet] if layout.cabinet else []))}

    def tag_corners(self, spec, opening: float = 0.0) -> np.ndarray:
        """(4, 3) corners of a drawer or cabinet tag in the cabinet frame."""
        T = (self.L.frames.T_cab_front(opening) @ spec.T_parent_tag) if spec.frame == "drawer_front" else spec.T_parent_tag
        return T @ spec.object_points()

    def correspondences(self, dets, opening: float = 0.0, drawer: bool = True, cabinet: bool = True,
                        min_side_px: float = 0.0):
        """(X_cab (N, 3), uv (N, 2), ids) for detected tags that belong to the cabinet / drawer front.
        If the same tag ID appears more than once (e.g. a stray background tag), keeps the largest detection."""
        best: dict[int, tuple[float, object, np.ndarray]] = {}
        for d in dets:
            spec = (self.specs.get(d.id) if drawer else None) or (self.cab_specs.get(d.id) if cabinet else None)
            if spec is None or spec.T_parent_tag is None:
                continue
            side = float(np.mean([np.linalg.norm(d.corners[i] - d.corners[(i + 1) % 4]) for i in range(4)]))
            if side < min_side_px:
                continue
            prev = best.get(d.id)
            if prev is None or side > prev[0]:
                best[d.id] = (side, spec, np.asarray(d.corners, float))
        if not best:
            return np.zeros((0, 3)), np.zeros((0, 2)), []
        X, U, ids = [], [], []
        for tid, (_, spec, corners) in best.items():
            X.append(self.tag_corners(spec, opening))
            U.append(corners)
            ids.append(tid)
        return np.vstack(X), np.vstack(U), ids

    def handle(self, opening: float) -> np.ndarray:
        return self.handle_closed + self.open_axis * opening

    def front_face_samples(self, opening: float, n_y: int = 24, n_z: int = 10, edge: float = 0.015) -> np.ndarray:
        """Grid of points on the drawer-front face (cabinet frame), away from its edges and from the handle band."""
        x = -self.ft - opening
        ys = np.linspace(-self.front_w / 2 + edge, self.front_w / 2 - edge, n_y)
        zs = np.linspace(self.front_z[0] + edge, self.front_z[1] - edge, n_z)
        Y, Z = np.meshgrid(ys, zs)
        P = np.column_stack([np.full(Y.size, x), Y.ravel(), Z.ravel()])
        hz, hy = self.handle_closed[2], self.handle_closed[1]
        away = (np.abs(P[:, 2] - hz) > 0.025) | (np.abs(P[:, 1] - hy) > self.handle_len / 2 + 0.03)
        return P[away]


# ----------------------------------------------------------------------------------- depth measurements
def sample_depth(depth: np.ndarray, intr, uv: np.ndarray, win: int = 2) -> np.ndarray:
    """Median depth in a (2 win + 1)^2 window around each pixel (NaN where invalid / outside)."""
    H, W = depth.shape
    out = np.full(len(uv), np.nan)
    for i, (u, v) in enumerate(np.round(uv).astype(int)):
        if win <= u < W - win and win <= v < H - win:
            patch = depth[v - win:v + win + 1, u - win:u + win + 1]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if patch.size:
                out[i] = float(np.median(patch))
    return out


def front_plane_from_depth(depth, intr, T_base_cam: Transform, T_base_cab: Transform, model: CabinetModel,
                           opening: float, max_dev: float = 0.02) -> dict | None:
    """Fit the drawer-front plane to the depth map where the model predicts the face (cabinet frame result).

    Returns {"n_cab": outward normal in the cabinet frame, "x_cab": plane position along the cabinet x axis (the face
    is at x = -ft - opening), "rms", "n"} or None.  Points farther than ``max_dev`` from the predicted plane (the
    gripper, the handle, the background) are ignored."""
    if depth is None:
        return None
    P_cab = model.front_face_samples(opening)
    T_cam_cab = T_base_cam.inv() @ T_base_cab
    P_cam = T_cam_cab @ P_cab
    ok = P_cam[:, 2] > 0.1
    uv = project(intr, P_cam[ok])
    z = sample_depth(depth, intr, uv)
    good = np.isfinite(z)
    if good.sum() < 30:
        return None
    Q_cab = T_cam_cab.inv() @ backproject(intr, uv[good], z[good])
    x_pred = -model.ft - opening
    near = np.abs(Q_cab[:, 0] - x_pred) < max_dev
    if near.sum() < 30:
        return None
    c, n, rms, mask = robust_plane(Q_cab[near])
    if n is None or not np.isfinite(rms):
        return None
    if n[0] > 0:                          # outward = toward the robot = -x of the cabinet
        n = -n
    return {"n_cab": n, "x_cab": float(c[0]), "rms": rms, "n": int(mask.sum()),
            "width": float(np.ptp(Q_cab[near][mask][:, 1])) if mask.any() else 0.0}


# ---------------------------------------------------------------------------------- the cabinet pose
@dataclass
class CabinetFit:
    T_base_cab: Transform | None
    rms_px: float = np.inf
    n_corners: int = 0
    tags: list = field(default_factory=list)
    depth_yaw_deg: float | None = None      # yaw difference tags vs depth plane (deg), if depth was used
    ok: bool = False
    message: str = ""


def _initial_guesses(dets, model: CabinetModel, T_base_cam: Transform, opening: float):
    """Upright cabinet poses implied by each tag's two planar PnP solutions."""
    out = []
    specs = {**model.specs, **model.cab_specs}
    for d in dets:
        spec = specs.get(d.id)
        if spec is None or spec.T_parent_tag is None:
            continue
        T_cab_tag = (model.L.frames.T_cab_front(opening) @ spec.T_parent_tag) if spec.frame == "drawer_front" \
            else spec.T_parent_tag
        for T_cam_tag in (d.T_cam_tag, d.alt_T_cam_tag):
            if T_cam_tag is None:
                continue
            T = T_base_cam @ T_cam_tag @ T_cab_tag.inv()
            x = T.R[:, 0].copy()
            x[2] = 0.0
            if np.linalg.norm(x) < 0.3:              # this solution has the cabinet lying on its side: not upright
                continue
            out.append(np.array([T.t[0], T.t[1], T.t[2], math.atan2(x[1], x[0])]))
    return out


def fit_cabinet_frame(dets, intr, T_base_cam: Transform, model: CabinetModel, opening: float = 0.0,
                      p0=None, depth=None, sigma_px: float = 0.5, use_drawer_tags: bool = True,
                      fix_z: float | None = None, min_side_px: float = 15.0) -> CabinetFit:
    """Upright cabinet pose (x, y, z, yaw) from one frame: every corner of every visible cabinet / drawer tag in one
    robust least-squares problem, plus (with ``depth``) the yaw of the drawer-front plane in the depth map.
    ``opening``: the drawer opening the drawer tags are at (0 while recording the closed reference)."""
    X, U, ids = model.correspondences(dets, opening, drawer=use_drawer_tags, cabinet=True, min_side_px=min_side_px)
    if len(X) < 4:
        return CabinetFit(None, message="no cabinet / drawer tag visible")
    T_cam_base = T_base_cam.inv()

    def _pose(p):
        return upright(p[0], p[1], fix_z, p[2]) if fix_z is not None else upright(p[0], p[1], p[2], p[3])

    def reproj(p):
        return (project(intr, T_cam_base @ (_pose(p) @ X)) - U).ravel()

    cands_raw = [np.asarray(p0, float)] if p0 is not None else _initial_guesses(dets, model, T_base_cam, opening)
    if not cands_raw:
        return CabinetFit(None, message="no upright pose candidate")
    cands = [np.array([c[0], c[1], c[3]], float) for c in cands_raw] if fix_z is not None else cands_raw
    errs = [float(np.sqrt(np.mean(reproj(c) ** 2))) for c in cands]
    p_init = cands[int(np.argmin(errs))]
    T_init = _pose(p_init)

    dplane = yaw_depth = sig_depth = None
    if depth is not None:
        dplane = front_plane_from_depth(depth, intr, T_base_cam, T_init, model, opening)
    if dplane is not None:
        # the measured face normal in the base frame (the depth points are fixed in the base frame) gives the cabinet
        # yaw directly: the face normal is the cabinet's -x axis.  A constant depth offset does not change a normal.
        n_base = T_init.R @ dplane["n_cab"]
        yaw_depth = math.atan2(-n_base[1], -n_base[0])
        # normal uncertainty ~ rms / (sqrt(N) * spread of the points across the face); floor for the ZED's correlated
        # (low-frequency) depth errors, which averaging over pixels does not remove
        sig_depth = max(0.005, dplane["rms"] / max(1e-3, math.sqrt(dplane["n"]) * max(dplane["width"], 0.05) / 3.5))

    yaw_idx = 2 if fix_z is not None else 3

    def resid(p):
        r = reproj(p) / sigma_px
        if yaw_depth is not None:
            r = np.append(r, ((p[yaw_idx] - yaw_depth + math.pi) % (2 * math.pi) - math.pi) / sig_depth)
        return r

    xscale = [0.01, 0.01, 0.01] if fix_z is not None else [0.01, 0.01, 0.01, 0.01]
    sol = least_squares(resid, p_init, loss="soft_l1", f_scale=3.0, x_scale=xscale, max_nfev=200)
    p = sol.x
    # per-coordinate pixel RMS: what max_rms_px (2.0) was tuned on in the lab.  The Euclidean RMS reads ~1.4x higher
    # and made the same threshold stricter (audit 2026-11-29 change, reverted).
    rms = float(np.sqrt(np.mean(reproj(p) ** 2)))
    T = _pose(p)
    fit = CabinetFit(T, rms, len(X), sorted(set(ids)), ok=rms < 3.0 * max(1.0, sigma_px * 2))
    if yaw_depth is not None:
        fit.depth_yaw_deg = math.degrees(((p[yaw_idx] - yaw_depth) + math.pi) % (2 * math.pi) - math.pi)
    if not fit.ok:
        fit.message = f"reprojection {rms:.1f} px"
    return fit


class CabinetEstimator:
    """Static cabinet pose from many frames (drawer closed, arm out of view): robust average of per-frame fits."""

    def __init__(self, model: CabinetModel, use_depth: bool = True, max_rms_px: float = 2.0,
                 min_side_px: float = 15.0, fix_z: float | None = None):
        self.model, self.use_depth, self.max_rms = model, use_depth, max_rms_px
        self.min_side_px = float(min_side_px)
        self.fix_z = None if fix_z is None else float(fix_z)
        self.fits: list[CabinetFit] = []

    def add(self, dets, intr, T_base_cam: Transform, depth=None) -> CabinetFit:
        p0 = None
        if self.fits:                                    # start from the running estimate (faster, consistent)
            T = self.fits[-1].T_base_cab
            p0 = [T.t[0], T.t[1], T.t[2], yaw_of(T)]
        f = fit_cabinet_frame(dets, intr, T_base_cam, self.model, 0.0, p0=p0, depth=depth if self.use_depth else None,
                              fix_z=self.fix_z, min_side_px=self.min_side_px)
        if f.T_base_cab is not None and f.rms_px <= self.max_rms:
            self.fits.append(f)
        return f

    def result(self, max_dev_m: float = 0.006, max_dev_deg: float = 1.0):
        """(T_base_cab, stats) or (None, stats)."""
        if not self.fits:
            return None, {"n": 0}
        P = np.array([[f.T_base_cab.t[0], f.T_base_cab.t[1], f.T_base_cab.t[2], yaw_of(f.T_base_cab)] for f in self.fits])
        med = np.median(P, axis=0)
        dyaw = np.degrees((P[:, 3] - med[3] + math.pi) % (2 * math.pi) - math.pi)
        inl = (np.linalg.norm(P[:, :3] - med[:3], axis=1) < max_dev_m) & (np.abs(dyaw) < max_dev_deg)
        if inl.sum() < max(3, len(P) // 3):
            inl = np.ones(len(P), bool)
        Q = P[inl]
        yaw = med[3] + math.radians(float(np.mean(dyaw[inl])))
        T = upright(*Q[:, :3].mean(axis=0), yaw)
        stats = {"n": int(len(P)), "n_inliers": int(inl.sum()),
                 "spread_mm": float(np.max(np.std(Q[:, :3], axis=0)) * 1000),
                 "spread_deg": float(np.std(dyaw[inl])),
                 "rms_px": float(np.median([f.rms_px for f in self.fits])),
                 "tags": sorted({t for f in self.fits for t in f.tags})}
        dy = [f.depth_yaw_deg for f in self.fits if f.depth_yaw_deg is not None]
        if dy:
            stats["depth_vs_tags_yaw_deg"] = float(np.median(dy))
        return T, stats


# --------------------------------------------------------------------------------------- the opening
def opening_from_tags(dets, intr, T_base_cam: Transform, T_base_cab: Transform, model: CabinetModel, s0: float = 0.0,
                      min_side_px: float = 15.0, s_range=(-0.02, 0.40)):
    """1-D least squares: the opening that best explains every visible drawer-tag corner, the cabinet being where the
    reference says.  Returns (s, rms_px, n_corners) or (None, inf, n)."""
    X0, U, ids = model.correspondences(dets, 0.0, drawer=True, cabinet=False, min_side_px=min_side_px)
    if len(X0) < 4:
        return None, np.inf, 0
    T_cam_cab = T_base_cam.inv() @ T_base_cab
    a = model.open_axis

    def solve(X, Uo):
        def r(s):
            return (project(intr, T_cam_cab @ (X + s * a)) - Uo).ravel()
        s = float(np.clip(s0, *s_range))
        for _ in range(8):
            e = r(s)
            eps = 1e-4
            J = (r(s + eps) - e) / eps
            jj = float(J @ J)
            if jj < 1e-12:
                break
            ds = -float(J @ e) / jj
            s = float(np.clip(s + ds, *s_range))
            if abs(ds) < 1e-6:
                break
        return s, r(s).reshape(-1, 2)

    s, res = solve(X0, U)
    per_tag = np.sqrt(np.mean(np.sum(res.reshape(-1, 4, 2) ** 2, axis=2), axis=1))      # rms per tag (px)
    if len(per_tag) >= 3 and per_tag.max() > 2.0 and per_tag.max() > 3.0 * np.median(per_tag):
        keep = np.repeat(per_tag < per_tag.max(), 4)                 # one tag disagrees (false detection?): drop it
        s, res = solve(X0[keep], U[keep])
        X0 = X0[keep]
    elif len(per_tag) == 2 and per_tag.max() > 2.0:
        # With 2 tags, 3 * median is always >= 1.5 * max so the 3-tag test is dead code.  Fit each tag alone:
        # if one fits the cabinet model cleanly while the other does not (or both fit at different openings), pick it.
        joint_rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
        singles = []
        for idx in range(2):
            sl = slice(4 * idx, 4 * (idx + 1))
            si, ri = solve(X0[sl], U[sl])
            rmsi = float(np.sqrt(np.mean(np.sum(ri ** 2, axis=1))))
            singles.append((idx, si, ri, rmsi))
        good = [x for x in singles if x[3] < 2.0 and x[3] < 0.35 * joint_rms]
        if len(good) == 1:
            idx, s, res, _ = good[0]
            X0 = X0[4 * idx:4 * (idx + 1)]
        elif len(good) == 2 and abs(good[0][1] - good[1][1]) > 0.01:
            idx, s, res, _ = min(good, key=lambda x: abs(x[1] - s0))
            X0 = X0[4 * idx:4 * (idx + 1)]
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return s, rms, len(X0)


def opening_from_depth(depth, intr, T_base_cam: Transform, T_base_cab: Transform, model: CabinetModel,
                       s_pred: float | None = None, bias: float = 0.0, max_opening: float = 0.36,
                       pixel_step: int = 6, scale: float = 1.0, mask: np.ndarray | None = None,
                       min_visible: float = 0.2, window_m: float = 0.04):
    """Opening from where the depth map puts the drawer-front plane, WITHOUT needing a prediction (works when every tag
    is hidden): every pixel the drawer front could cover at any opening is back-projected into the cabinet frame; the
    points inside the front's outline (away from its edges and the handle) pile up at x = -ft - opening, so the
    dominant x (histogram peak) and a plane fit around it give the opening.  The drawer box walls behind the front and
    a gripper in front of it spread over x and do not form the peak.  ``bias``: the reading with the drawer closed
    (a constant depth offset cancels).  Returns (s, sigma) or (None, inf).

    2026-11-23 (audit H4, lab problem 13):
      * ``scale``: the depth map's scale error (measured / true, from the closed reference; real ZED depth reads 2-3 %
        short).  A scale about the camera centre scales the drawer's motion too, so a constant ``bias`` alone left
        the opening ~2-3 % short; depths are divided by it first.
      * ``mask``: pixels covered by the arm (occlusion.py) are left out; if less than ``min_visible`` of the drawer
        front (at the predicted opening) is left, there is no depth reading -- the arm would form the peak.
      * ``s_pred``: when given, only a peak within ``window_m`` of the prediction is accepted (the global peak can be
        the gripper)."""
    if depth is None:
        return None, np.inf
    ft, hw = model.ft, model.front_w / 2
    z0, z1 = model.front_z
    T_cam_cab = T_base_cam.inv() @ T_base_cab
    face = np.array([[0.0, -hw, z0], [0.0, hw, z0], [0.0, hw, z1], [0.0, -hw, z1]])
    outline = np.vstack([face + [-ft - s, 0.0, 0.0] for s in (0.0, max_opening)])
    Pc = T_cam_cab @ outline
    if np.any(Pc[:, 2] < 0.1):
        return None, np.inf
    hull = cv2.convexHull(project(intr, Pc).astype(np.float32)).reshape(-1, 2)
    H, W = depth.shape
    u0, v0 = np.clip(np.floor(hull.min(0)), 0, [W - 1, H - 1]).astype(int)
    u1, v1 = np.clip(np.ceil(hull.max(0)), 0, [W - 1, H - 1]).astype(int)
    us, vs = np.meshgrid(np.arange(u0, u1 + 1, pixel_step), np.arange(v0, v1 + 1, pixel_step))
    uv = np.column_stack([us.ravel(), vs.ravel()])
    if len(uv) < 50:
        return None, np.inf
    uv = uv[_in_hull_mask(hull, uv)]
    if mask is not None:
        s_vis = 0.0 if s_pred is None else float(np.clip(s_pred, 0.0, max_opening))
        fpc = T_cam_cab @ (face + [-ft - s_vis, 0.0, 0.0])
        if np.all(fpc[:, 2] > 0.1):
            fh = cv2.convexHull(project(intr, fpc).astype(np.float32)).reshape(-1, 2)
            on_face = uv[_in_hull_mask(fh, uv)]
            if len(on_face):
                vis = float(np.mean(mask[on_face[:, 1], on_face[:, 0]] == 0))
                if vis < min_visible:
                    return None, np.inf
        uv = uv[mask[uv[:, 1], uv[:, 0]] == 0]
        if len(uv) < 50:
            return None, np.inf
    z = depth[uv[:, 1], uv[:, 0]]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 50:
        return None, np.inf
    Q = T_cam_cab.inv() @ backproject(intr, uv[ok].astype(float), z[ok] / float(scale or 1.0))
    edge = 0.015
    hz, hy = model.handle_closed[2], model.handle_closed[1]
    x_hi = -ft - bias + 0.015
    x_lo = -ft - max_opening - bias - 0.015
    sel = ((np.abs(Q[:, 1]) < hw - edge) & (Q[:, 2] > z0 + edge) & (Q[:, 2] < z1 - edge)
           & ((np.abs(Q[:, 2] - hz) > 0.025) | (np.abs(Q[:, 1] - hy) > model.handle_len / 2 + 0.03))
           & (Q[:, 0] < x_hi) & (Q[:, 0] > x_lo))
    if sel.sum() < 40:
        return None, np.inf
    x = Q[sel, 0]
    bins = np.arange(x_lo, x_hi + 0.005, 0.005)
    hist, edges = np.histogram(x, bins)
    if s_pred is not None:                 # only a peak near the prediction counts (shifted by bias)
        centres = 0.5 * (edges[:-1] + edges[1:])
        hist = np.where(np.abs(centres - (-ft - float(s_pred) - bias)) <= window_m, hist, 0)
        if hist.max() == 0:
            return None, np.inf
    k = int(np.argmax(hist))
    x_peak = 0.5 * (edges[k] + edges[k + 1])
    near = np.abs(x - x_peak) < 0.015
    if near.sum() < 40 or near.sum() < 0.25 * sel.sum():
        return None, np.inf
    c, n, rms, inliers = robust_plane(Q[sel][near])
    if n is None or not np.isfinite(rms):
        return None, np.inf
    s = -(float(np.median(Q[sel][near][inliers][:, 0])) + ft) - bias
    sigma = max(0.003, 3.0 * rms / math.sqrt(max(1, int(inliers.sum()))))
    return float(s), float(sigma)


def depth_scale_from_reference(depth, intr, T_base_cam: Transform, T_base_cab: Transform, model: CabinetModel,
                               mask: np.ndarray | None = None):
    """Depth scale error (measured / true) from one frame of the CLOSED drawer: where the tags (and the calibration)
    put the drawer front vs where the depth map puts it, pixel by pixel.  A calibration error of a few mm at ~1 m adds
    only ~0.3 %; the ZED's 2-3 % reads clearly.  Returns (scale, n_pixels) or (None, 0)."""
    if depth is None:
        return None, 0
    P_cab = model.front_face_samples(0.0, n_y=40, n_z=16)
    P_cam = (T_base_cam.inv() @ T_base_cab) @ P_cab
    P_cam = P_cam[P_cam[:, 2] > 0.1]
    uv = project(intr, P_cam)
    z = sample_depth(depth, intr, uv)
    if mask is not None:
        H, W = mask.shape
        ui = np.clip(np.round(uv).astype(int), 0, [W - 1, H - 1])
        z[mask[ui[:, 1], ui[:, 0]] > 0] = np.nan
    ok = np.isfinite(z)
    if ok.sum() < 30:
        return None, 0
    r = z[ok] / P_cam[ok, 2]
    med = float(np.median(r))
    r = r[np.abs(r - med) < 0.03]                 # the handle, holes, edges
    if len(r) < 30:
        return None, 0
    return float(np.median(r)), int(len(r))


def _in_hull_mask(hull: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Vectorised point-in-convex-polygon test (pixels)."""
    h = np.asarray(hull, float)
    inside = np.ones(len(uv), bool)
    area = np.sum(h[:, 0] * np.roll(h[:, 1], -1) - np.roll(h[:, 0], -1) * h[:, 1])
    sgn = 1.0 if area > 0 else -1.0
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        cross = (b[0] - a[0]) * (uv[:, 1] - a[1]) - (b[1] - a[1]) * (uv[:, 0] - a[0])
        inside &= sgn * cross >= -1e-9
    return inside


class OpeningKalman:
    """Constant-velocity Kalman filter for the opening; gates outliers (a persistent jump is accepted after
    ``confirm`` consistent measurements, e.g. the drawer was moved while nobody looked)."""

    def __init__(self, accel_sigma: float = 2.0, gate: float = 4.0, confirm: int = 3, max_extrapolate_s: float = 0.1):
        self.q, self.gate, self.confirm, self.max_ext = accel_sigma, gate, confirm, max_extrapolate_s
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self.t_meas = -np.inf
        self._rejected = []

    def _predicted(self, t):
        dt = max(0.0, t - self.t)
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([0.5 * dt * dt, dt])
        return F @ self.x, F @ self.P @ F.T + np.outer(G, G) * self.q ** 2

    def update(self, z: float, sigma: float, t: float, can_reset: bool = True,
               max_innovation: float | None = None) -> bool:
        """``can_reset=False``: this measurement may start an empty filter and is fused when it agrees, but a
        rejected one never re-seats the filter (depth: a gripper in front of the drawer gives a CONSISTENT wrong
        reading, which the jump confirmation used to accept -- audit H4).  ``max_innovation``: reject a reading farther
        than this from the prediction whatever the covariance says (while only rejected readings arrive the covariance
        grows, and after a few frames the gate would let the wrong reading in)."""
        if self.x is None:
            self.x, self.P, self.t, self.t_meas = np.array([z, 0.0]), np.diag([sigma ** 2, 0.05 ** 2]), t, t
            return True
        # Predict into locals first: a rejected reading must NOT mutate self.x, self.P or self.t (otherwise
        # self.t advances every frame, bypassing max_extrapolate_s and letting velocity run away).
        x_p, P_p = self._predicted(t)
        S = P_p[0, 0] + sigma ** 2
        nu = z - x_p[0]
        if nu * nu > (self.gate ** 2) * S or (max_innovation is not None and abs(nu) > max_innovation):
            if not can_reset:
                return False
            self._rejected.append(z)
            if len(self._rejected) >= self.confirm and np.ptp(self._rejected[-self.confirm:]) < 3 * sigma + 0.005:
                self.x = np.array([float(np.mean(self._rejected[-self.confirm:])), 0.0])
                self.P = np.diag([sigma ** 2, 0.05 ** 2])
                self._rejected, self.t, self.t_meas = [], t, t
                return True
            return False
        if can_reset:
            self._rejected = []
        K = P_p[:, 0] / S
        self.x = x_p + K * nu
        self.P = P_p - np.outer(K, P_p[0, :])
        self.t = self.t_meas = t
        return True

    def value(self, t: float) -> float | None:
        if self.x is None:
            return None
        dt = float(np.clip(t - self.t, 0.0, self.max_ext))
        return float(self.x[0] + self.x[1] * dt)

    @property
    def sigma(self) -> float:
        return float(math.sqrt(self.P[0, 0])) if self.P is not None else float("inf")


# ------------------------------------------------------------------------------------ run-time estimator
class SceneModelEstimator:
    """Run-time drawer state from the static cabinet reference + the tracked opening (see the module docstring).

    Same interface as DrawerStateEstimator (``update``, ``reset``, ``T_base_cab_ref``), so VisionPipeline can use either."""

    def __init__(self, layout, pipeline_cfg: dict, dcfg: dict, T_base_cabinet_ref: Transform | None = None,
                 scene_extra: dict | None = None):
        self.L = layout
        self.cfg = pipeline_cfg
        self.dcfg = dcfg
        sm = pipeline_cfg.get("scene_model") or {}
        self.sm = sm
        self.T_base_cab_ref = T_base_cabinet_ref
        self.set_extra(scene_extra or {})
        self.kf = OpeningKalman(accel_sigma=float(sm.get("accel_sigma", 2.0)), gate=float(sm.get("gate_sigma", 4.0)),
                                confirm=int(sm.get("jump_confirm_frames", 3)),
                                max_extrapolate_s=float(sm.get("max_extrapolate_s", 0.1)))
        self._moved = 0
        self._moved_cab = 0
        self.last_info: dict = {}

    def set_extra(self, extra: dict):
        self.extra = dict(extra or {})
        self.model = CabinetModel(self.L, self.dcfg, self.extra.get("handle_offset_cab"))
        self.depth_bias = float(self.extra.get("depth_opening_bias_m", 0.0) or 0.0)
        self.depth_scale = float(self.extra.get("depth_scale", 1.0) or 1.0)

    def reset(self):
        self.kf.reset()
        self._moved = 0
        self._moved_cab = 0

    # compatibility with code written for DrawerStateEstimator (e.g. the closed-reference recorder)
    def front_from_drawer_tags(self, dets, T_base_cam):
        if self.T_base_cab_ref is None:
            return None, []
        s = self.kf.value(self.kf.t) if self.kf.x is not None else 0.0
        return self.T_base_cab_ref @ self.L.frames.T_cab_front(s or 0.0), [d.id for d in dets if d.id in self.model.specs]

    def update(self, dets, T_base_cam: Transform, timestamp: float, intr=None, depth=None, mask=None) -> DrawerState:
        st = DrawerState(timestamp)
        T_cab = self.T_base_cab_ref
        if T_cab is None or intr is None:
            st.messages.append("no cabinet reference: run scripts/vision/setup_scene.py" if T_cab is None
                               else "no camera intrinsics")
            return st
        sm, info = self.sm, {}
        s_track = self.kf.value(timestamp)            # None until the first measurement
        s_pred = 0.0 if s_track is None else s_track
        if mask is not None:                          # a finger over a tag corner moves that corner: leave it out
            from .occlusion import corners_masked
            hidden = [d.id for d in dets if corners_masked(d.corners, mask)]
            if hidden:
                info["tags_under_arm"] = hidden
                dets = [d for d in dets if d.id not in hidden]
        sigma_px = float(sm.get("sigma_px", 0.5))
        max_rms = float(sm.get("max_rms_px", 2.5))
        # 2026-11-25 (lab): a real drawer pulled out sits slightly twisted in its runners (~0.7-0.9 deg roll / pitch /
        # yaw at 10 cm), which put the drawer tags 3.4 px off a perfectly straight slide while the opening was still
        # right (10.5 cm by tags, 10.25 cm by depth, ruler 10).  The tags are therefore used up to max_rms_drawer_px,
        # and a drawer-tag misfit only counts as "the cabinet moved" when no cabinet tag can check it (below).
        max_rms_drawer = float(sm.get("max_rms_drawer_px", max_rms))
        min_side = float(self.cfg["quality"].get("min_side_px", 15))
        used = []
        drawer_misfit = False
        # ---- tags: the opening along the known axis
        s_t, rms, n = opening_from_tags(dets, intr, T_base_cam, T_cab, self.model, s_pred, min_side_px=min_side)
        info.update(tag_rms_px=rms, tag_corners=n)
        if s_t is not None:
            drawer_misfit = rms > max_rms        # the strict test, used for "moved" only without cabinet tags
            if rms <= max_rms_drawer:
                # a 7 cm tag 1 m away moves ~0.7 px per mm along the axis -> ~1 mm per 0.7 px of corner noise
                sig = float(sm.get("tag_sigma_m", 0.0015)) * max(1.0, rms / sigma_px) / math.sqrt(max(1, n // 4))
                if self.kf.update(s_t, sig, timestamp):
                    used.append("tags")
                    s_track = self.kf.value(timestamp)    # depth search sees the post-tag tracked opening
            else:
                st.messages.append(f"drawer tags {rms:.1f} px off the cabinet model (not used)")
            if drawer_misfit and rms <= max_rms_drawer:
                info["drawer_twist_px"] = rms     # tolerated: a slightly twisted drawer, still measured
        # ---- depth: the drawer-front plane (works while the gripper hides the tags)
        if sm.get("use_depth", True) and depth is not None:
            oc = self.cfg.get("occlusion") or {}
            s_d, sig_d = opening_from_depth(depth, intr, T_base_cam, T_cab, self.model, s_track, self.depth_bias,
                                            scale=self.depth_scale, mask=mask,
                                            min_visible=float(oc.get("min_visible_face", 0.2)),
                                            window_m=float(sm.get("depth_window_m", 0.04)))
            info.update(depth_opening=s_d, depth_sigma=sig_d)
            # depth never re-seats the filter on its own: only tags can confirm a jump
            if s_d is not None and self.kf.update(s_d, max(sig_d, float(sm.get("depth_sigma_floor_m", 0.004))),
                                                  timestamp, can_reset=False,
                                                  max_innovation=float(sm.get("depth_window_m", 0.04))):
                used.append("depth")
        # ---- cabinet moved?  (persistent misfit of the drawer tags, or the cabinet tags away from the reference)
        cabinet_checked = False
        if self.model.cab_specs:
            T_cam_base = T_base_cam.inv()
            Xc, Uc, _ = self.model.correspondences(dets, cabinet=True, drawer=False, min_side_px=min_side)
            if len(Xc) >= 4:
                cabinet_checked = True
                err_c = project(intr, T_cam_base @ (T_cab @ Xc)) - Uc
                rc = float(np.sqrt(np.mean(err_c ** 2)))   # per-coordinate RMS, as on 2026-11-25 (see fit_cabinet_frame)
                info["cabinet_tag_rms_px"] = rc
                # 2026-11-25: own counter.  The drawer-tag branch above resets self._moved on every good fit, and a
                # cabinet slide ALONG the drawer axis fits the drawer tags perfectly (the opening absorbs it), so a
                # shared counter never reached moved_frames: the cabinet slid 13 mm and read as "drawer 9 mm open".
                self._moved_cab = getattr(self, "_moved_cab", 0) + 1 if rc > max_rms else 0
        # drawer-tag misfit -> "moved" only when no cabinet tag checked the cabinet this frame (the old rule)
        if s_t is not None:
            self._moved = 0 if (cabinet_checked or not drawer_misfit) else self._moved + 1
        moved = max(self._moved, getattr(self, "_moved_cab", 0)) >= int(sm.get("moved_frames", 5))
        st.cabinet_moved = moved
        if moved:
            st.messages.append("the cabinet seems to have MOVED: clamp it and re-run scripts/vision/setup_scene.py")
        # ---- output
        s = self.kf.value(timestamp)
        age = timestamp - self.kf.t_meas if s is not None else np.inf
        self.last_info = info
        if s is None:
            st.messages.append("drawer not measured yet (tags hidden, no depth)")
            return st
        clip = self.cfg["opening"]["clip"]
        s = float(np.clip(s, *clip))
        st.drawer_opening = s
        st.opening_valid = True
        st.opening_source = "+".join(used) if used else "held"
        st.opening_sigma = self.kf.sigma
        st.handle_pos = T_cab @ self.model.handle(s)
        st.drawer_axis = T_cab.apply_dir(self.model.open_axis)
        st.T_base_cabinet = T_cab
        st.T_base_front = T_cab @ self.L.frames.T_cab_front(s)
        st.tags_used = [d.id for d in dets if d.id in self.model.specs]
        st.age_s = float(age)
        # the rate is only handed on while it is being measured: a held estimate is not driven forward blindly
        st.opening_rate = float(self.kf.x[1]) if used else 0.0
        st.valid = bool(age <= float(self.cfg["filter"]["stale_after_s"]) and not moved)
        if not used:
            st.messages.append(f"opening held from {age:.2f} s ago")
        return st
