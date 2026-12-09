"""Interactive capture procedures for camera -> robot-base (extrinsic) calibration.

Each procedure captures samples, saves the raw dataset (so it can be re-solved
offline with a different solver), solves, prints diagnostics and returns an
ExtrinsicsResult.  The robot is NEVER commanded: you jog it yourself (Kinova
Web App / joystick) and press a key when it is still.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..camera.base import CameraSource
from ..config import load_yaml, resolve_path, save_yaml
from ..geometry import Transform, robust_average_transforms
from ..markers.detector import ArucoDetector
from ..markers.layout import MarkerLayout
from ..robot.base import RobotStateProvider
from ..ui import Window, ask
from ..viz.overlay import draw_detections, draw_hud
from .base_markers import T_base_cam_from_base_markers
from .hand_eye import consistent_samples, rotation_diversity_deg, solve_best, solve_eye_to_hand
from .sampling import average_tag_pose, pose_spread
from .storage import ExtrinsicsResult
from .touch_points import solve_touch_points


def _dataset_dir(cal_dir, method: str) -> Path:
    d = resolve_path(cal_dir) / "datasets" / f"{method}_{time.strftime('%Y%m%d_%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _preview(camera, detector, win: Window, lines_fn, wait_ms=1):
    """Show one annotated frame; returns (key, frame, detections)."""
    f = camera.read()
    if f is None:
        return -1, None, []
    dets = detector.detect_and_estimate(f.image, f.intrinsics)
    img = f.image.copy()
    draw_detections(img, dets, f.intrinsics)
    draw_hud(img, lines_fn(dets))
    return win.show(img, wait_ms), f, dets


def _wait_trigger(camera, detector, win, lines_fn, prompt) -> tuple[str, list]:
    """GUI: SPACE = capture, c = compute/finish, u = undo, q = quit.  Headless: Enter-driven."""
    if not win.enabled:
        r = ask(f"{prompt}  [Enter]=capture  c=compute  u=undo  q=quit >").lower()
        return {"": "capture", "c": "compute", "u": "undo", "q": "quit"}.get(r, "capture"), []
    while True:
        key, f, dets = _preview(camera, detector, win, lines_fn)
        if f is None:
            return "quit", []
        if key == ord(" "):
            return "capture", dets
        if key in (ord("c"), ord("u"), ord("q")):
            return {ord("c"): "compute", ord("u"): "undo", ord("q"): "quit"}[key], dets


# ----------------------------------------------------------------- base markers
def calibrate_base_markers(camera: CameraSource, detector: ArucoDetector, layout: MarkerLayout, cal_cfg: dict,
                           cal_dir="calibration", n_frames: int | None = None, win: Window | None = None):
    if not layout.base:
        raise RuntimeError("no base_markers defined in markers.yaml")
    n = n_frames or cal_cfg["extrinsics"]["frames_per_sample"] * 3
    win = win or Window("extrinsics: base markers", False)
    print(f"Base-marker calibration: tags {[b.id for b in layout.base]} must be visible. Capturing {n} frames...")
    Ts, rms_all, used_all, intr = [], [], set(), None
    for _ in range(n * 3):
        if len(Ts) >= n:
            break
        key, f, dets = _preview(camera, detector, win, lambda d: [f"base-marker calibration {len(Ts)}/{n}"])
        if f is None:
            break
        intr = f.intrinsics
        T, rms, used = T_base_cam_from_base_markers(dets, layout, intr, Ts[-1] if Ts else None)
        if T is not None and rms < 2.0:
            Ts.append(T)
            rms_all.append(rms)
            used_all.update(used)
    if len(Ts) < max(3, n // 3):
        raise RuntimeError(f"base markers seen in only {len(Ts)} frames -- check visibility")
    T, inl = robust_average_transforms(Ts)
    smm, sdeg = pose_spread([t for t, k in zip(Ts, inl) if k])
    print(f"  {len(Ts)} frames, tags used {sorted(used_all)}, reprojection {np.mean(rms_all):.2f}px, "
          f"frame-to-frame spread {smm:.1f} mm / {sdeg:.2f} deg")
    if len(used_all) == 1:
        print("  NOTE: only one base tag -- orientation accuracy is limited; add 2-3 tags spread apart.")
    d = _dataset_dir(cal_dir, "base_markers")
    save_yaml({"T_base_cam_per_frame": [t.to_dict()["matrix"] for t in Ts], "rms_px": rms_all}, d / "samples.yaml")
    return ExtrinsicsResult(T, "base_markers", residual_mm=None, n_samples=len(Ts),
                            extra={"reprojection_px": float(np.mean(rms_all)), "spread_mm": smm,
                                   "tags": sorted(used_all), "dataset": str(d),
                                   "note": "accuracy limited by how well the tag positions were measured"})


# --------------------------------------------------------------------- hand-eye
def calibrate_hand_eye(camera: CameraSource, detector: ArucoDetector, layout: MarkerLayout, robot: RobotStateProvider,
                       cal_cfg: dict, cal_dir="calibration", win: Window | None = None, use_depth=False):
    if layout.gripper is None:
        raise RuntimeError("markers.yaml has no gripper_marker")
    he = cal_cfg["extrinsics"]["hand_eye"]
    nf = cal_cfg["extrinsics"]["frames_per_sample"]
    tag_id = layout.gripper.id
    win = win or Window("extrinsics: hand-eye", True)
    d = _dataset_dir(cal_dir, "hand_eye")
    A, B, samples = [], [], []        # T_base_tool, T_cam_tag
    print(f"Hand-eye calibration.  Gripper tag id {tag_id}.  For each sample: jog the arm so the tag is visible "
          f"(vary the tool ORIENTATION a lot: tilt +/-30-45 deg about every axis), let it stop, then capture.\n"
          f"Need >= {he['min_samples']} samples.")

    def lines(dets):
        seen = any(x.id == tag_id and x.valid for x in dets)
        div = rotation_diversity_deg(A) if len(A) > 1 else 0
        return [f"samples {len(A)} / {he['min_samples']}   rotation spread {div:.0f} deg (want > 60)",
                f"gripper tag {'VISIBLE' if seen else 'not visible'}",
                "SPACE capture | u undo | c compute | q quit"]

    while True:
        action, _ = _wait_trigger(camera, detector, win, lines, f"sample {len(A) + 1}")
        if action == "quit":
            raise KeyboardInterrupt("hand-eye calibration aborted")
        if action == "undo" and A:
            A.pop(), B.pop(), samples.pop()
            print("  removed last sample")
            continue
        if action == "compute":
            if len(A) < he["min_samples"]:
                print(f"  need {he['min_samples']} samples, have {len(A)}")
                continue
            break
        T_tool_1 = robot.get_state().T_base_tool
        T_tag, dets = average_tag_pose(camera, detector, tag_id, nf, use_depth=use_depth)
        T_tool_2 = robot.get_state().T_base_tool
        if T_tag is None:
            print("  gripper tag not reliably visible -- sample skipped")
            continue
        if np.linalg.norm(T_tool_1.t - T_tool_2.t) > 0.002:
            print("  robot moved during capture -- sample skipped")
            continue
        smm, _ = pose_spread([x.T_cam_tag for x in dets])
        A.append(T_tool_2)
        B.append(T_tag)
        samples.append({"T_base_tool": T_tool_2.to_dict()["matrix"], "T_cam_tag": T_tag.to_dict()["matrix"],
                        "tag_spread_mm": smm})
        save_yaml({"samples": samples, "depth_refined": bool(use_depth)}, d / "samples.yaml")
        print(f"  sample {len(A)}: tag at {np.round(T_tag.t, 3).tolist()} m (noise {smm:.1f} mm)")
    return solve_hand_eye_dataset(A, B, he, d)


def solve_hand_eye_dataset(A: list[Transform], B: list[Transform], he_cfg: dict, dataset_dir=None,
                           drop_outliers: bool = True) -> ExtrinsicsResult:
    if drop_outliers and len(A) >= 8:
        keep, lines = consistent_samples(A, B)
        for line in lines:
            print("  " + line)
        if len(keep) >= max(6, len(A) // 2):
            A, B = [A[i] for i in keep], [B[i] for i in keep]
        else:
            print(f"  only {len(keep)} consistent samples -- keeping all; recapture with the tag facing the camera")
    res = solve_best(A, B) if he_cfg.get("solver", "auto").upper() == "AUTO" else solve_eye_to_hand(A, B, he_cfg["solver"])
    print(f"  solver {res.solver}: residual {res.residual_mm:.2f} mm / {res.residual_deg:.2f} deg")
    if drop_outliers and len(A) > 8:
        med = np.median(res.per_sample_mm)
        keep = res.per_sample_mm < max(3 * med, 3.0)
        if keep.sum() < len(A) and keep.sum() >= 6:
            print(f"  dropping {len(A) - keep.sum()} outlier samples: {np.nonzero(~keep)[0].tolist()}")
            A = [a for a, k in zip(A, keep) if k]
            B = [b for b, k in zip(B, keep) if k]
            res = solve_eye_to_hand(A, B, res.solver)
            print(f"  re-solved: residual {res.residual_mm:.2f} mm / {res.residual_deg:.2f} deg")
    if res.extra:
        if "ray_rms_mrad" in res.extra:
            print(f"  ray fit: {res.extra['ray_rms_mrad']:.2f} mrad rms, "
                  f"PnP depth scale {res.extra['pnp_depth_scale']:.4f} "
                  f"(median {res.extra['pnp_depth_bias_mm']:+.1f} mm)")
    print("  per-sample error (mm):", np.round(res.per_sample_mm, 1).tolist())
    if res.residual_mm > he_cfg["max_residual_mm"]:
        print(f"  WARNING residual above {he_cfg['max_residual_mm']} mm: more rotation diversity, keep the tag "
              "closer / larger, check the robot pose is read while it is still.")
    print(f"  tag on gripper: {res.T_ee_tag}")
    # where the samples were: the calibration is only trustworthy inside (or near) this box (audit C4: the 2026-11-19
    # samples reached x <= 0.36 m, the handle is at ~0.535 m)
    P = np.array([a.t for a in A])
    lo, hi = P.min(axis=0), P.max(axis=0)
    print(f"  tool positions covered (base frame, m): x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[1]:.2f}..{hi[1]:.2f}  "
          f"z {lo[2]:.2f}..{hi[2]:.2f}  -- the handle should lie inside")
    extra = {"T_tool_tag": res.T_ee_tag.to_dict(),
             "dataset": str(dataset_dir) if dataset_dir else None,
             "tool_box_m": [lo.round(4).tolist(), hi.round(4).tolist()],
             **res.extra}
    return ExtrinsicsResult(res.T_base_cam, f"hand_eye:{res.solver}", res.residual_mm, res.residual_deg, len(A),
                            extra=extra)


def hand_eye_dataset_depth(path) -> bool | None:
    """Whether a saved hand-eye dataset's tag poses were depth-corrected (None: recorded before this was stored)."""
    d = load_yaml(Path(path) / "samples.yaml" if Path(path).is_dir() else path)
    v = d.get("depth_refined")
    return None if v is None else bool(v)


def load_hand_eye_dataset(path) -> tuple[list[Transform], list[Transform]]:
    d = load_yaml(Path(path) / "samples.yaml" if Path(path).is_dir() else path)
    A = [Transform.from_matrix(np.array(s["T_base_tool"])) for s in d["samples"]]
    B = [Transform.from_matrix(np.array(s["T_cam_tag"])) for s in d["samples"]]
    return A, B


# ----------------------------------------------------------------- touch points
def calibrate_touch_points(camera: CameraSource, detector: ArucoDetector, layout: MarkerLayout,
                           robot: RobotStateProvider, cal_cfg: dict, cal_dir="calibration",
                           points: str = "center", win: Window | None = None):
    """1) with the arm out of view, measure tag points with the camera;
       2) jog the TCP tip onto each point and record the robot position."""
    nf = cal_cfg["extrinsics"]["frames_per_sample"]
    win = win or Window("extrinsics: touch points", True)
    print("Step 1: move the arm OUT of the camera view. Measuring all visible tags...")
    seen: dict[int, Transform] = {}
    ids = [s.id for s in layout.by_id.values() if s.T_parent_tag is not None or s.frame == "gripper"]
    for _ in range(3):
        _preview(camera, detector, win, lambda d: ["measuring tags..."])
    for tid in ids:
        T, _ = average_tag_pose(camera, detector, tid, nf)
        if T is not None:
            seen[tid] = T
    if not seen:
        raise RuntimeError("no tags visible")
    targets = []   # (label, point in camera frame)
    for tid, T in seen.items():
        spec = layout.by_id[tid]
        if points == "corners":
            for k, p in enumerate(spec.object_points()):
                targets.append((f"tag {tid} corner {k} ({['TL', 'TR', 'BR', 'BL'][k]})", T @ p))
        else:
            targets.append((f"tag {tid} centre", T.t.copy()))
    print(f"  {len(targets)} target points from tags {sorted(seen)}")
    print("Step 2: jog the TCP tip (calibration.robot.tool_to_tcp must describe the tip!) onto each point.")
    p_cam, p_base, labels = [], [], []
    for label, pc in targets:
        r = ask(f"  touch {label}, then Enter (s = skip, q = finish) >").lower()
        if r == "q":
            break
        if r == "s":
            continue
        p_base.append(robot.get_tcp_pose().t)
        p_cam.append(pc)
        labels.append(label)
    res = solve_touch_points(np.array(p_cam), np.array(p_base))
    for lbl, e in zip(labels, res.per_point_mm):
        print(f"    {lbl}: {e:.1f} mm")
    print(f"  residual {res.residual_mm:.2f} mm over {len(labels)} points")
    d = _dataset_dir(cal_dir, "touch_points")
    save_yaml({"labels": labels, "p_cam": np.array(p_cam).tolist(), "p_base": np.array(p_base).tolist()},
              d / "samples.yaml")
    return ExtrinsicsResult(res.T_base_cam, "touch_points", res.residual_mm, None, len(labels),
                            extra={"dataset": str(d)})


def verify_extrinsics(ext: ExtrinsicsResult, camera, detector, layout, robot: RobotStateProvider | None = None,
                      n_frames: int = 10) -> list[str]:
    """Independent checks after calibration: base tags and/or gripper tag vs robot pose."""
    out = []
    frames = [camera.read() for _ in range(n_frames)]
    frames = [f for f in frames if f is not None]
    if layout.base and frames:
        errs = []
        for f in frames:
            dets = detector.detect_and_estimate(f.image, f.intrinsics)
            for dd in dets:
                spec = layout.by_id.get(dd.id)
                if spec in layout.base and dd.valid:
                    errs.append(np.linalg.norm((ext.T_base_cam @ dd.T_cam_tag).t - spec.T_parent_tag.t) * 1000)
        if errs:
            out.append(f"base tags: camera-measured vs configured position differ by {np.mean(errs):.1f} mm")
    if robot is not None and layout.gripper is not None and "T_tool_tag" in ext.extra:
        T_tool_tag = Transform.from_dict(ext.extra["T_tool_tag"])
        T, _ = average_tag_pose(camera, detector, layout.gripper.id, n_frames)
        if T is not None:
            pred = robot.get_state().T_base_tool @ T_tool_tag
            meas = ext.T_base_cam @ T
            out.append(f"gripper tag: robot-predicted vs camera-measured {np.linalg.norm(pred.t - meas.t) * 1000:.1f} mm")
    return out


def draw_verification(img, ext, intr):
    from ..viz.overlay import draw_frame_axes
    draw_frame_axes(img, ext.T_base_cam.inv(), intr, 0.15, 3, "robot base (calibrated)")
    return img


__all__ = ["calibrate_base_markers", "calibrate_hand_eye", "calibrate_touch_points", "solve_hand_eye_dataset",
           "load_hand_eye_dataset", "verify_extrinsics"]
