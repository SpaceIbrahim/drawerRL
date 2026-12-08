"""Runtime vision pipeline:  camera frame -> tags -> drawer state (robot base frame)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .calibration.base_markers import T_base_cam_from_base_markers
from .calibration.storage import ExtrinsicsResult, SceneState
from .camera.base import CameraSource, Frame
from .camera.factory import make_camera
from .config import load_vision_config
from .estimation.depth import refine_with_depth
from .estimation.drawer_state import DrawerState, DrawerStateEstimator
from .geometry import Transform
from .markers.detector import ArucoDetector, TagDetection
from .markers.layout import MarkerLayout

log = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    frame: Frame
    detections: list[TagDetection]
    state: DrawerState
    T_base_cam: Transform | None
    extrinsics_source: str
    notes: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)     # seconds per stage: read, detect, estimate
    roi: tuple | None = None                         # the window the tags were searched in (None = whole image)
    arm_mask: np.ndarray | None = None               # pixels covered by the arm (255), if the arm pose is known


class VisionPipeline:
    def __init__(self, vcfg: dict | None = None, camera: CameraSource | None = None,
                 extrinsics: ExtrinsicsResult | Transform | None = None, scene_state: SceneState | None = None,
                 load_files: bool = True):
        self.cfg = vcfg or load_vision_config()
        p = self.cfg["pipeline"]
        self.pcfg = p
        self.layout = MarkerLayout.from_config(self.cfg)
        self.detector = ArucoDetector(self.layout.dictionary, self.cfg["markers"].get("detector"),
                                      self.layout.by_id, p["pose"], p["quality"])
        self.camera = camera if camera is not None else make_camera(self.cfg)

        # extrinsics: camera pose in the robot base frame
        self.extrinsics_result = None
        from_file = False
        if isinstance(extrinsics, Transform):
            self.T_base_cam_fixed = extrinsics
        elif isinstance(extrinsics, ExtrinsicsResult):
            self.extrinsics_result, self.T_base_cam_fixed = extrinsics, extrinsics.T_base_cam
        elif load_files:
            try:
                self.extrinsics_result = ExtrinsicsResult.load(p["extrinsics_file"])
                self.T_base_cam_fixed = self.extrinsics_result.T_base_cam
                from_file = True
            except FileNotFoundError:
                log.warning("no extrinsics file yet (%s)", p["extrinsics_file"])
                self.T_base_cam_fixed = None
        else:
            self.T_base_cam_fixed = None

        # 2026-12-01: a measured correction of the calibrated camera POSITION (base frame, m), null = none.  Shifting
        # the camera shifts everything it sees -- cabinet, handle, placement, task frame -- by the same vector.  For a
        # camera error measured with the arm (fingertips vs drawer face at a known pose); the closed reference records
        # it and the provenance check refuses a reference made with a different one.
        off = p.get("extrinsics_offset_m")
        self.extrinsics_offset = None if off is None else np.asarray(off, float).reshape(3)
        # the offset belongs to ONE calibration: after a recalibration it is not applied and the provenance check
        # stops the run until it is re-measured (or set to null)
        self.extrinsics_offset_stale = None
        if self.extrinsics_offset is not None and (not from_file or self.cfg["camera"].get("source") == "mujoco"):
            # measured against the calibration FILE on the real camera: not for a calibration handed in directly
            # (tests, sim truth) or the simulated camera, which has its own truth
            self.extrinsics_offset = None
        for_cal = p.get("extrinsics_offset_for")
        if (self.extrinsics_offset is not None and for_cal and self.extrinsics_result is not None
                and str(for_cal) != str(self.extrinsics_result.created)):
            self.extrinsics_offset_stale = (f"pipeline.extrinsics_offset_m was measured for the calibration of "
                                            f"{for_cal}, the current one is {self.extrinsics_result.created}: "
                                            "re-measure it (docs/lab_procedure.md) or set it to null")
            log.warning(self.extrinsics_offset_stale)
            self.extrinsics_offset = None
        if self.extrinsics_offset is not None and self.T_base_cam_fixed is not None:
            T = self.T_base_cam_fixed
            self.T_base_cam_fixed = Transform(T.R, T.t + self.extrinsics_offset)
            log.warning("camera position corrected by %s mm (pipeline.extrinsics_offset_m)",
                        np.round(self.extrinsics_offset * 1000, 1).tolist())
        if scene_state is None and load_files:
            scene_state = SceneState.load(p["scene_state_file"])
        self.scene_state = scene_state
        # v9 "scene_model": static cabinet pose + tracked opening, tags and depth fused (estimation/scene_model.py);
        # "scene_model_gripper": the same, plus the gripper tag (id 20) as a moving reference next to the handle: the
        #   camera's error there is measured on the tag and removed from the handle (estimation/gripper_tag.py);
        # "tags": the v8 per-frame 6-DoF tag fusion (estimation/drawer_state.py)
        self.estimator_name = p.get("estimator", "tags")
        if self.estimator_name not in ("scene_model", "scene_model_gripper", "tags"):
            raise ValueError(f"pipeline.estimator must be scene_model | scene_model_gripper | tags, "
                             f"not {self.estimator_name!r}")
        self.scene_model = self.estimator_name in ("scene_model", "scene_model_gripper")
        if self.scene_model:
            from .estimation.scene_model import SceneModelEstimator
            self.estimator = SceneModelEstimator(self.layout, p, self.cfg["env"]["drawer"],
                                                 scene_state.T_base_cabinet if scene_state else None,
                                                 scene_state.extra if scene_state else None)
        else:
            self.estimator = DrawerStateEstimator(self.layout, p, scene_state.T_base_cabinet if scene_state else None)
        self.T_base_cam = self.T_base_cam_fixed
        self._occluders = None          # arm boxes (robot base frame), set by the deploy loop
        self.gripper, self.gripper_offset, self.gripper_problems = None, {}, []
        if self.estimator_name == "scene_model_gripper":
            self._init_gripper(load_files)
        self._frame_n = 0
        self._roi_expected: set[int] = set()

    # ------------------------------------------------------------------ setup
    def set_scene_state(self, scene_state: SceneState | None):
        self.scene_state = scene_state
        self.estimator.T_base_cab_ref = scene_state.T_base_cabinet if scene_state else None
        if hasattr(self.estimator, "set_extra"):
            self.estimator.set_extra(scene_state.extra if scene_state else {})
        self.estimator.reset()

    def record_reference(self, n: int = 30, use_depth: bool | None = None, extrinsics_created: str = ""):
        """Record the closed-drawer reference from ``n`` camera frames (drawer CLOSED, robot out of view) and make it
        the pipeline's reference.  Returns (SceneState or None, stats).

        scene_model: the upright cabinet pose from every corner of every cabinet / drawer tag in each frame, plus the
        depth plane of the drawer front; robust average over the frames; then the depth map's reading of the closed
        drawer (its constant offset, subtracted from depth openings later).  tags: the v8 method."""
        from .scene.reference import record_closed_reference
        self.set_scene_state(None)
        if self.T_base_cam is None:
            return None, {"error": "no extrinsics"}
        if not self.scene_model:
            fronts = []
            for _ in range(n):
                out = self.step()
                if out is None:
                    continue
                T, _ = self.estimator.front_from_drawer_tags(out.detections, out.T_base_cam)
                if T is not None:
                    fronts.append(T)
            if len(fronts) < max(2, n // 3):
                return None, {"n": len(fronts), "error": f"drawer tags seen in only {len(fronts)} frames"}
            state = record_closed_reference(fronts, self.layout, extrinsics_created)
            spread = float(np.std([f.t for f in fronts], axis=0).max() * 1000)
            self.set_scene_state(state)
            return state, {"n": len(fronts), "spread_mm": spread}
        from .estimation.scene_model import (CabinetEstimator, CabinetModel, depth_scale_from_reference,
                                             opening_from_depth)
        use_depth = self.pcfg.get("scene_model", {}).get("use_depth", True) if use_depth is None else use_depth
        model = CabinetModel(self.layout, self.cfg["env"]["drawer"])
        min_side = float(self.pcfg["quality"].get("min_side_px", 15.0))
        fix_z = (self.pcfg.get("scene_model") or {}).get("fix_z")
        est = CabinetEstimator(model, use_depth=use_depth, min_side_px=min_side, fix_z=fix_z)
        frames = []
        for _ in range(n):
            f = self.camera.read()
            if f is None:
                continue
            dets = self.detector.detect_and_estimate(f.image, f.intrinsics, self._priors())
            est.add(dets, f.intrinsics, self.T_base_cam, f.depth if use_depth else None)
            frames.append(f)
        T, stats = est.result()
        if T is None or stats.get("n", 0) < max(2, n // 3):
            return None, {**stats, "error": f"cabinet fitted in only {stats.get('n', 0)} of {len(frames)} frames"}
        extra = {"estimator": "scene_model", **{k: v for k, v in stats.items()}}
        if use_depth:
            scale = 1.0
            if self.pcfg.get("scene_model", {}).get("depth_scale_correction", True):
                ks = [depth_scale_from_reference(f.depth, f.intrinsics, self.T_base_cam, T, model)[0]
                      for f in frames[-10:] if f.depth is not None]
                ks = [k for k in ks if k is not None]
                if ks:
                    k = float(np.median(ks))
                    if 0.9 < k < 1.1:
                        scale = k
                        extra["depth_scale"] = scale
                        stats["depth_scale_pct"] = round((scale - 1.0) * 100, 2)
                    else:
                        stats["depth_scale_rejected"] = round(k, 4)
            vals = [opening_from_depth(f.depth, f.intrinsics, self.T_base_cam, T, model, 0.0, 0.0, scale=scale)[0]
                    for f in frames[-10:] if f.depth is not None]
            vals = [v for v in vals if v is not None]
            if vals:
                extra["depth_opening_bias_m"] = float(np.median(vals))
                stats["depth_opening_bias_mm"] = round(float(np.median(vals)) * 1000, 1)
        extra["extrinsics_offset_m"] = None if self.extrinsics_offset is None else self.extrinsics_offset.round(4).tolist()
        state = SceneState(T, extrinsics_created=extrinsics_created, extra=extra)
        self.set_scene_state(state)
        return state, stats

    # ------------------------------------------------------------- provenance
    def provenance(self) -> dict:
        """Which calibration and scene reference this pipeline runs on (for every run log): file hashes, dates,
        methods, the depth settings."""
        import hashlib

        from .config import resolve_path

        def sha(path):
            try:
                return hashlib.sha256(resolve_path(path).read_bytes()).hexdigest()[:16]
            except (OSError, TypeError):
                return None
        p, e, sc = self.pcfg, self.extrinsics_result, self.scene_state
        out = {"estimator": p.get("estimator", "tags"),
               "use_depth_refinement": bool(p["pose"].get("use_depth_refinement", False)),
               "scene_model_use_depth": bool((p.get("scene_model") or {}).get("use_depth", False)),
               "extrinsics_file": str(p["extrinsics_file"]), "extrinsics_sha256": sha(p["extrinsics_file"]),
               "scene_state_file": str(p["scene_state_file"]), "scene_state_sha256": sha(p["scene_state_file"])}
        if e is not None:
            out.update(extrinsics_created=e.created, extrinsics_method=e.method, extrinsics_residual_mm=e.residual_mm,
                       extrinsics_depth_refined=e.extra.get("depth_refined"), camera_serial=e.camera_serial)
        if self.gripper is not None:
            g = self.gripper_offset
            out.update(gripper_tag_file=str((p.get("gripper_tag") or {}).get("offset_file", "calibration/gripper_tag.yaml")),
                       gripper_tag_created=g.get("created"), gripper_tag_extrinsics=g.get("extrinsics_created"),
                       gripper_tag_residual_mm=g.get("residual_mm"),
                       gripper_tag_mode=self.gripper.c["correct"])
        if sc is not None:
            out.update(scene_created=sc.created, scene_extrinsics_created=sc.extrinsics_created,
                       scene_estimator=sc.extra.get("estimator", "tags"), depth_scale=sc.extra.get("depth_scale"),
                       depth_opening_bias_m=sc.extra.get("depth_opening_bias_m"))
        return out

    def check_provenance(self, camera_serial=None) -> tuple[list[str], list[str]]:
        """(problems, warnings) about the calibration / scene this pipeline would run on.  Problems should stop a real
        run (``pipeline.yaml provenance.enforce: false`` turns them into warnings).  Audit C4: a calibration solved
        with depth-corrected tag poses while run time used none, and a scene reference older than the cabinet's last
        slide, both went unnoticed on 2026-11-19."""
        import datetime as dt
        pc = self.pcfg.get("provenance") or {}
        probs, warns = [], []
        e, sc = self.extrinsics_result, self.scene_state
        if e is None:
            probs.append("no camera calibration loaded")
        else:
            dr, want = e.extra.get("depth_refined"), bool(self.pcfg["pose"].get("use_depth_refinement", False))
            if pc.get("require_depth_match", True):
                if dr is None:
                    probs.append(f"calibration of {e.created} does not record whether its tag poses were depth-corrected "
                                 "(those before 2026-11-23 were, run time is not): recalibrate "
                                 "(scripts/vision/calibrate_extrinsics.py --method hand_eye)")
                elif bool(dr) != want:
                    probs.append(f"calibration tag poses depth-corrected={bool(dr)} but run time uses {want}: recalibrate")
            if camera_serial is not None and e.camera_serial not in (None, "") and str(e.camera_serial) != str(camera_serial):
                probs.append(f"calibration is for camera {e.camera_serial}, this camera is {camera_serial}")
            box = e.extra.get("tool_box_m")
            if box and sc is not None and self.scene_model:
                h = sc.T_base_cabinet @ self.estimator.model.handle_closed
                lo, hi = np.asarray(box[0]) - 0.08, np.asarray(box[1]) + 0.08
                if np.any(h < lo) or np.any(h > hi):
                    warns.append(f"the handle {np.round(h, 3).tolist()} m is outside the region the hand-eye samples "
                                 "covered (+8 cm): calibrate with poses near the drawer")
        if sc is None:
            probs.append("no closed-drawer reference: run scripts/vision/setup_scene.py")
        else:
            if pc.get("require_scene_matches_extrinsics", True) and e is not None and sc.extrinsics_created != e.created:
                probs.append(f"the closed-drawer reference ({sc.created}) was recorded with calibration "
                             f"'{sc.extrinsics_created or '?'}', not the current one ({e.created}): re-run setup_scene.py")
            if self.extrinsics_offset_stale:
                probs.append(self.extrinsics_offset_stale)
            ref_off = sc.extra.get("extrinsics_offset_m")
            cur_off = None if self.extrinsics_offset is None else self.extrinsics_offset.round(4).tolist()
            if (ref_off is None) != (cur_off is None) or (ref_off is not None and
                                                          not np.allclose(ref_off, cur_off, atol=5e-4)):
                probs.append(f"the closed-drawer reference was recorded with camera offset {ref_off}, the pipeline now "
                             f"uses {cur_off} (pipeline.extrinsics_offset_m): re-run setup_scene.py")
            est = self.pcfg.get("estimator", "tags")
            est = "scene_model" if est == "scene_model_gripper" else est        # same closed-drawer reference
            if sc.extra.get("estimator", "tags") != est:
                probs.append(f"the closed-drawer reference was recorded for the '{sc.extra.get('estimator', 'tags')}' "
                             f"estimator, the pipeline runs '{est}': re-run setup_scene.py")
            max_h = pc.get("max_scene_age_h")
            if max_h is not None:
                try:
                    age = (dt.datetime.now() - dt.datetime.fromisoformat(sc.created)).total_seconds() / 3600
                except ValueError:
                    age = float("inf")
                if age > float(max_h):
                    probs.append(f"the closed-drawer reference is {age:.0f} h old (limit {max_h} h): re-run setup_scene.py "
                                 "(the cabinet may have moved)")
            if (self.scene_model and (self.pcfg.get("scene_model") or {}).get("use_depth", False)
                    and (self.pcfg.get("scene_model") or {}).get("depth_scale_correction", True)
                    and "depth_scale" not in sc.extra):
                warns.append("the reference has no depth scale (recorded before 2026-11-23): re-run setup_scene.py")
        probs += list(self.gripper_problems)
        if not pc.get("enforce", True):
            warns, probs = probs + warns, []
        return probs, warns

    def set_occluders(self, boxes) -> None:
        """The arm's link boxes (list of (8, 3) corners, robot base frame) for the next frame, or None."""
        self._occluders = boxes

    def _init_gripper(self, load_files: bool) -> None:
        """The gripper-tag reference: tag 20's offset on the hand from ``gripper_tag.T_tcp_tag`` (tests, simulation)
        or ``gripper_tag.offset_file`` (scripts/vision/fit_gripper_tag.py, refused if fitted with another
        calibration)."""
        from .estimation.gripper_tag import GripperTagCorrector, load_tag_offset
        gc = dict(self.pcfg.get("gripper_tag") or {})
        if self.layout.gripper is None:
            raise ValueError("estimator scene_model_gripper needs markers.yaml gripper_marker")
        T = None
        if gc.get("T_tcp_tag") is not None:
            T = Transform.from_dict(gc["T_tcp_tag"])
            self.gripper_offset = {"source": "config"}
        elif load_files:
            created = self.extrinsics_result.created if self.extrinsics_result is not None else None
            T, self.gripper_offset, self.gripper_problems = load_tag_offset(
                gc.get("offset_file", "calibration/gripper_tag.yaml"), created)
        else:
            self.gripper_problems = ["no gripper tag offset (gripper_tag.T_tcp_tag)"]
        face = abs(float(self.layout.frames.handle_in_front[0]))       # bar centre in front of the drawer face
        self.gripper = GripperTagCorrector(gc, T, self.layout.gripper.id, face)

    def set_gripper_pose(self, T_base_tcp: Transform | None, speed: float | None = None) -> None:
        """The hand's TCP pose (robot base frame, kinematic twin) at the capture time of the next image, and its speed
        (m/s).  Only used by the scene_model_gripper estimator."""
        if self.gripper is not None:
            self.gripper.set_arm_pose(T_base_tcp, speed)

    def gripper_report(self) -> dict | None:
        return None if self.gripper is None else {**self.gripper.report(), "problems": list(self.gripper_problems)}

    def _arm_mask(self, frame: Frame):
        oc = self.pcfg.get("occlusion") or {}
        if not oc.get("enabled", True) or not self._occluders or self.T_base_cam is None:
            return None
        from .estimation.occlusion import occlusion_mask
        return occlusion_mask(self._occluders, self.T_base_cam, frame.intrinsics, frame.image.shape,
                              int(oc.get("dilate_px", 8)))

    def _roi(self, frame: Frame):
        """Where the drawer / cabinet tags must be, from the cabinet reference and the tracked opening (pixels), or
        None for a full-image search (periodically, after a miss, or when nothing is tracked yet)."""
        rc = self.pcfg.get("roi") or {}
        self._frame_n += 1
        if (not rc.get("enabled", False) or not self.scene_model or self.T_base_cam is None
                or self.estimator.T_base_cab_ref is None or self.estimator.kf.x is None or not self._roi_expected
                or self._frame_n % max(1, int(rc.get("full_frame_every", 15))) == 0
                or self.pcfg["extrinsics_mode"] == "live_base_marker"):
            return None
        from .estimation.scene_model import project
        est, m = self.estimator, self.estimator.model
        s = float(est.kf.value(est.kf.t))
        ds = float(rc.get("opening_margin_m", 0.06))
        lo, hi = self.pcfg["opening"]["clip"]
        pts = [m.tag_corners(spec, float(np.clip(o, lo, hi))) for spec in m.specs.values() if spec.T_parent_tag is not None
               for o in (s - ds, s + ds)]
        pts += [m.tag_corners(spec) for spec in m.cab_specs.values() if spec.T_parent_tag is not None]
        pred = self.gripper.predicted_tag() if self.gripper is not None else None
        if pred is not None:                         # the gripper tag, when it is near the handle (where it is used)
            h = est.T_base_cab_ref @ m.handle(float(np.clip(s, lo, hi)))
            if np.linalg.norm(pred.t - h) < float(self.gripper.c["max_range_m"]) + 0.1:
                corners = pred @ self.layout.gripper.object_points()
                pts.append(est.T_base_cab_ref.inv() @ corners)
        if not pts:
            return None
        P = (self.T_base_cam.inv() @ est.T_base_cab_ref) @ np.vstack(pts)
        if np.any(P[:, 2] < 0.1):
            return None
        uv = project(frame.intrinsics, P)
        H, W = frame.image.shape[:2]
        mg = float(rc.get("margin_px", 40))
        x0, y0 = np.floor(uv.min(0) - mg).astype(int)
        x1, y1 = np.ceil(uv.max(0) + mg).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 32 or y1 - y0 < 32 or (x1 - x0) * (y1 - y0) > 0.6 * W * H:
            return None
        return (int(x0), int(y0), int(x1), int(y1))

    def set_extrinsics(self, T_base_cam: Transform):
        self.T_base_cam_fixed = self.T_base_cam = T_base_cam
        self.estimator.reset()

    def _priors(self) -> dict:
        """Expected tag orientations in the camera frame, used to resolve planar pose ambiguity."""
        if self.T_base_cam is None:
            return {}
        R_cam_base = self.T_base_cam.R.T
        pri = {b.id: R_cam_base @ b.T_parent_tag.R for b in self.layout.base}
        T_cab = self.estimator.T_base_cab_ref
        if T_cab is not None:
            for d in self.layout.drawer_tags:
                pri[d.id] = R_cam_base @ T_cab.R @ d.T_parent_tag.R      # drawer front axes = cabinet axes
            for c in self.layout.cabinet_tags or ([self.layout.cabinet] if self.layout.cabinet else []):
                pri[c.id] = R_cam_base @ T_cab.R @ c.T_parent_tag.R
        pred = self.gripper.predicted_tag() if self.gripper is not None else None
        if pred is not None:                         # the arm says how tag 20 is turned: resolves a flipped pose
            pri[self.layout.gripper.id] = R_cam_base @ pred.R
        return pri

    # -------------------------------------------------------------------- run
    def process(self, frame: Frame) -> PipelineOutput:
        notes = []
        t0 = time.perf_counter()
        roi = self._roi(frame)
        dets = self.detector.detect_and_estimate(frame.image, frame.intrinsics, self._priors(), roi)
        if roi is not None and not ({d.id for d in dets} & self._roi_expected):
            roi = None                                   # lost the drawer tags in the window: search the whole image
            dets = self.detector.detect_and_estimate(frame.image, frame.intrinsics, self._priors())
        if self.scene_model:
            m = self.estimator.model
            # Track only moving drawer tags so static cabinet tags (6, 7) cannot suppress full-frame fallback.
            self._roi_expected = {d.id for d in dets} & set(m.specs)
        t1 = time.perf_counter()
        arm_mask = self._arm_mask(frame)
        if self.pcfg["pose"].get("use_depth_refinement") and frame.depth is not None:
            for d in dets:
                if d.T_cam_tag is not None:
                    refine_with_depth(d, frame.depth, frame.intrinsics, self.pcfg["pose"]["depth_patch_shrink"])

        source = "fixed"
        if self.pcfg["extrinsics_mode"] == "live_base_marker" and self.layout.base:
            T, rms, used = T_base_cam_from_base_markers(dets, self.layout, frame.intrinsics, self.T_base_cam)
            if T is not None and rms < self.pcfg["quality"]["max_reprojection_px"]:
                self.T_base_cam, source = T, f"live({used})"
            else:
                self.T_base_cam = self.T_base_cam_fixed
        if self.T_base_cam is None:
            notes.append("no extrinsics: run calibrate_extrinsics.py")
            state = DrawerState(frame.timestamp, messages=["no extrinsics"])
            return PipelineOutput(frame, dets, state, None, "none", notes)

        if self.scene_model:
            state = self.estimator.update(dets, self.T_base_cam, frame.timestamp, frame.intrinsics, frame.depth,
                                          mask=arm_mask)
            if self.gripper is not None:
                state = self.gripper.apply(dets, self.T_base_cam, state)
        else:
            state = self.estimator.update(dets, self.T_base_cam, frame.timestamp)
        return PipelineOutput(frame, dets, state, self.T_base_cam, source, notes,
                              {"detect": t1 - t0, "estimate": time.perf_counter() - t1}, roi, arm_mask)

    def step(self) -> PipelineOutput | None:
        t0 = time.perf_counter()
        f = self.camera.read()
        if f is None:
            return None
        t_read = time.perf_counter() - t0
        out = self.process(f)
        out.timings["read"] = t_read
        return out

    def __enter__(self):
        self.camera.open()
        return self

    def __exit__(self, *exc):
        self.camera.close()
