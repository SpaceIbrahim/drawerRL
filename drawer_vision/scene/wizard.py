"""Step-by-step scene setup for the real robot cell.

  1. camera + intrinsics check
  2. tag visibility / image quality (live, with advice on moving the camera)
  3. extrinsics check (exists, residual, age, consistency with base tags)
  4. record the CLOSED-drawer reference (cabinet pose in the robot base frame)
  5. verify the opening measurement against a ruler
  6. compare the real drawer pose with what the policy was trained on, and print
     sim overrides to retrain on the real placement
Writes calibration/scene_state.yaml and calibration/scene_report.yaml.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..calibration.storage import ExtrinsicsResult
from ..config import save_yaml
from ..pipeline import VisionPipeline
from ..ui import Window, ask, confirm
from ..viz.overlay import draw_hud, render_output
from .checks import (FAIL, WARN, CheckResult, check_against_training, check_camera_geometry, check_extrinsics,
                     check_intrinsics, check_tag_visibility)
from .reference import placement_from_cabinet, record_closed_reference, sim_overrides


class SceneSetupWizard:
    def __init__(self, vcfg: dict, interactive: bool = True, gui: bool = True, n_frames: int = 30,
                 camera=None, sim_truth: bool = False, check_env: dict | None = None, check_env_name: str = "configs/"):
        self.cfg = vcfg
        # step [6] judges the placement with THIS policy's training range and arm map (setup_scene.py --agent; the
        # vision config's env is configs/, which since v11 is not the deployed v10 policy's)
        self.check_env, self.check_env_name = check_env, check_env_name
        self.interactive = interactive
        self.n = n_frames
        self.pipe = VisionPipeline(vcfg, camera=camera)
        self.win = Window("scene setup", gui)
        self.results: list[CheckResult] = []
        self.sim_truth = sim_truth
        self.report: dict = {}

    # ------------------------------------------------------------------ utils
    def _log(self, results):
        for r in results if isinstance(results, list) else [results]:
            print("  " + str(r))
            self.results.append(r)

    def _frames(self, n):
        outs = []
        for _ in range(n):
            o = self.pipe.step()
            if o is None:
                break
            outs.append(o)
            self.win.show(render_output(o, self.cfg["pipeline"]["display"]))
        return outs

    def _live_until_enter(self, title: str):
        """GUI: show live view until SPACE/Enter.  Headless: ask on the terminal."""
        if not self.interactive:
            return
        if not self.win.enabled:
            ask(f"{title} -- press Enter when ready")
            return
        print(f"  {title} -- press SPACE in the window when ready")
        while True:
            o = self.pipe.step()
            if o is None:
                return
            img = render_output(o, self.cfg["pipeline"]["display"])
            draw_hud(img, [title, "SPACE = continue"], origin=(10, img.shape[0] - 40), color=(0, 255, 255))
            if self.win.show(img) in (ord(" "), 13):
                return

    # ------------------------------------------------------------------ steps
    def step_camera(self):
        print("\n[1] Camera")
        self._log(check_intrinsics(self.pipe.camera.intrinsics))
        if self.pipe.camera.has_depth:
            on = self.pipe.pcfg["pose"].get("use_depth_refinement")
            self._log(CheckResult("depth", "OK", f"depth available (tag distance refinement {'on' if on else 'off'})"))
        else:
            self._log(CheckResult("depth", WARN, "no depth: tag distance from monocular PnP only"))

    def step_visibility(self):
        print("\n[2] Tag visibility")
        self._live_until_enter("Make sure the drawer is CLOSED and all tags are visible")
        outs = self._frames(self.n)
        seen = Counter(d.id for o in outs for d in o.detections if d.valid)
        last = outs[-1].detections if outs else []
        self._log(check_tag_visibility(last, self.pipe.layout, seen, len(outs)))
        return outs

    def step_extrinsics(self, outs):
        print("\n[3] Extrinsics (camera pose in robot base frame)")
        ext = self.pipe.extrinsics_result
        if self.sim_truth:
            gt = self.pipe.camera.ground_truth()
            ext = ExtrinsicsResult(gt["T_base_cam"], "sim_ground_truth", 0.0)
            self.pipe.set_extrinsics(ext.T_base_cam)
        intr = self.pipe.camera.intrinsics
        self._log(check_extrinsics(ext, outs[-1].detections if outs else [], self.pipe.layout, intr))
        # tag-10 camera pose per frame, for the check at the handle in step [6]
        self.T_base_cam_tag10 = []
        if ext is not None and self.pipe.layout.base:
            from ..calibration.base_markers import T_base_cam_from_base_markers
            for o in outs:
                T, _, _ = T_base_cam_from_base_markers(o.detections, self.pipe.layout, intr, ext.T_base_cam)
                if T is not None:
                    self.T_base_cam_tag10.append(T)
        return ext is not None

    def step_reference(self):
        print("\n[4] Closed-drawer reference")
        self._live_until_enter("CLOSE the drawer fully and keep the robot out of the camera view")
        if self.pipe.scene_model:            # v9: static cabinet model from every tag corner + the depth plane
            ext = self.pipe.extrinsics_result
            state, st = self.pipe.record_reference(self.n, extrinsics_created=ext.created if ext else "")
            if state is None:
                self._log(CheckResult("closed reference", FAIL, st.get("error", "no cabinet pose")))
                return None
            yaw = math.degrees(math.atan2(state.T_base_cabinet.R[1, 0], state.T_base_cabinet.R[0, 0]))
            good = st["spread_mm"] < 2.0 and st["spread_deg"] < 0.5 and st["rms_px"] < 1.5
            msg = (f"cabinet at {np.round(state.T_base_cabinet.t, 3).tolist()} m, yaw {yaw:.1f} deg from "
                   f"{st['n_inliers']}/{st['n']} frames (spread {st['spread_mm']:.1f} mm / {st['spread_deg']:.2f} deg, "
                   f"corner fit {st['rms_px']:.2f} px, tags {st['tags']})")
            if "depth_vs_tags_yaw_deg" in st:
                msg += f"; depth plane vs tags yaw {st['depth_vs_tags_yaw_deg']:+.2f} deg"
            if "depth_opening_bias_mm" in st:
                msg += f"; depth reads the closed drawer {st['depth_opening_bias_mm']:+.1f} mm (subtracted)"
            if "depth_scale_pct" in st:
                msg += f"; depth scale {st['depth_scale_pct']:+.2f} % (corrected)"
            if "depth_scale_rejected" in st:
                msg += f"; depth scale {st['depth_scale_rejected']:.3f} implausible, NOT corrected -- check the calibration"
            if not good:
                msg += " -- noisy: check the tag sizes / positions in markers.yaml and that nothing moves"
            self._log(CheckResult("closed reference", "OK" if good else WARN, msg))
            if abs(st.get("depth_vs_tags_yaw_deg", 0.0)) > 1.5:
                self._log(CheckResult("depth vs tags", WARN, "the depth plane and the tags disagree on the cabinet "
                                      "yaw by > 1.5 deg: are the drawer tags flat and square to the front?"))
            return state
        self.pipe.set_scene_state(None)
        fronts = []
        for o in self._frames(self.n):
            T, _ = self.pipe.estimator.front_from_drawer_tags(o.detections, o.T_base_cam)
            if T is not None:
                fronts.append(T)
        if len(fronts) < self.n // 3:
            self._log(CheckResult("closed reference", FAIL, f"drawer tags seen in only {len(fronts)} frames"))
            return None
        ext = self.pipe.extrinsics_result
        state = record_closed_reference(fronts, self.pipe.layout, ext.created if ext else "")
        spread = np.std([f.t for f in fronts], axis=0).max() * 1000
        self._log(CheckResult("closed reference", "OK" if spread < 3 else WARN,
                              f"cabinet at {np.round(state.T_base_cabinet.t, 3).tolist()} m, "
                              f"yaw {placement_from_cabinet(state.T_base_cabinet)['yaw_deg']:.1f} deg "
                              f"({len(fronts)} frames, noise {spread:.1f} mm)"))
        if self.pipe.layout.cabinet:
            T_cabs = [self.pipe.estimator.cabinet_from_tag(o.detections, o.T_base_cam) for o in self._frames(10)]
            T_cabs = [t for t in T_cabs if t is not None]
            if T_cabs:
                diff = np.linalg.norm(np.mean([t.t for t in T_cabs], 0) - state.T_base_cabinet.t) * 1000
                self._log(CheckResult("cabinet tag vs drawer tags", "OK" if diff < 8 else WARN,
                                      f"cabinet pose from the two methods differs by {diff:.1f} mm" +
                                      ("" if diff < 8 else " -- re-measure the cabinet tag position in markers.yaml")))
        self.pipe.set_scene_state(state)
        return state

    def step_provenance(self):
        """What scripts/real/run_real.py will refuse (calibration / reference provenance, audit C4)."""
        print("\n[7] Calibration / reference provenance (checked again by run_real.py)")
        try:
            serial = self.pipe.camera.intrinsics.meta.get("serial")
        except (RuntimeError, AttributeError):
            serial = None
        if self.sim_truth:
            return
        probs, warns = self.pipe.check_provenance(camera_serial=serial)
        for m in probs:
            self._log(CheckResult("provenance", FAIL, m))
        for m in warns:
            self._log(CheckResult("provenance", WARN, m))
        if not probs and not warns:
            self._log(CheckResult("provenance", "OK", "calibration and reference match the run-time settings"))

    def step_opening_check(self):
        print("\n[5] Opening measurement check")
        if not self.interactive:
            return
        if not confirm("  Pull the drawer open by a measured amount (e.g. 10 cm) to verify?", True):
            return
        self._live_until_enter("Open the drawer and hold it still")
        true_cm = float(ask("  how far is it open (cm, measured with a ruler)?", "10"))
        outs = self._frames(15)
        vals = [o.state.drawer_opening for o in outs if o.state.valid and o.state.opening_valid]
        if not vals:
            self._log(CheckResult("opening", FAIL, "no valid opening estimate"))
            return
        est = float(np.median(vals)) * 100
        err = est - true_cm
        self._log(CheckResult("opening", "OK" if abs(err) < 1.0 else WARN,
                              f"measured {est:.1f} cm vs ruler {true_cm:.1f} cm (error {err:+.1f} cm)" +
                              ("" if abs(err) < 1.0 else " -- check tag sizes / handle offsets in the configs")))

    def step_training_match(self, state, outs):
        print("\n[6] Real drawer vs training setup")
        if state is None:
            return
        handle = state.T_base_cabinet @ (self.pipe.layout.frames.T_cab_front_closed @ self.pipe.layout.frames.handle_in_front)
        axis = state.T_base_cabinet.apply_dir(self.pipe.layout.frames.open_axis_cab)
        env = self.check_env or self.cfg["env"]
        print(f"  (placement checked against {self.check_env_name}'s training range and arm map)")
        self._log(check_against_training(state.T_base_cabinet, handle, env))
        self._log(check_camera_geometry(self.pipe.T_base_cam, handle, axis))
        # the calibration where it matters: at the handle (tag 10 vs hand-eye), and the tape check that decides
        from ..calibration.base_markers import describe_handle_shift, handle_shift_from_base_tags
        c = handle_shift_from_base_tags(self.pipe.T_base_cam, getattr(self, "T_base_cam_tag10", []), handle, axis)
        st, msg = describe_handle_shift(c)
        self._log([CheckResult("calibration at the handle", st, msg)])
        self.report["handle_check"] = c
        r_cm = float(np.hypot(*handle[:2]) * 100)
        print(f"  TAPE CHECK: base centre to the middle of the handle bar, horizontally, should read {r_cm:.1f} cm. "
              "More than 1 cm off = the camera calibration is off near the drawer (the push guard stops in the "
              "wrong place)")
        pc = (env["task"]["randomization"].get("placement") or {})
        if pc.get("mode") == "table":         # v9: report the placement in the training parametrisation
            from drawer_rl.placement import placement_from_cabinet as pfc
            T = state.T_base_cabinet
            p = pfc(T.t, math.degrees(math.atan2(T.R[1, 0], T.R[0, 0])), env["drawer"], env["scene"])
            p = {k: round(float(v), 4) for k, v in p.items()}
            print(f"  placement: {p}  (rehearse it in sim: scripts/real/rehearse.py --placement "
                  f"{p['theta_deg']} {p['r']} {p['delta_deg']} {p['dz']})")
            self.report["placement"] = p
        else:
            ov = sim_overrides(state.T_base_cabinet, self.cfg["env"])
            print("  To train / evaluate in sim with the REAL placement add:\n    --set " + " ".join(ov))
            self.report["sim_overrides"] = ov
        self.report["handle_closed_base"] = handle.round(4).tolist()

    # -------------------------------------------------------------------- run
    def run(self) -> bool:
        p = self.cfg["pipeline"]
        with self.pipe:
            self.step_camera()
            outs = self.step_visibility()
            if not self.step_extrinsics(outs):
                print("\nStop: calibrate the extrinsics first (scripts/vision/calibrate_extrinsics.py).")
                return False
            state = self.step_reference()
            if state is not None:
                state.save(p["scene_state_file"])
                print(f"  saved {p['scene_state_file']}")
            self.step_opening_check()
            self.step_training_match(state, outs)
            self.step_provenance()
        self.win.close()
        n_fail = sum(r.status == FAIL for r in self.results)
        n_warn = sum(r.status == WARN for r in self.results)
        self.report["checks"] = [{"name": r.name, "status": r.status, "message": r.message} for r in self.results]
        save_yaml(self.report, f"{p['calibration_dir']}/scene_report.yaml")
        print(f"\nSummary: {len(self.results)} checks, {n_fail} FAIL, {n_warn} WARN "
              f"(report: {p['calibration_dir']}/scene_report.yaml)")
        return n_fail == 0
