# Vision pipeline (ZED 2 + ArUco) — real-world drawer state

The trained policy needs three drawer quantities, all in the **robot base frame**:
`handle_pos` (handle-bar centre), `drawer_axis` (direction it opens) and `drawer_opening` (metres).
In sim they come from MuJoCo. On the real robot they come from this pipeline:

```
ZED 2 frame ──► ArUco detection (in a window around the predicted tags) ──► tag corners
            ──► T_base_camera (extrinsic calibration) + static cabinet pose (setup_scene.py)
            ──► opening: 1-D fit of the drawer-tag corners + drawer-front depth plane (arm masked out), Kalman filter
            ──► handle / axis / opening, stamped with the image's capture time
            ──► deploy loop: predicted forward to the control time ──► policy observation
```

Two estimators exist (`pipeline.yaml estimator`): **`scene_model`** (v9, default, described below) and **`tags`**
(v8: a 6-DoF pose per tag per frame, averaged; see "How the drawer state is computed (v8)").

The drawer geometry (where the handle is on the drawer front) is read from `configs/drawer.yaml`,
the same file the simulator uses, so the sim and the real pipeline can't disagree about it.

## Package layout (`drawer_vision/`)

| Module | Purpose |
|---|---|
| `config.py` | Loads `configs/vision/*.yaml` plus the env configs (`--set` overrides work) |
| `geometry.py` | `Transform` (SE(3)), averaging, Kabsch, look-at, tag orientation presets |
| `camera/` | `CameraSource` interface. `zed.py` (SDK, depth), `uvc.py` (ZED as a webcam), `replay.py` (recordings), `mujoco_sim.py` (virtual ZED with real tag geometry), `zed_conf.py` (factory calibration file), `factory.py` |
| `markers/` | `layout.py` (where every tag is, drawer frames), `detector.py` (detection, pose, quality gating), `generate.py` (printable tags/boards), `dictionary.py` |
| `calibration/` | `intrinsics.py` (ChArUco), `base_markers.py`, `hand_eye.py`, `touch_points.py` (three extrinsic methods), `procedures.py` (interactive capture flows), `sampling.py`, `storage.py` (YAML results) |
| `estimation/` | `scene_model.py` (v9: static cabinet model + opening tracker), `occlusion.py` (arm boxes → image mask), `drawer_state.py` (`DrawerState`, v8 estimator), `filters.py` (gated EMA), `depth.py` (ZED depth refinement) |
| `scene/` | `wizard.py` (setup procedure), `checks.py` (health checks with advice), `reference.py` (closed reference, sim overrides), `camera_planner.py` (choose a stand position in sim) |
| `robot/` | Read-only robot state: `kortex.py` (Kortex API), `manual.py` (type the pose from the Web App) |
| `bridge/observation.py` | Robot state + drawer state → exact policy observation; loads a trained run and outputs actions (does **not** send commands) |
| `viz/overlay.py` | Annotated live view |
| `pipeline.py` | `VisionPipeline`: the run-time loop |

Scripts are in `scripts/vision/`, tests in `tests/vision/` (`.venv/bin/python -m pytest tests/vision`).

## Frames
* **Robot base**: Kortex base frame (+x forward, +z up). Every output is in this frame.
* **Camera**: OpenCV convention (x right, y down, z forward). Stored as `T_base_camera`.
* **Cabinet** (`drawer.yaml`): bottom-centre of the carcass front edge, +x into the cabinet, +y to the left as seen from the front, +z up.
* **Drawer front**: centre of the top drawer's front face, cabinet axes; moves with the drawer.
* **Tag**: centre of the black square, x right, y up, z out of the paper.

## One-time setup

### 0. Install the hardware SDKs
* **ZED SDK** (stereolabs.com), then `python /usr/local/zed/get_python_api.py` using **this venv's python**.
  Without the SDK you can still use `camera.source: uvc` (no depth; needs intrinsics, see step 2).
* **Kortex API** wheel (Kinova GitHub releases) into the venv. This is only needed for hand-eye or touch calibration;
  `calibration.robot.interface: manual` works without it.
* Credentials are read from environment variables: `export KINOVA_USERNAME=... KINOVA_PASSWORD=...`

### 1. Print the tags
```bash
.venv/bin/python scripts/vision/generate_markers.py      # -> printables/*.pdf
```
Print at **100 % / actual size** on matte paper (glossy paper reflects light, and a reflection kills detection).
**Measure each black square** and put the measured size in `configs/vision/markers.yaml`.

| Tag | Default | Where |
|---|---|---|
| drawer `id 0`, `id 2` | 7 cm | On the top drawer front, 11.5 cm left/right of the handle centre, at handle height. Two tags so that the handle (sticks out 3 cm) or the gripper can never hide both. |
| cabinet `id 1` (optional, off by default) | 5 cm | Flat on top near the front-left. Lets the pipeline measure the opening even if the cabinet gets bumped. |
| base `id 10` | 10 cm | Flat on the table at a **measured** spot in the robot base frame, out of the arm's path (only for the `base_markers` method / live re-calibration). |
| gripper `id 20` | 4 cm | Rigidly taped/clamped to the gripper (only for `hand_eye`). Its exact pose doesn't matter; the calibration solves for it. |

If you put a tag somewhere else, change its `position` (metres, in its parent frame) and its `orientation` (`facing_out`, `facing_up`, or `rpy_deg`).

### 2. Intrinsics (UVC source only)
The ZED SDK gives factory intrinsics, so skip this step if you use the SDK. Without the SDK, either point `uvc.zed_conf_file` at the factory
`SN<serial>.conf`, or calibrate:
```bash
.venv/bin/python scripts/vision/calibrate_intrinsics.py --source uvc     # SPACE add view, c calibrate
```

### 3. Choose where the camera stand goes
```bash
.venv/bin/python scripts/vision/plan_camera.py --images           # searches poses around the drawer in sim
.venv/bin/python scripts/vision/plan_camera.py --pos 0.0 -0.6 0.8 # score a pose you have in mind
```
Each pose is scored with the arm parked **and** grasping the handle at several openings.
Rules of thumb:
* About 45° to the side of the drawer front, not behind the robot. Otherwise the arm hides the tags while it grasps.
* Raised 20–40° looking down.
* 0.7–1.1 m from the handle.
* HD1080 resolution.

### 4. Extrinsic calibration (camera → robot base). Redo whenever the stand moves.
```bash
.venv/bin/python scripts/vision/calibrate_extrinsics.py --method hand_eye       # most accurate (~1-3 mm)
.venv/bin/python scripts/vision/calibrate_extrinsics.py --method base_markers   # quickest (limited by tape measure)
.venv/bin/python scripts/vision/calibrate_extrinsics.py --method touch_points   # no extra tag on the gripper
```
* **Depth:** hand-eye tag poses are depth-corrected only if run time does the same (`pipeline.yaml
  pose.use_depth_refinement`, off). The setting is stored in the result (`extra.depth_refined`) and the run-time
  pipeline refuses a mismatch. `--depth on|off` overrides. The result also records the region the samples covered
  (`extra.tool_box_m`); a handle outside it (+8 cm) is warned about. Pose the arm near the drawer.
* **hand_eye**: tag on the gripper. Jog the arm (Web App or joystick) to 12–25 poses with **large orientation changes**
  (tilt ±30–45° about every axis) while keeping the tag visible, and press SPACE at each one. Several solvers run and the best is kept;
  outlier samples are dropped. Raw data is saved to `calibration/datasets/`, and you can re-solve it later with `--solve <folder>`.
* **base_markers**: tags at measured table positions. All corners go into one PnP problem. Use 2–3 tags spread out.
* **touch_points**: the camera measures tag centres or corners first, then you touch each one with the TCP tip.
  Set `calibration.robot.tool_to_tcp` to the tip offset.

`pipeline.extrinsics_mode: live_base_marker` re-estimates the camera pose every frame from visible base tags.
That makes the pipeline robust to the stand being bumped.

### 5. Scene setup wizard (each session, or after moving the drawer)
```bash
.venv/bin/python scripts/vision/setup_scene.py
```
The wizard:
1. Checks the camera and intrinsics.
2. Checks every tag: visibility, size in pixels, viewing angle, flicker. It tells you how to move the camera if needed.
3. Checks the calibration age and residual, and compares it against the base tags.
4. Records the **closed-drawer reference** (`calibration/scene_state.yaml`).
5. Compares the measured opening against a ruler.
6. Compares the real drawer pose with the pose the policy was trained on. It prints `--set scene.drawer_placement...` so you can retrain or evaluate in sim with the real placement.

It also writes `calibration/scene_report.yaml`.

### 6. Run / watch
```bash
.venv/bin/python scripts/vision/live_view.py               # annotated live view + state printout
.venv/bin/python scripts/vision/record.py --frames 200     # record for offline debugging (camera.source=replay)
```

## Trying it without hardware
Every script accepts `--source mujoco`. The simulated ZED renders the real tag geometry, so the full flow can be dry-run:
```bash
.venv/bin/python scripts/vision/calibrate_extrinsics.py --method base_markers --source mujoco --yes
.venv/bin/python scripts/vision/setup_scene.py --source mujoco --auto
.venv/bin/python scripts/vision/live_view.py --source mujoco          # keys o / c open and close the drawer
```
(Add `--set pipeline.calibration_dir=... pipeline.extrinsics_file=... pipeline.scene_state_file=...` to keep sim results
out of the real `calibration/` folder.)

## How the drawer state is computed (v9 `scene_model`)
1. **Closed reference** (`setup_scene.py`, drawer closed, arm out of view): the upright cabinet pose (x, y, z, yaw)
   from every corner of every cabinet and drawer tag over many frames, plus the yaw of the drawer-front depth plane.
   With depth on it also measures the depth map's **scale error** (depth / tag geometry over the drawer front; the
   real ZED reads 2–3 % short) and its offset on the closed drawer. Both are stored in `scene_state.yaml` and undone
   at run time.
2. **Tags → opening:** a 1-D least-squares fit of every visible drawer-tag corner along the known drawer axis. A tag
   that disagrees with the others is dropped. Tags with a corner under the arm mask are left out.
3. **Depth → opening:** the dominant plane where the drawer front can be, with the arm's pixels masked out. No
   reading if less than `occlusion.min_visible_face` of the front is visible, or if the plane is not within
   `scene_model.depth_window_m` of the tracked opening.
4. **Kalman filter** (constant velocity) fuses both. A persistent jump is accepted after `jump_confirm_frames`, but
   only from **tags**: depth never re-seats the filter (audit H4: a gripper in front of the drawer gives a consistent
   wrong depth reading).
5. **Output:** handle = cabinet pose × (closed handle + opening × axis), so the handle can only move along the axis.
   The state carries the filtered opening rate and is stamped with the image's capture time.
6. **Cabinet moved:** drawer tags that no longer fit the cabinet model, or cabinet tags away from the reference, for
   `moved_frames` frames → invalid state ("clamp it and re-run setup_scene.py").

## Latency, tag window, arm mask (2026-11-23)
* **Latency** (audit C3: ~250 ms image → command on 2026-11-19, training covers 0–100 ms). The threaded camera
  source stamps every estimate with the image's **capture** time (the ZED image timestamp). It reports age from
  then, not from when processing finished. `get()` predicts the estimate forward to the control time along the
  drawer axis at the filtered opening rate (`latency.max_predict_s`, 0.3 s), and a held estimate is not driven
  forward. Each run log has `drawer_age` / `drawer_predicted` per tick and a `vision_latency` report (median / p95 of
  read, detect, estimate, capture → estimate, image age at use). **Measure the real lag from these logs.**
* **Tag window** (`roi`): tags are searched only around where the cabinet reference and the tracked opening put
  them. The whole image is searched every `full_frame_every` frames and whenever the window loses every tag.
* **Arm mask** (`occlusion`): the deploy loop passes the kinematic twin's link boxes (`Twin.occluder_boxes`) for the
  image's capture time. The pipeline projects them and masks them out of the depth fit and the tag fit. The live
  view tints the masked pixels and draws the tag window.
* **Provenance** (audit C4): `VisionPipeline.check_provenance()` refuses (in `run_real.py`; listed by
  `setup_scene.py`) a calibration whose depth setting differs from run time or is unknown, a reference recorded with
  another calibration or for the other estimator, a reference older than `provenance.max_scene_age_h`, and a different
  camera. Every run log stores `vision_provenance` (file hashes, dates, methods).

## Gripper tag in the runs (`scene_model_gripper`, 2026-11-29)
An opt-in second pipeline. The default `scene_model` is unchanged and stays the default; the code before this change
is also copied to `~/workspace/snapshots/vision_before_gripper_2026-11-29/`.

**Idea.** The arm knows where tag 20 (the hand-eye calibration tag on the gripper) is from its joint angles. The camera
sees tag 20 and the drawer front in the same image, so it measures the **distance from the tag to the drawer face**
directly. A calibration error shifts the camera's picture of the tag and of the handle by nearly the same amount
(they are ~10 cm apart at the same distance from the camera), so that distance stays right even when both absolute
positions are off. The face therefore lies that distance behind where the *arm* says the tag is. In practice: the
gap "arm minus camera" measured on the tag is the camera's local error, and it is removed from the handle estimate.
This targets the 2026-11-25 fingertip touch (handle estimate ~1 cm too far along the drawer axis).

```
every frame:  tag 20 seen (PnP)  vs  FK(joints at the image's capture time) x T_tcp_tag
              gap = arm - camera  (only near the handle, slow hand, sane gap, orientation agrees)
              median of the last 15 usable frames (from 5 on)  ->  handle += (gap . axis) axis, capped at 2 cm
```

* `pipeline.yaml gripper_tag`: `correct: axis` (default: only the distance to the face), `full` (3-D) or `off`
  (measure and log only); range, speed, gap and orientation gates; window; cap.
* **Tag offset on the hand:** `scripts/vision/fit_gripper_tag.py` computes tag 20's pose in the kinematic twin's TCP
  frame from the hand-eye dataset already on disk (no arm needed) and writes `calibration/gripper_tag.yaml`.
  2026-11-25 data: 22 of 23 samples, median 4.1 mm; the twin and the Kortex tool frame differ by a fixed
  (−1.1, 0.6, −8.4) mm, spread < 0.5 mm. **Re-run it after every hand-eye calibration**; `run_real.py` refuses an
  offset fitted with another calibration.
* **Tag 20 must stay on the gripper**, exactly where it was calibrated. If it comes off or moves, redo the hand-eye
  calibration and the fit.
* The deploy loop passes the TCP pose every tick (`source.set_arm_pose`); the vision thread interpolates it to each
  image's capture time (`ArmPoseHistory`). The correction is held for the rest of the attempt once established, also
  while the tag is hidden, and reset at the start of each attempt.
* **Logs:** per tick `gripper_corr` (m along the drawer axis) and `gripper_used`; per run `vision_gripper` (frames, tag
  seen / used, rejection reasons, the gap and correction in mm, and `first_gap` = the gap at the start pose, a
  calibration check before the arm moves).
* **Run it:** `run_real.py ... --vision-set pipeline.estimator=scene_model_gripper`. Same closed-drawer reference as
  `scene_model` (no new `setup_scene.py` needed). Start with `--vision-set pipeline.estimator=scene_model_gripper
  pipeline.gripper_tag.correct=off` to log what it would correct without changing anything.
* **Simulation:** `camera.yaml mujoco.gripper_tag` puts tag 20 on the simulated hand at the fitted offset;
  `rehearse.py --vision --vision-set pipeline.estimator=scene_model_gripper --calib-err-ray-mm 15` rehearses it
  against a calibration error along the camera's line of sight and prints the handle error near the grasp.

## How the drawer state is computed (v8 `tags`)
1. **Tag pose:** each tag's pose comes from `SOLVEPNP_IPPE_SQUARE`, which returns both mirror-image solutions of the planar ambiguity.
   The solution is picked by reprojection error, then by the orientation expected from the calibration.
2. **Depth refinement (ZED):** a plane is fitted to the depth pixels inside the tag, and the tag centre is moved onto it.
3. **Quality gate:** detections are dropped for high reprojection error, a too-small tag in pixels, too oblique a view, too large a distance, or an unresolved ambiguity. The reason is shown in the live view.
4. **Drawer front pose:** the weighted mean over every valid drawer tag.
5. **Handle and axis:** handle = drawer front plus the handle offset from `drawer.yaml`. The axis comes from the cabinet pose.
6. **Opening:** the drawer front's displacement along the axis relative to the cabinet. The cabinet pose comes from the cabinet tag if it is visible, otherwise from the closed reference.
7. **Filtering:** an EMA with jump gating; a jump is accepted only if it persists. If every drawer tag is hidden, the last estimate is held for `stale_after_s`, then marked invalid.

## Accuracy in simulation (from the tests)
* **Handle position:** < 2 mm across 0–25 cm openings with a camera 0.9 m away at about 45°. Opening error < 1.1 mm.
* **Extrinsics from one 10 cm base tag:** 2.4 mm / 0.15°.

Real-world numbers will be worse. Expect 3–8 mm, dominated by calibration and tag-measurement errors.

## Sim-to-real notes / things to verify on the real cell
* The Kortex tool frame vs. the policy TCP (`ee_site` in the MJCF): set `calibration.robot.tool_to_tcp` so that
  `RobotStateProvider.get_tcp_pose()` matches the sim TCP.
* Kortex joint angles are wrapped to [-π, π] to match the MJCF joint convention. Check one pose against the sim.
* `bridge/observation.py` only **computes** actions (and converts them to m/s for a Cartesian twist). A real controller
  needs safety limits, a workspace box and an e-stop, and should be reviewed before running on the arm.
