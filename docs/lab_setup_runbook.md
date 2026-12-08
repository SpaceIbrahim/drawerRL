# Lab runbook (v10): setting up again and running the policy

*Written 2026-11-25 at the end of the lab session that got v10 working on the real Gen3 Lite.*

> **Step by step for a lab session** (start of the lab → hand-eye → setup scene → running), updated 2026-12-01:
> [lab_procedure.md](lab_procedure.md). This runbook keeps the reference details.

Policy: `runs/sac_v10`. Every action it takes is the scripted base controller plus 0.5 × the learned SAC correction.
The deploy layer (`drawer_deploy/`) adds the safety monitor, the push guard, grasp compliance, holds, release and
retreat. All commands run from `~/workspace/drawerRL`.

> **Safety.** Someone keeps a hand on the **e-stop** whenever the arm is powered. Ctrl+C in any script stops the
> arm. After an e-stop, don't restart straight away: check the log first (section 7).

## What worked on 2026-11-25

* 13 full successes in a row after the deploy fixes. Placements ranged from 20° right to 19° left, 57–62 cm from the
  base; each took 11.6–17.0 s to reach 15 cm.
* Pull: straight (2–4 mm vertical drift), torque median 79–90 %, peak ≤ 105 %.
* Known leftovers: the retreat usually stops at the elbow joint-margin abort, and the fingertips sometimes touch the
  face at the 15 mm stop (see section 8).

---

## 1. Positions to restore

The goal is to put everything back where it was. If you do, the **camera calibration and the tag config stay
valid** and only `setup_scene.py` is needed (about 2 min). The hand-eye calibration took over an hour.

All positions are in the robot base frame:
* origin at the centre of the base;
* x forward, y to the robot's **left**, z up;
* the base stands on a 5 cm mount, so the table top is z = −5 cm.

### Camera: ZED 2, S/N 23159544

| | Value |
|---|---|
| Position (centre between the two lenses) | **6.0 cm forward, 50.4 cm left, 81.2 cm up** (≈ 86 cm above the table) |
| Aim | tilted ~40° down, turned 63° to the right, level (no roll) |
| Centre of the image hits the table at | ~53 cm forward, 42.5 cm right |
| Settings | HD1080, NEURAL depth (`configs/vision/camera.yaml`) |

* Tape-mark the tripod or mount position and the aim point, and photograph the mount from two sides.
* Calibration: `calibration/extrinsics.yaml` (hand-eye PARK, 23 samples, 5.8 mm, 2026-11-25 16:48).
* If the camera has moved more than about 1 cm or 1°, redo the hand-eye calibration (section 6).

### Robot

* Robot IP **192.168.1.10** (`configs/vision/calibration.yaml`).
* Credentials come from the env vars `KINOVA_USERNAME` / `KINOVA_PASSWORD`; never write them into files.
* The base on its 5 cm mount must not move. If it does, redo everything.
* Tag 10 (10 cm, lying flat) at **35.5 cm straight ahead** of the base centre, measured centre to centre. Leave it
  taped down.
* Tag 20 (4 cm) on the gripper is needed for hand-eye calibration **and by the gripper-tag pipeline**
  (section 4, step 5). **Leave it on, exactly where it is.** If it comes off or moves, recalibrate (section 6).

### Tags on the cabinet (`configs/vision/markers.yaml`)

| Tag | Where | Size |
|---|---|---|
| 3, 4, 5 | drawer front, in a row above the handle: 4.3 cm from the left edge, centre, 4.6 cm from the right edge; 3.5 cm above the bar | 4 cm |
| 6 | cabinet top, left (seen from the front): ~5.5 cm from the front edge, ~5.5 cm from the side | 8 cm |
| 7 | cabinet top, right: ~5.4 cm from the front edge, ~5.3 cm from the side | 8 cm |

* Tag 6/7 positions in `markers.yaml` are **fitted from the drawer tags**, not taped. Tag 7 shifted ~1 cm on
  2026-11-25 and was re-fitted at 19:15. If a top tag moves, the cabinet fit goes above 2 px; see section 7.
* **Move the cabinet by its sides, never by the top** (that's how tag 7 shifted).
* Keep the black squares clean and flat, with at least 1 cm of white border.

### Cabinet placement

* It can go anywhere in the trained region:
  * handle 55–70 cm from the base;
  * at most 20 cm to either side;
  * turned up to about ±30°.
* The **arm map** cuts that down. Comfortable placements at table height:
  * handle **60–64 cm** from the base;
  * drawer turned −10° to +15° from facing the base.
* At turn 0°, 58 cm and 66 cm are **not** safe. `setup_scene.py` step 6 and the run pre-check tell you if it is
  outside.
* Tested good spot: handle about 61 cm from the base, 7–20° to the right, face roughly square to the base.
* The cabinet is weighed down, not clamped. It slid 13 mm once; put the weights back on.
* Keep **other groups' ArUco tags** out of the camera view. Tags with IDs 1, 2 and 3 behind the glass broke the fit
  on 2026-11-25. Cover them.

---

## 2. Before going to the lab

* Back up the gitignored folders:
  * `drawer_deploy/`
  * `drawer_vision/`
  * `scripts/`
  * `configs/`
  * `calibration/`
  * `docs/`
  * `logs/real/`
  * `runs/sac_v10/`

  For example:
  ```bash
  cd ~/workspace && zip -r drawerRL_backup.zip drawerRL/{drawer_deploy,drawer_vision,drawer_rl,scripts,configs,calibration,docs,logs/real,runs/sac_v10} -x "*/__pycache__/*"
  ```
* Bring: weights for the cabinet, tape measure, a spare tag print, and the gaffer tape used for the marks.

## 3. Setting up (every session)

```bash
cd ~/workspace/drawerRL
source .venv/bin/activate
```

1. Camera on its marks, plugged in. Robot powered on, laptop on the robot network.
2. Cabinet in place and weighed down. **Drawer fully shut.** Other groups' tags covered.
3. **Arm folded out of the camera view for both SPACE presses** in the next step. Tags flickering ("seen in 7 % of
   frames") in step 2 of the output almost always means the arm or a person was in the way.
4. Record the closed reference:
   ```bash
   python scripts/vision/setup_scene.py
   ```
   Good:
   * **step [4] OK**, with corner fit < 1 px (0.69–0.71 px at the end of 2026-11-25), 30/30 frames, tags [3, 4, 5, 6, 7];
   * **step [6] OK** ("drawer vs training distribution");
   * **step [7] OK**.

   Step 2 WARNs about small tags or steep viewing angles are normal here.

   Step [4] prints the cabinet pose in the base frame: front bottom edge centre `[x, y, z]` and yaw. Step [6] prints
   the handle distance and bearing. Use these to check the placement with a tape. The fit usually puts the
   cabinet ~1 cm *below* the table; that's a known small error.
5. **Whenever the cabinet moves, rerun step 4.** If you don't, the run uses the old reference and aborts with "the
   cabinet seems to have MOVED". The pre-check doesn't catch this yet.

## 4. Running

1. Arm to the start pose:
   ```bash
   python -m sim2real.mirror goto rl_start
   ```
   * `rl_start` is the start pose in `configs/robot.yaml`. Since v11 that is the **Ready** pose, while
     `runs/sac_v10` starts from **Home**. If the arm isn't at the policy's start pose, `run_real.py` refuses to start
     and prints the exact `goto --deg ...` command for that policy. Run that command instead.
2. Full task:
   ```bash
   python scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0
   ```
   * `--speed-scale 1.0` is **required**. Lower speeds also slow the gripper, and the grasp times out.
   * The push guard (stop 15 mm before the handle) is on by default (`configs/deploy.yaml`).
   * Only for placements outside the safe region (not recommended), add:
     `--deploy-set preflight.require_safe_placement=false`
3. **Several attempts:** add `--attempts N`. Between attempts the script waits. Shut the drawer, then run the
   `python -m sim2real.mirror goto ...` command it prints, in a second terminal, then answer y.
4. **Testing a new setup step by step:**
   * `--stage approach`: stops in front of the handle;
   * `--stage grasp`: also closes the gripper;
   * then `--stage full`.

5. **Gripper-tag pipeline (new, opt-in, 2026-11-29).** Tag 20 corrects the handle estimate near the drawer
   ([vision_pipeline.md](vision_pipeline.md), "Gripper tag in the runs"). The default pipeline is unchanged.
   * First, measure only (the handle is not changed; the printout and the log show what it would correct):
     ```bash
     python scripts/real/run_real.py --agent runs/sac_v10 --stage approach --speed-scale 1.0 \
         --vision-set pipeline.estimator=scene_model_gripper pipeline.gripper_tag.correct=off
     ```
     Check the `gripper tag:` line: tag seen near the handle, the camera error in mm, the gap at the start pose.
   * Then with the correction: the same without `pipeline.gripper_tag.correct=off`, approach stage first, then full.
   * `run_real.py` refuses to start if `calibration/gripper_tag.yaml` was fitted with another calibration: run
     `python scripts/vision/fit_gripper_tag.py` (no arm needed).

Expected run: approach ~4 s, stop at the handle (15 mm), grasp 2–3 s, pull 0 → 15 cm in ~1.5 s, release, retreat.
Logs: `logs/real/<time>_policy_<stage>_<outcome>.npz/.json`.

## 5. Shutting down

* Arm to a safe pose (`goto rl_start`, or Home from the Kinova web app), then power off.
* Copy `logs/real/`, `calibration/`, phone videos (note which log each belongs to) off the laptop.

## 6. Recalibrating the camera (only if it moved)

The pose lists below were planned for the 2026-11-25 camera position. If the camera is somewhere new, new poses have
to be planned first (`scripts/vision/plan_hand_eye_poses.py`, which needs a rough tag-10 calibration that includes tag
20's offset).

1. Tag 20 on the gripper (flat side, facing the camera). Arm at Home (`python -m sim2real.mirror goto --deg 0.0 -16.0
   75.1 0.0 -60.2 0.0`, or Home in the Kinova web app). `KINOVA_USERNAME` / `KINOVA_PASSWORD` exported.
2. **The pre-move check knows only the table and the arm itself, not the cabinet or the camera.** The drawer-side poses
   keep 6 cm from the cabinet only at its 2026-11-25 spot (handle ~61 cm out, 7–20° right). Put the cabinet there or
   further away.
3. Back up the old calibration:
   `cp calibration/extrinsics.yaml calibration/extrinsics_before_$(date +%Y%m%d).yaml`
4. First pass, 15 poses on the camera side (about 3 mm expected):
   ```bash
   python scripts/vision/auto_hand_eye.py calibration/hand_eye_poses/planned_poses_deg.json calibration/extrinsics.yaml
   ```
   It saves to `calibration/extrinsics.yaml` and ends at Home. Note the `dataset calibration/datasets/hand_eye_<time>`
   it prints at the end.
5. Second pass, 8 poses near the drawer, solved together with the first pass:
   ```bash
   python scripts/vision/auto_hand_eye.py calibration/hand_eye_poses/planned_poses_drawer_side_deg.json \
       calibration/extrinsics.yaml calibration/datasets/hand_eye_<time from step 4>
   ```
   * Good: residual < 6 mm with 20+ samples (5.8 mm / 23 samples on 2026-11-25; the far samples are noisier).
   * Each move is checked in the simulation first and refused if unsafe. "tag 20 not reliably visible -- skipped" on
     many poses means the camera or tag 20 isn't where the poses were planned for.
6. `python scripts/vision/fit_gripper_tag.py` (tag 20's place on the hand for the gripper-tag pipeline; no arm
   needed).
7. Then run `setup_scene.py`.

## 7. Troubleshooting (all seen on 2026-11-25)

| Symptom | Cause | Fix |
|---|---|---|
| `setup_scene` step 4: "cabinet fitted in only 0 of 30 frames" | Stray tag with the same ID in view (e.g. another group's "3"), **or** a top tag shifted, **or** the arm/person in view | Cover stray tags. Arm out of view. If it still fails, a top tag moved: re-fit 6/7 from the drawer tags (the 2026-11-25 fit moved tag 7 by ~1 cm) or re-stick it where it was |
| Step 4 "noisy", corner fit > 1.5 px | Top tag slightly moved, steep view | As above; < 2.0 px is required, < 1 px is normal |
| Run aborts: "drawer tags N px off the cabinet model ... cabinet MOVED" | Cabinet moved since `setup_scene` (or a failed `setup_scene` left the old reference) | Rerun `setup_scene.py` |
| Pre-check: "outside the region the arm can open" | Placement not in the safe arm-map region | Move the handle to 60–64 cm and turn the face toward the base, or (not recommended) the override above |
| Pre-check: "arm is N deg from the start pose" | Arm not at the start pose | Run the printed `python -m sim2real.mirror goto --deg ...` |
| Pre-check: "drawer already X cm open" | Drawer not shut | Shut it |
| Grasp times out at about 0.74 closed | Run at `--speed-scale` < 1 | Use 1.0 |
| Fingertips touch the face at the stop | Handle estimate ~1 cm too far | Check the handle with a tape against step 4; raising `push_guard.stop_depth_m` (0.015) may stop the fingers reaching the bar |
| "STOPPED during the finish ... joint within ~4-5 deg of its limit" | Elbow folds during the retreat after a ~20 cm pull | Harmless (task done). Move the arm away with `goto rl_start` |
| Arm in fault / e-stopped | – | Clear it in the Kinova web app or on the controller, then `goto rl_start`. Check the log before re-running |

## 8. Open items (as of 2026-11-25)

1. Cap the pull at ~16–17 cm, or retreat differently, so the finish doesn't hit the elbow limit.
2. The pre-check should refuse a stale reference: check the cabinet tags against it before moving.
3. Fingertip contact at the stop: model the real fingertip reach in the simulation, and/or pin the cabinet height to
   the table in the fit (`fit_cabinet_frame(fix_z=...)`).
4. Torque margin: pull peaks 92–105 %, approach swing up to 108 %.
5. Measurements still to take for the simulation:
   * handle and fingertip geometry;
   * drawer pull force;
   * opening ruler check (`scripts/vision/check_opening.py`);
   * camera recordings for offline vision work (`scripts/vision/record.py`).
