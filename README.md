# drawerRL: RL for Drawer Opening on a Kinova Gen3 Lite

A robot arm that **reaches a drawer handle, grasps it and pulls the drawer open**. It is trained with reinforcement
learning (Soft Actor-Critic) in a MuJoCo simulation and runs on a real **Kinova Gen3 Lite**, with a **ZED 2 camera**
giving it the drawer's position.

GS/EECS 5324 A, Introduction to Robotics (Fall 2026-2027): Muhammad Ibrahim, Gorav Malhotra, Sanad Al Ajrami.

| | |
|---|---|
| Robot | Kinova Gen3 Lite (6 joints + 2-finger gripper) |
| Simulator | [MuJoCo](https://mujoco.org) 3, with the Gen3 Lite model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), and the lab table and cabinet built from our measurements |
| Learning | [Stable-Baselines3](https://stable-baselines3.readthedocs.io) **SAC** (Soft Actor-Critic) through a [Gymnasium](https://gymnasium.farama.org) environment |
| Perception | ZED 2 camera, ArUco markers on the cabinet, OpenCV PnP and ZED depth |
| Included policy | `runs/sac_v10_nobase`: 2.4 M training steps. It opens **90.8 %** of 500 unseen drawer placements in simulation (95.8 % with 45 s per attempt) |
| Real arm | **22 of 30** attempts opened the drawer |
| Video | <https://youtu.be/k4iXMiITEek?si=04_Nvxd1p7aROApU> |

**Contents:** [Overview](#overview) · [Results](#results) · [How it works](#how-it-works) ·
[Setup](#setup) · [Running in simulation](#running-in-simulation) · [Training your own policy](#training-your-own-policy) ·
[Running on the real arm](#running-on-the-real-arm) · [Repository layout](#repository-layout) ·
[Project history](#project-history) · [References](#references)

---

## Overview

**The task.** The arm starts at the Kinova factory Home pose. One measured cabinet stands on the table in front of it,
with its handle 55–70 cm from the robot base, up to 20 cm to either side, turned up to ±30° and ±2 cm in height.
The arm has to grasp the handle and pull the drawer at least **15 cm** open within 22.5 s, without pushing the handle
sideways, lifting it or letting go of it.

**The approach.**

1. **A simulation built from measurements.** We measured the cabinet (34.5 × 39.5 × 49 cm, with a 10.5 cm bar handle
   that stands 3 cm off the drawer front and leaves 1.9 cm for the fingers) and the lab table, and built both in MuJoCo.
   The arm's joint speed and acceleration limits, its 2.1 s gripper and its mount come from the real Gen3 Lite.
2. **Domain randomisation.** Every episode places the drawer somewhere new, only where the arm can physically open
   it, and randomises the drawer friction, the grip force, delays and sensor noise. This stops the policy from
   memorising one motion.
3. **SAC with a staged reward.** The policy commands the gripper directly. Approaching pays a little, holding the
   handle pays more and opening pays the most. Opening is only rewarded while the handle is actually grasped.
4. **Vision on the real arm.** ArUco markers seen by the ZED 2 give the handle position, the drawer's opening direction
   and how far it is open, in the robot base frame. These are the same values the simulator gives the policy, so the
   trained policy runs unchanged on the real arm.
5. **A safety layer.** The policy runs at 20 Hz through the same controller as in simulation. A safety monitor,
   independent of the policy, stops the arm if something goes wrong.

---

## Results

**Training.** In each periodic evaluation (100 new drawers, starting from Home), success rose from 60 % at 0.4 M
steps to 86 % at 0.8 M and peaked at **90 % at 2.4 M steps** (about 3 hours), out of 2.5 M steps in total. The
included model is that 2.4 M checkpoint.

| Steps | 0.4 M | 0.8 M | 1.2 M | 1.6 M | 2.0 M | **2.4 M** |
|---|---|---|---|---|---|---|
| Drawers opened (of 100) | 60 | 86 | 87 | 86 | 89 | **90** |

**Held-out test in simulation**: 500 new drawers from the training range, with the full physics and camera
randomisation, starting from Home with deterministic actions.

| | Opened |
|---|---|
| 22.5 s per attempt (as trained) | **454 / 500 = 90.8 %** (95 % CI 87.9–93.0 %) |
| 45 s per attempt | 479 / 500 = 95.8 % |
| 200 fully closed drawers, 22.5 s | 89.5 % |

* Success depends mainly on distance: 95 % of handles 55–65 cm away were opened, but 83 % at 65–70 cm, where the arm
  is nearly stretched out. Clockwise-turned drawers are harder (84 % against 92–95 %), and the far clockwise corner
  is the weakest region (70 %).
* Of the 46 failures, 32 grasped and pulled but stopped before 15 cm, usually because the bar slipped out of the
  fingers and a re-grasp did not finish in time. 5 dragged the drawer open without holding the handle (not a
  success), 5 grasped but did not pull, 3 never grasped and 1 hit the joint-limit safety stop. With 45 s, partial pulls
  fall from 32 to 11.
* The grip slips on heavy drawers: success was 95 % below 18 N of drawer friction but 78 % for the heaviest drawers
  (24–30 N).

**Vision.** The fitted cabinet pose was repeatable to under 0.2 mm over 30 frames, with about 1 px of corner error.
The hand-eye calibration has a 0.5 mm residual. After we fixed the scale of the measured marker layout, the depth
reading of the opening agreed with a ruler to within 0.7 mm.

**Real arm.** The policy opened the drawer in **22 of 30** attempts at many positions and angles. Most failures came
from the vision pipeline, not the policy:

* The first attempts failed because the ArUco tag on the gripper used for hand-eye calibration was not flat (about
  14 mm residual). We fixed this by mounting it on cardboard.
* Two attempts failed with the drawer too far away and turned about 35°, outside the training range, where the arm
  hit its joint limits.

With the fixed pipeline and the drawer inside the training range, it opened the drawer every time.

---

## How it works

```mermaid
flowchart LR
    subgraph EP [Every episode]
        R[Random drawer placement,<br/>friction, grip force,<br/>delays, noise] --> O
    end
    O[Observation, 47 numbers<br/>joints, gripper, hand,<br/>handle, drawer axis, opening] --> P[SAC actor<br/>MLP 3×256]
    P -->|5 numbers: hand x/y/z,<br/>gripper yaw, open/close| C[Cartesian controller<br/>IK + real arm limits]
    C --> M[MuJoCo physics<br/>25 × 2 ms per step]
    M --> RW[Reward<br/>reach, grasp, open,<br/>minus penalties]
    RW -->|SAC updates actor + 2 critics| P
    M --> O
```

* **Observation (47 numbers), every 50 ms (20 Hz):** the six joint angles and velocities, the gripper opening, the hand
  position and orientation, the handle position (also relative to the hand), the drawer's opening direction and its
  current opening, the policy's previous action and two quantities from the motion controller. Everything is in the
  robot base frame, turned to face the drawer, so the same behaviour works for any drawer bearing.
* **Action (5 numbers in −1…1):** hand velocity in x, y and z (at most 1.25 cm per step), the gripper's yaw φ, and
  gripper open/close. A Cartesian controller turns them into joint motion with inverse kinematics, within the real
  arm's speed and acceleration limits. The same controller code runs on the real arm.
* **Physics:** the drawer is a 1.5 kg body on a slide joint with up to 30 cm of travel, 3 N of friction and
  8 N/(m/s) of damping. Every newton of sideways or vertical force on the handle adds 0.25 N of friction, so a
  crooked pull binds the drawer.
* **Randomisation per episode:** grip force ×0.9–1.2, drawer friction ×0.6–10 (up to about 30 N; our lab drawer needs
  about 27 N), sensor noise (e.g. 3 mm on the handle position, 0.002 rad on the joint angles), and a constant camera
  offset of up to ±6 mm and ±1.5°.
* **Reward (staged):**

  | Phase | Terms (weight) |
  |---|---|
  | Approach | reach (+1), align (+0.5) |
  | Grasp | grasp (+4), grasp progress (+10) |
  | Open (only while grasping) | open (+6), progress (+30), success (+10 per step at ≥ 15 cm) |
  | Penalties | collision (−2), finger contact (−0.5), contact force above 20 N (−1), side force (−3), joint within 10° of its limit (−1), drawer faster than 0.25 m/s (−5), small smoothness terms |

  All penalties together are capped at 2.5 per step, so continuing on a hard drawer always beats giving up.
* **SAC:** actor and two critics with 3 hidden layers × 256, γ = 0.99, replay buffer 1 M, batch 512, learning rate
  3×10⁻⁴, entropy weight tuned automatically within 0.01–0.3, 5 parallel environments, 3 gradient steps per step.
  30 % of training episodes start with the open gripper next to the handle so the policy finds the grasp early, and
  placements where the policy fails most are sampled more often (every 5,000 steps). Evaluations always start at
  Home. All settings are in [`configs/train.yaml`](configs/README.md#trainyaml-the-learning-algorithm).

---

## Setup

**Requirements**

* Linux (tested on Ubuntu 22.04) with **Python 3.10**
* An NVIDIA GPU is recommended for training (we used an RTX 3060 laptop GPU). Running the included policy works on CPU.
* A display, for the 3D viewer

**Install**

```bash
git clone https://github.com/SpaceIbrahim/drawerRL.git
cd drawerRL
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins exact versions. Keep them: a saved policy needs the same library versions to load.

**Check it works:** run the included policy on 10 random drawers without the viewer. It opens about 91 % of drawers,
so expect a success rate of roughly 80–100 %:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10_nobase --which best --episodes 10
```

For the real arm you also need the Kortex API and the ZED SDK: see [Running on the real arm](#running-on-the-real-arm).

---

## Running in simulation

Run every command from the repository folder.

**Look at the world:** the arm, the lab table and the cabinet. You can drag the drawer with the mouse:

```bash
.venv/bin/python scripts/build_scene.py --view
```

**Watch a hand-written grasp-and-pull** (no neural network). It shows the task is physically possible in the
simulation; the policy does not use it:

```bash
.venv/bin/python scripts/scripted_demo.py --viewer
```

**Watch the trained policy** open the drawer:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10_nobase --which best --viewer
```

`--video out.mp4` saves a video instead, `--episodes N` sets how many drawers it tries, and `--help` lists every
option. [`scripts/README.md`](scripts/README.md) describes each script.

---

## Training your own policy

```bash
.venv/bin/python scripts/train.py --name my_run
.venv/bin/tensorboard --logdir runs        # in a second terminal: watch progress in the browser
```

* `configs/train.yaml` trains the included policy's setup: **2.5 M steps**, about 3.3 h on our laptop.
* The run is saved to `runs/my_run/`. The best model so far is in `runs/my_run/best/`, tested on 100 drawers from
  Home every 400,000 steps.
* Ctrl+C stops it early **and saves**. `--resume runs/my_run` continues it.
* Watch the result with `scripts/evaluate.py runs/my_run --which best --viewer`.

**Changing the setup.** All settings are YAML files in [`configs/`](configs/README.md): drawer measurements, robot,
table, task, reward weights, randomisation ranges and SAC hyperparameters. Edit them, or change a value for one run
from the command line:

```bash
.venv/bin/python scripts/train.py --name stiff_drawer --set drawer.top_drawer.slide.frictionloss=6
```

> [!IMPORTANT]
> After changing the **table, robot mount, drawer or handle dimensions, start pose or arm speed limits**, rebuild the
> arm map (where the arm can open the drawer, about 3 minutes), or training refuses to start:
> ```bash
> .venv/bin/python scripts/build_placement_map.py
> ```

---

## Running on the real arm

> [!WARNING]
> This moves a real robot. Keep a hand on the emergency stop, and test a new setup one stage at a time (step 4).

**How it works.** The trained network runs in a 20 Hz loop. Each cycle reads the joints through the Kortex API, takes
the latest drawer state from the vision thread, builds the same 47-number observation and sends the action through
the same Cartesian controller as joint speeds to the arm.

* **Vision.** Three ArUco markers on the drawer front and two on the cabinet top. Before each run, a closed-drawer
  reference (30 frames, arm out of view) fits the cabinet pose (x, y, z, yaw) to all marker corners at once, with a
  ZED depth plane on the drawer front as a second check on the yaw. During the run only the opening *s* changes. It is
  measured from the drawer-marker corners (markers hidden by the arm are masked out using its joint angles) and from
  the ZED depth of the drawer front, and the two are combined by a constant-velocity Kalman filter.
* **Hand-eye calibration.** A tag on the gripper is seen by the camera at a list of arm poses, which gives the camera's
  pose in the robot base frame (AX = XB).
* **Safety.** A pre-flight check requires the arm near Home, the drawer closed and the cabinet inside the trained
  range. During the attempt a safety monitor stops the arm if a joint comes within 5° of its limit, the hand exceeds
  0.45 m/s or leaves its workspace, a joint stays at 98 % torque for 1 s, the drawer is unseen for 2 s, or the attempt
  exceeds 25 s. A push guard fades out motion into the drawer near the bar. After the drawer is held 15 cm open for
  0.5 s, the gripper opens and the hand backs away. The limits are in `configs/deploy.yaml`.

**Hardware**

* A Kinova Gen3 Lite on a wired network: the laptop on `192.168.1.x`, the arm at `192.168.1.10`
* A ZED 2 camera on a USB 3 port, looking at the cabinet
* The ArUco tags listed in [`configs/vision/markers.yaml`](configs/vision/README.md), printed and stuck on the
  cabinet. The cabinet must not move during an attempt (we weighed down the bottom drawer)
* The camera's position relative to the robot in `calibration/extrinsics.yaml`. The included file is for our lab's
  camera position: recalibrate (step 5) for yours

**Install** (on top of the simulation install):

1. The extra Python packages:
   ```bash
   .venv/bin/pip install -r requirements-real.txt
   ```
2. Kinova's Kortex API 2.6.0 wheel (from Kinova), without its old dependencies:
   ```bash
   .venv/bin/pip install --no-deps kortex_api-2.6.0.post3-py3-none-any.whl
   ```
3. The ZED SDK 5.2 from Stereolabs, then its Python package into this environment:
   ```bash
   .venv/bin/python /usr/local/zed/get_python_api.py
   ```
4. The Kortex API needs the pure-Python protobuf implementation:
   ```bash
   echo 'import os; os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")' \
     > .venv/lib/python3.10/site-packages/zz_kortex_protobuf.pth
   ```
5. The arm's login, in every terminal you use:
   ```bash
   export KINOVA_USERNAME=... KINOVA_PASSWORD=...
   ```

**Every session**

1. **Check and record the scene.** Drawer fully shut, arm folded out of the camera's view:
   ```bash
   bash scripts/real/demo_check.sh
   ```
   It checks the configs, the camera, the arm and the network, then records the closed drawer as the reference
   (`scripts/vision/setup_scene.py`). Rerun it whenever the cabinet moves.
2. **Move the arm to its start pose** (Home):
   ```bash
   .venv/bin/python -m sim2real.mirror goto rl_start
   ```
3. **Open the drawer:**
   ```bash
   .venv/bin/python scripts/real/run_real.py --agent runs/sac_v10_nobase --stage full --speed-scale 1.0
   ```
   Keep `--speed-scale 1.0`: slower speeds also slow the gripper, and the grasp times out. `--attempts N` runs
   several in a row: shut the drawer and repeat step 2 between attempts.
4. **Testing a new setup:** first `--real fake --stage probe` (a dry run with a simulated arm), then
   `--stage approach` (stops in front of the handle), `--stage grasp` (also closes the gripper), and `--stage full`.
5. **Only if the camera moved:** put tag 20 on the gripper, mounted flat (on cardboard), and recalibrate. The arm
   moves through a list of poses, and each move is checked in simulation first:
   ```bash
   .venv/bin/python scripts/vision/auto_hand_eye.py calibration/hand_eye_poses/planned_poses_deg.json calibration/extrinsics.yaml
   ```

Run logs are saved to `logs/real/`.

---

## Repository layout

| Folder | What's inside |
|---|---|
| [`drawer_rl/`](drawer_rl/README.md) | **The simulation and RL environment**: builds the MuJoCo scene and cabinet, the controller, the reward function and the Gymnasium environment |
| [`configs/`](configs/README.md) | **Every setting** as YAML: drawer measurements, robot, table, task, reward weights, randomisation ranges, SAC hyperparameters, arm map |
| [`runs/`](runs/README.md) | The included policy and its training evaluations; new training runs are saved here |
| [`model/`](model/README.md) | The Kinova Gen3 Lite model from MuJoCo Menagerie |
| [`scripts/`](scripts/README.md) | Command-line tools: view the world, train, evaluate, rebuild the arm map |
| `drawer_deploy/` | Real arm: the 20 Hz deploy loop (policy agent, controller twin, safety monitor, Kortex backend) |
| `drawer_vision/` | Real arm: the vision pipeline (ZED 2 camera, ArUco detection, cabinet fit, opening tracking, hand-eye calibration) |
| `sim2real/` | Real arm: the Kortex arm driver, and `mirror.py`, which moves the arm to named poses |
| `scripts/real/`, `scripts/vision/` | Real arm: run the policy, pre-flight check, record the scene, recalibrate the camera |
| [`configs/vision/`](configs/vision/README.md), `configs/deploy.yaml` | Real arm: camera, markers, vision pipeline and calibration settings, and the safety limits |
| `calibration/` | The lab's camera pose (`extrinsics.yaml`) and the arm poses used to recalibrate it |
| `requirements.txt`, `requirements-real.txt` | Python packages for simulation and training, and the extras for the real arm |

---

## Project history

Most progress came from fixing the simulation and the task, not from tuning SAC.

| Version | What changed | Problem found / fixed |
|---|---|---|
| v1–v3 | First SAC policies, staged reward | Hovered at the 15 cm threshold, then hooked the drawer front. Cause: the simulated gripper squeezed with ~1000 N and closed instantly, pushing the bar out, so a real grasp was impossible |
| v4 | Fixed gripper; opening paid only while grasping | First real grasps, but one memorised motion that failed with the drawer moved 2 cm |
| v5–v6 | Random distance, then rotation; gripper-turn action | A fixed gripper angle opened 0–12 % of drawers turned 5°; clockwise drawers hit the wrist limit, so only reachable placements are sampled |
| v7–v8 | Measured table, joint speeds, noise and delay | Wedged the handle (~33 N sideways), joints at their torque limit on 20–28 % of steps; fixed with the side-force penalty and a torque abort |
| v9 | Drawer anywhere reachable, height ±4 cm; new vision | After the first lab session the policy failed when the drawer was slightly off |
| **v10 (final)** | Start from Home; handle 55–70 cm, ±20 cm, ±30°, ±2 cm | **90.8 %** on 500 unseen drawers (`runs/sac_v10_nobase`) |
| Fine-tune | Penalty on fingertip force against the drawer front (`reward.weights.face_contact`) | Hard contact fell from 55 % to 29 % of attempts, but success fell to 73.8 %, so we kept v10 |

---

## References

* T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement
  learning with a stochastic actor", ICML 2018.
* [MuJoCo](https://mujoco.readthedocs.io), [Gymnasium](https://gymnasium.farama.org),
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io), [PyTorch](https://pytorch.org),
  [OpenCV ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) and
  [PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html),
  [ZED SDK](https://www.stereolabs.com/docs), [Kortex API](https://github.com/Kinovarobotics/kortex).
* Kinova Gen3 Lite model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause,
  © Kinova inc. (see [`model/kinova_gen3_lite/LICENSE`](model/kinova_gen3_lite/LICENSE)).
