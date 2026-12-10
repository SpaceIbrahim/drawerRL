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
| Included policy | `runs/sac_v10_nobase`: the best checkpoint, at 2.4 M training steps. It opens **90.8 %** of 500 unseen drawer placements in simulation (95.8 % with 45 s per attempt) |
| Real arm | **22 of 30** attempts opened the drawer |
| Video | <https://youtu.be/k4iXMiITEek?si=04_Nvxd1p7aROApU> |

**Contents:** [Overview](#overview) · [Method](#method) · [Results](#results) · [Setup](#setup) ·
[Running in simulation](#running-in-simulation) · [Training your own policy](#training-your-own-policy) ·
[Running on the real arm](#running-on-the-real-arm) · [Repository layout](#repository-layout) ·
[Project history](#project-history) · [References](#references)

---

## Overview

**The task.** The arm starts at the Kinova factory Home pose. One measured cabinet stands on the table in front of it,
with its handle 55–70 cm from the robot base, up to 20 cm to either side, turned up to ±30° and ±2 cm in height.
The arm has to grasp the handle and pull the drawer at least **15 cm** open within 22.5 s, without pushing the handle
sideways, lifting it or letting go of it.

**The approach.** The policy is trained only in simulation. On the real robot, the camera pipeline produces the same
drawer values the simulator gave the policy during training, so the trained network runs unchanged on the real arm.

![System overview](media/system_overview.png)
*Top: the policy is trained with SAC in a MuJoCo simulation wrapped as a Gymnasium environment. Bottom: on the real
robot, ArUco markers seen by the ZED 2 camera give the drawer state in the robot base frame, and the policy commands
the arm through the Kortex API.*

---

## Method

### The drawer and the lab setup

We measured the cabinet and its handle by hand: body 34.5 × 39.5 × 49 cm, top drawer front 14.5 cm tall, and a bar
handle 10.5 cm long that stands 3 cm off the drawer front with 1.9 cm of clearance for the fingers. We also measured
the lab table, where the robot is mounted on it, the arm's joint speed and acceleration limits and the time the
gripper takes to close (2.1 s). All of these are in [`configs/`](configs/README.md) and are used to build the
simulation.

![The cabinet and its measurements](media/drawer_measurements.jpg)

![The lab setup](media/lab_setup.jpg)
*Left: the ZED 2 camera's view of the lab setup. Right: the top-view layout used to place the cabinet and camera.*

### Simulation environment

The simulation uses MuJoCo. The arm is the Kinova Gen3 Lite model from MuJoCo Menagerie; the table and cabinet are
generated in code ([`drawer_rl/scene_builder.py`](drawer_rl/README.md), `drawer_builder.py`) from the measurements.
The drawer is a 1.5 kg body on a slide joint with up to 30 cm of travel, 3 N of friction and 8 N/(m/s) of damping.
Every newton of sideways or vertical force on the handle adds 0.25 N of friction, so a crooked pull binds the drawer,
like a real one. Physics runs in 2 ms steps.

![The simulated scene](media/sim_scene.jpg)

The simulation is wrapped as a **Gymnasium environment** ([`drawer_rl/env.py`](drawer_rl/env.py)): `reset()` places
a new drawer and puts the arm at Home, and `step(action)` applies one action, advances the physics by 50 ms (25 physics
steps, 20 decisions per second) and returns the observation, the reward and whether the attempt has ended. An attempt
ends after 450 steps (22.5 s). We started with 15 s, but some attempts that were still making progress were cut off.

![Observation and action](media/observation_action.png)

* **Observation (47 numbers):** the six joint angles and velocities, the gripper opening, the hand position and
  orientation, the handle position (in the base frame and relative to the hand), the drawer's opening direction and
  its current opening, the controller's target and the policy's previous action. Everything is in the robot base
  frame turned to face the drawer, so the same behaviour works for any drawer bearing.
* **Action (5 numbers in −1…1):** hand velocity forward/back, left/right and up/down (at most 1.25 cm per step), the
  gripper's yaw φ, and gripper open/close. A Cartesian controller ([`drawer_rl/controller.py`](drawer_rl/controller.py))
  turns them into joint motion with inverse kinematics, within the real arm's speed and acceleration limits. The same
  controller runs on the real arm, so the action space is identical in simulation and reality.
* **Domain randomisation, every episode:** a new drawer placement (only where the arm can physically open it, checked
  beforehand and stored in `configs/arm_map.yaml`), grip force ×0.9–1.2, drawer friction ×0.6–10 (up to about 30 N;
  our lab drawer needs about 27 N), sensor noise (e.g. 3 mm on the handle position, 0.002 rad on the joint angles)
  and a constant camera offset of up to ±6 mm and ±1.5°. A policy trained on one exact setting would only work if
  our measurements were perfect.

### Learning algorithm: Soft Actor-Critic

We use SAC from Stable-Baselines3. The **actor** outputs a Gaussian distribution over the five actions. Two **critic**
networks estimate the expected future reward of an action, and the smaller of the two estimates is used: a single
critic's estimates are noisy, and the actor would chase the actions it overrates. SAC also rewards the policy for
keeping its actions random where that costs little (an entropy bonus whose weight is tuned automatically), which keeps
it exploring. Our version ([`drawer_rl/sac_variants.py`](drawer_rl/sac_variants.py)) leaves the entropy bonus out of
the critic's target and caps the entropy weight, so ending an attempt early is never cheaper than continuing.

![How SAC trains](media/sac_training.png)
*Five parallel environments fill the replay buffer; random batches from it update the two critics and the actor.*

| Setting | Value |
|---|---|
| Actor and critic networks | 3 hidden layers × 256 units |
| Discount factor γ | 0.99 (about 5 s look-ahead at 20 Hz) |
| Replay buffer / batch size | 1,000,000 / 512 |
| Learning rate | 3×10⁻⁴, decaying to 3×10⁻⁵ over the last 30 % of the run |
| Entropy weight | automatic, kept between 0.01 and 0.3 |
| Parallel environments / gradient steps per step | 5 / 3 |
| Training length | 2.5 M steps (`configs/train.yaml`), about 3.3 h on an RTX 3060 laptop |

Learning the reach and the grasp from Home is slow at first, because the robot rarely touches the handle by chance.
For the first part of training, 30 % of episodes start with the open gripper next to the handle; this share fades to
zero between 40 % and 70 % of the training time, so the final policy always starts from Home. Every 5,000 steps, the
placements where the policy fails most are sampled more often. All settings are in
[`configs/train.yaml`](configs/README.md#trainyaml-the-learning-algorithm).

### Reward function

The reward ([`drawer_rl/rewards.py`](drawer_rl/rewards.py)) is **staged**: approaching pays a little, holding the
handle pays more, and opening pays the most, so the robot never gains anything by stopping halfway. Every opening term
is only paid while the handle is actually grasped (both fingers on the bar and the gripper closed). Closing the drawer
is always penalised, and all penalties together are capped at 2.5 per step, so continuing on a hard drawer always
beats giving up.

| Phase | Terms (weight) | What it measures |
|---|---|---|
| Approach | reach (+1), align (+0.5) | hand-to-handle distance; the angle the gripper comes in at |
| Grasp | grasp (+4), grasp progress (+10) | both fingers on the bar and gripper closed; closing on the bar |
| Open | open (+6), progress (+30), success (+10) | opening, and a bonus per step once ≥ 15 cm, only while grasping |
| Penalties | collision (−2), finger contact (−0.5), contact force (−1) | arm touching the cabinet or table; fingers touching anything but the handle; pressing harder than 20 N |
| Penalties | side force (−3), joint limit (−1), drawer speed (−5) | pushing the handle sideways; a joint within 10° of its limit; drawer faster than 0.25 m/s |
| Smoothness | small weights | large or jerky actions and fast joints |

The reward is tailored to this task by design. That is what lets training take a few hours and transfer to the real
arm, but it also means the policy is only as good as the reward describes, and each early version found a loophole.

![Why opening is paid only while grasping](media/reward_loophole.jpg)
*(a) With an earlier reward, the policy hooked a fingertip over the drawer front and dragged it open. (b) With the
grasp-gated reward, the fingers close around the handle before pulling.*

### Vision pipeline

The policy needs three drawer values in the robot base frame: the handle position, the drawer's opening direction and
how far it is open ([`drawer_vision/`](drawer_vision)). Instead of recognising the handle in the image, we use
**ArUco markers**, which OpenCV detects quickly and reliably, with sub-pixel corners and an ID per marker. Three
3.8 cm markers sit on the drawer front above the handle and move with the drawer; two 7.7 cm markers lie on the
cabinet top and never move ([`configs/vision/markers.yaml`](configs/vision/README.md)).

![Marker layout](media/markers.jpg)

* **Marker pose (PnP).** Because each marker's printed size is known, its four image corners give its 3-D position
  and orientation relative to the camera (OpenCV `solvePnP`, square-marker solver plus least-squares refinement).
* **Hand-eye calibration** ([`scripts/vision/auto_hand_eye.py`](scripts/vision)). A marker on the gripper is seen by
  the camera while the arm moves through a list of poses; the robot knows where the gripper is, the camera sees where
  the marker is, and the unknown camera pose X satisfies AX = XB for every pair of poses. OpenCV's Park–Martin solver
  uses the marker's full PnP pose, and PnP on a small marker overestimated its distance by about 2 %, which pushed the
  solved camera 1.5–2.5 cm back. Our **ray-based solver** (the default, `configs/vision/calibration.yaml`) matches only
  the direction from the camera to the marker and takes the scale from the robot's kinematics.

![Hand-eye calibration](media/hand_eye.png)

* **Locating the cabinet before each run** ([`scripts/vision/setup_scene.py`](scripts/vision)). The cabinet stands
  upright and does not move, so its pose has four unknowns (x, y, z, yaw). With the drawer closed and the arm out of
  view, we fit them to all corners of all visible markers over 30 frames at once, and a plane fitted to the ZED depth
  of the drawer front gives an independent check on the yaw.
* **Tracking the opening s during a run.** Only the opening changes, so the handle is h = T_base←cabinet ·
  (h_closed + s · x̂), where x̂ is the drawer's sliding direction. Each frame (30 Hz), s is measured by a 1-D fit of
  the drawer-marker corners (markers covered by the arm are masked out using its joint angles) and from the ZED depth
  of the drawer front, which works even when the gripper hides the markers. A constant-velocity Kalman filter combines
  the two and rejects outliers.

![Chain of transforms](media/frames.png)

### Deploying on the real arm

The trained network runs in a 20 Hz loop ([`drawer_deploy/`](drawer_deploy), [`scripts/real/run_real.py`](scripts/real)).
Each cycle reads the joints through the Kortex API, takes the latest drawer state from the vision thread, builds the
same 47-number observation and sends the action through the same Cartesian controller as joint speeds to the arm.
A pre-flight check requires the arm near Home, the drawer closed and the cabinet inside the trained range. A safety
monitor, independent of the policy, stops the arm if a joint comes within 5° of its limit, the hand exceeds 0.45 m/s
or leaves its workspace, a joint stays at 98 % torque for 1 s, the drawer is unseen for 2 s, or the attempt exceeds
25 s. A push guard fades out motion into the drawer near the bar. After the drawer is held 15 cm open for 0.5 s, the
gripper opens and the hand backs away. The limits are in `configs/deploy.yaml`.

![One attempt on the real arm](media/real_arm_sequence.png)

---

## Results

### Training

In each periodic evaluation (100 new drawers, starting from Home), success rose from 60 % at 0.4 M steps to 86 % at
0.8 M and peaked at **90 % at 2.4 M steps** (about 3 hours). The included model is that 2.4 M checkpoint; the config
trains for 2.5 M steps.

![Training curve](media/training_curve.png)

### Evaluation in simulation

We tested the policy on **500 new drawers** it never saw in training, drawn from the training range with the full
physics and camera randomisation, starting from Home with deterministic actions.

![A clean attempt](media/filmstrip.jpg)
*The hand reaches the handle at about 3.8 s, grasps it at 4.5 s and pulls the drawer 25 cm open.*

| | Opened |
|---|---|
| 22.5 s per attempt (as trained) | **454 / 500 = 90.8 %** (95 % CI 87.9–93.0 %) |
| 45 s per attempt | 479 / 500 = 95.8 % |
| 200 fully closed drawers, 22.5 s | 89.5 % |

![Held-out success](media/heldout_success.png)

With twice the time, about half of the failures succeed: they were still making progress when time ran out.
Success depends mainly on distance: 95 % of handles 55–65 cm away were opened, but 83 % at 65–70 cm, where the arm is
nearly stretched out. Clockwise-turned drawers are harder (84 % against 92–95 %), and the far clockwise corner is the
weakest region (70 %).

![Success by placement](media/success_by_placement.png)

### Why attempts fail

Of the 46 failures, 32 grasped and pulled but stopped before 15 cm, usually because the bar slipped out of the fingers
and a re-grasp did not finish in time. 5 dragged the drawer open without holding the handle (not a success), 5 grasped
but did not pull, 3 never grasped and 1 hit the joint-limit safety stop. With 45 s, partial pulls fall from 32 to 11.
Re-creating each drawer's random physics shows what makes the grip slip: success was 95 % below 18 N of drawer
friction but 78 % for the heaviest drawers (24–30 N), 87 % with the weakest grip force against 94 % with the strongest,
and only 76 % for drawers that are both far and heavy.

![Failure modes](media/failure_modes.png)

### Vision accuracy

On 37 calibration poses, the gripper marker predicted through the robot misses the camera's line of sight by
**0.7 mm** RMS with our ray-based solver, against 4.2 mm with Park–Martin. In a live check the robot and the camera
with ZED depth agreed on the marker's position to within 0.5 mm, and the included calibration
(`calibration/extrinsics.yaml`) has a 0.5 mm residual. The fitted cabinet pose was repeatable to under 0.2 mm over
30 frames, with about 1 pixel of corner error. After we fixed the scale of our measured marker layout, the depth
reading of the opening agreed with a ruler to within 0.7 mm.

### Real arm

The policy opened the drawer in **22 of 30** attempts at many positions and angles. Most failures came from the
vision pipeline, not the policy: the first attempts failed because the tag on the gripper used for hand-eye
calibration was not flat (about 14 mm residual), which we fixed by mounting it on cardboard, and two attempts failed
with the drawer too far away and turned about 35°, outside the training range, where the arm hit its joint limits.
With the fixed pipeline and the drawer inside the training range, it opened the drawer every time.
[Watch the video](https://youtu.be/k4iXMiITEek?si=04_Nvxd1p7aROApU).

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

How the loop, the vision pipeline and the safety monitor work is described in [Method](#deploying-on-the-real-arm).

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
| [`drawer_rl/`](drawer_rl/README.md) | **The simulation and RL environment**: builds the MuJoCo scene and cabinet, the Cartesian controller, the reward function, the Gymnasium environment and the arm map |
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
| `media/` | The figures and graphs in this README |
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
