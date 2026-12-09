# drawerRL: teaching a Kinova Gen3 Lite to open a drawer

A robot arm that **finds a drawer handle, grasps it and pulls the drawer open**, trained with reinforcement learning
in simulation and run on a real **Kinova Gen3 Lite** guided by a **ZED 2 camera**.

| | |
|---|---|
| Robot | Kinova Gen3 Lite (6 joints + 2-finger gripper) |
| Simulator | [MuJoCo](https://mujoco.org) 3.17, with the arm, the lab table and a cabinet built from real measurements |
| Learning | [Stable-Baselines3](https://stable-baselines3.readthedocs.io) **SAC** (Soft Actor-Critic) through a [Gymnasium](https://gymnasium.farama.org) environment |
| Perception | ZED 2 stereo camera + ArUco tags on the cabinet |
| Included policy | `runs/sac_v10`: opens 93 % of 500 unseen drawer placements in simulation, and opened the drawer in 13 of 13 attempts on the real arm (2026-11-25) |

**Contents:** [Overview](#overview) · [Results](#results) · [How it works](#how-it-works) ·
[Setup](#setup) · [Running in simulation](#running-in-simulation) · [Training your own policy](#training-your-own-policy) ·
[Running on the real arm](#running-on-the-real-arm) · [Repository layout](#repository-layout) ·
[Project history](#project-history) · [Acknowledgements](#acknowledgements)

---

## Overview

**The task.** The arm starts at its Home pose. A cabinet stands on the table in front of it: 55–70 cm from the robot,
up to 20 cm to either side, turned up to ±30°. The arm has to reach the handle, close the gripper on it and pull the
drawer at least **15 cm** open within 22.5 seconds, without hitting the cabinet or straining its joints.

**The approach.**

1. **A simulation that matches the real arm.** The arm model, its joint speed and acceleration limits, the gripper's
   2.1 s close time, the robot mount and the table were measured on the real Gen3 Lite and put into MuJoCo. The
   simulated arm's kinematics match the real one to within 0.01 mm.
2. **Randomisation.** Every training episode places the drawer somewhere new, only where the arm can physically open
   it (precomputed in an "arm map"), and randomises drawer friction, grip force, delays and camera noise, so the
   policy can't memorise one motion.
3. **Residual reinforcement learning.** A hand-written controller does reach → insert → grasp → pull. The neural
   network sees the same state and adds a correction on top of the controller's command. SAC trains the
   network to maximise a reward for reaching, grasping and opening, minus penalties for collisions, crooked pulls,
   yanking and joint strain.
4. **Vision on the real arm.** On the real robot the drawer state (handle position, drawer direction, how far it's
   open) comes from ArUco tags seen by the ZED 2, in exactly the format the policy was trained on.
5. **A safe deploy loop.** The policy runs at 20 Hz through the same controller as in simulation. A safety monitor
   stops the arm if a joint nears its limit or its torque limit, the gripper leaves its workspace or moves too
   fast, or the camera loses the drawer.

---

## Results

| | Success | Notes |
|---|---|---|
| v10 policy, simulation | **93.0 %** of 500 unseen placements | The hand-written controller alone: 93.4 %. The learned correction doesn't add successes, but makes contact with the cabinet a little gentler (attempts over 200 N: 55 vs 67) |
| v10 policy, real arm | **13 / 13** full openings (2026-11-25) | Drawer turned from 20° right to 19° left, opened ~19 cm in ~12 s |

The real-arm runs use the same `runs/sac_v10` files included here.

---

## How it works

```mermaid
flowchart LR
    subgraph EP [Every episode]
        R[Random drawer placement,<br/>friction, delays, noise] --> O
    end
    O[Observation<br/>joints, gripper, handle,<br/>drawer axis, opening] --> B[Hand-written<br/>controller]
    O --> P[Policy<br/>neural network 3×256]
    B -->|base command| S((+))
    P -->|correction| S
    S -->|5 numbers: move x/y/z,<br/>turn, open/close| C[Controller<br/>IK + real arm limits]
    C --> M[MuJoCo physics<br/>50 ms per step]
    M --> RW[Reward<br/>reach, grasp, pull,<br/>minus penalties]
    RW -->|SAC updates the network| P
    M --> O
```

* **Every 50 ms** (20 Hz) the policy sees the arm's joints and gripper, and the drawer state: handle position,
  drawer direction and opening.
* It outputs **5 numbers**: move the gripper in x, y and z, turn it about the vertical axis, and open or close it.
  These are added to the hand-written controller's command (the correction can shift each number by up to half its
  range).
* A **controller** turns the command into joint motion with inverse kinematics, within the real arm's speed and
  acceleration limits. The same controller code runs on the real arm.
* The **reward** pays for getting close to the handle, grasping it and opening the drawer while holding it.
* **SAC** trains the network for 6 hours (about 3–4 million steps) on one laptop GPU, in 5 parallel simulations.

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

**Check it works:** run the included policy on 10 random drawers without the viewer. It opens 93 % of drawers on
average, so expect a success rate of roughly 80–100 %:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10 --which best --episodes 10
```

For the real arm you also need the Kortex API and the ZED SDK: see [Running on the real arm](#running-on-the-real-arm).

---

## Running in simulation

Run every command from the repository folder.

**Look at the world:** the arm, the lab table and the cabinet. You can drag the drawer with the mouse:

```bash
.venv/bin/python scripts/build_scene.py --view
```

**Watch the hand-written controller** (no neural network), which shows the task is physically possible:

```bash
.venv/bin/python scripts/scripted_demo.py --viewer
```

**Watch the trained policy** open the drawer:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10 --which best --viewer
```

`--video out.mp4` saves a video instead, `--episodes N` sets how many drawers it tries, and `--help` lists every
option. [`scripts/README.md`](scripts/README.md) describes each script.

---

## Training your own policy

```bash
.venv/bin/python scripts/train.py --name my_run
.venv/bin/tensorboard --logdir runs        # in a second terminal: watch progress in the browser
```

* The run is saved to `runs/my_run/`. The best model so far is in `runs/my_run/best/`, tested every 400,000 steps (about every 35 minutes).
* A run stops after 6 hours (`time_limit_hours` in `configs/train.yaml`). Ctrl+C stops it early **and saves**.
  `--resume runs/my_run` continues it.
* Watch the result with `scripts/evaluate.py runs/my_run --which best --viewer`.

**Changing the setup.** All settings are YAML files in [`configs/`](configs/README.md): robot, drawer, table, task,
reward, randomisation and training. Edit them, or change a value for one run from the command line:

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

**Hardware**

* A Kinova Gen3 Lite on a wired network: the laptop on `192.168.1.x`, the arm at `192.168.1.10`
* A ZED 2 camera on a USB 3 port, looking at the cabinet
* The ArUco tags listed in [`configs/vision/markers.yaml`](configs/vision/README.md), printed and stuck on the
  cabinet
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
   .venv/bin/python scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0
   ```
   Keep `--speed-scale 1.0`: slower speeds also slow the gripper, and the grasp times out. `--attempts N` runs
   several in a row: shut the drawer and repeat step 2 between attempts.
4. **Testing a new setup:** first `--real fake --stage probe` (a dry run with a simulated arm), then
   `--stage approach` (stops in front of the handle), `--stage grasp` (also closes the gripper), and `--stage full`.
5. **Only if the camera moved:** put tag 20 on the gripper and recalibrate. The arm moves through a list of poses,
   and each move is checked in simulation first:
   ```bash
   .venv/bin/python scripts/vision/auto_hand_eye.py calibration/hand_eye_poses/planned_poses_deg.json calibration/extrinsics.yaml
   ```

Run logs are saved to `logs/real/`. The safety limits (joint torques, speeds, how close the gripper may push towards
the handle) are in `configs/deploy.yaml`.

---

## Repository layout

| Folder | What's inside |
|---|---|
| [`drawer_rl/`](drawer_rl/README.md) | **The simulation and RL environment**: world and cabinet builders, controller, hand-written controller, reward, reachability |
| [`scripts/`](scripts/README.md) | Command-line tools: view the world, train, evaluate, rebuild the arm map |
| [`configs/`](configs/README.md) | **All settings** as YAML: robot, drawer, table, task, reward, randomisation, training, arm map |
| [`runs/`](runs/README.md) | The included v10 policy, and where new training runs are saved |
| [`model/`](model/README.md) | The Kinova Gen3 Lite arm model (MuJoCo Menagerie) |
| `drawer_deploy/` | Real arm: the deploy loop that runs a policy on the arm (twin, controller, safety monitor, Kortex backend) |
| `drawer_vision/` | Real arm: the vision pipeline (ZED 2 camera, ArUco detection, drawer state, camera calibration) |
| `sim2real/` | Real arm: the Kortex arm driver, and `mirror.py`, which moves the arm to named poses |
| `scripts/real/`, `scripts/vision/` | Real arm: run the policy, preflight check, record the scene, recalibrate the camera |
| [`configs/vision/`](configs/vision/README.md), `configs/deploy.yaml` | Real arm: camera, tags, vision pipeline and calibration settings, and the deploy loop's safety limits |
| `calibration/` | The lab's camera pose (`extrinsics.yaml`) and the arm poses used to recalibrate it |
| `requirements.txt`, `requirements-real.txt` | Python packages for simulation and training, and the extras for the real arm |

---

## Project history

| Version | What changed | Result |
|---|---|---|
| v1–v7 | Simulation, reward design and training with randomised placement, friction and noise | v7 opens the drawer 100 % of the time in its simulation. 20+ reward loopholes and physics bugs fixed along the way |
| v8 | Simulation matched to the real arm: acceleration limits, 2.1 s gripper, 5 cm mount, measured table | 99 % in simulation; on the real arm it only worked for one drawer placement |
| v9 | Drawer anywhere on the table, depth-based vision | Pure RL didn't generalise (25–62 %) |
| v9d | Residual RL on top of the hand-written controller | 89 % on 400 test drawers |
| **v10** | Start at Home, drawer in front of the robot | **93 %** in simulation, **13 / 13** on the real arm |

---

## Acknowledgements

* Kinova Gen3 Lite model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause,
  © Kinova inc. (see [`model/kinova_gen3_lite/LICENSE`](model/kinova_gen3_lite/LICENSE)).
* Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org),
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io) and [PyTorch](https://pytorch.org).
