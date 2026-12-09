# drawerRL: teaching a Kinova Gen3 Lite to open a drawer with reinforcement learning

A robot arm learns, in simulation, to **find a drawer handle, grasp it and pull the drawer open**. The simulation is
built to match the real **Kinova Gen3 Lite** in our lab. This repository has everything needed to **run the
trained policy in simulation, train new ones, and run the policy on the real arm** with a ZED 2 camera.

| | |
|---|---|
| Simulator | [MuJoCo](https://mujoco.org) 3.17 with the Gen3 Lite model and a cabinet built from real measurements |
| Learning | [Stable-Baselines3](https://stable-baselines3.readthedocs.io) **SAC** (Soft Actor-Critic) through a [Gymnasium](https://gymnasium.farama.org) environment |
| Task | Grasp the handle and open the drawer ≥ 15 cm, **v10: the arm starts at Home with the drawer in front of the robot** |
| Sim-to-real | Arm speed and acceleration limits, gripper speed, robot mount and table measured on the real arm and put into the simulation |
| Included policy | `runs/sac_v10`, ready to watch in simulation or [run on the real arm](#running-on-the-real-arm) |

---

## Quick start

**1. Install** (Python 3.10):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Look at the world**: the arm, the lab table and the cabinet. You can drag the drawer with the mouse:

```bash
.venv/bin/python scripts/build_scene.py --view
```

**3. Watch a hand-written grasp-and-pull** (no AI), which shows the task is physically possible:

```bash
.venv/bin/python scripts/scripted_demo.py --viewer
```

**4. Watch the trained policy** open the drawer:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10 --which best --viewer
```

**5. Train your own** (one run is capped at 6 hours, ~3-4 M steps on a laptop with an RTX 3060):

```bash
.venv/bin/python scripts/build_placement_map.py   # only after changing the robot, drawer, table or controller (3 min)
.venv/bin/python scripts/train.py --name my_run
.venv/bin/tensorboard --logdir runs        # watch progress in the browser
```

---

## How it works

```mermaid
flowchart LR
    subgraph EP [Every episode]
        R[Random drawer placement,<br/>friction, delays, noise] --> O
    end
    O[Observation<br/>joints, gripper, handle,<br/>drawer axis, opening] --> P[Policy<br/>neural network 3×256]
    P -->|5 numbers: move x/y/z,<br/>turn, open/close| C[Controller<br/>IK + real arm limits]
    C --> M[MuJoCo physics<br/>50 ms]
    M --> RW[Reward<br/>reach, grasp, pull,<br/>minus penalties]
    RW -->|SAC updates the network| P
    M --> O
```

1. **Each episode** the drawer is placed somewhere new (only where the arm can really open it), and friction, grip
   force, delays and sensor noise are randomised. This way the policy can't memorise one motion, and it's ready for
   an imperfect real world.
2. **Every 50 ms** the policy sees the robot's state and the drawer state, and outputs 5 numbers: move the gripper,
   turn it, open or close it.
3. A **controller** turns those into joint motion, using the real arm's speed and acceleration limits.
4. A **reward** pays for getting close to the handle, grasping it and opening the drawer while holding it. It
   penalises collisions, pulling crooked, wedging the handle, yanking and straining the joints.
5. **SAC** adjusts the network's weights, about 600,000 small updates over 1M steps, until the policy reliably
   opens the drawer.

On the real robot, the drawer state comes from **ArUco tags seen by a ZED 2 camera** instead of the simulator, in
exactly the same format ([Running on the real arm](#running-on-the-real-arm)).

---

## Repository layout

The simulation folders have their own README with a detailed description of each file.

| Folder | What's inside |
|---|---|
| [`configs/`](configs/README.md) | **All settings** as YAML: robot, drawer, table, task, reward, randomisation, training, placement map |
| [`configs/vision/`](configs/vision/README.md), `configs/deploy.yaml` | Real arm: camera, ArUco tags, vision pipeline, calibration, and the deploy loop's safety limits |
| [`drawer_rl/`](drawer_rl/README.md) | **The simulation and RL environment**: world builder, cabinet builder, controller, reward, reachability |
| [`model/`](model/README.md) | The Kinova Gen3 Lite arm model (MuJoCo Menagerie) |
| [`scripts/`](scripts/README.md) | Command-line tools: build/view the world, train, evaluate |
| [`runs/`](runs/README.md) | The included trained policy (v10) and where new runs are saved |
| `drawer_deploy/` | Real arm: the deploy loop that runs a policy on the arm (twin, controller, safety monitor, Kortex backend) |
| `drawer_vision/` | Real arm: the vision pipeline (ZED 2 camera, ArUco detection, drawer state, camera calibration) |
| `sim2real/` | Real arm: the Kortex arm driver and `mirror.py`, which moves the arm to named poses (`goto rl_start`) |
| `calibration/` | The lab's camera pose (`extrinsics.yaml`) and the arm poses used to recalibrate it |
| `requirements.txt` | Exact package versions. Keep them: saved policies need matching library versions to load |
| `requirements-real.txt` | The extra packages for the real arm (OpenCV, SciPy) |

## Running on the real arm

The same policy runs on the real Gen3 Lite. A **ZED 2 camera** looks at ArUco tags on the cabinet, and the vision
pipeline turns them into the same drawer state the simulation gives the policy.

> [!WARNING]
> This moves a real robot. Keep a hand on the emergency stop. Test a new setup one stage at a time (below).

**Hardware:** a Kinova Gen3 Lite on a wired network (laptop on `192.168.1.x`, arm at `192.168.1.10`), a ZED 2 on a
USB 3 port, the tags from [`configs/vision/markers.yaml`](configs/vision/README.md) stuck on the cabinet, and a
calibrated camera pose in `calibration/extrinsics.yaml`. The included file is for our lab's camera position:
recalibrate (step 5) for yours.

**Install** (on top of the simulation install):

```bash
.venv/bin/pip install -r requirements-real.txt
.venv/bin/pip install --no-deps kortex_api-2.6.0.post3-py3-none-any.whl   # Kinova's Kortex API wheel
python3 /usr/local/zed/get_python_api.py                                  # pyzed, after installing the ZED SDK 5.2
echo 'import os; os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")' \
  > .venv/lib/python3.10/site-packages/zz_kortex_protobuf.pth              # Kortex needs pure-Python protobuf
export KINOVA_USERNAME=... KINOVA_PASSWORD=...                             # the arm's login
```

**Every session:**

1. **Check and record the scene.** Drawer fully shut, arm folded out of the camera's view:
   ```bash
   bash scripts/real/demo_check.sh
   ```
   It checks the configs, the camera, the arm and the network, then runs `scripts/vision/setup_scene.py`, which
   records the closed drawer as the reference. Rerun it whenever the cabinet moves.
2. **Move the arm to the start pose** (Home):
   ```bash
   .venv/bin/python -m sim2real.mirror goto rl_start
   ```
3. **Open the drawer:**
   ```bash
   .venv/bin/python scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0
   ```
   Keep `--speed-scale 1.0`: slower speeds also slow the gripper and the grasp times out. `--attempts N` runs
   several in a row (shut the drawer and rerun step 2 between attempts).
4. **Testing a new setup:** run `--stage approach` (stops in front of the handle), then `--stage grasp` (also
   closes the gripper), then `--stage full`. `--real fake --stage probe` is a dry run with a simulated arm.
5. **Only if the camera moved:** put tag 20 on the gripper and recalibrate. Every move is checked in simulation first:
   ```bash
   .venv/bin/python scripts/vision/auto_hand_eye.py calibration/hand_eye_poses/planned_poses_deg.json calibration/extrinsics.yaml
   ```

Run logs are saved to `logs/real/`. Safety limits (joint torques, speeds, the push guard in front of the handle) are
in `configs/deploy.yaml`.

---

## Changing the setup

All numbers live in `configs/`. Edit the YAML, or change a value for one run from the command line:

```bash
.venv/bin/python scripts/build_scene.py --view --set drawer.top_drawer.slide.damping=12
.venv/bin/python scripts/train.py --name stiff_drawer --set drawer.top_drawer.slide.frictionloss=6
```

> [!IMPORTANT]
> After changing the **table, robot mount, drawer or handle dimensions, start pose or controller limits**, rebuild the
> arm map (where the arm can open the drawer), or training will refuse to start:
> ```bash
> .venv/bin/python scripts/build_placement_map.py
> ```

---

## Project status

| Stage | Status |
|---|---|
| Simulation of the arm, table and drawer | ✅ Done. Kinematics match the real arm to 0.00 mm |
| RL design and reward shaping | ✅ Done. 20+ reward loopholes and physics bugs found and fixed along the way |
| Training with randomised placement, friction and noise | ✅ v7 opens the drawer 100 % of the time in its (older) simulation |
| Simulation matched to the real arm (v8) | ✅ Built: acceleration limits, 2.1 s gripper, 5 cm mount, measured table |
| Training the v8 policy | ✅ `sac_real_v8k200`: 99 % in sim; first real-arm runs 2026-11-19 (too specific to one placement) |
| **v9: drawer anywhere on the table, depth-based vision** | ✅ Built and tested in sim; two 12-hour runs (sac_v9, sac_v9b) did not generalise |
| **v9c: planner to the handle, scripted demonstrations, balanced placements** | ✅ Trained (`runs/sac_v9c`): best 62.5 % on 200 test drawers, every failure an abort it chose |
| **v9d: residual RL on the scripted controller** | ✅ Trained (`runs/sac_v9d`): final model 89 % over 400 test drawers with 22.5 s attempts and the servo-target fix (85 % before; base alone 77.5 %, v9c 62.5 %) |
| **v10: start at Home, drawer in front of the robot** | ✅ Trained (`runs/sac_v10`): on 500 unseen drawers the best model opens 93.0 %, the base controller alone 93.4 % (no gain); the model hits a little less hard (attempts over 200 N: 55 vs 67) |
| Running on the real arm | ✅ v10 opens the drawer on the real Gen3 Lite with a ZED 2 camera (first full openings 2026-11-25) |

---

## Acknowledgements

* Kinova Gen3 Lite model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause,
  © Kinova inc. (see [`model/kinova_gen3_lite/LICENSE`](model/kinova_gen3_lite/LICENSE)).
* Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org),
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io) and [PyTorch](https://pytorch.org).
