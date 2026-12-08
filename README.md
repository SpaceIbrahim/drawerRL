# drawerRL: teaching a Kinova Gen3 Lite to open a drawer with reinforcement learning

A robot arm learns, in simulation, to **reach a drawer handle, grasp it and pull the drawer open**. The policy then
runs on the **real Kinova Gen3 Lite**, with the drawer tracked by a **ZED 2 camera** and ArUco tags.

| | |
|---|---|
| Simulator | [MuJoCo](https://mujoco.org) 3.17 with the Gen3 Lite model and a cabinet built from real measurements |
| Learning | [Stable-Baselines3](https://stable-baselines3.readthedocs.io) **SAC**, as a **residual** on a scripted controller: each action = base controller + 0.5 × the learned correction |
| Task | Start at the Kinova Home pose, grasp the handle and open the drawer ≥ 15 cm. Handle 55–70 cm from the base, ±20 cm sideways, drawer turned up to ±30°, height ±2 cm |
| Included policy | **`runs/sac_v10`** (best checkpoint, 800k steps) |
| Real arm (2026-11-25) | **13 full successes in a row** after the deploy fixes, drawer placed from 20° right to 19° left of the robot; 11.6–17 s per opening |

---

## Quick start (simulation)

**1. Install** (Python 3.10):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Look at the world**: the arm, the lab table and the cabinet:

```bash
.venv/bin/python scripts/build_scene.py --view
```

**3. Watch the trained policy**, with sliders to put the drawer anywhere in the trained range:

```bash
.venv/bin/python scripts/try_placement.py runs/sac_v10 --which best
```

or evaluate it on random drawers:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10 --which best --viewer
.venv/bin/python scripts/eval_placements.py runs/sac_v10 --episodes 200     # success rate over the placement range
```

**4. Train your own** (v10 trains for 6 h on a laptop with an RTX 3060):

```bash
.venv/bin/python scripts/build_placement_map.py   # only after changing the robot, drawer, table or controller
.venv/bin/python scripts/train.py --name my_run
.venv/bin/tensorboard --logdir runs
```

## Running on the real arm

You need a Kinova Gen3 Lite (Kortex API 2.6), a ZED 2 (ZED SDK + `pyzed`) and printed ArUco tags. The arm login is
read from `KINOVA_USERNAME` / `KINOVA_PASSWORD`. Without them, the Kinova factory default is used.

```bash
python scripts/vision/setup_scene.py                  # every session: checks tags, records the closed drawer
python -m sim2real.mirror goto rl_start               # arm to the start pose
python scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0
```

The full procedure is in **[docs/lab_setup_runbook.md](docs/lab_setup_runbook.md)**. It covers:
* camera and tag placement;
* hand-eye calibration;
* the safety layer;
* troubleshooting.

The included `calibration/extrinsics.yaml` is the camera pose of our lab setup. Recalibrate for a different setup.

---

## How it works

```mermaid
flowchart LR
    subgraph EP [Every episode]
        R[Random drawer placement,<br/>friction, delays, noise] --> O
    end
    O[Observation<br/>joints, gripper, handle,<br/>drawer axis, opening] --> P[Policy<br/>3×256 network]
    O --> B[Scripted base<br/>controller]
    P -->|0.5 × correction| S((+))
    B --> S
    S -->|move x/y/z, turn,<br/>open/close| C[Controller<br/>IK + real arm limits]
    C --> M[MuJoCo physics<br/>50 ms]
    M --> O
```

1. **Each episode** the drawer is placed somewhere new, but only where the arm can really open it (the *arm map*,
   `configs/arm_map.yaml`). Friction, grip force, delays and camera errors are randomised too.
2. **Every 50 ms** a scripted controller proposes a motion (approach, grasp, pull), and the policy adds a learned
   correction.
3. A **controller** turns the action into joint motion within the real arm's speed and acceleration limits.
4. On the real robot, the drawer state comes from the **ZED 2 and ArUco tags**, in the same format as in simulation.
   A **deploy layer** (`drawer_deploy/`) wraps the policy:
   * safety monitor;
   * push guard that stops 15 mm before the handle;
   * grasp compliance;
   * release and retreat.

---

## Repository layout

| Folder | What's inside |
|---|---|
| [`configs/`](configs/README.md) | All settings as YAML: robot, drawer, table, task, reward, randomisation, training, arm map, real-arm deploy (`deploy.yaml`) |
| [`configs/vision/`](configs/vision/README.md) | Camera, ArUco tag, vision-pipeline and calibration settings |
| [`drawer_rl/`](drawer_rl/README.md) | The simulation and RL environment: world builder, controller, base controller, reward, placement |
| `drawer_deploy/` | Runs a policy on the real arm (or a simulated stand-in): agent loading, Kortex backend, safety, deploy loop |
| `drawer_vision/` | ZED 2 / ArUco pipeline: tag detection, cabinet model fit, drawer-opening tracking, calibration |
| [`sim2real/`](sim2real/README.md) | Real-arm tools: Kortex wrapper, joint moves checked in simulation first (`python -m sim2real.mirror`) |
| `calibration/` | The lab's camera pose (`extrinsics.yaml`) and the hand-eye calibration pose lists |
| [`scripts/`](scripts/README.md) | Command-line tools: train, evaluate, vision setup and calibration (`scripts/vision/`), real runs (`scripts/real/`) |
| [`runs/`](runs/README.md) | The v10 policy, and where new runs are saved |
| `docs/` | [Lab runbook](docs/lab_setup_runbook.md), [v10 design](docs/v10.md), [vision pipeline](docs/vision_pipeline.md) |
| [`model/`](model/README.md) | The Kinova Gen3 Lite arm model (MuJoCo Menagerie) |
| `tests/` | `pytest` tests: environment, controller, placement, deploy loop, vision (synthetic and simulated) |
| `requirements.txt` | Exact package versions. Keep them: saved policies need matching library versions to load |

## Changing the setup

All numbers live in `configs/`. Edit the YAML, or override a value from the command line:

```bash
.venv/bin/python scripts/train.py --name stiff_drawer --set drawer.top_drawer.slide.frictionloss=6
```

> [!IMPORTANT]
> After changing the **table, robot mount, drawer or handle dimensions, start pose or controller limits**, rebuild the
> arm map with `scripts/build_placement_map.py`, or training will refuse to start.

## Status

| Stage | Status |
|---|---|
| Simulation of the arm, table and drawer | ✅ Kinematics match the real arm; real speed, acceleration, gripper and mount measured |
| v10 training (residual SAC from Home) | ✅ `runs/sac_v10`: 93 % on 500 unseen simulated drawers |
| Vision (ZED 2 + ArUco, cabinet model + depth) | ✅ Hand-eye calibration 5.8 mm; opening tracked through the whole pull |
| **Real arm** | ✅ 13/13 full openings (2026-11-25), placements from 20° right to 19° left |
| Open items | The retreat after success can stop at the elbow joint margin. The fingertips sometimes touch the drawer face before grasping. Torque peaks near 100 % (see the runbook) |

## Acknowledgements

* Kinova Gen3 Lite model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3-Clause,
  © Kinova inc. (see [`model/kinova_gen3_lite/LICENSE`](model/kinova_gen3_lite/LICENSE)).
* Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org),
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io), [PyTorch](https://pytorch.org),
  [OpenCV](https://opencv.org) and the [ZED SDK](https://www.stereolabs.com/developers).
