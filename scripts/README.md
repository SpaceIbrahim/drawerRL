# `scripts/`: command-line tools

The entry points of the project: build and look at the world, train a policy, and watch or measure a trained one.
Run everything from the project root with the project's Python, e.g.:

```bash
.venv/bin/python scripts/scripted_demo.py --viewer
```

## At a glance

| Script | What it's for | Typical command |
|---|---|---|
| [`build_scene.py`](#build_scenepy) | Look at the simulated world | `scripts/build_scene.py --view` |
| [`scripted_demo.py`](#scripted_demopy) | Watch a hand-written grasp-and-pull (no AI) | `scripts/scripted_demo.py --viewer` |
| [`build_placement_map.py`](#build_placement_mappy) | Rebuild the arm map after a setup change (3 min) | `scripts/build_placement_map.py` |
| [`train.py`](#trainpy) | Train a policy (2.5 M steps, about 3.3 h; `--resume` continues a run) | `scripts/train.py --name my_run` |
| [`evaluate.py`](#evaluatepy) | Run a trained policy, watch it, count successes | `scripts/evaluate.py runs/<run> --which best --viewer` |

```mermaid
flowchart LR
    B[build_scene.py<br/>look at the world] --> S[scripted_demo.py<br/>task is possible?]
    S --> C[build_placement_map.py<br/>only after setup changes]
    C --> T[train.py<br/>train a policy]
    T --> E[evaluate.py<br/>watch + measure it]
```

Every script accepts `--set key=value` to change any config value for one run, and `--help` to list its options.

---

## `build_scene.py`

Builds the world (table, robot mount, Gen3 Lite, cabinet) from `configs/` and either shows it or saves it.

* `--view` opens the **interactive MuJoCo viewer**. You can grab the drawer with the mouse and pull it.
* Without `--view` it writes `generated/scene.xml` (the whole world in one file) and preview pictures
  (`generated/preview_overview.png`, `preview_side_view.png`, `preview_drawer_closeup.png`).
* `--set ...` shows the world with a changed setting, e.g. `--set drawer.top_drawer.front_height=0.135`.

**Use it** to check that a config change looks right before training.

## `scripted_demo.py`

Runs the hand-written controller from [`drawer_rl/scripted.py`](../drawer_rl/README.md#scriptedpy): approach,
insert, grasp, pull, hold. There's no neural network involved, and the trained policy does not use it. It prints the phase, grasp state and drawer opening
every 10 steps, then the final result.

* `--viewer`: watch it live in 3D, in real time. The window stays open at the end until you close it.
* `--video file.mp4`: save a video instead.
* `--offset 0.08 0 0`: move the drawer (x y z in metres); `--seed N`: a different random setup.

**Use it** as a physics sanity check. If this succeeds, the simulation allows the task, so a policy that fails has
a learning problem, not a broken world.

## `build_placement_map.py`

Finds where the drawer can be placed so the arm can still **physically** open it, using
[`drawer_rl/reachability.py`](../drawer_rl/README.md#reachabilitypy), and writes `configs/arm_map.yaml`
(handle distance × drawer yaw × height). Required after changing the table, mount, drawer, start pose or controller
limits, or training refuses to start. Takes about 3 minutes.

The default grid (distance 0.48–0.76 m, yaw ±40°, height ±4 cm) reproduces the map `runs/sac_v10_nobase` was trained with.
`--r`, `--delta` and `--dz` (each MIN MAX STEP) change it. It also saves two pictures: `generated/arm_map.png` and
`generated/table_guide.png`.

## `train.py`

**Trains a policy** with Stable-Baselines3 (SAC by default, settings from `configs/train.yaml`) in 5 parallel
copies of the environment. The default config trains the included policy's setup for 2.5 M steps (about 3.3 h on
our laptop). 30 % of training episodes start with the open gripper next to the handle; the evaluations always start
at Home.

```bash
.venv/bin/python scripts/train.py --name my_run
```

It writes `runs/<name>/`:
* `best/best_model.zip` + `best/vecnormalize.pkl`: the best policy found, tested on 100 new drawers every 400k steps (`eval_every` in `configs/train.yaml`);
* `final_model.zip`, `replay_buffer.pkl`, `vecnormalize.pkl`: the state at the end;
* `checkpoints/` every 500k steps, `tb/` TensorBoard logs, `eval/` test results;
* `configs/`: a frozen copy of every config.

| Option | What it does |
|---|---|
| `--resume runs/X` | Continue a stopped or crashed run |
| `--init-from runs/X` | Start from another run's weights (only if inputs and actions are unchanged) |
| `--set train.seed=1` | Another seed, to check the result repeats |

Ctrl+C or `kill <pid>` stops it **and saves**. Watch progress with `.venv/bin/tensorboard --logdir runs`.

## `evaluate.py`

**Runs a trained policy** on the simulated robot. It rebuilds the exact world the run was trained in (from
`runs/<run>/configs/`), loads the model and its input scaling, and lets the network control the arm. It prints success
and opening per episode, then the success rate.

* `--which best` / `final`: which saved model to load;
* `--viewer`: watch it live in 3D;
* `--video file.mp4`: save the first 3 episodes;
* `--episodes N`, `--stochastic`, `--set ...`.

Watch the included policy:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10_nobase --which best --viewer
```

`evaluate.py` imports the algorithm list from `train.py`, so the two files belong together.
