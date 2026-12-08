# `runs/`: trained policies

`scripts/train.py` writes each training run into its own folder here. Full runs are large: the v10 run's replay
buffer alone is ~460 MB. So **the repository includes only what's needed to run the v10 policy**:

```
runs/
└── sac_v10/
    ├── best/
    │   ├── best_model.zip     ← the trained network (SAC, 3 × 256), 800k steps
    │   ├── vecnormalize.pkl   ← its input scaling (required to run it)
    │   └── best.json          ← its evaluation when it was saved (94 % of 100 episodes)
    └── configs/
        ├── robot.yaml  drawer.yaml  scene.yaml  task.yaml   ← the world it was trained in
        ├── arm_map.yaml                                      ← where the arm can open the drawer
        └── train.yaml                                        ← how it was trained
```

## `sac_v10`: the included policy

| | |
|---|---|
| What it does | From the Kinova Home pose: approaches the handle, grasps it and pulls the drawer at least 15 cm open |
| Drawer range | Handle 55–70 cm from the base, ±20 cm sideways, turned up to ±30°, height ±2 cm (only placements the arm map marks as openable) |
| Action | Residual: scripted base controller (`drawer_rl/base_controller.py`) + 0.5 × the policy's output |
| Training | SAC (Stable-Baselines3), 6 h on one laptop GPU; `configs/train.yaml` |
| Simulation | 93.0 % on 500 unseen drawers (the base controller alone: 93.4 %), with slightly gentler contacts |
| Real arm | 13/13 full openings on 2026-11-25 (drawer from 20° right to 19° left), see [docs/lab_setup_runbook.md](../docs/lab_setup_runbook.md) |

The real runs used the **best** checkpoint (`--which best`, the default of `drawer_deploy`).

Run it:

```bash
.venv/bin/python scripts/try_placement.py runs/sac_v10 --which best              # simulation, interactive
python scripts/real/run_real.py --agent runs/sac_v10 --stage full --speed-scale 1.0   # real arm (see the runbook)
```

The current `configs/` are the same as `sac_v10/configs/`, so `scripts/train.py --name my_run` retrains v10.
