# `runs/`: trained policies

`scripts/train.py` writes each training run into its own folder here. Full runs are large (the replay buffer alone is
~400 MB), so **the repository includes only what's needed to run the final policy**, and its training evaluations:

```
runs/
└── sac_v10_nobase/
    ├── best/
    │   ├── best_model.zip     ← the trained network (SAC actor + 2 critics, 3 × 256), saved at 2.4 M steps
    │   ├── vecnormalize.pkl   ← its input scaling (required to run it)
    │   └── best.json          ← its evaluation when it was saved (90 % of 100 drawers from Home)
    ├── configs/
    │   ├── robot.yaml  drawer.yaml  scene.yaml  task.yaml   ← the world it was trained in
    │   ├── arm_map.yaml                                      ← where the arm can open the drawer
    │   └── train.yaml                                        ← how it was trained (2.5 M steps)
    └── eval/
        ├── evaluations.npz    ← the periodic evaluations (100 new drawers each, every 400 k steps)
        └── failures.jsonl     ← the placements of the failed evaluation drawers
```

## `sac_v10_nobase`: the included policy (v10, final)

| | |
|---|---|
| What it does | From the Kinova Home pose: reaches the handle, grasps it and pulls the drawer at least 15 cm open |
| Drawer range | Handle 55–70 cm from the base, ±20 cm sideways, turned up to ±30°, height ±2 cm (only placements the arm map marks as openable) |
| Policy | Plain SAC: the network's 5 outputs are the action (hand x/y/z, gripper yaw, open/close). Observation: 47 numbers |
| Training | SAC (Stable-Baselines3), 2.5 M steps in 5 parallel environments on one laptop GPU; best checkpoint at 2.4 M steps (about 3 hours) |
| Training evaluations | 60 % at 0.4 M steps, 86 % at 0.8 M, 87 % at 1.2 M, 86 % at 1.6 M, 89 % at 2.0 M, **90 % at 2.4 M** |
| Held-out test | **90.8 %** of 500 unseen drawers (95 % CI 87.9–93.0 %) with 22.5 s per attempt, 95.8 % with 45 s; 89.5 % of 200 fully closed drawers |

Run it:

```bash
.venv/bin/python scripts/evaluate.py runs/sac_v10_nobase --which best --viewer
```

The current `configs/` match `sac_v10_nobase/configs/`, so `scripts/train.py --name my_run` trains the same setup again.

Read the training curve:

```python
import numpy as np
d = np.load("runs/sac_v10_nobase/eval/evaluations.npz")
print(d["timesteps"], d["successes"].mean(axis=1))
```
