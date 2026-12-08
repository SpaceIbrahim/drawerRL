"""v10: Home start, drawer in front of the robot, no partly-open starts, contact force instead of torque."""
import importlib.util
import json

import numpy as np

from drawer_rl.config import load_env_config, load_yaml
from drawer_rl.env import DrawerEnv
from drawer_rl.rewards import DrawerReward

# v11 changed the live configs (docs/v11.md): these tests check the v10 world, frozen in runs/sac_v10/configs
V10 = {k: f"runs/sac_v10/configs/{k}.yaml" for k in ("robot", "drawer", "scene", "task")}
V10_SET = ["task.randomization.placement.arm_map=runs/sac_v10/configs/arm_map.yaml"]



def test_v10_configs():
    cfg = load_env_config(V10, V10_SET)
    r, t = cfg["robot"], cfg["task"]
    assert r["start_qpos"] == [0.0, -0.28, 1.31, 0.0, -1.05, 0.0] and r["start_turn_to_drawer"] is False
    assert t["randomization"]["start_mode"] == "fixed"
    p = t["randomization"]["placement"]
    assert p["r"] == [0.55, 0.70] and p["delta_deg"] == [-30.0, 30.0] and p["dz"] == [-0.02, 0.02]
    assert p["lateral_m"] == 0.20
    assert not t["randomization"].get("partial_open_prob")
    assert t["episode"]["torque_abort"]["enabled"] is False
    assert t["reward"]["weights"]["torque_saturation"] == 0.0 and t["reward"]["weights"]["impact"] > 0


def test_episodes_start_at_home_with_the_drawer_closed_in_range():
    e = DrawerEnv(config_paths=V10, overrides=V10_SET + ["robot.start_qpos_noise=0"])
    for s in range(8):
        _, info = e.reset(seed=s)
        assert np.allclose(e.data.qpos[e.arm_qadr], e.q_start, atol=0.03)     # (50 settling steps)
        assert e._opening() <= 0.021
        p = e.placement
        assert 0.55 <= p["r"] <= 0.70 and abs(p["r"] * np.sin(np.radians(p["theta_deg"]))) <= 0.20
        assert -0.02 <= p["dz"] <= 0.02


def test_impact_penalty_grows_with_force():
    cfg = load_env_config(V10, V10_SET)["task"]
    rw = DrawerReward(cfg["reward"], cfg["episode"]["success_opening"])
    assert rw.w["impact"] > 0
    term = lambda f: (rw.impact_free <= f) * (f - rw.impact_free) / rw.impact_scale   # noqa: E731
    assert term(10.0) == 0.0 and term(60.0) == 2.0


def test_training_ranges_cover_the_lab():
    """docs/v10.md 'Set up for training': the ranges the lab measured, the grasp on the bar's centre."""
    t = load_env_config(V10, V10_SET)["task"]
    rnd = t["randomization"]
    assert rnd["gripper_force_scale"] == [0.9, 1.2]        # the real gripper held the lab drawer (2026-11-23)
    assert rnd["slide_friction_scale"] == [0.6, 10.0]      # 1.8-30 N: the lab drawer needed ~27 N
    assert rnd["vision_delay_steps"] == [0, 6]             # 0-300 ms: the real lag was ~250 ms
    assert not rnd.get("finger_friction")                  # off until the real fingertip friction is measured
    assert t["residual"]["base"]["grasp_depth_m"] == 0.0
    tr = load_yaml("configs/train.yaml")
    assert not (tr.get("curriculum") or {}).get("partial_open_prob")      # no drawers pushed back shut
    assert not ((tr.get("schedule") or {}).get("curriculum") or {}).get("partial_open_prob")


def test_paired_comparison_counts_the_drawers_that_differ(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("eval_placements", "scripts/eval_placements.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = [{"seed": s, "success": s % 4 != 0} for s in range(100)]          # 75 % (fails every 4th drawer)
    (tmp_path / "base.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base))
    pol = [{"seed": s, "success": s % 10 != 1} for s in range(50, 150)]      # 90 %, 50 shared seeds
    mod.compare(pol, tmp_path / "base.jsonl")
    out = capsys.readouterr().out
    # shared seeds 50-99: the policy opens all 12 of the base's failures (multiples of 4) and misses 5 the base
    # opened (seeds ending in 1): 90 % vs 76 %, +12 / -5
    assert "on 50 shared drawers: 90.0% vs 76.0%  (+12 / -5," in out
    assert "p = 0.143" in out                                    # 2 x P(X <= 5 | n=17, 1/2) = 2 x 9402 / 2^17
