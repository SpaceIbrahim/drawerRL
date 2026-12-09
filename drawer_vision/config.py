"""Load the vision configs (``configs/vision/*.yaml``) together with the RL
environment configs, so the drawer geometry has ONE source of truth
(``configs/drawer.yaml``) shared by simulation and the real-world pipeline."""
from __future__ import annotations

from typing import Iterable

from drawer_rl.config import PROJECT_ROOT, apply_overrides, load_env_config, load_yaml, resolve_path, save_yaml

VISION_CONFIGS = {
    "camera": "configs/vision/camera.yaml",
    "markers": "configs/vision/markers.yaml",
    "pipeline": "configs/vision/pipeline.yaml",
    "calibration": "configs/vision/calibration.yaml",
}

__all__ = ["load_vision_config", "resolve_path", "save_yaml", "load_yaml", "PROJECT_ROOT"]


def load_vision_config(paths: dict | None = None, overrides: Iterable[str] | None = None,
                       env_paths: dict | None = None) -> dict:
    """Returns ``{"camera", "markers", "pipeline", "calibration", "env": {robot, drawer, scene, task}}``.

    Overrides use the same top-level names, e.g. ``markers.drawer.size=0.048``
    or ``env.drawer.handle.offset_z=0.01``.
    """
    paths = {**VISION_CONFIGS, **(paths or {})}
    cfg = {k: load_yaml(p) for k, p in paths.items()}
    cfg["env"] = load_env_config(env_paths)
    return apply_overrides(cfg, overrides)
