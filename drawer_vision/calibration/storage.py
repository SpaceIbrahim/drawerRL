"""Save / load calibration results with metadata (method, residuals, date)."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from ..config import load_yaml, resolve_path, save_yaml
from ..geometry import Transform


@dataclass
class ExtrinsicsResult:
    T_base_cam: Transform
    method: str
    residual_mm: float | None = None
    residual_deg: float | None = None
    n_samples: int = 0
    camera_serial: int | str | None = None
    created: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))
    extra: dict = field(default_factory=dict)

    def save(self, path):
        save_yaml({
            "T_base_camera": self.T_base_cam.to_dict(),
            "method": self.method,
            "residual_mm": self.residual_mm,
            "residual_deg": self.residual_deg,
            "n_samples": self.n_samples,
            "camera_serial": self.camera_serial,
            "created": self.created,
            "extra": self.extra,
        }, path)

    @staticmethod
    def load(path) -> "ExtrinsicsResult":
        p = resolve_path(path)
        if not p.exists():
            raise FileNotFoundError(f"{p} not found -- run scripts/vision/auto_hand_eye.py first (see the README)")
        d = load_yaml(p)
        return ExtrinsicsResult(Transform.from_dict(d["T_base_camera"]), d["method"], d.get("residual_mm"),
                                d.get("residual_deg"), d.get("n_samples", 0), d.get("camera_serial"),
                                d.get("created", ""), d.get("extra", {}))

    def age_hours(self) -> float:
        try:
            return (dt.datetime.now() - dt.datetime.fromisoformat(self.created)).total_seconds() / 3600
        except ValueError:
            return float("inf")


@dataclass
class SceneState:
    """Closed-drawer reference recorded by setup_scene.py (robot base frame)."""
    T_base_cabinet: Transform
    created: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))
    extrinsics_created: str = ""
    extra: dict = field(default_factory=dict)

    def save(self, path):
        save_yaml({"T_base_cabinet": self.T_base_cabinet.to_dict(), "created": self.created,
                   "extrinsics_created": self.extrinsics_created, "extra": self.extra}, path)

    @staticmethod
    def load(path) -> "SceneState | None":
        p = resolve_path(path)
        if not p.exists():
            return None
        d = load_yaml(p)
        return SceneState(Transform.from_dict(d["T_base_cabinet"]), d.get("created", ""),
                          d.get("extrinsics_created", ""), d.get("extra", {}))
