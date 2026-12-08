"""Temporal filtering with outlier gating and staleness tracking."""
from __future__ import annotations

import numpy as np


class GatedEMA:
    """Exponential moving average for vectors.

    A sample further than ``max_jump`` from the current estimate is treated as an
    outlier, unless ``confirm`` consecutive samples agree on the new value (the
    object really moved), in which case the filter snaps to it.
    """

    def __init__(self, alpha: float, max_jump: float = np.inf, confirm: int = 3, normalize: bool = False):
        self.alpha, self.max_jump, self.confirm, self.normalize = alpha, max_jump, confirm, normalize
        self.value = None
        self._pending: list[np.ndarray] = []

    def reset(self):
        self.value, self._pending = None, []

    def update(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if self.value is None:
            self.value = x.copy()
            return self._out()
        if np.linalg.norm(x - self.value) > self.max_jump:
            self._pending.append(x)
            if len(self._pending) >= self.confirm:
                tail = self._pending[-self.confirm:]
                if max(np.linalg.norm(p - tail[0]) for p in tail[1:]) < self.max_jump:
                    self.value = np.mean(tail, axis=0)
                    self._pending = []
            return self._out()
        self._pending = []
        self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self._out()

    def _out(self):
        if self.normalize:
            self.value = self.value / max(np.linalg.norm(self.value), 1e-9)
        return self.value.copy()


class PassThrough(GatedEMA):
    def __init__(self, normalize=False):
        super().__init__(1.0, np.inf, 1, normalize)


def make_filter(fcfg: dict, kind: str):
    """kind: pos | axis | scalar"""
    if fcfg.get("type", "ema") == "none":
        return PassThrough(normalize=(kind == "axis"))
    alpha = fcfg["alpha_axis"] if kind == "axis" else fcfg["alpha_pos"]
    jump = np.inf if kind == "axis" else fcfg["max_jump_m"]
    return GatedEMA(alpha, jump, fcfg["jump_confirm_frames"], normalize=(kind == "axis"))
