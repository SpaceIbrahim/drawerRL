"""Wall-clock schedules for time-capped training (v9, scripts/train.py).

Training is capped in TIME (e.g. 12 hours), not in steps, so the number of steps a run reaches depends on the machine
and its load.  Curriculum, reward-penalty ramp and learning-rate decay are therefore scheduled over the FRACTION OF
THE TIME BUDGET used so far (0 at the start, 1 at the cap), as piecewise-linear lists of [fraction, value] points.

Defined here (not in the training script) so that models saved with a schedule can be loaded from any script.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def piecewise(points, f: float) -> float:
    """Linear interpolation through [[f0, v0], [f1, v1], ...] (f ascending), constant outside."""
    pts = [(float(a), float(b)) for a, b in points]
    if f <= pts[0][0]:
        return pts[0][1]
    for (f0, v0), (f1, v1) in zip(pts, pts[1:]):
        if f <= f1:
            return v0 if f1 <= f0 else v0 + (v1 - v0) * (f - f0) / (f1 - f0)
    return pts[-1][1]


class TimeBudget:
    """Elapsed training time against a budget.  ``offset_s``: time already used by earlier segments of the same run
    (resume), kept in ``<run>/time_budget.json``."""

    def __init__(self, hours: float | None, offset_s: float = 0.0):
        self.budget_s = None if hours in (None, 0) else float(hours) * 3600.0
        self.offset_s = float(offset_s)
        self.t0 = time.time()

    def elapsed(self) -> float:
        return self.offset_s + (time.time() - self.t0)

    def fraction(self) -> float:
        return 0.0 if self.budget_s is None else min(1.0, self.elapsed() / self.budget_s)

    def remaining(self) -> float:
        return float("inf") if self.budget_s is None else self.budget_s - self.elapsed()

    # ---------------------------------------------------------------- persistence
    @staticmethod
    def load_offset(run_dir) -> float:
        p = Path(run_dir) / "time_budget.json"
        if p.exists():
            try:
                return float(json.loads(p.read_text())["elapsed_s"])
            except (ValueError, KeyError):
                return 0.0
        return 0.0

    def save(self, run_dir, steps: int | None = None) -> None:
        p = Path(run_dir) / "time_budget.json"
        d = {"elapsed_s": round(self.elapsed(), 1), "budget_s": self.budget_s, "fraction": round(self.fraction(), 4),
             "steps": steps, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        p.write_text(json.dumps(d, indent=1))


class WallClockSchedule:
    """SB3 learning-rate schedule driven by the time budget (and optionally step progress, whichever finishes first)."""

    def __init__(self, points, budget: TimeBudget, use_step_progress: bool = False):
        self.points = [[float(a), float(b)] for a, b in points]
        self.budget = budget
        self.use_step_progress = bool(use_step_progress)

    def __call__(self, progress_remaining: float) -> float:
        f = self.budget.fraction()
        if getattr(self, "use_step_progress", False):
            f = max(f, min(1.0, max(0.0, 1.0 - float(progress_remaining))))
        return piecewise(self.points, f)


class SuccessGate:
    """v9b: a second schedule clock that only runs while the policy is doing well (scripts/train.py ScheduleCallback).

    runs/sac_v9 widened the placements and ramped the contact penalties on the wall clock alone; both landed while
    the policy was still at ~50 % and it collapsed.  The gated clock ``g`` (in fractions of the time budget, like the
    wall clock ``f``) starts once the training success rate first reaches ``open_success`` and then advances with the
    wall clock only while success stays >= ``hold_success``.  It never lags the wall clock by more than ``max_lag``,
    so everything scheduled on it still happens in a run that never gets good."""

    def __init__(self, open_success: float = 0.4, hold_success: float = 0.3, max_lag: float = 0.35,
                 min_episodes: int = 100, state: dict | None = None):
        self.open_success, self.hold_success = float(open_success), float(hold_success)
        self.max_lag, self.min_episodes = float(max_lag), int(min_episodes)
        s = state or {}
        self.g = float(s.get("g", 0.0))
        self.opened_at = s.get("opened_at")              # wall-clock fraction when the gate first opened
        self.last_f = s.get("last_f")

    def update(self, f: float, success: float | None, n_episodes: int) -> float:
        known = success is not None and n_episodes >= self.min_episodes
        if self.opened_at is not None and self.last_f is not None and known and success >= self.hold_success:
            self.g += max(0.0, f - self.last_f)
        if self.opened_at is None and known and success >= self.open_success:
            self.opened_at = float(f)                    # the clock runs from here on
        self.g = max(self.g, f - self.max_lag)
        self.last_f = float(f)
        return self.g

    def state(self) -> dict:
        return {"g": round(self.g, 6), "opened_at": self.opened_at, "last_f": self.last_f}
