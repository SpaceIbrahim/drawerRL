"""Turn tag detections into the drawer state the RL policy needs.

Outputs (robot base frame, same keys as drawer_rl.env.build_observation):
    handle_pos      (3,) handle bar centre
    drawer_axis     (3,) unit vector the drawer opens along
    drawer_opening  float, metres
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import Transform, average_transforms
from ..markers.detector import TagDetection
from ..markers.layout import MarkerLayout
from .filters import make_filter


@dataclass
class DrawerState:
    timestamp: float
    valid: bool = False                     # handle pose known & fresh
    handle_pos: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    drawer_axis: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    drawer_opening: float = float("nan")
    opening_valid: bool = False
    opening_source: str = ""                # cabinet_tag | reference | none
    T_base_front: Transform | None = None   # drawer-front frame
    T_base_cabinet: Transform | None = None
    tags_used: list[int] = field(default_factory=list)
    age_s: float = float("inf")
    messages: list[str] = field(default_factory=list)
    # v9 (scene_model estimator)
    opening_sigma: float = float("nan")     # 1-sigma uncertainty of the opening (m)
    cabinet_moved: bool = False             # the tags no longer fit the cabinet reference
    # latency (2026-11-23): how fast the opening changes (m/s, from the filter; 0 when nothing was measured this
    # frame), and the extra time the estimate has been predicted forward past its image (s)
    opening_rate: float = 0.0
    predicted_s: float = 0.0
    # estimator scene_model_gripper (estimation/gripper_tag.py): the correction from the gripper tag, or None
    gripper: dict | None = None

    def predicted(self, dt: float, max_dt: float = 0.3, clip=(-0.01, 0.35)) -> "DrawerState":
        """This estimate moved forward by ``dt`` seconds (from its image's time to the control time): the handle can
        only move along the drawer axis, at the filtered opening rate.  The horizon is capped at ``max_dt``; the
        returned ``age_s`` grows by the full ``dt`` (staleness is never hidden by the prediction)."""
        import copy
        dt = max(0.0, float(dt))
        s = copy.copy(self)
        s.messages = list(self.messages)
        s.age_s = self.age_s + dt
        h = min(dt, max(0.0, float(max_dt)))
        if not (self.opening_valid and np.isfinite(self.drawer_opening)) or h <= 0.0 or self.opening_rate == 0.0:
            return s
        ds = float(np.clip(self.drawer_opening + self.opening_rate * h, *clip)) - self.drawer_opening
        s.drawer_opening = self.drawer_opening + ds
        if np.all(np.isfinite(self.handle_pos)) and np.all(np.isfinite(self.drawer_axis)):
            s.handle_pos = self.handle_pos + ds * self.drawer_axis
        if self.T_base_front is not None and np.all(np.isfinite(self.drawer_axis)):
            s.T_base_front = Transform(self.T_base_front.R, self.T_base_front.t + ds * self.drawer_axis)
        s.predicted_s = self.predicted_s + h
        return s

    def as_obs_dict(self) -> dict:
        return {"handle_pos": self.handle_pos, "drawer_axis": self.drawer_axis,
                "drawer_opening": self.drawer_opening}


class DrawerStateEstimator:
    def __init__(self, layout: MarkerLayout, pipeline_cfg: dict, T_base_cabinet_ref: Transform | None = None):
        self.L = layout
        self.cfg = pipeline_cfg
        self.T_base_cab_ref = T_base_cabinet_ref
        f = pipeline_cfg["filter"]
        self.f_handle = make_filter(f, "pos")
        self.f_axis = make_filter(f, "axis")
        self.f_open = make_filter(f, "scalar")
        self._last_good_t = -np.inf
        self._last: DrawerState | None = None

    def reset(self):
        for f in (self.f_handle, self.f_axis, self.f_open):
            f.reset()
        self._last_good_t = -np.inf
        self._last = None

    # --------------------------------------------------------------- helpers
    def front_from_drawer_tags(self, dets: list[TagDetection], T_base_cam: Transform):
        """Fused drawer-front pose from every valid drawer tag (weighted by 1/reprojection)."""
        ests, w, ids = [], [], []
        drawer_ids = {d.id: d for d in self.L.drawer_tags}
        for d in dets:
            if d.valid and d.id in drawer_ids:
                T_base_tag = T_base_cam @ d.T_cam_tag
                ests.append(T_base_tag @ drawer_ids[d.id].T_parent_tag.inv())
                w.append(1.0 / max(d.reproj_px, 0.05))
                ids.append(d.id)
        if not ests:
            return None, []
        return average_transforms(ests, w), ids

    def _cabinet_from_tags(self, dets: list[TagDetection], T_base_cam: Transform):
        cab_specs = self.L.cabinet_tags or ([self.L.cabinet] if self.L.cabinet is not None else [])
        if not cab_specs:
            return None, []
        cab_ids = {c.id: c for c in cab_specs if c.T_parent_tag is not None}
        ests, w, ids = [], [], []
        for d in dets:
            if d.valid and d.id in cab_ids:
                ests.append(T_base_cam @ d.T_cam_tag @ cab_ids[d.id].T_parent_tag.inv())
                w.append(1.0 / max(d.reproj_px, 0.05))
                ids.append(d.id)
        if not ests:
            return None, []
        return average_transforms(ests, w), ids

    def cabinet_from_tag(self, dets: list[TagDetection], T_base_cam: Transform):
        return self._cabinet_from_tags(dets, T_base_cam)[0]

    def opening_from(self, T_base_front: Transform, T_base_cab: Transform) -> float:
        p_cab = T_base_cab.inv() @ T_base_front.t
        return float((p_cab - self.L.frames.T_cab_front_closed.t) @ self.L.frames.open_axis_cab)

    # ------------------------------------------------------------------ main
    def update(self, dets: list[TagDetection], T_base_cam: Transform, timestamp: float) -> DrawerState:
        s = DrawerState(timestamp)
        T_front, ids = self.front_from_drawer_tags(dets, T_base_cam)
        T_cab_tag, cab_ids = self._cabinet_from_tags(dets, T_base_cam)
        method = self.cfg["opening"]["method"]

        if T_front is not None:
            s.T_base_front, s.tags_used = T_front, list(ids)
            handle = T_front @ self.L.frames.handle_in_front
            # opening + cabinet pose
            T_cab = None
            if T_cab_tag is not None and method in ("auto", "cabinet_tag"):
                T_cab, s.opening_source = T_cab_tag, "cabinet_tag"
                s.tags_used.extend(cab_ids)
            elif self.T_base_cab_ref is not None and method in ("auto", "reference"):
                T_cab, s.opening_source = self.T_base_cab_ref, "reference"
            if T_cab is not None:
                opening = np.clip(self.opening_from(T_front, T_cab), *self.cfg["opening"]["clip"])
                axis = T_cab.apply_dir(self.L.frames.open_axis_cab)
                s.drawer_opening = float(self.f_open.update([opening])[0])
                s.opening_valid = True
                s.T_base_cabinet = T_cab
            else:
                axis = T_front.apply_dir(self.L.frames.open_axis_cab)
                s.opening_source = "none"
                s.messages.append("no cabinet tag and no closed reference: run setup_scene.py")
            s.handle_pos = self.f_handle.update(handle)
            s.drawer_axis = self.f_axis.update(axis)
            s.valid = True
            s.age_s = 0.0
            self._last_good_t = timestamp
        elif self._last is not None:
            # hold the last estimate until it goes stale (e.g. tag briefly occluded by the gripper)
            last = self._last
            s.handle_pos, s.drawer_axis = last.handle_pos, last.drawer_axis
            s.drawer_opening, s.opening_valid, s.opening_source = last.drawer_opening, last.opening_valid, last.opening_source
            s.T_base_front, s.T_base_cabinet = last.T_base_front, last.T_base_cabinet
            s.age_s = timestamp - self._last_good_t
            s.valid = s.age_s <= self.cfg["filter"]["stale_after_s"]
            s.messages.append("drawer tag not visible" + ("" if s.valid else " (stale)"))
        else:
            s.messages.append("drawer tag not visible")
        self._last = s
        return s
