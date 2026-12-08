"""Drawer placements anywhere on the table, facing the robot (v9).

A placement is four numbers (robot base frame):

    theta  bearing of the CLOSED handle centre, seen from the robot base axis (deg, counter-clockwise from +x)
    r      horizontal distance from the base axis (joint 1) to the closed handle centre (m)
    delta  drawer yaw relative to "facing the base" (deg, + = counter-clockwise seen from above).  0 = the drawer
           opens straight toward the robot base
    dz     cabinet height relative to standing on the table top (m; > 0 = on a shim, < 0 = handle lower than modelled)

Why this parametrisation: the Gen3 Lite's kinematics and dynamics are symmetric about joint 1 (the base z axis, gravity
is along it too).  Rotating the drawer by any bearing and the arm's joint 1 by the same angle gives exactly the same
problem.  So *whether the arm can open the drawer* depends on (r, delta, dz) only -- an `ArmMap`, a 3-D grid built
once by ``scripts/build_placement_map.py`` with the reachability checker at theta = 0.  The policy works in a frame
rotated to the drawer's bearing (``DeltaController.set_task_frame``), so it learns one 3-parameter family of drawers
and covers every bearing for free.

Which bearings are possible for a given (r, delta, dz) is decided per sample by
  * the table: the cabinet footprint must stand on it (``scene.table.max_cabinet_overhang`` allowed, centre on it);
  * joint 1's limits: the arm's joint-1 path for that drawer, rotated by theta, must stay inside them.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import yaml

from .config import resolve_path
from .drawer_builder import drawer_geometry


# --------------------------------------------------------------------------------------------- geometry
def handle_center_local(dcfg: dict) -> np.ndarray:
    """Closed handle-bar centre in the cabinet frame (+x into the cabinet, origin at the carcass front bottom)."""
    return drawer_geometry(dcfg)["handle_center_closed"]


def cabinet_pose(theta_deg: float, r: float, delta_deg: float, dz: float, dcfg: dict, scfg: dict, hc=None):
    """Cabinet origin (base frame, m) and yaw (deg, base frame) for a placement.

    The handle lands exactly at bearing ``theta`` and distance ``r``; the cabinet's x axis (into the cabinet) points
    along ``theta + delta``, so with delta = 0 the drawer opens straight toward the robot base.  ``hc``: closed handle
    centre in the cabinet frame if the handle geometry differs from drawer.yaml (randomised handles)."""
    hc = handle_center_local(dcfg) if hc is None else np.asarray(hc, float)
    yaw = math.radians(theta_deg + delta_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    th = math.radians(theta_deg)
    h_xy = np.array([r * math.cos(th), r * math.sin(th)])
    off = np.array([c * hc[0] - s * hc[1], s * hc[0] + c * hc[1]])
    mount = float(scfg["table"].get("robot_mount_height", 0.0))
    pos = np.array([h_xy[0] - off[0], h_xy[1] - off[1], -mount + dz])
    return pos, theta_deg + delta_deg


def placement_from_cabinet(cab_pos_b: np.ndarray, cab_yaw_deg: float, dcfg: dict, scfg: dict) -> dict:
    """Inverse of `cabinet_pose`: (theta, r, delta, dz) of a measured cabinet pose (base frame)."""
    hc = handle_center_local(dcfg)
    yaw = math.radians(cab_yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    h = np.asarray(cab_pos_b[:2], float) + np.array([c * hc[0] - s * hc[1], s * hc[0] + c * hc[1]])
    theta = math.degrees(math.atan2(h[1], h[0]))
    delta = (cab_yaw_deg - theta + 180.0) % 360.0 - 180.0
    mount = float(scfg["table"].get("robot_mount_height", 0.0))
    return {"theta_deg": theta, "r": float(np.hypot(*h)), "delta_deg": delta, "dz": float(cab_pos_b[2] + mount)}


def footprint_corners(cab_pos_b, cab_yaw_deg, dcfg: dict) -> np.ndarray:
    """(4, 2) footprint corners of the carcass on the table (base frame x, y)."""
    cab = dcfg["cabinet"]
    yaw = np.radians(cab_yaw_deg)
    loc = np.array([[0.0, -1.0], [0.0, 1.0], [1.0, -1.0], [1.0, 1.0]]) * [cab["depth"], cab["width"] / 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return loc @ np.array([[c, s], [-s, c]]) + np.asarray(cab_pos_b[:2], float)


def table_bounds(scfg: dict):
    """(xmin, xmax, ymin, ymax) of the table top in the base frame."""
    t = scfg["table"]
    ox, oy = t["robot_offset_on_table"]
    sx, sy = t["size"]
    return -ox - sx / 2, -ox + sx / 2, -oy - sy / 2, -oy + sy / 2


def fits_table(corners: np.ndarray, scfg: dict) -> np.ndarray | bool:
    """Cabinet stands on the table: every corner within the table + max_cabinet_overhang, footprint centre on it.
    ``corners``: (4, 2) or (N, 4, 2)."""
    x0, x1, y0, y1 = table_bounds(scfg)
    tol = float(scfg["table"].get("max_cabinet_overhang", 0.0))
    c = np.asarray(corners, float)
    ok = np.all((c[..., 0] >= x0 - tol) & (c[..., 0] <= x1 + tol) & (c[..., 1] >= y0 - tol) & (c[..., 1] <= y1 + tol),
                axis=-1)
    ctr = c.mean(axis=-2)
    ok &= (ctr[..., 0] >= x0) & (ctr[..., 0] <= x1) & (ctr[..., 1] >= y0) & (ctr[..., 1] <= y1)
    return ok


def table_fit_mask(thetas_deg: np.ndarray, r: float, delta_deg: float, dcfg: dict, scfg: dict) -> np.ndarray:
    """Vectorised table check over many bearings for one (r, delta)."""
    hc = handle_center_local(dcfg)
    th = np.radians(thetas_deg)
    yaw = np.radians(thetas_deg + delta_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    pos = np.stack([r * np.cos(th) - (c * hc[0] - s * hc[1]), r * np.sin(th) - (s * hc[0] + c * hc[1])], axis=-1)
    cab = dcfg["cabinet"]
    loc = np.array([[0.0, -1.0], [0.0, 1.0], [1.0, -1.0], [1.0, 1.0]]) * [cab["depth"], cab["width"] / 2]
    # corners[n, k] = R(yaw_n) @ loc[k] + pos[n]
    cx = c[:, None] * loc[None, :, 0] - s[:, None] * loc[None, :, 1] + pos[:, None, 0]
    cy = s[:, None] * loc[None, :, 0] + c[:, None] * loc[None, :, 1] + pos[:, None, 1]
    return fits_table(np.stack([cx, cy], axis=-1), scfg)


# ------------------------------------------------------------------------------------------ the arm map
def arm_map_fingerprint(cfg: dict) -> dict:
    """Settings the arm map depends on: if any changes, rebuild it (scripts/build_placement_map.py)."""
    tc, rc, dc = cfg["task"], cfg["robot"], cfg["drawer"]
    keys = ("ee_max_step", "joint_max_speed", "actuation", "joint_max_accel", "velocity_kp", "gripper_max_speed",
            "servo_lead_margin", "cap_tcp_speed", "grasp_compliance", "torque_reflex", "ee_max_yaw_deg", "workspace")
    return {
        "start_tcp_pos": rc.get("start_tcp_pos"),
        "start_qpos": rc.get("start_qpos"),
        **({"start_turn_to_drawer": False} if rc.get("start_turn_to_drawer", True) is False else {}),
        "tcp_offset": list(rc["tcp"]["offset"]),
        "mount": cfg["scene"]["table"].get("robot_mount_height", 0.0),
        "cabinet": dc["cabinet"],
        "top_drawer": {k: v for k, v in dc["top_drawer"].items() if k != "slide"},
        "handle": {k: dc["handle"][k] for k in ("length", "standoff", "clearance", "post_diameter", "offset_y", "offset_z")},
        "success_opening": tc["episode"]["success_opening"],
        "max_steps": tc["episode"]["max_steps"],
        "control": {k: tc["control"][k] for k in keys if k in tc["control"]},
    }


class ArmMap:
    """Where the arm can open the drawer, as a function of (r, delta, dz), at bearing 0 (see module docstring).

    ``feasible[i, j, k]`` for rs[i], deltas[j], dzs[k]; ``q1_min/q1_max`` the joint-1 range (rad) along the arm's path
    (approach from the start pose + the pull), needed to decide which bearings joint 1 allows.  ``safe`` is the
    feasible set eroded by ``erode`` cells in every direction (a safety margin of one grid step).

    ``min_margin_deg`` (v9b) also drops cells whose IK path comes closer than this to a joint limit.  The map is built
    with the 5 deg the deploy abort uses, so a policy that strays a little from the ideal path in such a cell hits the
    abort (runs/sac_v9 collapsed into joint-limit aborts at r 0.46-0.56, delta +16..+30 deg)."""

    def __init__(self, rs, deltas, dzs, feasible, q1_min, q1_max, margin_deg=None, erode: int = 1, meta=None,
                 min_margin_deg: float | None = None):
        self.rs = np.asarray(rs, float)
        self.deltas = np.asarray(deltas, float)
        self.dzs = np.asarray(dzs, float)
        self.feasible = np.asarray(feasible, bool)
        self.built_feasible = self.feasible.copy()       # as built (before min_margin_deg)
        self.q1_min = np.asarray(q1_min, float)
        self.q1_max = np.asarray(q1_max, float)
        self.margin_deg = None if margin_deg is None else np.asarray(margin_deg, float)
        self.erode = int(erode)
        self.meta = meta or {}
        self.min_margin_deg = None if min_margin_deg is None else float(min_margin_deg)
        if self.min_margin_deg is not None:
            if self.margin_deg is None:
                raise ValueError("min_margin_deg needs a map with per-cell joint margins (rebuild it)")
            self.feasible = self.feasible & (np.nan_to_num(self.margin_deg, nan=-1.0) >= self.min_margin_deg)
        self.safe = self.eroded(self.feasible, self.erode)

    @staticmethod
    def eroded(f: np.ndarray, n: int) -> np.ndarray:
        s = f.copy()
        for _ in range(n):
            p = np.pad(s, 1, constant_values=False)
            s = (s & p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 2:, 1:-1]
                 & p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:])
        return s

    @property
    def steps(self):
        st = lambda a: float(a[1] - a[0]) if len(a) > 1 else 0.0   # noqa: E731
        return st(self.rs), st(self.deltas), st(self.dzs)

    def index(self, r, delta, dz):
        return (int(np.abs(self.rs - r).argmin()), int(np.abs(self.deltas - delta).argmin()),
                int(np.abs(self.dzs - dz).argmin()))

    def inside(self, r, delta, dz) -> bool:
        hr, hd, hz = (s / 2 for s in self.steps)
        return (self.rs[0] - hr <= r <= self.rs[-1] + hr and self.deltas[0] - hd <= delta <= self.deltas[-1] + hd
                and self.dzs[0] - hz <= dz <= self.dzs[-1] + hz)

    def is_safe(self, r, delta, dz) -> bool:
        return self.inside(r, delta, dz) and bool(self.safe[self.index(r, delta, dz)])

    def is_feasible(self, r, delta, dz) -> bool:
        return self.inside(r, delta, dz) and bool(self.feasible[self.index(r, delta, dz)])

    def q1_range(self, r, delta, dz):
        i = self.index(r, delta, dz)
        return float(self.q1_min[i]), float(self.q1_max[i])

    def check_matches(self, cfg) -> list[str]:
        fp = arm_map_fingerprint(cfg)
        old = self.meta.get("fingerprint", {})
        norm = lambda v: yaml.safe_load(yaml.safe_dump(v))      # noqa: E731
        stale = [k for k in fp if norm(fp[k]) != old.get(k)]
        if "start_turn_to_drawer" in old and "start_turn_to_drawer" not in fp:    # v10 map, turning config
            stale.append("start_turn_to_drawer")
        # a map built with SHORTER attempts is a conservative subset (more time can only open more cells): still valid
        if "max_steps" in stale and old.get("max_steps") is not None and fp["max_steps"] >= old["max_steps"]:
            stale.remove("max_steps")
        return stale

    # ------------------------------------------------------------------------------------- I/O
    def save(self, path, cfg, extra: dict | None = None):
        d = {"created": dt.datetime.now().isoformat(timespec="seconds"),
             "note": "Where the arm can open the drawer at bearing 0, by (r, delta, dz); feasible[i][j][k] for "
                     "rs[i], deltas_deg[j], dzs[k].  Rebuild with scripts/build_placement_map.py",
             "fingerprint": arm_map_fingerprint(cfg), "erode": self.erode,
             "rs": self.rs.round(4).tolist(), "deltas_deg": self.deltas.round(3).tolist(), "dzs": self.dzs.round(4).tolist(),
             "feasible": self.built_feasible.astype(int).tolist(),
             "q1_min_deg": np.degrees(self.q1_min).round(1).tolist(),
             "q1_max_deg": np.degrees(self.q1_max).round(1).tolist(),
             "min_joint_margin_deg": None if self.margin_deg is None else np.round(self.margin_deg, 1).tolist()}
        d.update(extra or {})
        p = resolve_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            yaml.safe_dump(d, f, sort_keys=False, width=400)

    @staticmethod
    def load(path, erode: int | None = None, min_margin_deg: float | None = None) -> "ArmMap":
        with open(resolve_path(path)) as f:
            d = yaml.safe_load(f)
        nan = lambda a: np.where(np.isnan(np.asarray(a, float)), 0.0, np.asarray(a, float))   # noqa: E731
        return ArmMap(d["rs"], d["deltas_deg"], d["dzs"], d["feasible"], np.radians(nan(d["q1_min_deg"])),
                      np.radians(nan(d["q1_max_deg"])), d.get("min_joint_margin_deg"),
                      d.get("erode", 1) if erode is None else erode, d, min_margin_deg)


# ---------------------------------------------------------------------------------------------- sampler
class PlacementSampler:
    """Draws drawer placements: (r, delta, dz) uniformly over the safe arm-map cells inside the configured ranges,
    then a bearing where the cabinet stands on the table and joint 1 stays inside its limits.

    Config (``task.randomization.placement``): r, delta_deg, dz ranges; theta_deg (bearing range searched);
    joint1_margin_deg; require_table_fit; theta_noise_deg (task-frame error, see the env).
    ``breadth`` (0..1, a training curriculum) shrinks the (r, delta, dz) ranges around their centre."""

    def __init__(self, arm_map: ArmMap, pcfg: dict, dcfg: dict, scfg: dict, q1_limits, theta_step_deg: float = 1.0):
        self.map, self.pcfg, self.dcfg, self.scfg = arm_map, pcfg, dcfg, scfg
        self.r_range = tuple(pcfg.get("r", [arm_map.rs[0], arm_map.rs[-1]]))
        self.delta_range = tuple(pcfg.get("delta_deg", [arm_map.deltas[0], arm_map.deltas[-1]]))
        self.dz_range = tuple(pcfg.get("dz", [arm_map.dzs[0], arm_map.dzs[-1]]))
        th = pcfg.get("theta_deg", [-180.0, 180.0])
        self.thetas = np.arange(th[0], th[1] + 1e-9, theta_step_deg)
        self.q1_lo = float(q1_limits[0]) + math.radians(pcfg.get("joint1_margin_deg", 10.0))
        self.q1_hi = float(q1_limits[1]) - math.radians(pcfg.get("joint1_margin_deg", 10.0))
        self.require_table = bool(pcfg.get("require_table_fit", True))
        # v10: the closed handle at most this far to either side of the robot's front axis (|r sin theta|, m)
        lat = pcfg.get("lateral_m")
        self.lateral = None if lat is None else float(lat)
        self.breadth = 1.0
        self._cells_cache = {}
        # v9c: balanced sampling over (r, delta) bins, re-weighted toward the bins the policy fails in
        # (scripts/train.py PlacementBalanceCallback; Prioritized Level Replay, Jiang et al. 2021).  sac_v9b drew 49 %
        # of its drawers at r >= 0.60 and 44 % at delta +20..+30 deg, because those regions have more arm-map cells.
        bal = pcfg.get("balance") or None
        self.r_edges = np.asarray(bal["r_edges"], float) if bal else None
        self.delta_edges = np.asarray(bal["delta_edges"], float) if bal else None
        self.bin_weights = np.ones(self.n_bins) if bal else None
        self._bins_cache = {}

    def _ranges(self):
        b = float(np.clip(self.breadth, 0.0, 1.0))
        shrink = lambda lo, hi: ((lo + hi) / 2 - b * (hi - lo) / 2, (lo + hi) / 2 + b * (hi - lo) / 2)  # noqa: E731
        return shrink(*self.r_range), shrink(*self.delta_range), shrink(*self.dz_range)

    def bearings(self, r, delta, dz) -> np.ndarray:
        """Bearings (deg) allowed by the table and joint 1 for this (r, delta, dz)."""
        q1a, q1b = self.map.q1_range(r, delta, dz)
        th = np.radians(self.thetas)
        ok = (q1a + th >= self.q1_lo) & (q1b + th <= self.q1_hi)
        if self.lateral is not None:
            ok &= np.abs(r * np.sin(th)) <= self.lateral + 1e-9
        if self.require_table:
            ok &= table_fit_mask(self.thetas, r, delta, self.dcfg, self.scfg)
        return self.thetas[ok]

    def cells(self):
        """Safe cells inside the current ranges that have at least one allowed bearing: list of (i, j, k)."""
        key = round(self.breadth, 3)
        if key not in self._cells_cache:
            (r0, r1), (d0, d1), (z0, z1) = self._ranges()
            m = self.map
            out = []
            for i, j, k in zip(*np.nonzero(m.safe)):
                r, d, z = m.rs[i], m.deltas[j], m.dzs[k]
                if r0 - 1e-9 <= r <= r1 + 1e-9 and d0 - 1e-9 <= d <= d1 + 1e-9 and z0 - 1e-9 <= z <= z1 + 1e-9 \
                        and len(self.bearings(r, d, z)):
                    out.append((i, j, k))
            if not out:          # breadth so small that no node is inside: take the usable node nearest the centre
                cand = [(i, j, k) for i, j, k in zip(*np.nonzero(m.safe))
                        if len(self.bearings(m.rs[i], m.deltas[j], m.dzs[k]))]
                if not cand:
                    raise RuntimeError("no safe drawer placement fits on the table -- check the arm map / table")
                scale = np.array([max(r1 - r0, 1e-3), max(d1 - d0, 1e-3), max(z1 - z0, 1e-3)])
                ctr = np.array([(r0 + r1) / 2, (d0 + d1) / 2, (z0 + z1) / 2])
                dist = [np.linalg.norm((np.array([m.rs[i], m.deltas[j], m.dzs[k]]) - ctr) / scale) for i, j, k in cand]
                out = [cand[int(np.argmin(dist))]]
            self._cells_cache[key] = out
        return self._cells_cache[key]

    # ------------------------------------------------------------------------------------- v9c bins
    @property
    def n_bins(self) -> int:
        return 0 if self.r_edges is None else (len(self.r_edges) - 1) * (len(self.delta_edges) - 1)

    def bin_index(self, r: float, delta: float) -> int:
        """(r, delta) bin of a placement, -1 without balancing."""
        if self.r_edges is None:
            return -1
        i = int(np.clip(np.searchsorted(self.r_edges, r, side="right") - 1, 0, len(self.r_edges) - 2))
        j = int(np.clip(np.searchsorted(self.delta_edges, delta, side="right") - 1, 0, len(self.delta_edges) - 2))
        return i * (len(self.delta_edges) - 1) + j

    def bin_label(self, b: int) -> str:
        nd = len(self.delta_edges) - 1
        i, j = divmod(int(b), nd)
        return (f"r {self.r_edges[i]:.2f}-{self.r_edges[i + 1]:.2f} "
                f"yaw {self.delta_edges[j]:+.0f}..{self.delta_edges[j + 1]:+.0f}")

    def bins(self) -> dict:
        """Usable cells grouped by bin, for the current breadth: {bin: [(i, j, k), ...]}."""
        key = round(self.breadth, 3)
        if key not in self._bins_cache:
            out = {}
            for c in self.cells():
                out.setdefault(self.bin_index(self.map.rs[c[0]], self.map.deltas[c[1]]), []).append(c)
            self._bins_cache[key] = out
        return self._bins_cache[key]

    def set_bin_weights(self, w) -> None:
        if self.r_edges is not None:
            w = np.clip(np.asarray(w, float), 0.0, None)
            if w.shape != (self.n_bins,):
                raise ValueError(f"expected {self.n_bins} bin weights, got {w.shape}")
            self.bin_weights = w

    def _pick_cell(self, rng):
        if self.r_edges is None:
            cells = self.cells()
            return cells[int(rng.integers(len(cells)))]
        groups = self.bins()
        keys = sorted(groups)
        w = np.array([self.bin_weights[b] for b in keys], float)
        w = np.ones(len(keys)) if w.sum() <= 0 else w
        b = keys[int(rng.choice(len(keys), p=w / w.sum()))]
        return groups[b][int(rng.integers(len(groups[b])))]

    def sample(self, rng, max_tries: int = 200) -> dict:
        """One placement {theta_deg, r, delta_deg, dz}."""
        m = self.map
        hr, hd, hz = (s / 2 for s in m.steps)
        (r0, r1), (d0, d1), (z0, z1) = self._ranges()
        for _ in range(max_tries):
            i, j, k = self._pick_cell(rng)
            r = float(np.clip(m.rs[i] + rng.uniform(-hr, hr), r0, r1))
            d = float(np.clip(m.deltas[j] + rng.uniform(-hd, hd), d0, d1))
            z = float(np.clip(m.dzs[k] + rng.uniform(-hz, hz), z0, z1))
            if not m.is_feasible(r, d, z):
                continue
            ths = self.bearings(r, d, z)
            if len(ths) == 0:
                continue
            step = float(self.thetas[1] - self.thetas[0]) if len(self.thetas) > 1 else 0.0
            th = float(ths[int(rng.integers(len(ths)))] + rng.uniform(-step / 2, step / 2))
            if self.lateral is not None and abs(r * math.sin(math.radians(th))) > self.lateral:
                continue
            if self.require_table:
                pos, yaw = cabinet_pose(th, r, d, z, self.dcfg, self.scfg)
                if not fits_table(footprint_corners(pos, yaw, self.dcfg), self.scfg):
                    continue
            return {"theta_deg": th, "r": r, "delta_deg": d, "dz": z}
        raise RuntimeError("could not sample a drawer placement -- check the arm map and the placement ranges")

    def coverage(self) -> dict:
        """How much of the configured (r, delta, dz) box is safe and fits on the table (for reports)."""
        m = self.map
        (r0, r1), (d0, d1), (z0, z1) = (self.r_range, self.delta_range, self.dz_range)
        box = [(i, j, k) for i in range(len(m.rs)) for j in range(len(m.deltas)) for k in range(len(m.dzs))
               if r0 - 1e-9 <= m.rs[i] <= r1 + 1e-9 and d0 - 1e-9 <= m.deltas[j] <= d1 + 1e-9 and z0 - 1e-9 <= m.dzs[k] <= z1 + 1e-9]
        safe = [c for c in box if m.safe[c]]
        b = self.breadth
        self.breadth = 1.0
        usable = self.cells()
        self.breadth = b
        return {"box_cells": len(box), "safe_cells": len(safe), "usable_cells": len(usable)}
