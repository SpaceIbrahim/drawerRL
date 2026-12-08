"""Where every ArUco tag is, and how the drawer frames relate to each other.

Drawer geometry comes from ``configs/drawer.yaml`` (via drawer_rl) so the sim
and the real pipeline always agree about where the handle is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drawer_rl.drawer_builder import drawer_geometry

from ..geometry import Transform, tag_pose_from_cfg


@dataclass
class MarkerSpec:
    name: str
    id: int
    size: float                    # black square side (m)
    frame: str                     # parent frame: drawer_front | cabinet | base | gripper
    T_parent_tag: Transform | None  # None = unknown (e.g. gripper tag before hand-eye)

    def object_points(self) -> np.ndarray:
        """Tag corners in the TAG frame, OpenCV order: TL, TR, BR, BL (x right, y up, z out)."""
        s = self.size / 2
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)


@dataclass
class DrawerFrames:
    """Rigid relations inside the cabinet (all in the cabinet frame of drawer.yaml)."""
    T_cab_front_closed: Transform        # drawer-front frame when the drawer is closed
    handle_in_front: np.ndarray          # handle bar centre in the drawer-front frame
    open_axis_cab: np.ndarray = field(default_factory=lambda: np.array([-1.0, 0.0, 0.0]))

    @staticmethod
    def from_drawer_cfg(dcfg: dict) -> "DrawerFrames":
        geo = drawer_geometry(dcfg)
        ft = dcfg["top_drawer"]["front_thickness"]
        front_origin = np.array([-ft, 0.0, geo["front_center_z"]])
        return DrawerFrames(Transform(np.eye(3), front_origin), geo["handle_center_closed"] - front_origin)

    def T_cab_front(self, opening: float) -> Transform:
        T = self.T_cab_front_closed
        return Transform(T.R, T.t + self.open_axis_cab * opening)


@dataclass
class MarkerLayout:
    drawer_tags: list[MarkerSpec]        # one or more tags on the moving drawer front
    cabinet: MarkerSpec | None           # the first static cabinet tag (v8 code uses this one)
    base: list[MarkerSpec]
    gripper: MarkerSpec | None
    frames: DrawerFrames
    dictionary: str
    cabinet_tags: list[MarkerSpec] = field(default_factory=list)   # v9: every static tag on the cabinet

    @property
    def drawer(self) -> MarkerSpec:
        return self.drawer_tags[0]

    @property
    def by_id(self) -> dict[int, MarkerSpec]:
        out = {d.id: d for d in self.drawer_tags}
        for c in self.cabinet_tags or ([self.cabinet] if self.cabinet else []):
            out[c.id] = c
        for b in self.base:
            out[b.id] = b
        if self.gripper:
            out[self.gripper.id] = self.gripper
        return out

    @staticmethod
    def from_config(vcfg: dict) -> "MarkerLayout":
        m = vcfg["markers"]

        def spec(name, c, frame=None):
            return MarkerSpec(name, int(c["id"]), float(c["size"]), frame or c["frame"], tag_pose_from_cfg(c))

        dcfgs = m["drawer"] if isinstance(m["drawer"], list) else [m["drawer"]]
        drawer_tags = [spec(f"drawer_{c['id']}", c) for c in dcfgs]
        for d in drawer_tags:
            if d.frame != "drawer_front":
                raise ValueError("markers.drawer[*].frame must be 'drawer_front'")
        # cabinet: one tag (v8: a dict with enabled) or a list of tags (v9), all static on the carcass
        cab = m.get("cabinet") or []
        cab_list = cab if isinstance(cab, list) else [cab]
        cabinet_tags = [spec(f"cabinet_{c['id']}", c) for c in cab_list if c and c.get("enabled", isinstance(cab, list))]
        for c in cabinet_tags:
            if c.frame != "cabinet":
                raise ValueError("markers.cabinet[*].frame must be 'cabinet'")
        cabinet = cabinet_tags[0] if cabinet_tags else None
        base = [spec(f"base_{b['id']}", b, "base") for b in (m.get("base_markers") or [])]
        g = m.get("gripper_marker")
        gripper = MarkerSpec("gripper", int(g["id"]), float(g["size"]), "gripper", None) if g else None
        layout = MarkerLayout(drawer_tags, cabinet, base, gripper, DrawerFrames.from_drawer_cfg(vcfg["env"]["drawer"]),
                              m["dictionary"], cabinet_tags)
        ids = [s.id for s in [*drawer_tags, *cabinet_tags, gripper, *base] if s]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate marker ids in markers.yaml: {ids}")
        return layout

    # convenience: tag pose in the cabinet frame for a given opening
    def T_cab_drawer_tag(self, opening: float, spec: MarkerSpec | None = None) -> Transform:
        return self.frames.T_cab_front(opening) @ (spec or self.drawer).T_parent_tag
