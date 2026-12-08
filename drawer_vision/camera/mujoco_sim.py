"""Virtual ZED inside the MuJoCo scene, with ArUco tags modelled as real geometry.

This lets the whole real-world pipeline (detection -> calibration -> drawer
state) be tested end-to-end with exact ground truth before touching hardware,
and lets you try camera placements: just change ``camera.yaml -> mujoco.pos/lookat``.
Tags are built from small black boxes (one per ArUco cell) on a white plate,
so their geometry is exact (no texture mapping ambiguity).
"""
from __future__ import annotations

import time

import cv2
import mujoco
import numpy as np

from drawer_rl.drawer_builder import CABINET_BODY, DRAWER_BODY, DRAWER_JOINT
from drawer_rl.scene_builder import build_spec

from ..geometry import Transform, look_at
from ..markers.dictionary import get_dictionary
from ..markers.layout import MarkerLayout, MarkerSpec
from .base import CameraSource, Frame
from .intrinsics import CameraIntrinsics

_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])   # OpenCV cam (z fwd, y down) -> MuJoCo cam (-z fwd, y up)


def _add_tag(body, spec: MarkerSpec, T_body_tag: Transform, dictionary, prefix: str, massless: bool = False):
    """Add a planar ArUco tag (white plate + black cells) to a MuJoCo body (``massless``: no mass, for a tag on the
    moving arm, so the arm's dynamics are unchanged)."""
    extra = {"density": 0.0} if massless else {}
    n_bits = dictionary.markerSize
    cells = n_bits + 2                                     # including the black border
    img = cv2.aruco.generateImageMarker(dictionary, spec.id, cells, borderBits=1)
    cell = spec.size / cells
    quiet = cell * 1.5                                      # white margin around the tag
    R, t = T_body_tag.R, T_body_tag.t
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.reshape(-1))
    thick = 0.0008
    # white plate on top of the surface (tag plane = surface the sticker is on)
    body.add_geom(name=f"{prefix}_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=(t + R @ [0, 0, thick / 2]).tolist(), quat=quat.tolist(),
                  size=[spec.size / 2 + quiet, spec.size / 2 + quiet, thick / 2],
                  rgba=[1, 1, 1, 1], contype=0, conaffinity=0, group=1, **extra)
    for r in range(cells):
        for c in range(cells):
            if img[r, c] > 127:
                continue
            p_tag = np.array([(c + 0.5) * cell - spec.size / 2, spec.size / 2 - (r + 0.5) * cell, thick + 0.0002])
            body.add_geom(name=f"{prefix}_c{r}_{c}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=(t + R @ p_tag).tolist(), quat=quat.tolist(),
                          size=[cell / 2, cell / 2, 0.0002], rgba=[0, 0, 0, 1],
                          contype=0, conaffinity=0, group=1, **extra)


def sim_gripper_tag_offset(vcfg: dict) -> Transform | None:
    """Where tag 20 sits on the SIMULATED hand, in the twin's TCP frame (camera.yaml ``mujoco.gripper_tag``: the
    offset fitted on the real arm, calibration/gripper_tag.yaml, so the simulated camera sees it as the real one does;
    a pose dict; or null = no tag on the simulated gripper)."""
    g = vcfg["camera"]["mujoco"].get("gripper_tag")
    if not g:
        return None
    if isinstance(g, dict):
        return Transform.from_dict(g.get("T_tcp_tag", g))
    from drawer_rl.config import load_yaml, resolve_path
    try:
        return Transform.from_dict(load_yaml(resolve_path(g))["T_tcp_tag"])
    except FileNotFoundError:
        return None


def add_vision_assets(spec, vcfg: dict) -> None:
    """Add the ArUco tags (drawer, cabinet, table) and the simulated ZED to a scene spec.
    Use as ``DrawerEnv(cfg, spec_hook=lambda s: add_vision_assets(s, vcfg))`` to get a physics
    simulation the vision pipeline can look at (vision-in-the-loop tests)."""
    cfg = vcfg["camera"]["mujoco"]
    L = MarkerLayout.from_config(vcfg)
    spec.visual.global_.offwidth = max(1920, cfg["width"])
    spec.visual.global_.offheight = max(1080, cfg["height"])
    spec.visual.quality.shadowsize = 0
    dictionary = get_dictionary(L.dictionary)
    for d in L.drawer_tags:
        _add_tag(spec.body(DRAWER_BODY), d, L.T_cab_drawer_tag(0.0, d), dictionary, f"tag_{d.name}")
    for c in L.cabinet_tags or ([L.cabinet] if L.cabinet else []):
        _add_tag(spec.body(CABINET_BODY), c, c.T_parent_tag, dictionary, f"tag_{c.name}")
    tbl = vcfg["env"]["scene"]["table"]       # the robot base sits robot_mount_height above the table top
    T_world_base = Transform(np.eye(3), np.array([0.0, 0.0, tbl["height"] + tbl.get("robot_mount_height", 0.0)]))
    for b in L.base:
        _add_tag(spec.worldbody, b, T_world_base @ b.T_parent_tag, dictionary, f"tag_{b.name}")
    T_tcp_tag = sim_gripper_tag_offset(vcfg) if L.gripper is not None else None
    if T_tcp_tag is not None:                  # tag 20 on the hand (TCP = the site + robot.yaml tcp.offset)
        rc = vcfg["env"]["robot"]["tcp"]
        site = spec.site(rc["site"])
        q = np.asarray(site.quat, float)
        R_site = np.zeros(9)
        mujoco.mju_quat2Mat(R_site, q / np.linalg.norm(q))
        T_body_tcp = Transform(R_site.reshape(3, 3), np.asarray(site.pos, float)) @ \
            Transform(np.eye(3), np.asarray(rc.get("offset", [0, 0, 0]), float))
        _add_tag(site.parent, L.gripper, T_body_tcp @ T_tcp_tag, dictionary, "tag_gripper", massless=True)
    spec.worldbody.add_camera(name="zed_sim", pos=[0, 0, 1], fovy=cfg["fovy_deg"])


class MujocoCamera(CameraSource):
    """Simulated ZED.  Stand-alone (builds its own static scene) or, with ``env=``, attached to
    a running DrawerEnv that was built with ``add_vision_assets`` (it then films the live physics)."""
    name = "mujoco"

    def __init__(self, vcfg: dict, depth: bool = True, seed: int = 0, env=None):
        self.vcfg = vcfg
        self.cfg = vcfg["camera"]["mujoco"]
        self.layout = MarkerLayout.from_config(vcfg)
        self._want_depth = depth
        self._rng = np.random.default_rng(seed)
        self._idx = 0
        self.attached = env is not None
        env_cfg = vcfg["env"] if env is None else env.cfg
        tbl = env_cfg["scene"]["table"]
        self.T_world_base = Transform(np.eye(3), np.array([0.0, 0.0, tbl["height"] + tbl.get("robot_mount_height", 0.0)]))
        if env is None:
            spec = build_spec(env_cfg)
            add_vision_assets(spec, vcfg)
            self.model = spec.compile()
            self.data = mujoco.MjData(self.model)
        else:
            self.model, self.data = env.model, env.data
        self._cam_id = self.model.camera("zed_sim").id
        self._drawer_q = self.model.jnt_qposadr[self.model.joint(DRAWER_JOINT).id]
        self.robot_joints = [self.model.joint(j).id for j in env_cfg["robot"]["arm_joints"]]
        self._intr = CameraIntrinsics.from_fov(self.cfg["width"], self.cfg["height"], self.cfg["fovy_deg"],
                                               "mujoco_fov")
        self.set_camera_pose(self.cfg["pos"], self.cfg["lookat"])
        if not self.attached:
            self.set_arm_qpos(np.array([0.0, -0.9, 2.3, 0.0, -0.6, 0.0]))   # tucked out of the way
        self._renderer = None
        # v9: ZED-like depth errors (camera.yaml mujoco.depth_noise; absent/null = perfect depth as before)
        self.depth_noise = dict(self.cfg.get("depth_noise") or {})
        b, s = float(self.depth_noise.get("bias_m", 0.0)), float(self.depth_noise.get("scale", 0.0))
        self._depth_bias = float(self._rng.uniform(-b, b)) if b else 0.0
        self._depth_scale = float(self._rng.uniform(-s, s)) if s else 0.0
        if self.depth_noise.get("scale_fixed") is not None:     # a fixed scale error (eval: real ZED reads 2-3 % short)
            self._depth_scale = float(self.depth_noise["scale_fixed"])

    def _noisy_depth(self, d: np.ndarray) -> np.ndarray:
        """Perfect rendered depth -> what a stereo camera returns: an error growing with distance^2 that is mostly
        SMOOTH (low-frequency, so averaging pixels does not remove it), a per-session offset and scale error, no depth
        at depth discontinuities and in random holes, nothing beyond the range."""
        dn = self.depth_noise
        if not dn:
            return d
        z = d.astype(np.float32).copy()
        H, W = z.shape
        z[(z <= 0) | (z > float(dn.get("max_range_m", 3.0)))] = np.nan
        s1 = float(dn.get("sigma_at_1m", 0.003))
        lf_share = float(dn.get("lowfreq_share", 0.7))
        coarse = self._rng.normal(0.0, 1.0, (max(2, H // 60), max(2, W // 60))).astype(np.float32)
        lf = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_CUBIC)
        hf = self._rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
        noise = (lf_share * lf + (1.0 - lf_share) * hf) * s1 * z * z
        z = z * (1.0 + self._depth_scale) + self._depth_bias + noise
        if dn.get("edge_invalid", True):
            g = np.abs(cv2.Sobel(d.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)) + \
                np.abs(cv2.Sobel(d.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
            z[g > float(dn.get("edge_jump_m", 0.08))] = np.nan
        holes = float(dn.get("hole_fraction", 0.0))
        if holes:
            z[self._rng.random((H, W)) < holes] = np.nan
        return z

    # ----------------------------------------------------------- scene control
    def set_camera_pose(self, pos_base, lookat_base):
        T_base_cam = look_at(pos_base, lookat_base)              # OpenCV camera pose in base frame
        self.T_base_cam_true = T_base_cam
        T_world_cam = self.T_world_base @ T_base_cam
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (T_world_cam.R @ _CV_TO_MJ).reshape(-1))
        self.model.cam_pos[self._cam_id] = T_world_cam.t
        self.model.cam_quat[self._cam_id] = q

    def set_drawer_opening(self, opening: float):
        self.data.qpos[self._drawer_q] = opening

    def set_arm_qpos(self, q):
        for jid, v in zip(self.robot_joints, q):
            self.data.qpos[self.model.jnt_qposadr[jid]] = v

    def ground_truth(self) -> dict:
        if not self.attached:            # never disturb a live physics simulation
            mujoco.mj_forward(self.model, self.data)
        opening = float(self.data.qpos[self._drawer_q])
        L = self.layout
        cab = self.data.body(CABINET_BODY)
        T_world_cab = Transform(cab.xmat.reshape(3, 3).copy(), cab.xpos.copy())
        T_base_cab = self.T_world_base.inv() @ T_world_cab
        T_base_front = T_base_cab @ L.frames.T_cab_front(opening)
        return {
            "T_base_cam": self.T_base_cam_true,
            "T_base_cabinet": T_base_cab,
            "handle_pos": T_base_front @ L.frames.handle_in_front,
            "drawer_axis": T_base_cab.apply_dir(L.frames.open_axis_cab),
            "opening": opening,
        }

    # ---------------------------------------------------------- CameraSource
    def open(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.cfg["height"], self.cfg["width"])

    def read(self) -> Frame:
        if not self.attached:
            mujoco.mj_forward(self.model, self.data)
        r = self._renderer
        r.update_scene(self.data, self._cam_id)
        rgb = r.render()
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.cfg.get("noise_std", 0) > 0:
            img = np.clip(img + self._rng.normal(0, self.cfg["noise_std"], img.shape), 0, 255).astype(np.uint8)
        depth = None
        if self._want_depth:
            r.enable_depth_rendering()
            r.update_scene(self.data, self._cam_id)
            depth = self._noisy_depth(r.render().astype(np.float32))
            r.disable_depth_rendering()
        self._idx += 1
        stamp = float(self.data.time) if self.attached else time.time()      # sim clock when filming physics
        return Frame(img, stamp, self._intr, depth, self._idx)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @property
    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    @property
    def has_depth(self) -> bool:
        return self._want_depth
