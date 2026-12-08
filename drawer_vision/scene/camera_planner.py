"""Evaluate candidate camera placements in simulation before mounting the stand.

For each candidate pose the planner renders the scene with the arm actually
reaching / grasping / pulling the handle at several drawer openings, runs the
real detection + estimation code, and scores visibility and accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from drawer_rl.kinematics import TCP, orientation_from_axes, solve_ik

from ..calibration.storage import SceneState
from ..camera.mujoco_sim import MujocoCamera
from ..pipeline import VisionPipeline


@dataclass
class PlacementScore:
    pos: list
    lookat: list
    visible_frac: float          # fraction of test situations with a valid drawer state
    handle_err_mm: float         # mean handle position error when visible
    opening_err_mm: float
    min_tag_px: float
    max_view_angle: float
    details: list

    @property
    def score(self) -> float:
        acc = 1.0 / (1.0 + self.handle_err_mm / 5.0)
        return self.visible_frac * 0.7 + acc * 0.3

    def summary(self) -> str:
        return (f"pos={np.round(self.pos, 2).tolist()} lookat={np.round(self.lookat, 2).tolist()}  "
                f"visible {self.visible_frac:4.0%}  handle err {self.handle_err_mm:5.1f} mm  "
                f"opening err {self.opening_err_mm:5.1f} mm  min tag {self.min_tag_px:4.0f}px  "
                f"max angle {self.max_view_angle:3.0f}deg  score {self.score:.2f}")


class CameraPlanner:
    def __init__(self, vcfg: dict, openings=(0.0, 0.05, 0.10, 0.15), arm_phases=("away", "grasp")):
        self.vcfg = vcfg
        self.cam = MujocoCamera(vcfg)
        self.openings, self.arm_phases = openings, arm_phases
        env = vcfg["env"]
        m = self.cam.model
        self.tcp = TCP(m, env["robot"]["tcp"]["site"], env["robot"]["tcp"]["offset"])
        jids = [m.joint(j).id for j in env["robot"]["arm_joints"]]
        self.qadr, self.dadr = m.jnt_qposadr[jids], m.jnt_dofadr[jids]
        self.qlim = m.jnt_range[jids].copy()
        to = env["task"]["control"]["target_orientation"]
        self.R_target = orientation_from_axes(to["approach"], to["finger"], env["robot"]["tcp"]["approach_axis"],
                                              env["robot"]["tcp"]["finger_axis"])
        self.q_pref = np.asarray(env["robot"].get("ik_preferred_qpos") or np.zeros(6), float)
        self._scratch = mujoco.MjData(m)
        self.facing = 180.0                  # direction (deg, base frame) the drawer opens toward; v8: -x
        self.placement = None

    def set_placement(self, p: dict) -> None:
        """v9: put the cabinet at placement {theta_deg, r, delta_deg, dz} (drawer_rl/placement.py) in the planner's
        scene; the grasp poses turn the gripper along that drawer."""
        import math

        from drawer_rl.placement import cabinet_pose
        from drawer_rl.drawer_builder import CABINET_BODY
        env = self.vcfg["env"]
        pos_b, yaw = cabinet_pose(p["theta_deg"], p["r"], p["delta_deg"], p["dz"], env["drawer"], env["scene"])
        m = self.cam.model
        b = m.body(CABINET_BODY).id
        m.body_pos[b] = self.cam.T_world_base @ pos_b
        m.body_quat[b] = [math.cos(math.radians(yaw) / 2), 0.0, 0.0, math.sin(math.radians(yaw) / 2)]
        self.facing = yaw + 180.0
        self.placement = dict(p)
        mujoco.mj_forward(m, self.cam.data)

    def _grasp_q(self, handle_base: np.ndarray, q_seed):
        target_w = self.cam.T_world_base @ handle_base
        self._scratch.qpos[:] = self.cam.data.qpos
        a = np.radians(self.facing - 180.0)                 # gripper points INTO the drawer
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
        q, err = solve_ik(self.cam.model, self._scratch, self.tcp, self.qadr, self.dadr, target_w,
                          Rz @ self.R_target, self.qlim, q_seed=q_seed, iters=400)
        return q if err < 0.01 else None

    def evaluate(self, pos, lookat) -> PlacementScore:
        cam = self.cam
        cam.set_camera_pose(pos, lookat)
        gt0 = cam.ground_truth()
        pipe = VisionPipeline(self.vcfg, camera=cam, extrinsics=gt0["T_base_cam"],
                              scene_state=SceneState(gt0["T_base_cabinet"]), load_files=False)
        details, herr, oerr, pxs, angs = [], [], [], [], []
        q_away = np.array([0.0, -0.9, 2.3, 0.0, -0.6, 0.0])
        q_seed = self.q_pref.copy()
        h0 = gt0["handle_pos"]
        q_seed[0] += np.arctan2(h0[1], h0[0])               # start the IK facing the drawer
        cam.open()
        try:
            for op in self.openings:
                cam.set_drawer_opening(op)
                for phase in self.arm_phases:
                    q = q_away
                    if phase == "grasp":
                        g = self._grasp_q(cam.ground_truth()["handle_pos"], q_seed)
                        if g is None:
                            continue
                        q, q_seed = g, g
                    cam.set_arm_qpos(q)
                    pipe.estimator.reset()
                    pipe.estimator._last = None
                    out = None
                    for _ in range(3):
                        out = pipe.step()
                    gt = cam.ground_truth()
                    ok = out.state.valid and out.state.age_s == 0.0
                    rec = {"opening": op, "arm": phase, "visible": bool(ok), "tags": out.state.tags_used}
                    for d in out.detections:
                        if d.valid:
                            pxs.append(d.side_px)
                            angs.append(d.view_angle_deg)
                    if ok:
                        e = np.linalg.norm(out.state.handle_pos - gt["handle_pos"]) * 1000
                        herr.append(e)
                        oerr.append(abs(out.state.drawer_opening - op) * 1000)
                        rec["handle_err_mm"] = round(float(e), 2)
                    details.append(rec)
        finally:
            cam.close()
        vis = np.mean([d["visible"] for d in details]) if details else 0.0
        return PlacementScore(list(pos), list(lookat), float(vis), float(np.mean(herr)) if herr else np.inf,
                              float(np.mean(oerr)) if oerr else np.inf, float(min(pxs)) if pxs else 0.0,
                              float(max(angs)) if angs else 90.0, details)

    @staticmethod
    def candidate_ring(center, radii=(0.8, 1.1), heights=(0.55, 0.85), azimuths_deg=(-110, -80, -60, -40, -20, 20, 40, 60, 80, 110),
                       facing_deg: float = 180.0):
        """Camera positions around the drawer handle (robot base frame), all looking at the handle.

        azimuth 0 = straight out from the drawer front (``facing_deg``: the direction the drawer opens toward; v8:
        180 = toward the robot at -x), negative = to the right of the drawer seen from the robot, positive = to its
        left.  Heights are above the table.
        """
        c = np.asarray(center, float)
        out = []
        for r in radii:
            for h in heights:
                for az in azimuths_deg:
                    a = np.radians(facing_deg - az)        # (v8 convention: -90 = the robot's right side)
                    p = [c[0] + r * np.cos(a), c[1] + r * np.sin(a), h]
                    out.append((p, c.tolist()))
        return out
