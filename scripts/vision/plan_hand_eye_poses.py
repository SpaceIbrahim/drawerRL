"""Plan ~15 arm poses for the hand-eye calibration and draw them as the camera will see them.

Uses the camera pose and the tag-on-gripper offset from an existing calibration (a first rough one is
enough), the measured drawer placement, and the simulated arm.  A pose is kept only if:
  * tag 20 faces the camera (view angle < --max-angle, default 35 deg: steeper views flip the tag's tilt);
  * the tag is 0.45-0.85 m from the camera and well inside the image;
  * the arm touches neither the table nor the cabinet, and every joint is >= 15 deg from its limit;
and the set is chosen for the largest spread of hand ORIENTATIONS (what makes the solve accurate).

    .venv/bin/python scripts/vision/plan_hand_eye_poses.py --calib calibration/extrinsics.yaml

Writes docs/media/hand_eye_poses.png (one picture per pose, camera view) and prints the joint angles. Each
pose can be reached with  python -m sim2real.mirror goto --deg <6 angles>  (the poses are ordered so that
consecutive ones are close).
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from drawer_rl.config import apply_overrides, load_env_config  # noqa: E402
from drawer_rl.env import DrawerEnv  # noqa: E402
from drawer_vision.calibration.storage import ExtrinsicsResult  # noqa: E402
from drawer_vision.camera.mujoco_sim import _CV_TO_MJ, add_vision_assets  # noqa: E402
from drawer_vision.config import load_vision_config  # noqa: E402
from drawer_vision.geometry import Transform, rotation_angle_deg  # noqa: E402

W, H, FY = 1920, 1080, 1060.7          # real ZED 2 left camera at HD1080 (rectified)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", default="calibration/extrinsics.yaml")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--max-angle", type=float, default=35.0)
    ap.add_argument("--drawer-offset", type=float, nargs=2, default=[-0.015, -0.002],
                    help="cabinet offset from nominal (x, y m); default: measured 2026-11-19")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clearance", type=float, default=0.06, help="min distance arm <-> table / cabinet (m)")
    ap.add_argument("--out", default="docs/media/hand_eye_poses.png")
    args = ap.parse_args()

    ext = ExtrinsicsResult.load(ROOT / args.calib)
    T_bc = ext.T_base_cam
    T_tt = Transform.from_dict(ext.extra["T_tool_tag"])
    tag_size = 0.04

    v = load_vision_config()
    cfg = apply_overrides(load_env_config(), ["task.randomization.validate_reachability=false"])
    v["env"] = cfg
    e = DrawerEnv(cfg=cfg, spec_hook=lambda s: add_vision_assets(s, v))
    e.reset(seed=0)
    e.set_drawer_offset(np.array([*args.drawer_offset, 0.0]), 0.0)
    m, d = e.model, e.data
    tool = m.body("tool_frame").id
    robot = e.robot_body_geoms | e.finger_l_geoms | e.finger_r_geoms
    near = {m.body(n).id for n in ("table",)} | {e.cabinet_body}
    near |= {b for b in range(m.nbody) if m.body_rootid[b] == e.cabinet_body}
    env_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in near]
    fixed = {m.body(n).id for n in ("base_link", "shoulder_link")}       # stand on / just above the table
    robot_geoms = sorted(g for g in robot if m.geom_bodyid[g] not in fixed)
    fromto = np.zeros(6)
    jr = m.jnt_range[e.arm_jids]
    base_w = d.xpos[0] * 0 + np.array([0, 0, cfg["scene"]["table"]["height"] + cfg["scene"]["table"]["robot_mount_height"]])

    def set_q(q):
        d.qpos[e.arm_qadr] = q
        mujoco.mj_forward(m, d)

    def tag_pose():
        R = e.base_R.T @ d.xmat[tool].reshape(3, 3)
        return Transform(R, e._w2b(d.xpos[tool])) @ T_tt

    def project(p_base):
        pc = T_bc.inv().apply(p_base) if hasattr(T_bc.inv(), "apply") else T_bc.inv().R @ p_base + T_bc.inv().t
        return np.array([W / 2 + FY * pc[0] / pc[2], H / 2 + FY * pc[1] / pc[2]]), pc[2]

    def clearance(q, need):
        """True if every arm/gripper geom is at least ``need`` m from the table and the cabinet."""
        set_q(q)
        for g1 in robot_geoms:
            for g2 in env_geoms:
                if mujoco.mj_geomDistance(m, d, g1, g2, need, fromto) < need:
                    return False
        return True

    def check(q):
        if np.any(np.degrees(np.minimum(q - jr[:, 0], jr[:, 1] - q)) < 15):
            return None
        set_q(q)
        Tg = tag_pose()
        to_cam = T_bc.t - Tg.t
        dist = np.linalg.norm(to_cam)
        ang = np.degrees(np.arccos(np.clip(Tg.R[:, 2] @ to_cam / dist, -1, 1)))
        uv, z = project(Tg.t)
        if not (0.45 < dist < 0.85 and ang < args.max_angle and z > 0
                and 200 < uv[0] < W - 200 and 150 < uv[1] < H - 150):
            return None
        tcp = e._w2b(d.xpos[tool])
        if tcp[2] < 0.10 or not clearance(q, args.clearance):
            return None
        return Tg, dist, ang

    def path_ok(qa, qb, n=25):
        return all(clearance(qa + (qb - qa) * s, args.clearance * 0.6) for s in np.linspace(0, 1, n)[1:-1])

    rng = np.random.default_rng(args.seed)
    q0 = e.q_start.copy()
    cands = []
    lo = np.radians([-30, -25, -25, -70, -50, -80])
    hi = np.radians([30, 25, 25, 70, 50, 80])
    for _ in range(6000):
        q = q0 + rng.uniform(lo, hi)
        r = check(q)
        if r is not None:
            cands.append((q, *r))
    if len(cands) < args.n:
        sys.exit(f"only {len(cands)} usable poses found")
    # farthest-point selection on orientation (deg) + position (cm)
    def dist_fn(a, b):
        return rotation_angle_deg(a[1].R, b[1].R) + 100 * np.linalg.norm(a[1].t - b[1].t)
    chosen = [cands[0]]
    while len(chosen) < args.n:
        best = max(cands, key=lambda c: min(dist_fn(c, s) for s in chosen))
        chosen.append(best)
    # order: start nearest to the start pose, then nearest neighbour in joint space
    order, left, cur = [], list(range(len(chosen))), q0
    while left:
        ranked = sorted(left, key=lambda i: np.abs(chosen[i][0] - cur).max())
        k = next((i for i in ranked if path_ok(cur, chosen[i][0])), None)
        if k is None:                                      # no clear straight path: drop the closest one
            print(f"  dropped a pose: no clear joint-space path to it")
            left.remove(ranked[0])
            continue
        order.append(k)
        left.remove(k)
        cur = chosen[k][0]
    back_ok = path_ok(cur, q0)
    chosen = [chosen[i] for i in order]
    spread = max(rotation_angle_deg(a[1].R, b[1].R) for a in chosen for b in chosen)

    # render from the calibrated camera
    cam = m.camera("zed_sim").id
    T_wc = Transform(np.eye(3), base_w) @ T_bc
    qm = np.zeros(4)
    mujoco.mju_mat2Quat(qm, (T_wc.R @ _CV_TO_MJ).reshape(-1))
    m.cam_pos[cam], m.cam_quat[cam] = T_wc.t, qm
    m.cam_fovy[cam] = np.degrees(2 * np.arctan(H / 2 / FY))
    r = mujoco.Renderer(m, H // 2, W // 2)
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 6, rows * 3.75), dpi=90)
    lines = []
    for i, ax in enumerate(axs.ravel()):
        ax.axis("off")
        if i >= len(chosen):
            continue
        q, Tg, dist, ang = chosen[i]
        set_q(q)
        r.update_scene(d, camera=cam)
        img = r.render().copy()
        corners = [Tg.R @ np.array([sx * tag_size / 2, sy * tag_size / 2, 0]) + Tg.t
                   for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        pts = np.array([project(c)[0] / 2 for c in corners], np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 0), 3)
        ax.imshow(img)
        deg = np.degrees((q + np.pi) % (2 * np.pi) - np.pi)
        tcp = e._w2b(d.xpos[tool])
        ax.set_title(f"Pose {i + 1}   tag {dist * 100:.0f} cm from camera, {ang:.0f} deg\n"
                     f"joints [{', '.join(f'{x:.0f}' for x in deg)}] deg", fontsize=11)
        lines.append(f"{i + 1:2d}  " + " ".join(f"{x:7.1f}" for x in deg)
                     + f"   tool at {np.round(tcp * 100).astype(int).tolist()} cm")
    r.close()
    fig.suptitle(f"Hand-eye calibration poses, seen from the camera (green = tag 20). "
                 f"Orientation spread {spread:.0f} deg", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = ROOT / args.out
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
    print(f"{len(chosen)} poses, orientation spread {spread:.0f} deg. Joint angles (deg), J1..J6:")
    print("\n".join(lines))
    print("path from the last pose back to the start pose is", "clear" if back_ok else "NOT clear: go via home")
    print("\nMove to pose k:  .venv/bin/python -m sim2real.mirror goto --deg <J1 J2 J3 J4 J5 J6>")


if __name__ == "__main__":
    main()
