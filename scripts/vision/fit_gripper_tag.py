"""Where the gripper tag (id 20) sits on the hand, in the frame the deploy loop uses for the hand.

The ``scene_model_gripper`` vision pipeline compares, every frame, where the camera sees tag 20 with where the arm's
joint angles put it.  That needs the tag's pose relative to the hand's TCP in the KINEMATIC TWIN's frame
(``robot.yaml tcp``: what the deploy loop and the policy call the TCP), not in the Kortex tool frame the hand-eye
calibration used.  This script gets it from the hand-eye dataset already on disk (no arm, no camera needed):

    for every sample:  T_tcp_tag = FK(joints)^-1  x  T_base_camera  x  T_camera_tag(seen)

averaged over the samples, with the CURRENT camera calibration (calibration/extrinsics.yaml).  Re-run it after every
new hand-eye calibration (the pipeline refuses an offset that was fitted with another calibration).

    python scripts/vision/fit_gripper_tag.py        # every hand_eye_* dataset of the calibration's day, up to its time
    python scripts/vision/fit_gripper_tag.py --dataset calibration/datasets/hand_eye_20261125_161440 ...
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
import hashlib

import numpy as np
from _common import ROOT, base_parser, load_cfg
from scipy.spatial.transform import Rotation

from drawer_rl.config import load_yaml, save_yaml
from drawer_vision.calibration.storage import ExtrinsicsResult
from drawer_vision.config import resolve_path
from drawer_vision.geometry import Transform


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--dataset", nargs="*", default=None,
                    help="hand-eye dataset folder(s) (default: those recorded on the calibration's day, up to its time)")
    ap.add_argument("--out", default="calibration/gripper_tag.yaml")
    ap.add_argument("--max-residual-mm", type=float, default=15.0, help="drop samples worse than this")
    args = ap.parse_args()
    vcfg = load_cfg(args)

    ext_file = vcfg["pipeline"]["extrinsics_file"]
    ext = ExtrinsicsResult.load(ext_file)
    T_bc = ext.T_base_cam
    own = ext.extra.get("dataset")
    own = resolve_path(own) if own else None
    if args.dataset:
        dss = [resolve_path(d) for d in args.dataset]
    elif own is not None and (own / "samples.yaml").exists() and \
            len(load_yaml(own / "samples.yaml")["samples"]) >= ext.n_samples:
        # the folder the calibration names holds every sample it was solved from (auto_hand_eye.py saves merged
        # samples since 2026-12-01).  Other folders of the same day may come from a camera position that no longer
        # exists (2026-12-01: three calibrations in one morning)
        dss = [own]
    else:   # the calibration was solved from that day's datasets (2026-11-25: 15 + 8 samples, two folders)
        stamp = ext.created.replace("-", "").replace(":", "").replace("T", "_")[:15]       # 20261125_164843
        dss = sorted(d for d in (ROOT / "calibration/datasets").glob("hand_eye_*")
                     if d.name[9:17] == stamp[:8] and d.name[9:] <= stamp and (d / "samples.yaml").exists())
    if not dss:
        raise SystemExit("no hand-eye dataset found for this calibration: pass --dataset")
    # auto_hand_eye.py with a previous dataset saves the merged samples (2026-12-01): drop the folder it merged from,
    # or its samples would be counted twice
    merged = {Path(str(m)).name for d in dss if (m := load_yaml(d / "samples.yaml").get("merged_from"))}
    dss = [d for d in dss if d.name not in merged]
    samples = [s for d in dss for s in load_yaml(d / "samples.yaml")["samples"]]
    rel_name = lambda d: str(d.relative_to(ROOT) if d.is_relative_to(ROOT) else d)
    print(f"datasets {[rel_name(d) for d in dss]}: {len(samples)} samples; "
          f"calibration {ext.created} ({ext.method}, {ext.residual_mm:.1f} mm, {ext.n_samples} samples)")

    from drawer_deploy.backends.base import ArmState
    from drawer_deploy.twin import Twin
    twin = Twin(vcfg["env"])
    n_j = len(twin.env.arm_qadr)

    rows = []
    for k, s in enumerate(samples):
        q = np.radians(np.asarray(s["joints_deg"], float))
        twin.sync(ArmState(q, np.zeros(n_j), 1.0, None, 0.0))
        T_tcp = Transform(twin.tcp_rot(), twin.tcp_pos())
        T_tag = T_bc @ Transform.from_matrix(np.asarray(s["T_cam_tag"], float))
        T_tool = Transform.from_matrix(np.asarray(s["T_base_tool"], float))
        rows.append((k, T_tcp, T_tag, T_tool))

    def solve(rs):
        X = [r[1].inv() @ r[2] for r in rs]
        t = np.median([x.t for x in X], axis=0)
        R = Rotation.from_matrix(np.array([x.R for x in X])).mean().as_matrix()
        return Transform(R, t)

    def residuals(X, rs):
        out = []
        for _, T_tcp, T_tag, _ in rs:
            P = T_tcp @ X
            out.append((np.linalg.norm(P.t - T_tag.t) * 1000,
                        np.degrees(Rotation.from_matrix(P.R.T @ T_tag.R).magnitude())))
        return np.array(out)

    X = solve(rows)
    res = residuals(X, rows)
    keep = [r for r, e in zip(rows, res) if e[0] <= args.max_residual_mm]
    if len(keep) < max(4, len(rows) // 2):
        raise SystemExit(f"only {len(keep)} of {len(rows)} samples within {args.max_residual_mm} mm: wrong joint "
                         "convention, wrong dataset, or the calibration does not belong to it")
    X = solve(keep)
    res = residuals(X, keep)
    print("\nper sample (mm / deg):  " + "  ".join(f"{r[0]}:{e[0]:.1f}/{e[1]:.1f}" for r, e in zip(keep, res)))
    dropped = sorted({r[0] for r in rows} - {r[0] for r in keep})
    if dropped:
        print(f"dropped (> {args.max_residual_mm} mm): {dropped}")

    # consistency with the Kortex tool frame: the twin TCP should sit at a FIXED offset from it
    rel = [r[1].inv() @ r[3] for r in keep]
    rel_t = np.array([x.t for x in rel]) * 1000
    print(f"\ntag 20 on the hand (twin TCP frame): {np.round(X.t * 1000, 1).tolist()} mm "
          f"({np.linalg.norm(X.t) * 1000:.0f} mm from the TCP)")
    print(f"fit residual: median {np.median(res[:, 0]):.1f} mm, max {res[:, 0].max():.1f} mm; "
          f"median {np.median(res[:, 1]):.2f} deg")
    print(f"Kortex tool frame in the twin TCP frame: {np.round(rel_t.mean(0), 1).tolist()} mm, "
          f"spread {np.round(rel_t.std(0), 1).tolist()} mm (a small spread = the twin and Kortex agree)")

    sha = hashlib.sha256(resolve_path(ext_file).read_bytes()).hexdigest()[:16]
    out = {"tag_id": int(vcfg["markers"]["gripper_marker"]["id"]),
           "frame": "twin TCP (configs/robot.yaml tcp), robot base axes when the arm is at the joint angles",
           "T_tcp_tag": X.to_dict(),
           "residual_mm": round(float(np.median(res[:, 0])), 2), "residual_max_mm": round(float(res[:, 0].max()), 2),
           "residual_deg": round(float(np.median(res[:, 1])), 3), "n_samples": len(keep), "dropped": dropped,
           "extrinsics_created": ext.created, "extrinsics_sha256": sha,
           "datasets": [rel_name(d) for d in dss],
           "created": dt.datetime.now().isoformat(timespec="seconds")}
    path = resolve_path(args.out)
    save_yaml(out, path)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
