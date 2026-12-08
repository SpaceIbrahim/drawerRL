"""Check the drawer-opening measurement against a ruler, with and without the ZED depth correction.

    .venv/bin/python scripts/vision/check_opening.py

1. Close the drawer fully, press Enter: the closed pose is recorded in both modes.
2. Open the drawer, measure the opening with a ruler (how far the drawer front moved), type it, press Enter.
   Repeat at a few openings (e.g. 5, 10, 15 cm).  Empty input ends.

For each opening it prints the camera's reading with the depth correction ON (the pipeline default) and OFF.
The mode that tracks the ruler better is the one to use (configs/vision/pipeline.yaml ->
pose.use_depth_refinement).  Results are saved to calibration/opening_check.yaml.
"""
import copy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from drawer_vision.config import load_vision_config, save_yaml  # noqa: E402
from drawer_vision.estimation.depth import refine_with_depth  # noqa: E402
from drawer_vision.pipeline import VisionPipeline  # noqa: E402
from drawer_vision.scene.reference import record_closed_reference  # noqa: E402

N = 30


def _tags_fronts(pipe, n=N):
    """Drawer-front poses over n frames (legacy tags estimator), with (on) and without (off) depth refinement."""
    out = {"on": [], "off": []}
    shrink = pipe.pcfg["pose"]["depth_patch_shrink"]
    for _ in range(n):
        f = pipe.camera.read()
        if f is None:
            continue
        dets = pipe.detector.detect_and_estimate(f.image, f.intrinsics, pipe._priors())
        for mode in ("off", "on"):
            ds = copy.deepcopy(dets)
            if mode == "on" and f.depth is not None:
                for d in ds:
                    if d.T_cam_tag is not None:
                        refine_with_depth(d, f.depth, f.intrinsics, shrink)
            T, _ = pipe.estimator.front_from_drawer_tags(ds, pipe.T_base_cam)
            if T is not None:
                out[mode].append(T)
    return out


def _scene_model_measure(pipe, n=N):
    """Measure opening over n frames with scene_model: fused KF, tags-only, and depth-plane-only."""
    from drawer_vision.estimation.scene_model import opening_from_depth, opening_from_tags

    est = pipe.estimator
    T_cab = est.T_base_cab_ref
    min_side = float(pipe.pcfg["quality"].get("min_side_px", 15.0))
    bias = float(est.depth_bias)
    scale = float(est.depth_scale)
    est.reset()
    vals = {"fused": [], "tags": [], "depth": []}
    s_tag_prev = 0.0
    for _ in range(n):
        f = pipe.camera.read()
        if f is None:
            continue
        dets = pipe.detector.detect_and_estimate(f.image, f.intrinsics, pipe._priors())
        st = est.update(dets, pipe.T_base_cam, f.timestamp, intr=f.intrinsics, depth=f.depth)
        if st.opening_valid and np.isfinite(st.drawer_opening):
            vals["fused"].append(float(st.drawer_opening))
        s_tag, rms, _ = opening_from_tags(dets, f.intrinsics, pipe.T_base_cam, T_cab, est.model, s_tag_prev,
                                          min_side_px=min_side)
        # the estimator's own rule for using the drawer tags (SceneModelEstimator.update: max_rms_drawer_px)
        if s_tag is not None and rms <= float(est.sm.get("max_rms_drawer_px", est.sm.get("max_rms_px", 2.5))):
            s_tag_prev = float(s_tag)
            vals["tags"].append(float(s_tag))
        if f.depth is not None:
            s_dep, _ = opening_from_depth(f.depth, f.intrinsics, pipe.T_base_cam, T_cab, est.model,
                                          s_pred=None, bias=bias, scale=scale)
            if s_dep is not None:
                vals["depth"].append(float(s_dep))
    return {k: (float(np.median(v)) if v else float("nan")) for k, v in vals.items()}


def _summarize(rows, modes):
    r = np.array([x["ruler_m"] for x in rows])
    summary = {}
    for m in modes:
        vals = np.array([x[m] for x in rows], float)
        ok = np.isfinite(vals)
        if not ok.any():
            summary[m] = {"mean_error_cm": float("nan"), "max_abs_error_cm": float("nan")}
            continue
        e = vals[ok] - r[ok]
        summary[m] = {"mean_error_cm": round(float(np.mean(e)) * 100, 2),
                      "max_abs_error_cm": round(float(np.max(np.abs(e))) * 100, 2)}
        if ok.sum() >= 2 and np.ptp(r[ok]) > 1e-6:
            k = np.polyfit(r[ok], vals[ok], 1)
            summary[m]["scale"] = round(float(k[0]), 3)
    return summary


def main():
    pipe = VisionPipeline(load_vision_config())
    if pipe.T_base_cam is None:
        sys.exit("no camera calibration: run scripts/vision/calibrate_extrinsics.py first")
    pipe.camera.open()
    rows = []
    modes = ("fused", "tags", "depth") if pipe.scene_model else ("on", "off")
    try:
        for _ in range(10):
            pipe.camera.read()
        input("Close the drawer FULLY, keep the arm and people out of view, then press Enter ")
        if pipe.scene_model:
            state, stats = pipe.record_reference(n=N)
            if state is None:
                sys.exit(f"could not record closed reference: {stats.get('error', stats)}")
            print("closed reference:", stats)
            print("\n  ruler    fused (cm)         tags (cm)          depth (cm)")
            while True:
                s = input("Open the drawer, measure the opening (cm), type it and press Enter (empty = done): ").strip()
                if not s:
                    break
                ruler = float(s) / 100
                time.sleep(0.3)
                m = _scene_model_measure(pipe)
                row = {"ruler_m": ruler, **m}
                rows.append(row)
                print(f"  {ruler * 100:5.1f}    {row['fused'] * 100:6.2f} ({(row['fused'] - ruler) * 100:+5.2f})"
                      f"    {row['tags'] * 100:6.2f} ({(row['tags'] - ruler) * 100:+5.2f})"
                      f"    {row['depth'] * 100:6.2f} ({(row['depth'] - ruler) * 100:+5.2f})")
        else:
            closed = _tags_fronts(pipe)
            if min(len(v) for v in closed.values()) < N // 2:
                sys.exit("drawer tags not seen reliably")
            refs = {m: record_closed_reference(v, pipe.layout) for m, v in closed.items()}
            print("\n  ruler    depth ON (default)    depth OFF")
            while True:
                s = input("Open the drawer, measure the opening (cm), type it and press Enter (empty = done): ").strip()
                if not s:
                    break
                ruler = float(s) / 100
                time.sleep(0.3)
                meas = _tags_fronts(pipe)
                row = {"ruler_m": ruler}
                for m in ("on", "off"):
                    pipe.estimator.T_base_cab_ref = refs[m].T_base_cabinet
                    v = [pipe.estimator.opening_from(T, refs[m].T_base_cabinet) for T in meas[m]]
                    row[m] = float(np.median(v)) if v else float("nan")
                rows.append(row)
                print(f"  {ruler * 100:5.1f}    {row['on'] * 100:6.2f} ({(row['on'] - ruler) * 100:+5.2f})"
                      f"        {row['off'] * 100:6.2f} ({(row['off'] - ruler) * 100:+5.2f})   cm")
    finally:
        pipe.camera.close()
    if rows:
        summary = _summarize(rows, modes)
        print("\nsummary:", summary)
        save_yaml({"estimator": "scene_model" if pipe.scene_model else "tags",
                   "rows": rows, "summary": summary}, ROOT / "calibration" / "opening_check.yaml")
        print("saved calibration/opening_check.yaml")


if __name__ == "__main__":
    main()
