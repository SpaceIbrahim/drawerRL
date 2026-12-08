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
from drawer_vision.estimation.scene_model import opening_from_depth, opening_from_tags  # noqa: E402
from drawer_vision.pipeline import VisionPipeline  # noqa: E402
from drawer_vision.scene.reference import record_closed_reference  # noqa: E402

N = 30


def fronts(pipe, n=N):
    """Drawer-front poses over n frames, with (on) and without (off) the depth correction (v8 tags estimator)."""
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


def _measure_scene_model(pipe, ruler_m: float, n: int = N) -> dict:
    """Measure opening over n frames with the v9 scene_model estimator (tags, depth, and fused pipeline)."""
    est = pipe.estimator
    T_cab = est.T_base_cab_ref
    min_side = float(pipe.pcfg["quality"].get("min_side_px", 15))
    tags_vals, depth_vals, fused_vals = [], [], []
    est.reset()
    for _ in range(n):
        out = pipe.step()
        if out is None or out.frame is None:
            continue
        f = out.frame
        s_t, rms, _ = opening_from_tags(out.detections, f.intrinsics, pipe.T_base_cam, T_cab,
                                        est.model, s0=ruler_m, min_side_px=min_side)
        if s_t is not None and np.isfinite(rms) and rms <= float(est.sm.get("max_rms_drawer_px", 5.0)):
            tags_vals.append(s_t)
        if f.depth is not None:
            s_d, _ = opening_from_depth(f.depth, f.intrinsics, pipe.T_base_cam, T_cab, est.model,
                                        s_pred=ruler_m, bias=est.depth_bias, scale=est.depth_scale)
            if s_d is not None:
                depth_vals.append(s_d)
        if out.state.opening_valid:
            fused_vals.append(out.state.drawer_opening)
    return {
        "ruler_m": ruler_m,
        "tags": float(np.median(tags_vals)) if tags_vals else float("nan"),
        "depth": float(np.median(depth_vals)) if depth_vals else float("nan"),
        "fused": float(np.median(fused_vals)) if fused_vals else float("nan"),
    }


def _summarize(rows: list[dict], keys: tuple[str, ...]) -> dict:
    r = np.array([x["ruler_m"] for x in rows])
    summary = {}
    for m in keys:
        vals = np.array([x[m] for x in rows])
        ok = np.isfinite(vals)
        if not ok.any():
            continue
        e = vals[ok] - r[ok]
        summary[m] = {"mean_error_cm": round(float(np.mean(e)) * 100, 2),
                      "max_abs_error_cm": round(float(np.max(np.abs(e))) * 100, 2)}
        if ok.sum() >= 2 and np.ptp(r[ok]) > 1e-4:
            k = np.polyfit(r[ok], vals[ok], 1)
            summary[m]["scale"] = round(float(k[0]), 3)
    return summary


def main():
    pipe = VisionPipeline(load_vision_config())
    if pipe.T_base_cam is None:
        sys.exit("no camera calibration: run scripts/vision/calibrate_extrinsics.py first")
    pipe.camera.open()
    rows = []
    try:
        for _ in range(10):
            pipe.camera.read()
        if pipe.scene_model:
            if pipe.scene_state is None:
                input("No closed reference found. Close the drawer FULLY, keep arm out of view, then press Enter ")
                state, st = pipe.record_reference(N)
                if state is None:
                    sys.exit(f"could not record closed reference: {st.get('error')}")
            else:
                input("Close the drawer FULLY, keep the arm and people out of view, then press Enter ")
            zero = _measure_scene_model(pipe, 0.0)
            print(f"\n  closed check: tags {zero['tags'] * 100:+.2f} cm | depth {zero['depth'] * 100:+.2f} cm | "
                  f"fused {zero['fused'] * 100:+.2f} cm")
            print("\n  ruler       tags (err)           depth (err)          fused (err)")
            while True:
                s = input("Open the drawer, measure the opening (cm), type it and press Enter (empty = done): ").strip()
                if not s:
                    break
                ruler = float(s) / 100
                time.sleep(0.3)
                row = _measure_scene_model(pipe, ruler)
                rows.append(row)
                def _fmt(val):
                    return f"{val * 100:6.2f} ({(val - ruler) * 100:+5.2f})" if np.isfinite(val) else "   n/a        "
                print(f"  {ruler * 100:5.1f}   {_fmt(row['tags'])}      {_fmt(row['depth'])}      {_fmt(row['fused'])}   cm")
            keys = ("tags", "depth", "fused")
        else:
            input("Close the drawer FULLY, keep the arm and people out of view, then press Enter ")
            closed = fronts(pipe)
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
                meas = fronts(pipe)
                row = {"ruler_m": ruler}
                for m in ("on", "off"):
                    pipe.estimator.T_base_cab_ref = refs[m].T_base_cabinet
                    v = [pipe.estimator.opening_from(T, refs[m].T_base_cabinet) for T in meas[m]]
                    row[m] = float(np.median(v)) if v else float("nan")
                rows.append(row)
                print(f"  {ruler * 100:5.1f}    {row['on'] * 100:6.2f} ({(row['on'] - ruler) * 100:+5.2f})"
                      f"        {row['off'] * 100:6.2f} ({(row['off'] - ruler) * 100:+5.2f})   cm")
            keys = ("on", "off")
    finally:
        pipe.camera.close()
    if rows:
        summary = _summarize(rows, keys)
        print("\nsummary:", summary)
        save_yaml({"rows": rows, "summary": summary}, ROOT / "calibration" / "opening_check.yaml")
        print("saved calibration/opening_check.yaml")


if __name__ == "__main__":
    main()
