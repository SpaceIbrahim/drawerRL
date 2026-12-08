"""Measure the real handle with the ZED depth map and compare it with the model (v9).

    python scripts/vision/locate_handle.py                 # 30 frames, prints the comparison
    python scripts/vision/locate_handle.py --save          # also store the height / sideways correction in the scene state
    python scripts/vision/locate_handle.py --source mujoco # dry run in simulation

Needs the camera calibration and the closed-drawer reference (setup_scene.py).  The drawer must be CLOSED and the
robot out of view.  Thin bars are hard for stereo depth, so treat the result as a check: if the length or standoff is
far from drawer.yaml (handle.length, standoff, clearance), measure the handle with a ruler and fix drawer.yaml.  The
height / sideways offset can be stored (--save) and is then added to the handle position the pipeline reports.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common import base_parser, load_cfg  # noqa: E402

from drawer_vision.estimation.handle_locator import locate_handle, summarize  # noqa: E402
from drawer_vision.estimation.scene_model import CabinetModel  # noqa: E402
from drawer_vision.pipeline import VisionPipeline  # noqa: E402


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--save", action="store_true", help="store the height / sideways correction in the scene state")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    pipe = VisionPipeline(vcfg)
    if pipe.T_base_cam is None or pipe.scene_state is None:
        sys.exit("needs the camera calibration and the closed-drawer reference (scripts/vision/setup_scene.py)")
    model = CabinetModel(pipe.layout, vcfg["env"]["drawer"])
    T_cab = pipe.scene_state.T_base_cabinet
    extra = pipe.scene_state.extra or {}
    scale = float(extra.get("depth_scale", 1.0) or 1.0)
    bias = float(extra.get("depth_opening_bias_m", 0.0) or 0.0)
    fits = []
    with pipe:
        for _ in range(args.frames):
            f = pipe.camera.read()
            if f is None or f.depth is None:
                continue
            r = locate_handle(f.depth, f.intrinsics, pipe.T_base_cam, T_cab, model, scale=scale, bias=bias)
            if r is not None:
                fits.append(r)
    if len(fits) < max(3, args.frames // 4):
        sys.exit(f"handle found in only {len(fits)} of {args.frames} frames (depth enabled? drawer closed? arm away?)")
    s = summarize(fits, model)
    print(f"handle from depth ({s['frames']} frames, spread {s['spread_mm']} mm):")
    print(f"  height offset vs model   {s['height_offset_mm']:+.1f} mm   (+ = real handle higher)")
    print(f"  sideways offset vs model {s['sideways_offset_mm']:+.1f} mm   (+ = to the left, seen from the front)")
    print(f"  bar length               {s['length_mm']:.0f} mm (model {s['model_length_mm']:.0f})")
    print(f"  standoff (face -> front of bar) {s['standoff_mm']:.0f} mm (model {s['model_standoff_mm']:.0f})")
    if abs(s["length_mm"] - s["model_length_mm"]) > 15 or abs(s["standoff_mm"] - s["model_standoff_mm"]) > 6:
        print("  -> the handle differs from drawer.yaml: measure it with a ruler and update drawer.yaml handle.*")
    if args.save:
        st = pipe.scene_state
        off = np.array([0.0, s["sideways_offset_mm"] / 1000, s["height_offset_mm"] / 1000])
        st.extra["handle_offset_cab"] = off.round(4).tolist()
        st.extra["handle_locator"] = s
        st.save(vcfg["pipeline"]["scene_state_file"])
        print(f"saved the correction {off.round(4).tolist()} m to {vcfg['pipeline']['scene_state_file']}")


if __name__ == "__main__":
    main()
