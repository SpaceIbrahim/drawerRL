"""Run the vision pipeline live with an annotated view.

    python scripts/vision/live_view.py                     # real ZED
    python scripts/vision/live_view.py --source mujoco     # simulated camera (keys o/c open/close drawer)
    python scripts/vision/live_view.py --video generated/live.mp4 --frames 300

Keys: q quit | s save snapshot | o / c open / close the drawer (mujoco only)
"""
import time

import cv2
import numpy as np
from _common import ROOT, base_parser, load_cfg

from drawer_vision.pipeline import VisionPipeline
from drawer_vision.ui import Window
from drawer_vision.viz.overlay import render_output


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--video", default=None, help="save the annotated stream to this .mp4")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run until q)")
    ap.add_argument("--print-every", type=float, default=0.5, help="seconds between console state prints")
    ap.add_argument("--use-sim-truth", action="store_true",
                    help="mujoco only: use the true camera pose and closed reference (skip calibration)")
    args = ap.parse_args()
    vcfg = load_cfg(args)

    pipe = VisionPipeline(vcfg)
    sim = vcfg["camera"]["source"] == "mujoco"
    if sim and args.use_sim_truth:
        from drawer_vision.calibration.storage import SceneState
        gt = pipe.camera.ground_truth()
        pipe.set_extrinsics(gt["T_base_cam"])
        pipe.set_scene_state(SceneState(gt["T_base_cabinet"]))
    win = Window("drawer vision", not args.no_gui)
    writer, n, last_print, opening = None, 0, 0.0, 0.0
    with pipe:
        while True:
            out = pipe.step()
            if out is None:
                break
            n += 1
            img = render_output(out, vcfg["pipeline"]["display"])
            if args.video:
                if writer is None:
                    h, w = img.shape[:2]
                    writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(img)
            if time.time() - last_print > args.print_every:
                s = out.state
                msg = f"[{n:5d}] valid={s.valid} "
                if np.all(np.isfinite(s.handle_pos)):
                    msg += f"handle={np.round(s.handle_pos, 3).tolist()} opening={s.drawer_opening:.3f} ({s.opening_source})"
                if s.messages:
                    msg += "  | " + "; ".join(s.messages)
                print(msg)
                last_print = time.time()
            key = win.show(img)
            if key == ord("q") or (args.frames and n >= args.frames):
                break
            if key == ord("s"):
                p = ROOT / "generated" / f"snapshot_{int(time.time())}.png"
                cv2.imwrite(str(p), img)
                print("saved", p)
            if sim and key in (ord("o"), ord("c")):
                opening = float(np.clip(opening + (0.02 if key == ord("o") else -0.02), 0, 0.3))
                pipe.camera.set_drawer_opening(opening)
    if writer:
        writer.release()
        print("saved", args.video)
    win.close()


if __name__ == "__main__":
    main()
