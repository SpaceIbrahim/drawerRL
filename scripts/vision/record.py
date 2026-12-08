"""Record camera frames (+ depth, + intrinsics) for offline testing with camera.source=replay.

    python scripts/vision/record.py --name drawer_test --frames 200 --every 3
"""
import time

import cv2
import numpy as np
from _common import ROOT, base_parser, load_cfg

from drawer_vision.camera.factory import make_camera
from drawer_vision.ui import Window


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--name", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--every", type=int, default=1, help="keep every Nth frame")
    ap.add_argument("--no-depth", action="store_true")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    out = ROOT / "recordings" / args.name
    out.mkdir(parents=True, exist_ok=True)
    latest = ROOT / "recordings" / "latest"
    if latest.is_symlink() or not latest.exists():
        latest.unlink(missing_ok=True)
        latest.symlink_to(out.name)
    win = Window("record", not args.no_gui)
    saved, i = 0, 0
    with make_camera(vcfg) as cam:
        cam.intrinsics.save(out / "intrinsics.yaml")
        while saved < args.frames:
            f = cam.read()
            if f is None:
                break
            i += 1
            if i % args.every:
                continue
            cv2.imwrite(str(out / f"{saved:06d}.png"), f.image)
            if f.depth is not None and not args.no_depth:
                np.save(out / f"{saved:06d}_depth.npy", f.depth.astype(np.float32))
            saved += 1
            if win.show(f.image) == ord("q"):
                break
    print(f"saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
