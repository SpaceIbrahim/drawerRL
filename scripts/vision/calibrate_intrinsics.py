"""Intrinsic calibration with the ChArUco board (only needed for camera.source=uvc).

    python scripts/vision/calibrate_intrinsics.py --source uvc              # live: SPACE add view, c calibrate
    python scripts/vision/calibrate_intrinsics.py --from-folder recordings/charuco
    python scripts/vision/calibrate_intrinsics.py --source uvc --pattern charuco_a3    # the A3 board
    python scripts/vision/calibrate_intrinsics.py --source uvc --pattern checkerboard  # the 9x6 checkerboard

The ZED SDK source does not need this (factory-calibrated rectified images).
"""
from pathlib import Path

import cv2
from _common import ROOT, base_parser, load_cfg

from drawer_vision.calibration.intrinsics import CharucoCalibrator
from drawer_vision.camera.factory import make_camera
from drawer_vision.ui import Window


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--from-folder", default=None, help="calibrate from saved images instead of live capture")
    ap.add_argument("--out", default=None, help="output yaml (default: camera.uvc.intrinsics_file)")
    ap.add_argument("--auto", type=int, default=0, help="live: auto-add a view every N frames")
    ap.add_argument("--pattern", default="charuco", choices=["charuco", "charuco_a3", "checkerboard"],
                    help="which printed pattern (configs/vision/calibration.yaml block)")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    calib = CharucoCalibrator(vcfg["calibration"][args.pattern])
    out = Path(args.out or ROOT / vcfg["camera"]["uvc"]["intrinsics_file"])

    sdk_intr = None
    if args.from_folder:
        files = sorted(Path(args.from_folder).glob("*.png")) + sorted(Path(args.from_folder).glob("*.jpg"))
        for f in files:
            ok = calib.add(cv2.imread(str(f)))
            print(f"{f.name}: {'ok' if ok else 'board not found'}")
    else:
        win = Window("intrinsics", not args.no_gui)
        print("SPACE: add view   c: calibrate   q: quit.  Vary distance, tilt and image position!")
        with make_camera(vcfg) as cam:
            try:
                sdk_intr = cam.intrinsics          # the camera's own (e.g. ZED factory) values, for comparison
            except Exception:  # noqa: BLE001 - a source without built-in intrinsics (uvc without a file)
                sdk_intr = None
            n = 0
            while True:
                f = cam.read()
                if f is None:
                    break
                n += 1
                view = calib.detect(f.image)
                img = f.image.copy()
                if view is not None:
                    cv2.aruco.drawDetectedCornersCharuco(img, view.corners, view.ids)
                cv2.putText(img, f"views {len(calib.views)}  coverage {calib.coverage():.0%}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                key = win.show(img)
                if (key == ord(" ") or (args.auto and n % args.auto == 0)) and view is not None:
                    calib.views.append(view)
                    cv2.imwrite(str(ROOT / "calibration" / f"charuco_{len(calib.views):03d}.png"), f.image)
                    print(f"added view {len(calib.views)} ({len(view.ids)} corners)")
                if key == ord("c") or key == ord("q") or (not win.enabled and len(calib.views) >= 30):
                    break
        win.close()

    intr, rms, per_view = calib.calibrate()
    print(f"RMS reprojection error: {rms:.3f} px over {len(per_view)} views (good: < 0.5 px)")
    worst = per_view.argsort()[-3:][::-1]
    print("worst views:", [(int(i), round(float(per_view[i]), 3)) for i in worst])
    print(f"coverage: {calib.coverage():.0%} of the image (aim for > 80%)")
    print("K =\n", intr.K.round(2), "\ndist =", intr.dist.round(5))
    if sdk_intr is not None:
        K0, K1 = sdk_intr.K, intr.K
        print(f"\ncompared with the camera's own intrinsics ({sdk_intr.source}):")
        for name, a, b in (("fx", K0[0, 0], K1[0, 0]), ("fy", K0[1, 1], K1[1, 1]),
                           ("cx", K0[0, 2], K1[0, 2]), ("cy", K0[1, 2], K1[1, 2])):
            print(f"  {name}: camera {a:8.2f}   measured {b:8.2f}   diff {b - a:+7.2f} px ({(b - a) / a * 100:+.2f} %)")
        print("  good: fx / fy within ~1 %, cx / cy within ~5 px, distortion near 0 (ZED images are already rectified)")
    intr.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
