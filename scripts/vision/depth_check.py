"""See the ZED depth map live and measure how accurate it is, using the printed checkerboard as the reference.

    .venv/bin/python scripts/vision/depth_check.py                        # NEURAL depth (what the pipeline uses)
    .venv/bin/python scripts/vision/depth_check.py --set camera.zed.depth_mode=ULTRA     # compare another mode
    .venv/bin/python scripts/vision/depth_check.py --set calibration.checkerboard.square_size=0.0221

How it works: the board's corners in the COLOUR image give its exact plane (PnP with the known square size, accurate to
~0.1 % of the distance).  Every depth pixel on the board is compared with that plane:
    error = measured depth - true depth   (mm; negative = the camera reads too short)
Hold the board still at a distance and press SPACE to record it; do this at ~0.5, 0.7, 1.0, 1.3 m (the drawer is at
~0.9-1.1 m), tilted a little and flat-on.  c / q: finish and print the summary (bias, scale error, noise per distance).

The reference is only as good as the square size: measure ACROSS the 9 squares of a row with a ruler and divide by 9
(0.5 mm over 198 mm = 0.25 %), then pass it with --set calibration.checkerboard.square_size=...
Keys: SPACE record | c / q finish.
"""
from __future__ import annotations

import cv2
import numpy as np
from _common import ROOT, base_parser, load_cfg

from drawer_vision.camera.factory import make_camera
from drawer_vision.ui import Window


def board_plane(corners: np.ndarray, obj: np.ndarray, K: np.ndarray):
    """PnP of the checkerboard -> (unit normal n, point p) of its plane in the camera frame, and the reprojection RMS."""
    ok, rv, tv = cv2.solvePnP(obj, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj, corners, K, None, rv, tv)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))))
    R, _ = cv2.Rodrigues(rv)
    return R[:, 2], tv.ravel(), rms


def board_depth_errors(depth: np.ndarray, corners: np.ndarray, n: np.ndarray, p: np.ndarray, K: np.ndarray,
                       step: int = 2):
    """Measured minus true depth (m) for every valid depth pixel inside the board's inner-corner area.
    Returns (errors, true depths, fill rate) or None."""
    hull = cv2.convexHull(corners.reshape(-1, 2).astype(np.float32)).reshape(-1, 2)
    x0, y0 = np.floor(hull.min(0)).astype(int)
    x1, y1 = np.ceil(hull.max(0)).astype(int)
    H, W = depth.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
    us, vs = np.meshgrid(np.arange(x0, x1 + 1, step), np.arange(y0, y1 + 1, step))
    uv = np.column_stack([us.ravel(), vs.ravel()])
    inside = np.array([cv2.pointPolygonTest(hull, (float(u), float(v)), False) > 0 for u, v in uv]) if len(uv) else []
    uv = uv[inside] if len(uv) else uv
    if len(uv) < 50:
        return None
    rays = np.column_stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))])
    z_true = (n @ p) / (rays @ n)                              # depth (camera z) where each ray meets the board plane
    z = depth[uv[:, 1], uv[:, 0]].astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 30:
        return None
    return z[ok] - z_true[ok], z_true[ok], float(ok.mean())


def colour_depth(depth: np.ndarray, near: float = 0.3, far: float = 2.0) -> np.ndarray:
    d = np.nan_to_num(depth, nan=0.0)
    valid = d > 0
    norm = np.zeros(d.shape, np.uint8)
    norm[valid] = (255 * (1 - np.clip((d[valid] - near) / (far - near), 0, 1))).astype(np.uint8)
    img = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    img[~valid] = 0
    return img


def summarize(samples: list[dict]) -> None:
    if not samples:
        print("no samples recorded")
        return
    print("\n distance   bias (mean err)    error %   noise (std)   board filled   tilt")
    for s in sorted(samples, key=lambda s: s["z"]):
        print(f"  {s['z']:5.2f} m   {s['bias'] * 1000:+7.1f} mm     {s['bias'] / s['z'] * 100:+6.2f} %   "
              f"{s['std'] * 1000:6.1f} mm      {s['fill'] * 100:5.1f} %     {s['tilt']:4.0f} deg")
    Z = np.array([s["z"] for s in samples])
    M = Z + np.array([s["bias"] for s in samples])
    if len(samples) >= 2 and np.ptp(Z) > 0.15:
        a, b = np.polyfit(Z, M, 1)
        print(f"\n measured = {a:.4f} x true {b * 1000:+.1f} mm   ->  scale error {(a - 1) * 100:+.2f} %, offset "
              f"{b * 1000:+.1f} mm")
        print(" (setup_scene.py measures and removes the scale error for the drawer; real ZED read 2-3 % short "
              "on 2026-11-19)")
    else:
        print("\n record at least two distances >= 15 cm apart for the scale error")
    near1 = [s for s in samples if 0.8 <= s["z"] <= 1.2]
    if near1:
        print(f" at the drawer's distance (0.8-1.2 m): bias {np.mean([s['bias'] for s in near1]) * 1000:+.1f} mm, "
              f"noise {np.mean([s['std'] for s in near1]) * 1000:.1f} mm per pixel")


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--max-m", type=float, default=2.0, help="far end of the depth colour scale (m)")
    args = ap.parse_args()
    vcfg = load_cfg(args)
    if vcfg["camera"]["source"] == "zed" and vcfg["camera"]["zed"].get("depth_mode", "NONE") == "NONE":
        vcfg["camera"]["zed"]["depth_mode"] = "NEURAL"
    c = vcfg["calibration"]["checkerboard"]
    ps = (int(c["inner_cols"]), int(c["inner_rows"]))
    g = np.mgrid[0:ps[0], 0:ps[1]].T.reshape(-1, 2)
    obj = np.column_stack([g * float(c["square_size"]), np.zeros(len(g))]).astype(np.float64)
    print(f"checkerboard {ps[0]}x{ps[1]} inner corners, square {c['square_size'] * 1000:.2f} mm; depth mode "
          f"{vcfg['camera']['zed'].get('depth_mode')}.  SPACE record | c / q finish")
    win = Window("depth check  (left: colour | right: depth)", not args.no_gui, max_width=1800)
    samples = []
    with make_camera(vcfg) as cam:
        K = cam.intrinsics.K
        while True:
            f = cam.read()
            if f is None:
                continue
            if f.depth is None:
                print("this camera source gives no depth (camera.zed.depth_mode NONE?)")
                break
            img = f.image.copy()
            small = cv2.resize(f.gray, None, fx=0.5, fy=0.5)
            found, cs = cv2.findChessboardCorners(small, ps, flags=cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH)
            if found:
                cs = cs * 2.0
            else:                          # far away the board is small: try the full image
                found, cs = cv2.findChessboardCorners(f.gray, ps, flags=cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH)
            res = None
            if found:
                cs = cv2.cornerSubPix(f.gray, cs.astype(np.float32), (7, 7), (-1, -1),
                                      (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                pl = board_plane(cs, obj, K)
                if pl is not None and pl[2] < 1.0:
                    n, p, rms = pl
                    r = board_depth_errors(f.depth, cs, n, p, K)
                    if r is not None:
                        err, zt, fill = r
                        tilt = float(np.degrees(np.arccos(abs(n @ (p / np.linalg.norm(p))))))
                        res = {"z": float(np.median(zt)), "bias": float(np.median(err)), "std": float(np.std(err)),
                               "fill": fill, "tilt": tilt}
                cv2.drawChessboardCorners(img, ps, cs, True)
            # centre readout + board numbers
            h, w = f.depth.shape
            dc = f.depth[h // 2, w // 2]
            cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
            lines = [f"centre: {'no depth' if not np.isfinite(dc) else f'{dc:.3f} m'}   samples {len(samples)}"]
            if res:
                lines.append(f"board {res['z']:.3f} m: error {res['bias'] * 1000:+.1f} mm ({res['bias'] / res['z'] * 100:+.2f} %)"
                             f"  noise {res['std'] * 1000:.1f} mm  filled {res['fill'] * 100:.0f} %")
            else:
                lines.append("hold the checkerboard in view (whole board)")
            for i, t in enumerate(lines):
                cv2.putText(img, t, (15, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, t, (15, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
            key = win.show(np.hstack([img, colour_depth(f.depth, 0.3, args.max_m)]))
            if key == ord(" ") and res:
                samples.append(res)
                print(f"recorded {res['z']:.3f} m: error {res['bias'] * 1000:+.1f} mm, noise {res['std'] * 1000:.1f} mm")
            if key in (ord("c"), ord("q")) or (not win.enabled and len(samples) >= 8):
                break
    win.close()
    summarize(samples)


if __name__ == "__main__":
    main()
