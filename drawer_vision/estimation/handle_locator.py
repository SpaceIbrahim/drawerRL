"""Find the real handle in the ZED depth map (v9) and compare it with the handle model.

The policy reaches for the handle position the camera reports, which is (cabinet pose) x (closed handle offset from
drawer.yaml).  On 2026-11-19 that offset was wrong twice: the real bar is ~15-16 cm long (model 10.5 cm) and the camera
put the handle 0.45 cm high (the hand then held the bar 1.3 cm above the estimate and lifted the drawer).  With the
cabinet pose known, the handle is simply what sticks out of the drawer face: points 0.8-5 cm in front of it, inside the
face rectangle.  Their extent gives the bar length, their front surface the standoff, their centre the handle centre.

Thin bars are the hardest case for stereo depth (edges smear), so average many frames and treat the result as a check
of drawer.yaml / markers.yaml (or a correction stored in the scene state), not as ground truth.
"""
from __future__ import annotations

import numpy as np

from .scene_model import CabinetModel, backproject, project


def locate_handle(depth, intr, T_base_cam, T_base_cab, model: CabinetModel, band=(0.008, 0.05),
                  step: float = 0.002, scale: float = 1.0, bias: float = 0.0) -> dict | None:
    """One frame, drawer CLOSED.  Returns the handle in the cabinet frame:
    {"center_cab", "length", "standoff", "n"} or None.
    ``scale`` / ``bias``: ZED depth scale and closed-face bias from ``scene_state.extra``."""
    if depth is None:
        return None
    ft = model.ft
    # sample the face rectangle around the expected handle densely (cabinet frame), on the face plane
    ys = np.arange(-model.front_w / 2 + 0.01, model.front_w / 2 - 0.01, step)
    zs = np.arange(model.front_z[0] + 0.01, model.front_z[1] - 0.01, step)
    Y, Z = np.meshgrid(ys, zs)
    P = np.column_stack([np.full(Y.size, -ft - 0.02), Y.ravel(), Z.ravel()])   # 2 cm in front of the face
    T_cam_cab = T_base_cam.inv() @ T_base_cab
    Pc = T_cam_cab @ P
    uv = np.unique(np.round(project(intr, Pc[Pc[:, 2] > 0.1])).astype(int), axis=0)
    H, W = depth.shape
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    z = depth[uv[:, 1], uv[:, 0]]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 50:
        return None
    Q = T_cam_cab.inv() @ backproject(intr, uv[ok], z[ok] / float(scale or 1.0))
    d_front = -(Q[:, 0] + ft) - float(bias or 0.0)              # distance in front of the face (m)
    inside = (np.abs(Q[:, 1]) < model.front_w / 2 - 0.005) & (Q[:, 2] > model.front_z[0]) & (Q[:, 2] < model.front_z[1])
    sel = inside & (d_front > band[0]) & (d_front < band[1])
    if sel.sum() < 20:
        return None
    S = Q[sel]
    zc = float(np.median(S[:, 2]))
    S = S[np.abs(S[:, 2] - zc) < 0.03]                          # one horizontal object around the bar height
    if len(S) < 20:
        return None
    y_lo, y_hi = np.percentile(S[:, 1], [2, 98])
    front = -(np.percentile(S[:, 0], 5) + ft) - float(bias or 0.0)   # the most protruding surface (robust)
    return {"center_cab": np.array([float(np.median(S[:, 0])) + float(bias or 0.0), float((y_lo + y_hi) / 2), zc]),
            "length": float(y_hi - y_lo), "standoff": float(front), "n": int(len(S))}


def summarize(fits: list[dict], model: CabinetModel) -> dict:
    """Median over frames, compared with the model (mm)."""
    C = np.array([f["center_cab"] for f in fits])
    c = np.median(C, axis=0)
    L = float(np.median([f["length"] for f in fits]))
    so = float(np.median([f["standoff"] for f in fits]))
    hc = model.handle_closed
    return {"frames": len(fits),
            "center_cab_m": np.round(c, 4).tolist(),
            "model_center_cab_m": np.round(hc, 4).tolist(),
            "height_offset_mm": round((c[2] - hc[2]) * 1000, 1),
            "sideways_offset_mm": round((c[1] - hc[1]) * 1000, 1),
            "length_mm": round(L * 1000, 1), "model_length_mm": round(model.handle_len * 1000, 1),
            "standoff_mm": round(so * 1000, 1), "model_standoff_mm": round(model.standoff * 1000, 1),
            "spread_mm": round(float(np.max(np.std(C, axis=0))) * 1000, 1)}
