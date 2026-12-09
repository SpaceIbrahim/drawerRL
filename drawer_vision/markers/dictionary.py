"""ArUco dictionary / detector-parameter helpers."""
from __future__ import annotations

import cv2

_REFINE = {
    "NONE": cv2.aruco.CORNER_REFINE_NONE,
    "SUBPIX": cv2.aruco.CORNER_REFINE_SUBPIX,
    "CONTOUR": cv2.aruco.CORNER_REFINE_CONTOUR,
    "APRILTAG": cv2.aruco.CORNER_REFINE_APRILTAG,
}


def get_dictionary(name: str):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"unknown ArUco dictionary '{name}'")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_detector_params(dcfg: dict | None) -> "cv2.aruco.DetectorParameters":
    p = cv2.aruco.DetectorParameters()
    dcfg = dcfg or {}
    p.cornerRefinementMethod = _REFINE[dcfg.get("corner_refinement", "SUBPIX")]
    p.minMarkerPerimeterRate = float(dcfg.get("min_marker_perimeter_rate", 0.03))
    p.adaptiveThreshWinSizeMax = int(dcfg.get("adaptive_thresh_win_size_max", 23))
    p.cornerRefinementWinSize = int(dcfg.get("corner_refinement_win_size", 5))
    p.cornerRefinementMaxIterations = int(dcfg.get("corner_refinement_max_iterations", 50))
    return p
