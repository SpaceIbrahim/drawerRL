"""Printable, true-to-scale ArUco tags and ChArUco boards (PNG + PDF).

Print the PDF at 100 % / "actual size" (no "fit to page"), then MEASURE the
black square with a ruler and put that number in configs/vision/markers.yaml.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .dictionary import get_dictionary

MM_PER_INCH = 25.4


def _px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def marker_sheet(dictionary: str, marker_id: int, size_m: float, dpi: int = 300, label: str = "") -> np.ndarray:
    d = get_dictionary(dictionary)
    side = _px(size_m * 1000, dpi)
    tag = cv2.aruco.generateImageMarker(d, marker_id, side, borderBits=1)
    margin = _px(max(10.0, size_m * 1000 * 0.25), dpi)       # white quiet zone (>= 1 cell)
    text_h = _px(14, dpi)
    H, W = side + 2 * margin + text_h, side + 2 * margin
    img = np.full((H, W), 255, np.uint8)
    img[margin:margin + side, margin:margin + side] = tag
    # thin grey cut line around the sheet + corner ticks around the black square
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), 180, 1)
    tick = _px(3, dpi)
    for (x, y) in [(margin, margin), (margin + side, margin), (margin, margin + side), (margin + side, margin + side)]:
        cv2.line(img, (x - tick, y), (x - tick // 3, y), 120, 1)
        cv2.line(img, (x, y - tick), (x, y - tick // 3), 120, 1)
    txt = f"{dictionary} id={marker_id}  black square={size_m * 1000:.1f} mm  {label}"
    scale = max(0.4, dpi / 300 * 0.6)
    cv2.putText(img, txt, (margin // 2, H - text_h // 3), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, 0, 1, cv2.LINE_AA)
    return img


def charuco_board_image(cfg: dict, dpi: int = 300, margin_mm: float = 10.0) -> np.ndarray:
    d = get_dictionary(cfg["dictionary"])
    board = cv2.aruco.CharucoBoard((cfg["squares_x"], cfg["squares_y"]), cfg["square_size"], cfg["marker_size"], d)
    w_mm = cfg["squares_x"] * cfg["square_size"] * 1000
    h_mm = cfg["squares_y"] * cfg["square_size"] * 1000
    m = _px(margin_mm, dpi)
    img = board.generateImage((_px(w_mm, dpi) + 2 * m, _px(h_mm, dpi) + 2 * m), marginSize=m, borderBits=1)
    cv2.putText(img, f"ChArUco {cfg['squares_x']}x{cfg['squares_y']} square={cfg['square_size'] * 1000:.1f}mm "
                f"marker={cfg['marker_size'] * 1000:.1f}mm {cfg['dictionary']}", (m, img.shape[0] - m // 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * dpi / 300, 0, 1, cv2.LINE_AA)
    return img


PAPER_MM = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "letter": (215.9, 279.4)}


def checkerboard_image(cfg: dict, dpi: int = 300) -> np.ndarray:
    """Classic black/white checkerboard: (inner_cols + 1) x (inner_rows + 1) squares."""
    sq = _px(cfg["square_size"] * 1000, dpi)
    nx, ny = int(cfg["inner_cols"]) + 1, int(cfg["inner_rows"]) + 1
    img = np.full((ny * sq, nx * sq), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[j * sq:(j + 1) * sq, i * sq:(i + 1) * sq] = 0
    return img


def board_image(cfg: dict, dpi: int = 300) -> np.ndarray:
    """The pattern named by cfg["pattern"] (charuco | checkerboard), without margins."""
    if cfg.get("pattern", "charuco") == "checkerboard":
        return checkerboard_image(cfg, dpi)
    d = get_dictionary(cfg["dictionary"])
    board = cv2.aruco.CharucoBoard((cfg["squares_x"], cfg["squares_y"]), cfg["square_size"], cfg["marker_size"], d)
    w = _px(cfg["squares_x"] * cfg["square_size"] * 1000, dpi)
    h = _px(cfg["squares_y"] * cfg["square_size"] * 1000, dpi)
    return board.generateImage((w, h), marginSize=0, borderBits=1)


# The largest page that prints unscaled on each paper: inside every printer's printable area (an exactly paper-sized
# page is shrunk to that area by most drivers, ~3-6 %; charuco_board.pdf, 265 x 195 mm, printed exact on A4).
SAFE_PAGE_MM = {"A4": (265.0, 195.0), "A3": (390.0, 275.0)}


def _check_bar(page: np.ndarray, x: int, y: int, dpi: int, label: str) -> None:
    """A 100 mm bar with 10 mm ticks at (x, y) and a label under it."""
    L = _px(100, dpi)
    cv2.line(page, (x, y), (x + L, y), 0, max(1, dpi // 150))
    for k in range(11):
        xx = x + _px(10 * k, dpi)
        cv2.line(page, (xx, y - _px(2 if k % 5 else 4, dpi)), (xx, y), 0, max(1, dpi // 300))
    sc = 0.5 * dpi / 300
    cv2.putText(page, "100 mm - print at 100 % / actual size", (x, y + _px(5, dpi)), cv2.FONT_HERSHEY_SIMPLEX, sc, 0,
                1, cv2.LINE_AA)
    cv2.putText(page, label, (x, y + _px(10, dpi)), cv2.FONT_HERSHEY_SIMPLEX, sc, 0, 1, cv2.LINE_AA)


def on_page(pattern: np.ndarray, paper: str, dpi: int, label: str) -> np.ndarray:
    """The pattern with a 10 mm white margin and a 100 mm check bar under it; the page is only as big as that (like
    charuco_board.pdf) and must fit SAFE_PAGE_MM[paper] (either orientation)."""
    m, bar = _px(10, dpi), _px(20, dpi)
    ph, pw = pattern.shape
    W = max(pw, _px(110, dpi)) + 2 * m
    H = ph + 2 * m + bar
    sw, sh = (_px(v, dpi) for v in SAFE_PAGE_MM[paper])
    if not ((W <= sw and H <= sh) or (W <= sh and H <= sw)):
        raise ValueError(f"{label}: page {W / dpi * 25.4:.0f} x {H / dpi * 25.4:.0f} mm is larger than the unscaled "
                         f"area of {paper} ({SAFE_PAGE_MM[paper][0]:.0f} x {SAFE_PAGE_MM[paper][1]:.0f} mm)")
    page = np.full((H, W), 255, np.uint8)
    x0 = (W - pw) // 2
    page[m:m + ph, x0:x0 + pw] = pattern
    _check_bar(page, m, m + ph + _px(8, dpi), dpi, label)
    return page


def tag_sheets(tags: list[np.ndarray], dpi: int, paper: str = "A4", gap_mm: float = 3.0) -> list[np.ndarray]:
    """Pack tag images (marker_sheet output, already with quiet zone and cut line) onto pages that print unscaled
    (SAFE_PAGE_MM), each with a 100 mm check bar.  Shelf packing, largest first."""
    m, bar, gap = _px(10, dpi), _px(20, dpi), _px(gap_mm, dpi)
    sw, sh = (_px(v, dpi) for v in SAFE_PAGE_MM[paper])
    items = sorted(tags, key=lambda t: -t.shape[0])
    pages, cur = [], []                          # cur: list of rows, a row = list of images

    def size(rows):
        w = max([sum(t.shape[1] for t in r) + gap * (len(r) - 1) for r in rows] + [_px(110, dpi)])
        h = sum(max(t.shape[0] for t in r) for r in rows) + gap * (len(rows) - 1)
        return w + 2 * m, h + 2 * m + bar

    def fits(rows):
        w, h = size(rows)
        return (w <= sw and h <= sh) or (w <= sh and h <= sw)

    for t in items:
        if cur and fits(cur[:-1] + [cur[-1] + [t]]):
            cur[-1].append(t)
        elif cur and fits(cur + [[t]]):
            cur.append([t])
        else:
            if cur:
                pages.append(cur)
            cur = [[t]]
            if not fits(cur):
                raise ValueError("a tag is larger than the printable page")
    if cur:
        pages.append(cur)
    out = []
    for rows in pages:
        W, H = size(rows)
        page = np.full((H, W), 255, np.uint8)
        y = m
        for r in rows:
            x = m
            for t in r:
                page[y:y + t.shape[0], x:x + t.shape[1]] = t
                x += t.shape[1] + gap
            y += max(t.shape[0] for t in r) + gap
        _check_bar(page, m, y - gap + _px(8, dpi), dpi, "cut along the grey lines; measure each black square")
        out.append(page)
    return out


def save_printable(img: np.ndarray, path: Path, dpi: int) -> list[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    pil = Image.fromarray(img)
    png, pdf = path.with_suffix(".png"), path.with_suffix(".pdf")
    pil.save(png, dpi=(dpi, dpi))
    pil.convert("RGB").save(pdf, "PDF", resolution=float(dpi))
    return [png, pdf]
