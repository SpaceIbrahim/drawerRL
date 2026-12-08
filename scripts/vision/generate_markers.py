"""Generate printable, true-to-scale tags for every marker in markers.yaml plus the ChArUco board.

    python scripts/vision/generate_markers.py              # -> printables/*.pdf / *.png
    python scripts/vision/generate_markers.py --dpi 600

Print at 100 % ("actual size"), then measure each black square and update
markers.yaml if it differs from the nominal size.
"""
from _common import ROOT, base_parser, load_cfg

from drawer_vision.markers.generate import (board_image, charuco_board_image, marker_sheet, on_page,  # noqa: I001
                                           save_printable, tag_sheets)
from drawer_vision.markers.layout import MarkerLayout


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--out", default=str(ROOT / "printables"))
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    vcfg = load_cfg(args)
    L = MarkerLayout.from_config(vcfg)
    from pathlib import Path
    out = Path(args.out)
    specs = list(L.drawer_tags) + list(L.cabinet_tags) + list(L.base) + ([L.gripper] if L.gripper else [])
    # Every page is sized to print UNSCALED (inside the printable area of A4), like charuco_board.pdf: a page exactly
    # paper-sized gets shrunk by the printer, and a tiny one gets enlarged by "fit to page" (2026-11-24).
    for k, page in enumerate(tag_sheets([marker_sheet(L.dictionary, sp.id, sp.size, args.dpi, label=sp.name)
                                         for sp in specs], args.dpi), 1):
        for p in save_printable(page, out / f"tags_sheet{k}", args.dpi):
            print("wrote", p)
    board = charuco_board_image(vcfg["calibration"]["charuco"], args.dpi)
    for p in save_printable(board, out / "charuco_board", args.dpi):       # the A4 ChArUco board (verified exact)
        print("wrote", p)
    cal = vcfg["calibration"]
    for key, name in (("charuco_a3", "calib_charuco_A3paper"), ("checkerboard", "calib_checkerboard_A4")):
        c = cal.get(key)
        if not c:
            continue
        if c.get("pattern", "charuco") == "checkerboard":
            label = (f"checkerboard {c['inner_cols']}x{c['inner_rows']} inner corners, square "
                     f"{c['square_size'] * 1000:.1f} mm  (--pattern {key})")
        else:
            label = (f"ChArUco {c['squares_x']}x{c['squares_y']} square {c['square_size'] * 1000:.1f} mm "
                     f"marker {c['marker_size'] * 1000:.1f} mm {c['dictionary']}  (--pattern {key}, A3 paper)")
        page = on_page(board_image(c, args.dpi), c.get("paper", "A4"), args.dpi, label)
        for p in save_printable(page, out / name, args.dpi):
            print("wrote", p)
    if not L.cabinet:
        print("note: cabinet tag disabled in markers.yaml (enable it for bump-robust opening measurement)")


if __name__ == "__main__":
    main()
