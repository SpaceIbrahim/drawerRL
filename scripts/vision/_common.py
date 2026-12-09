"""Shared bits for the vision command-line tools."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drawer_vision.config import load_vision_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--source", default=None, help="override camera.source (zed | uvc | replay | mujoco)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. markers.drawer.0.size=0.068")
    ap.add_argument("--no-gui", action="store_true", help="do not open OpenCV windows")
    return ap


def load_cfg(args) -> dict:
    ov = list(args.set)
    if args.source:
        ov.append(f"camera.source={args.source}")
    return load_vision_config(overrides=ov)
