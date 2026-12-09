"""Tiny OpenCV window helper that degrades gracefully on headless machines."""
from __future__ import annotations

import os

import cv2


class Window:
    def __init__(self, name: str, enabled: bool = True, max_width: int = 1600):
        self.name = name
        self.max_width = max_width
        self.enabled = enabled and bool(os.environ.get("DISPLAY") or os.name == "nt")
        if self.enabled:
            try:
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            except cv2.error:
                self.enabled = False

    def show(self, img, wait_ms: int = 1) -> int:
        """Show an image; returns the pressed key code (-1 if none / headless)."""
        if not self.enabled:
            return -1
        if img.shape[1] > self.max_width:
            s = self.max_width / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s)
        cv2.imshow(self.name, img)
        return cv2.waitKey(wait_ms) & 0xFF

    def close(self):
        if self.enabled:
            cv2.destroyWindow(self.name)


def ask(prompt: str, default: str = "") -> str:
    try:
        r = input(f"{prompt} " + (f"[{default}] " if default else ""))
    except EOFError:
        return default
    return r.strip() or default


def confirm(prompt: str, default: bool = True) -> bool:
    r = ask(prompt + (" (Y/n)" if default else " (y/N)")).lower()
    return default if not r else r.startswith("y")
