"""Type the tool pose shown in the Kinova Web App (no Kortex API needed)."""
from __future__ import annotations

import time

import numpy as np

from .base import RobotState, RobotStateProvider
from .kortex import kortex_pose_to_transform


class ManualStateProvider(RobotStateProvider):
    def connect(self):
        print("[manual robot] you will be asked to type the TCP pose from the Kinova Web App "
              "(Cartesian: X Y Z in metres, θx θy θz in degrees).")

    def disconnect(self):
        pass

    def get_state(self) -> RobotState:
        while True:
            raw = input("  pose 'x y z theta_x theta_y theta_z' > ").replace(",", " ").split()
            try:
                vals = [float(v) for v in raw]
                if len(vals) == 6:
                    break
            except ValueError:
                pass
            print("  need 6 numbers")
        return RobotState(np.full(6, np.nan), np.zeros(6), float("nan"), kortex_pose_to_transform(*vals), time.time())
