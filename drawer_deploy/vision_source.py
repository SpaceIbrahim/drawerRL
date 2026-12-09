"""The camera as the deploy loop's drawer source -- shared by scripts/real/run_real.py (our policies) and
scripts/real/run_partner.py (the partner's policy, ``--drawer-source vision``).

* ``make_vision_source``  the real ZED: the vision pipeline + the checks run_real.py refuses to start without
                          (camera calibration, closed-drawer reference, provenance).
* ``sim_vision_pipeline`` the simulated ZED attached to a running simulator (the env must have been built with
                          ``drawer_vision.camera.mujoco_sim.add_vision_assets``), with a deliberate calibration error,
                          for dry runs of the whole camera path.
"""
from __future__ import annotations

import numpy as np


def make_vision_source(env_cfg: dict, vision_set=()):
    """(ThreadedVisionDrawerSource, VisionPipeline, problems).  ``problems`` non-empty = do not run on the real arm."""
    from drawer_vision.config import load_vision_config
    from drawer_vision.pipeline import VisionPipeline

    from .drawer_source import ThreadedVisionDrawerSource
    vcfg = load_vision_config(overrides=list(vision_set))
    vcfg["env"] = env_cfg
    pipe = VisionPipeline(vcfg)
    problems = []
    if pipe.T_base_cam_fixed is None:
        problems.append(f"no camera calibration ({vcfg['pipeline']['extrinsics_file']}): "
                        "run scripts/vision/auto_hand_eye.py (see the README)")
    if pipe.scene_state is None:
        problems.append(f"no closed-drawer reference ({vcfg['pipeline']['scene_state_file']}): "
                        "run scripts/vision/setup_scene.py")
    if pipe.T_base_cam_fixed is not None and pipe.scene_state is not None:
        probs, warns = pipe.check_provenance()
        problems += probs
        for w in warns:
            print("  vision warning:", w)
    return ThreadedVisionDrawerSource(pipe), pipe, problems


def sim_vision_pipeline(env, env_cfg: dict, calib_err_mm: float = 3.0, calib_err_deg: float = 0.3, seed: int = 0,
                        vision_set=()):
    """The simulated ZED filming ``env`` (built with add_vision_assets) + the real pipeline, given a camera
    calibration that is off by ``calib_err_mm`` / ``calib_err_deg`` in a random direction (as scripts/real/rehearse.py)."""
    from scipy.spatial.transform import Rotation

    from drawer_vision.camera.mujoco_sim import MujocoCamera
    from drawer_vision.config import load_vision_config
    from drawer_vision.geometry import Transform
    from drawer_vision.pipeline import VisionPipeline
    vcfg = load_vision_config(overrides=list(vision_set))
    vcfg["env"] = env_cfg
    cam = MujocoCamera(vcfg, env=env, seed=seed)
    rng = np.random.default_rng(seed)
    T = cam.T_base_cam_true
    d = rng.normal(size=3)
    d *= calib_err_mm / 1000 / np.linalg.norm(d)
    rv = rng.normal(size=3)
    rv *= np.radians(calib_err_deg) / np.linalg.norm(rv)
    T_err = Transform(Rotation.from_rotvec(rv).as_matrix() @ T.R, T.t + d)
    return VisionPipeline(vcfg, camera=cam, extrinsics=T_err, load_files=False)


def vision_spec_hook(env_cfg: dict, vision_set=()):
    """``spec_hook`` that adds the tags and the simulated ZED to a simulator's scene."""
    from drawer_vision.camera.mujoco_sim import add_vision_assets
    from drawer_vision.config import load_vision_config
    vcfg = load_vision_config(overrides=list(vision_set))
    vcfg["env"] = env_cfg
    return lambda spec: add_vision_assets(spec, vcfg)
