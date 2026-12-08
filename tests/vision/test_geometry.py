import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from drawer_vision.geometry import Transform, average_transforms, kabsch, look_at, rotation_angle_deg, tag_pose_from_cfg


def rand_T(rng):
    return Transform(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-1, 1, 3))


def test_compose_inverse():
    rng = np.random.default_rng(0)
    A, B = rand_T(rng), rand_T(rng)
    p = rng.normal(size=3)
    assert np.allclose((A @ B) @ p, A @ (B @ p))
    assert np.allclose((A @ A.inv()).matrix(), np.eye(4))


def test_dict_roundtrip():
    T = rand_T(np.random.default_rng(1))
    T2 = Transform.from_dict(T.to_dict())
    assert np.allclose(T.matrix(), T2.matrix())


def test_kabsch_recovers_transform():
    rng = np.random.default_rng(2)
    T = rand_T(rng)
    P = rng.uniform(-0.5, 0.5, (6, 3))
    assert np.allclose(kabsch(P, T @ P).matrix(), T.matrix(), atol=1e-9)


def test_average_transforms():
    T = rand_T(np.random.default_rng(3))
    noisy = [Transform(Rotation.from_rotvec(np.random.default_rng(i).normal(0, 0.01, 3)).as_matrix() @ T.R, T.t)
             for i in range(50)]
    m = average_transforms(noisy)
    assert rotation_angle_deg(m.R, T.R) < 0.3


def test_look_at_points_camera_z_at_target():
    T = look_at([1, 1, 1], [0, 0, 0])
    z = T.R[:, 2]
    assert np.allclose(z, -np.ones(3) / np.sqrt(3))
    assert np.isclose(np.linalg.det(T.R), 1)


@pytest.mark.parametrize("o,z", [("facing_out", [-1, 0, 0]), ("facing_up", [0, 0, 1])])
def test_tag_orientations_right_handed(o, z):
    T = tag_pose_from_cfg({"position": [0, 0, 0], "orientation": o})
    assert np.isclose(np.linalg.det(T.R), 1)
    assert np.allclose(T.R[:, 2], z)
