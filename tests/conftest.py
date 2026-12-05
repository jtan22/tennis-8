import numpy as np
import pytest

from tennis8.camera import Camera


def look_at_camera(centre, target, f=2800.0, width=1920, height=1080) -> Camera:
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    forward = target - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])  # camera axes: x right, y down, z forward
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    return Camera(K, R, -R @ centre, width, height)


@pytest.fixture
def broadcast_camera() -> Camera:
    """Roughly the main broadcast view: behind and above the near baseline."""
    return look_at_camera((0.3, -32.0, 8.0), (0.0, 0.0, 0.0))
