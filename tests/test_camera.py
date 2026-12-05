import numpy as np

from tennis8.camera import calibrate
from tennis8.court import KEYPOINTS_3D


def test_recovers_camera_from_noisy_keypoints(broadcast_camera):
    rng = np.random.default_rng(0)
    pts = broadcast_camera.project(KEYPOINTS_3D) + rng.normal(0, 1.0, (14, 2))
    cam = calibrate(pts, 1920, 1080)
    assert cam is not None
    assert abs(cam.K[0, 0] - 2800) / 2800 < 0.05
    assert np.linalg.norm(cam.centre - broadcast_camera.centre) < 1.0
    assert cam.rms_px < 2.0


def test_tolerates_missing_and_wrong_keypoints(broadcast_camera):
    pts = broadcast_camera.project(KEYPOINTS_3D)
    pts[[2, 9]] = np.nan
    pts[5] += (60, -40)  # a misdetection
    cam = calibrate(pts, 1920, 1080)
    assert cam is not None
    assert np.linalg.norm(cam.centre - broadcast_camera.centre) < 1.0


def test_ground_round_trip(broadcast_camera):
    ground = np.array([[1.0, 5.0, 0.0], [-3.0, -10.0, 0.0]])
    back = broadcast_camera.image_to_ground(broadcast_camera.project(ground))
    np.testing.assert_allclose(back, ground, atol=1e-6)


def test_too_few_points():
    assert calibrate(np.full((14, 2), np.nan), 1920, 1080) is None
