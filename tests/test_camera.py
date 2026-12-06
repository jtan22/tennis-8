import numpy as np
import pytest
from conftest import look_at_camera

from tennis8.camera import CameraTrack, calibrate, fit_track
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


def _panning_cameras(n=60):
    """Fixed head at the broadcast position; the camera pans 6 m right and zooms in a little."""
    return [look_at_camera((0.3, -32.0, 8.0), (6.0 * i / (n - 1), 0.0, 0.0), f=2800 + 200 * i / (n - 1))
            for i in range(n)]


@pytest.mark.filterwarnings("ignore:All-NaN slice")
def test_track_follows_a_pan_and_zoom():
    cams = _panning_cameras()
    rng = np.random.default_rng(0)
    kps = np.stack([c.project(KEYPOINTS_3D) for c in cams]) + rng.normal(0, 1.5, (len(cams), 14, 2))
    kps[:, [3, 8]] = np.nan  # never detected
    kps[10, 5] += (80, 30)  # a misdetection
    kps[30:34] = np.nan  # no court found for a few frames
    shot = calibrate(np.nanmedian(kps, axis=0), 1920, 1080)
    assert shot is not None
    track = fit_track(kps, shot, start=100)
    assert np.linalg.norm(track.centre - cams[0].centre) < 0.5
    grid = np.array([[x, y, 0.0] for x in (-5.5, 0.0, 5.5) for y in (-11.9, -6.4, 0.0, 6.4, 11.9)])
    for i, cam in enumerate(cams):
        err = np.linalg.norm(track.project(grid, 100 + i) - cam.project(grid), axis=1)
        assert err.max() < 3.0, (i, err.max())
    # The shot camera alone would be far off at the ends of the pan.
    assert np.linalg.norm(shot.project(grid) - cams[0].project(grid), axis=1).max() > 50


def test_track_round_trip_and_static(broadcast_camera):
    track = CameraTrack.static(broadcast_camera, 5, 3)
    back = CameraTrack.from_dict(track.to_dict())
    X = np.array([[1.0, 2.0, 1.0]])
    np.testing.assert_allclose(back.project(X, 6), broadcast_camera.project(X), atol=1e-6)
    np.testing.assert_allclose(back.P([5, 7])[1], broadcast_camera.P, atol=1e-6)
    np.testing.assert_allclose(back.at(0).project(X), broadcast_camera.project(X), atol=1e-6)  # clamps
