import cv2
import numpy as np
import pytest
from conftest import look_at_camera

from tennis8.camera import CameraTrack, Lens, calibrate, fit_to_lines, fit_track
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


def _court_image(cam, lens) -> np.ndarray:
    """Painted court lines as a wide-angle lens would show them: white on dark green."""
    from tennis8.court import LINES

    img = np.full((cam.height, cam.width, 3), (40, 110, 40), np.uint8)
    s = np.linspace(0, 1, 200)[:, None]
    for a, b in LINES:
        ground = np.column_stack([np.add(a, s * np.subtract(b, a)), np.zeros(len(s))])
        cv2.polylines(img, [lens.distort(cam.project(ground)).round().astype(np.int32)], False, (255, 255, 255), 3)
    return img


def test_lens_round_trip():
    lens = Lens(-0.27, 0.04, 1300.0, 1920, 1080)
    uv = np.array([[0.0, 0.0], [1919.0, 1079.0], [960.0, 540.0], [100.0, 800.0], [np.nan, np.nan]])
    back = lens.distort(lens.undistort(uv))
    np.testing.assert_allclose(back[:4], uv[:4], atol=0.01)
    assert np.isnan(back[4]).all()
    far = lens.distort(np.array([[20000.0, 540.0]]))[0]  # way off-frame: stays off-frame, no blow-up
    assert 1920 < far[0] < 1e5


def test_fits_fixed_wide_angle_camera_to_lines():
    """The near baseline bows; rough corners plus the paint recover the lens and the camera."""
    from tennis8.detect_court import line_distance

    cam = look_at_camera((0.1, -17.9, 3.75), (0.0, 2.0, 0.0), f=1300.0)
    lens = Lens(-0.27, 0.04, 1300.0, 1920, 1080)
    corners = lens.distort(cam.project(KEYPOINTS_3D)) + np.random.default_rng(0).normal(0, 4.0, (14, 2))
    corners[[8, 9, 12]] = np.nan  # hidden behind the net tape from this height
    fitted, fitted_lens, line_px = fit_to_lines(line_distance(_court_image(cam, lens)), corners)
    assert line_px < 1.5
    assert abs(fitted_lens.k1 - lens.k1) < 0.04
    assert np.linalg.norm(fitted.centre - cam.centre) < 0.3
    grid = np.array([[x, y, 0.0] for x in (-5.0, 0.0, 5.0) for y in (-11.0, -6.0, 0.0, 6.0, 11.0)])
    err = np.linalg.norm(fitted_lens.distort(fitted.project(grid)) - lens.distort(cam.project(grid)), axis=1)
    # The lines alone leave focal length, distance and k1 trading off with the lines still matched; the
    # rough corners settle that only to about their own accuracy, so points between the lines move a little.
    assert err.max() < 4.0


def test_scene_round_trip_keeps_lens(broadcast_camera):
    from tennis8.detect_court import Scene

    lens = Lens(-0.27, 0.04, 2800.0, 1920, 1080)
    scene = Scene(0, 10, broadcast_camera.project(KEYPOINTS_3D), broadcast_camera,
                  CameraTrack.static(broadcast_camera, 0, 10), None, lens)
    back = Scene.from_dict(scene.to_dict())
    assert back.lens == lens


def test_ball_on_the_court_alongside_is_not_ours():
    from tennis8.detect_court import on_our_court

    cam = look_at_camera((0.1, -17.9, 3.75), (0.0, 2.0, 0.0), f=1300.0)
    ours = np.array([[0.0, 5.0, 1.0], [-4.0, -8.0, 0.0], [6.5, -3.0, 1.0], [5.0, 8.0, 4.5], [0.0, 10.0, 7.0]])
    alongside = np.array([[14.0, 5.0, 0.0], [15.0, -8.0, 0.5], [-14.0, 0.0, 1.0], [13.0, 12.0, 0.0]])
    assert on_our_court(cam, cam.project(ours)).all()
    assert not on_our_court(cam, cam.project(alongside)).any()
