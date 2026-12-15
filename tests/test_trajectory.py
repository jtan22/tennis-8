from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from tennis8.camera import CameraTrack
from tennis8.trajectory import (
    BF,
    EVENTS,
    HF,
    HN,
    MISS,
    STATES,
    Segment,
    _accel,
    _island_frames,
    _rally_path,
    _reach_score,
    _start_emissions,
    choose_observations,
    label_breaks,
    launch_speed,
    move_tails_to_hits,
    reconstruct,
)

FPS = 25.0


def simulate_shot(p0, v0, n_frames, restitution=0.75, lift=0.0, fps=FPS):
    """Ball under the pipeline's flight model (gravity, drag, spin as a lift coefficient), integrated
    finely; returns (positions, first bounce frame as a float)."""
    steps = 40
    dt = 1 / fps / steps
    p, v = np.array(p0, float), np.array(v0, float)
    out, bounce = [], None
    for frame in range(n_frames):
        out.append(p.copy())
        for s in range(steps):
            acc = np.array(_accel(*v, lift))
            v = v + acc * dt
            p = p + v * dt
            if p[2] < 0 and v[2] < 0:
                p[2] = -p[2]
                v[2] = -restitution * v[2]
                v[:2] *= 0.8
                if bounce is None:
                    bounce = frame + (s + 1) / steps
    return np.array(out), bounce


@pytest.mark.parametrize("fps", [FPS, 59.94])  # broadcast, and the user's own 60 fps camera
def test_recovers_heights_and_bounce(broadcast_camera, fps):
    # Far player hits from 1 m high, ball lands near the near service line and kicks up.
    n = round(36 * fps / FPS)
    X, bounce = simulate_shot((1.0, 11.0, 1.0), (-1.0, -22.0, 3.0), n, fps=fps)
    assert bounce is not None
    uv = broadcast_camera.project(X)
    rng = np.random.default_rng(1)
    obs = uv + rng.normal(0, 1.5, uv.shape)
    obs[rng.choice(n, round(n * 7 / 36), replace=False)] = np.nan  # detector misses

    flights, events = reconstruct(obs, broadcast_camera, fps)
    assert [e.kind for e in events] == ["bounce"]
    assert abs(events[0].frame - bounce) < 1.0 * fps / FPS
    true_bounce_xy = X[int(bounce), :2]
    assert np.linalg.norm(events[0].position[:2] - true_bounce_xy) < 0.8

    for fl in flights:
        frames = np.arange(fl.first, fl.last + 1)
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.3


@pytest.mark.parametrize("fps", [FPS, 59.94])
def test_return_is_a_hit_and_prior_bounce_is_a_bounce(broadcast_camera, fps):
    # Ball comes in from the far side, near player returns it at ~1 m.
    X1, _ = simulate_shot((0.0, 11.0, 1.2), (0.0, -24.0, 4.0), round(60 * fps / FPS), fps=fps)
    hit_frame = int(np.argmin(np.abs(X1[:, 1] + 11.0)))  # reaches the near baseline
    X2, _ = simulate_shot(X1[hit_frame], (0.5, 22.0, 4.5), round(20 * fps / FPS), fps=fps)
    X = np.vstack([X1[:hit_frame], X2])
    uv = broadcast_camera.project(X)
    # A 1.85 m tall, 0.7 m wide player standing just right of the ball at the hit.
    foot = X1[hit_frame] * (1, 1, 0) + (0.5, -0.2, 0)
    corners = broadcast_camera.project(
        np.array([foot + (-0.35, 0, 0), foot + (0.35, 0, 0), foot + (-0.35, 0, 1.85), foot + (0.35, 0, 1.85)])
    )
    (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
    players = pd.DataFrame(
        [(f, "near", 1, x1, y1, x2, y2, foot[0], foot[1]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    flights, events = reconstruct(uv, broadcast_camera, fps, players)
    assert [(e.kind, e.player) for e in events] == [("bounce", None), ("hit", "near")]
    hit = events[1]
    assert abs(hit.frame - hit_frame) < 1.5 * fps / FPS
    assert np.linalg.norm(hit.position - X1[hit_frame]) < 0.5
    # Arcs with an anchor (bounce or hit) at both ends are tight. The first arc starts mid-flight with
    # nothing to pin its start, so only its anchored end is checked.
    for fl in flights[1:]:
        frames = np.arange(fl.first, fl.last + 1)
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.3
    end = np.arange(flights[0].last - round(5 * fps / FPS), flights[0].last + 1)
    assert np.abs(flights[0].position(end)[:, 2] - X[end, 2]).max() < 0.3


def test_outliers_and_static_blobs_are_ignored(broadcast_camera):
    X, _ = simulate_shot((0.0, -11.5, 1.2), (0.5, 25.0, 4.0), 30)
    uv = broadcast_camera.project(X)
    rows = [(f, *uv[f], 10, 200.0) for f in range(30)]
    rows += [(f, 1026.0, 235.0, 10, 200.0) for f in range(0, 30, 2)]  # static logo blob
    rows += [(7, 300.0, 900.0, 10, 200.0), (19, 1600.0, 100.0, 10, 200.0)]  # stray detections
    cands = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
    obs = choose_observations(cands, 30, FPS)
    np.testing.assert_allclose(obs, uv, atol=1e-6)



def test_racket_tracklet_does_not_take_the_ball(broadcast_camera):
    # A racket head is tracked from 8 frames before the ball appears, then passes close to the ball's
    # path. The longer tracklet must not take the ball's detections.
    X, _ = simulate_shot((0.0, 11.0, 1.0), (-1.0, -20.0, 2.0), 20)
    uv = broadcast_camera.project(X)
    rows = [(f + 8, *uv[f], 10, 200.0) for f in range(20)]
    rows += [(f, uv[0, 0] + 92 - 4 * f, uv[0, 1] - 64 + 3 * f, 10, 200.0) for f in range(14)]
    cands = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
    obs = choose_observations(cands, 28, FPS)
    np.testing.assert_allclose(obs[8:], uv, atol=1e-6)


def test_hit_hidden_from_view_is_found(broadcast_camera):
    # Like a hit behind the player: the ball is unseen for 0.4 s around the near player's return, and a
    # racket-like blob is detected in that gap. The hit must still be found, and the unseen stretch must
    # not be bridged by an implausibly fast flight.
    X1, bounce = simulate_shot((0.0, 11.0, 1.2), (0.0, -24.0, 4.0), 60)
    assert bounce is not None
    hit_frame = int(bounce) + 12  # the bounce is seen; the player takes the ball well after it
    X2, _ = simulate_shot(X1[hit_frame], (0.5, 22.0, 4.5), 25)
    X = np.vstack([X1[:hit_frame], X2])
    uv = broadcast_camera.project(X)
    foot = X1[hit_frame] * (1, 1, 0) + (0.5, -0.2, 0)
    corners = broadcast_camera.project(
        np.array([foot + (-0.35, 0, 0), foot + (0.35, 0, 0), foot + (-0.35, 0, 1.85), foot + (0.35, 0, 1.85)])
    )
    (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
    players = pd.DataFrame(
        [(f, "near", 1, x1, y1, x2, y2, foot[0], foot[1]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    obs = uv.copy()
    obs[hit_frame - 4 : hit_frame + 6] = np.nan
    for i, f in enumerate(range(hit_frame + 1, hit_frame + 5)):  # racket head swinging up beside the player
        obs[f] = (x2 + 40 + 10 * i, y1 - 50 - 25 * i)

    flights, events = reconstruct(obs, broadcast_camera, FPS, players)
    assert [(e.kind, e.player) for e in events] == [("bounce", None), ("hit", "near")]
    hit = events[1]
    assert abs(hit.frame - hit_frame) < 2.0
    assert np.linalg.norm(hit.position - X1[hit_frame]) < 0.8
    true_speed = max(np.linalg.norm(np.diff(X1[:hit_frame], axis=0), axis=1).max(),
                     np.linalg.norm(np.diff(X2, axis=0), axis=1).max()) * FPS
    for fl in flights:
        _, V = fl.state(np.arange(fl.first, fl.last + 1))
        assert np.linalg.norm(V, axis=1).max() < 1.2 * true_speed


def test_split_without_bounce_is_not_an_event(broadcast_camera):
    # The segmentation can split a flight where nothing happened (here at frame 6/7, well before the
    # bounce at 22.9). With no drop in on-screen vertical speed the split must not become a bounce,
    # and the flight must carry on through it with the same velocity: no anchor, no jump in speed,
    # no height error.
    X, bounce = simulate_shot((0.5, -11.5, 1.0), (-0.5, 24.0, 3.5), 30)
    assert bounce is not None
    rng = np.random.default_rng(0)
    obs = broadcast_camera.project(X) + rng.normal(0, 1.5, (30, 2))
    obs[12:17] = np.nan  # unseen in mid-air

    flights, events = reconstruct(obs, broadcast_camera, FPS)
    assert all(e.kind == "bounce" and abs(e.frame - bounce) < 1.5 for e in events)
    for fl in flights:
        frames = np.arange(fl.first, min(fl.last, int(bounce)) + 1)
        if len(frames) == 0:
            continue  # after the bounce: not what this test is about
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.15
    for a, b in pairwise(flights):
        if b.t_start < bounce - 1.5:
            _, va = a.state(np.array([b.t_start]))
            assert np.linalg.norm(va[0] - b.v0) < 0.5


def test_low_ball_clears_the_net(broadcast_camera):
    # A flat ball skimming the tape (0.7 cm clearance), first seen just before the net, so that end of
    # its flight has no anchor and depth from one camera is weak: without the net constraint the fit
    # passes 0.18 m under the tape.
    from tennis8.trajectory import BALL_R, _net_crossing, net_height

    X, bounce = simulate_shot((2.5, 11.0, 1.0), (-3.0, -26.0, 2.5), 34)
    y = X[:, 1]
    true_x, true_z = np.interp(0, y[::-1], X[::-1, 0]), np.interp(0, y[::-1], X[::-1, 2])
    assert true_z - net_height(true_x) - BALL_R > 0
    rng = np.random.default_rng(0)
    obs = broadcast_camera.project(X) + rng.normal(0, 2.0, X[:, :2].shape)
    obs[: int(np.argmin(np.abs(y))) - 3] = np.nan

    flights, events = reconstruct(obs, broadcast_camera, FPS)
    assert [e.kind for e in events] == ["bounce"]
    assert bounce is not None and abs(events[0].frame - bounce) < 1.0
    crossings = [c for fl in flights if (c := _net_crossing(fl.position(np.arange(fl.first, fl.last + 1, 0.25))))
                 is not None]
    assert len(crossings) == 1
    c = crossings[0]
    assert c[2] >= net_height(c[0]) + BALL_R - 0.01
    assert abs(c[2] - true_z) < 0.1


def test_short_arc_towards_camera_after_bounce(broadcast_camera):
    # Bounce near the near service line, then only 8 frames of the ball coming at the camera: the free
    # arc fit puts those behind the camera, so without a fallback the bounce is lost.
    X, bounce = simulate_shot((0.5, 11.0, 1.0), (0.0, -24.0, 3.0), 80)
    assert bounce is not None
    X = X[: int(np.ceil(bounce)) + 8]
    obs = broadcast_camera.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))

    flights, events = reconstruct(obs, broadcast_camera, FPS)
    assert [e.kind for e in events] == ["bounce"]
    assert abs(events[0].frame - bounce) < 1.0
    # Nothing anchors the far end of the last arc; what a bounce does to the velocity holds it up.
    last = flights[-1]
    assert last.first <= int(np.ceil(bounce)) and last.last == len(X) - 1
    frames = np.arange(last.first, last.last + 1)
    assert np.abs(last.position(frames)[:, 2] - X[frames, 2]).max() < 0.3


def test_serve_at_camera_seen_only_near_its_bounce(broadcast_camera):
    # A far serve coming at the camera, seen for its last 8 frames before the bounce. The free fit puts
    # that arc behind the camera, and it starts high, so only a ground point at its end can pin it.
    X, bounce = simulate_shot((-1.0, 12.0, 2.8), (2.0, -45.0, -6.0), 60)
    assert bounce is not None
    X = X[: int(np.ceil(bounce)) + 8]
    obs = broadcast_camera.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))
    obs[: int(bounce) + 1 - 8] = np.nan

    _, events = reconstruct(obs, broadcast_camera, FPS)
    assert [e.kind for e in events] == ["bounce"]
    assert abs(events[0].frame - bounce) < 1.0
    assert np.linalg.norm(events[0].position[:2] - X[int(bounce), :2]) < 1.0


def test_bounce_under_a_panning_camera():
    # The same flight as test_recovers_heights_and_bounce, filmed while the camera pans and zooms (as the
    # main broadcast camera does to follow a wide ball). Each frame has its own camera.
    from conftest import look_at_camera

    from tennis8.camera import CameraTrack

    n = 36
    cams = [look_at_camera((0.3, -32.0, 8.0), (-4.0 * i / (n - 1), -3.0 * i / (n - 1), 0.0), f=2800 + 150 * i / (n - 1))
            for i in range(n)]
    track = CameraTrack(0, cams[0].centre, np.stack([c.R for c in cams]), np.array([c.K[0, 0] for c in cams]),
                        1920, 1080, np.zeros(n))
    X, bounce = simulate_shot((1.0, 11.0, 1.0), (-1.0, -22.0, 3.0), n)
    assert bounce is not None
    rng = np.random.default_rng(1)
    obs = np.array([c.project(x[None])[0] for c, x in zip(cams, X, strict=True)]) + rng.normal(0, 1.5, (n, 2))
    obs[rng.choice(n, 7, replace=False)] = np.nan

    flights, events = reconstruct(obs, track, FPS)
    assert [e.kind for e in events] == ["bounce"]
    assert abs(events[0].frame - bounce) < 1.0
    assert np.linalg.norm(events[0].position[:2] - X[int(bounce), :2]) < 0.8
    for fl in flights:
        frames = np.arange(fl.first, fl.last + 1)
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.3
        # A single camera for the shot puts the ball up to about 3 m off on the ground here.
        assert np.linalg.norm(fl.position(frames)[:, :2] - X[frames, :2], axis=1).max() < 1.5


def test_ball_lying_on_court_is_ignored_while_panning():
    # A spare ball lies near the near baseline while the camera pans and zooms: it slides across the
    # screen, so a still-on-screen check keeps it, and as the longest tracklet it would take every frame
    # from the ball in play. TV graphics, fixed on screen, must still be dropped too.
    from conftest import look_at_camera

    from tennis8.camera import CameraTrack

    n = 36
    cams = [look_at_camera((0.3, -32.0, 8.0), (-4.0 * i / (n - 1), -3.0 * i / (n - 1), 0.0), f=2800 + 150 * i / (n - 1))
            for i in range(n)]
    track = CameraTrack(0, cams[0].centre, np.stack([c.R for c in cams]), np.array([c.K[0, 0] for c in cams]),
                        1920, 1080, np.zeros(n))
    X, _ = simulate_shot((1.0, 11.0, 1.0), (-1.0, -22.0, 3.0), n)
    uv = np.array([c.project(x[None])[0] for c, x in zip(cams, X, strict=True)])
    lying = np.array([c.project(np.array([[2.0, -10.5, 0.033]]))[0] for c in cams])
    assert np.ptp(lying[:, 0]) > 50  # it really does move on screen
    first = 6  # the ball in play is picked up a little later, so the lying ball has the longer tracklet
    rows = [(f, *uv[f], 10, 200.0) for f in range(first, n)]
    rows += [(f, *lying[f], 10, 200.0) for f in range(n)]
    rows += [(f, 1700.0, 60.0, 10, 200.0) for f in range(n)]  # score graphic
    cands = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
    obs = choose_observations(cands, n, FPS, [track])
    assert np.isnan(obs[:first]).all()
    np.testing.assert_allclose(obs[first:], uv[first:], atol=1e-6)


def test_spin_bends_the_flight_the_right_way():
    # Same launch, three spins: topspin dips the ball into the court sooner, slice holds it up.
    landings = []
    for lift in (0.3, 0.0, -0.2):
        X, bounce = simulate_shot((0.0, 11.0, 1.0), (0.0, -24.0, 4.0), 60, lift=lift)
        assert bounce is not None
        landings.append(X[int(bounce), 1])
    assert landings[0] > landings[1] + 1.0 > landings[2] + 2.0  # y runs towards the far end


def _player_box(cam, foot, height=1.85) -> tuple[float, float, float, float]:
    corners = cam.project(np.array([foot + (-0.35, 0, 0), foot + (0.35, 0, 0), foot + (-0.35, 0, height),
                                    foot + (0.35, 0, height)]))
    (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
    return x1, y1, x2, y2


def test_heavy_topspin_rally_shot(broadcast_camera):
    # The far player hits heavy topspin; it bounces and the near player returns it. The topspin flight
    # has an event at both ends. Spin and depth trade off from one camera, so the fitted spin is not
    # checked, but without spin in the model the flight's fit is off by up to 0.5 m and 7 px (seed 2; of
    # seeds 0-3, the others pass either way, and each costs about 3 s).
    cam = broadcast_camera
    for seed in (0, 2):
        A, _ = simulate_shot((-1.0, -4.0, 1.8), (0.5, 22.0, 3.0), 40)
        far_hit = int(np.argmin(np.abs(A[:, 1] - 11.0)))
        B, _ = simulate_shot(A[far_hit], (0.3, -25.0, 3.5), 60, lift=0.3)
        near_hit = far_hit + int(np.argmin(np.abs(B[:, 1] + 11.0)))
        D, _ = simulate_shot(B[near_hit - far_hit], (0.5, 22.0, 4.5), 12)
        X = np.vstack([A[:far_hit], B[: near_hit - far_hit], D])
        far_foot = X[far_hit] * (1, 1, 0) + (0.5, 0.2, 0)
        near_foot = X[near_hit] * (1, 1, 0) + (0.5, -0.2, 0)
        players = pd.DataFrame(
            [(f, "far", 1, *_player_box(cam, far_foot), *far_foot[:2]) for f in range(len(X))]
            + [(f, "near", 2, *_player_box(cam, near_foot), *near_foot[:2]) for f in range(len(X))],
            columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
        )
        obs = cam.project(X) + np.random.default_rng(seed).normal(0, 1.5, (len(X), 2))

        flights, events = reconstruct(obs, cam, FPS, players)
        assert [(e.kind, e.player) for e in events] == [("hit", "far"), ("bounce", None), ("hit", "near")]
        topspin = flights[1]
        frames = np.arange(topspin.first, topspin.last + 1)
        assert np.abs(topspin.position(frames)[:, 2] - X[frames, 2]).max() < 0.45
        r = np.linalg.norm(cam.project(topspin.position(frames)) - obs[frames], axis=1)
        assert np.sqrt((r**2).mean()) < 3.0
        # Speed off the racket from the hit and bounce positions, not the loose fitted velocity.
        assert events[0].speed_kmh is not None
        assert abs(events[0].speed_kmh / (np.linalg.norm((0.3, -25.0, 3.5)) * 3.6) - 1) < 0.1


def test_launch_speed_undoes_drag_and_spin():
    v0 = np.array([1.0, -45.0, -5.0])
    X, bounce = simulate_shot((0.5, 11.5, 2.8), v0, 30, lift=0.2)
    assert bounce is not None
    i = int(bounce)
    landing = X[i] + (bounce - i) * (X[i + 1] - X[i])  # near enough: the ball moves ~1.5 m a frame
    landing[2] = 0.0
    speed = launch_speed(X[0], landing, bounce / FPS, FPS, lift=0.2)
    assert abs(speed / np.linalg.norm(v0) - 1) < 0.02
    # The flight's average speed reads well under what left the racket.
    assert np.linalg.norm(landing - X[0]) / (bounce / FPS) < 0.85 * np.linalg.norm(v0)



def _far_return(cam):
    """Near player's shot bounces deep on the far side; the far player hits it back 7 frames later.

    Returns positions (to the return's bounce), the bounce and hit frames.
    """
    A, bounce = simulate_shot((-1.0, -11.0, 1.0), (1.5, 24.0, 3.5), 60)
    assert bounce is not None
    hit = int(bounce) + 7
    B, landing = simulate_shot(A[hit], (-1.0, -26.0, 3.0), 30)
    assert landing is not None
    return np.vstack([A[:hit], B[: int(landing) + 1]]), int(bounce), hit


def test_detections_after_a_hit_in_a_gap_move_to_the_shot(broadcast_camera):
    # Seen on point_17: the far player's hit falls in a one-frame gap, then one detection, then a longer
    # gap. The first-pass arc into the hit took the detections after it, so the hit came out 6 frames late.
    X, bounce, hit = _far_return(broadcast_camera)
    obs = broadcast_camera.project(X)
    obs[hit] = np.nan
    obs[hit + 2 : hit + 6] = np.nan
    track = CameraTrack.static(broadcast_camera, 0, len(obs))
    into = Segment(bounce + 1, hit + 6, np.zeros(9), bounce + 1)
    shot = Segment(hit + 7, len(X) - 1, np.zeros(9), hit + 7)
    a, b = move_tails_to_hits([into, shot], [HF], obs, track, FPS)
    assert (a.end, b.start) == (hit - 1, hit + 1)


def test_detection_before_a_hit_in_a_gap_moves_back(broadcast_camera):
    # Seen on point_11: the ball is seen once rising after the bounce, then lost over the hit; the shot
    # after the hit took that detection, so the hit came out before it.
    X, _, hit = _far_return(broadcast_camera)
    obs = broadcast_camera.project(X)
    obs[hit - 5 : hit - 3] = np.nan
    obs[hit - 2 : hit + 2] = np.nan
    track = CameraTrack.static(broadcast_camera, 0, len(obs))
    segments = [Segment(0, hit - 6, np.zeros(9), 0), Segment(hit - 5, hit - 4, np.zeros(9), hit - 5, bridge=True),
                Segment(hit - 3, len(X) - 1, np.zeros(9), hit - 3)]
    _, bridge, shot = move_tails_to_hits(segments, ["bounce_far", HF], obs, track, FPS)
    assert (bridge.end, shot.start) == (hit + 1, hit + 2)


def test_racket_followed_instead_of_the_ball_is_an_island(broadcast_camera):
    # Seen on point_11: after the hit the detector followed the racket for 9 frames, a smooth arc well
    # away from the ball, and the hit moved to its end.
    X, _, hit = _far_return(broadcast_camera)
    obs = broadcast_camera.project(X)
    racket = np.arange(hit + 3, hit + 12)
    obs[racket] = obs[hit + 2] + np.c_[-90 - 1.5 * (racket - racket[0]), -30 - 14 * (racket - racket[0])]
    segments = [Segment(0, hit + 2, np.zeros(9), 0), Segment(hit + 3, hit + 11, np.zeros(9), hit + 3),
                Segment(hit + 12, len(X) - 1, np.zeros(9), hit + 12)]
    assert _island_frames(segments, obs, 0, FPS) == list(racket)
    # The ball's own arcs, split at the hit, are not islands.
    assert _island_frames([segments[0], Segment(hit + 3, len(X) - 1, np.zeros(9), hit + 3)],
                          broadcast_camera.project(X), 0, FPS) == []


def test_far_lob_that_keeps_rising_on_screen_is_a_hit(broadcast_camera):
    # Seen on point_22 (220): the far player lifts the ball high back over the net, so on screen it keeps
    # rising for 10 frames after the hit; only its sideways motion turns. The hit went to the top of
    # the rise, 3.3 m up and behind the baseline.
    A, bounce = simulate_shot((-1.0, -11.0, 1.0), (3.0, 24.0, 3.5), 60)
    assert bounce is not None
    hit = int(bounce) + 7
    B, landing = simulate_shot(A[hit], (-6.0, -18.0, 11.0), 70)
    assert landing is not None
    X = np.vstack([A[:hit], B[: int(landing)]])
    obs = broadcast_camera.project(X)
    foot = X[hit] * (1, 1, 0) + (0.5, 0.2, 0)
    players = pd.DataFrame([(f, "far", 1, *_player_box(broadcast_camera, foot), *foot[:2]) for f in range(len(X))],
                           columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"])
    track = CameraTrack.static(broadcast_camera, 0, len(X))
    segments = [Segment(int(bounce) + 1, hit, np.zeros(9), 0), Segment(hit + 1, len(X) - 1, np.zeros(9), 0)]
    assert obs[hit + 6, 1] < obs[hit, 1]  # still rising on screen
    assert label_breaks(segments, obs, track, FPS, players) == [HF]


def test_racket_reach_is_bounded_sideways():
    # The labeller's reach constants were shadowed by the chain fit's px-per-metre weight (100), which
    # let a ball 100 box widths to the side count as within reach.
    box = pd.Series({"x1": 1000.0, "y1": 200.0, "x2": 1060.0, "y2": 320.0})
    assert _reach_score(np.array([1030.0, 260.0]), box) == 0.0
    assert _reach_score(np.array([1200.0, 260.0]), box) is None


def test_half_volley_just_after_a_bounce_is_a_hit(broadcast_camera):
    # Seen on point_22 (294/297): the far player half-volleys 3 frames after the bounce and lobs it back.
    # On screen the ball keeps rising and moving the same way, so bounce and hit are one turn, and the
    # lob came out as a flight from the bounce heading back down the court, with no hit.
    cam = broadcast_camera
    A, bounce = simulate_shot((-1.0, -11.0, 1.0), (-1.0, 22.0, 3.0), 60)
    assert bounce is not None
    hit = int(bounce) + 3
    B, landing = simulate_shot(A[hit], (-2.0, -16.0, 8.0), 80)
    assert landing is not None
    X = np.vstack([A[:hit], B[: int(landing) - 3]])
    far_foot = X[hit] * (1, 1, 0) + (1.0, 0.2, 0)  # the lob drifts away from the hitter on screen
    near_foot = X[-1] * (1, 1, 0) + (0.5, -0.5, 0)
    players = pd.DataFrame(
        [(f, "far", 1, *_player_box(cam, far_foot), *far_foot[:2]) for f in range(len(X))]
        + [(f, "near", 2, *_player_box(cam, near_foot), *near_foot[:2]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    obs = cam.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))

    _, events = reconstruct(obs, cam, FPS, players)
    assert [(e.kind, e.player) for e in events] == [("bounce", None), ("hit", "far")]
    assert abs(events[0].frame - bounce) < 1.0
    assert abs(events[1].frame - hit) < 1.5


def test_unreturned_ball_bounces_twice():
    # Seen on point_22 (354, then 370 behind the far baseline): with room for one bounce after the hit,
    # the two tied and the later one won.
    def emissions(*events):
        emit = np.full((len(events), len(STATES)), MISS)
        emit[:, len(EVENTS) :] = 0.0
        for k, (state, score) in enumerate(events):
            emit[k, STATES.index(state)] = score
        return emit

    assert _rally_path(emissions((HN, 0.0), (BF, -0.5), (BF, -0.5))) == [HN, BF, BF]
    # The rally goes on, so the ball did not bounce twice.
    path = _rally_path(emissions((HN, 0.0), (BF, -0.5), (BF, -0.5), (HF, 0.0)))
    assert [lab for lab in path if lab in EVENTS] == [HN, BF, HF]


def test_volley_in_a_gap_gets_no_bounce(broadcast_camera):
    # Seen on point_22 (336) and point_03 (138): the ball drops into a gap in the detections and is
    # volleyed there. The rally grammar put a bounce next to the volley, and the fit pressed the two
    # together at one instant.
    cam = broadcast_camera
    A, _ = simulate_shot((1.0, 11.5, 1.0), (-1.5, -22.0, 5.0), 60)
    volley = int(np.argmin(np.abs(A[:, 1] + 5.0)))
    B, landing = simulate_shot(A[volley], (1.0, 20.0, 3.0), 60)
    assert landing is not None
    X = np.vstack([A[:volley], B[: int(landing) + 8]])
    far_foot = X[0] * (1, 1, 0) + (0.5, 0.2, 0)
    near_foot = X[volley] * (1, 1, 0) + (0.6, -0.2, 0)
    players = pd.DataFrame(
        [(f, "far", 1, *_player_box(cam, far_foot), *far_foot[:2]) for f in range(len(X))]
        + [(f, "near", 2, *_player_box(cam, near_foot), *near_foot[:2]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    obs = cam.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))
    obs[volley - 3 : volley + 4] = np.nan

    _, events = reconstruct(obs, cam, FPS, players)
    near = [e for e in events if abs(e.frame - volley) < 6]
    assert [(e.kind, e.player) for e in near] == [("hit", "near")]
    assert abs(near[0].frame - volley) < 1.0
    assert 0.5 < near[0].position[2] < 1.5  # volleyed at about 1.1 m


def test_serve_starts_a_chain_and_its_toss_does_not(broadcast_camera):
    # Seen on point_11 (4): only two toss detections, too few for an arc, so the serve was the chain's
    # first arc and its start no event. With the toss seen (point_07, point_26), the toss leaves the
    # server's hand heading up the screen like a shot, and must not take the serve's place.
    cam = broadcast_camera
    contact = np.array([-0.5, -12.0, 2.8])
    n_toss = 14
    t = np.arange(n_toss)[::-1] / FPS
    toss = contact + np.c_[0 * t, 0 * t, 4.5 * t - 0.5 * 9.81 * t**2]  # straight up and back down
    S, bounce = simulate_shot(contact, (1.5, 40.0, -5.0), 30)
    assert bounce is not None
    X = np.vstack([toss, S])
    server = contact * (1, 1, 0) + (0.3, -0.3, 0)
    receiver = np.array([0.5, 12.5, 0.0])
    players = pd.DataFrame(
        [(f, "near", 1, *_player_box(cam, server, height=2.7), *server[:2]) for f in range(len(X))]  # arm up
        + [(f, "far", 2, *_player_box(cam, receiver), *receiver[:2]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    obs = cam.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))
    for o in (obs, np.r_[np.full((n_toss, 2), np.nan), obs[n_toss:]]):
        _, events = reconstruct(o, cam, FPS, players)
        assert [(e.kind, e.player) for e in events] == [("hit", "near"), ("bounce", None)]
        assert abs(events[0].frame - n_toss) < 1.0
        assert abs(events[0].position[2] - contact[2]) < 0.5


def test_toss_seen_from_behind_is_not_a_shot():
    # Seen on point_26: the toss rises and falls on screen at one x, but the first-pass fit gave it
    # 12 m/s along the ground (depth is loose for straight-up screen motion), so it passed for a serve.
    box = (1040.0, 560.0, 1160.0, 860.0)
    players = pd.DataFrame([(f, "near", 1, *box, 1.0, -12.5) for f in range(13)],
                           columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"])
    seg = Segment(0, 12, np.r_[1.0, -15.0, 4.0, 0.0, 12.0, 5.0, 0.0, 0.0, -9.81], 0)
    f = np.arange(13.0)
    toss = np.c_[1092 + 0 * f, 433 - 9 * f + 0.9 * f**2]  # up 22 px, then down 50
    serve = np.c_[1092 + 20 * f, 433 - 9 * f]
    assert _start_emissions(seg, toss, FPS, players)[STATES.index(HN)] == MISS
    assert _start_emissions(seg, serve, FPS, players)[STATES.index(HN)] > MISS


def test_serve_seen_in_too_few_frames_for_an_arc(broadcast_camera):
    # Seen on point_17 (7, 16): TrackNet finds the far serve in four frames before its bounce, plus a
    # stray, too few for an arc, so the chain started at the bounce with neither event.
    cam = broadcast_camera
    hit = 5
    contact = np.array([0.7, 12.4, 2.8])
    S, bounce = simulate_shot(contact, (-1.5, -45.0, -4.0), 25)
    assert bounce is not None
    X = np.vstack([np.repeat(contact[None], hit, 0), S])  # held up for the toss, unseen
    server = contact * (1, 1, 0) + (0.3, 0.3, 0)
    receiver = X[-1] * (1, 1, 0) + (1.5, -1.0, 0)
    players = pd.DataFrame(
        [(f, "far", 1, *_player_box(cam, server, height=2.7), *server[:2]) for f in range(len(X))]  # arm up
        + [(f, "near", 2, *_player_box(cam, receiver), *receiver[:2]) for f in range(len(X))],
        columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"],
    )
    obs = cam.project(X) + np.random.default_rng(0).normal(0, 1.5, (len(X), 2))
    seen = np.zeros(len(X), bool)
    seen[[hit, hit + 2, hit + 4, hit + 7]] = True
    seen[hit + int(bounce) + 1 :] = True
    obs[~seen] = np.nan
    obs[hit + 5] = cam.project(X[hit + 5][None])[0] + (80, -60)  # a stray

    _, events = reconstruct(obs, cam, FPS, players)
    assert [(e.kind, e.player) for e in events] == [("hit", "far"), ("bounce", None)]
    assert abs(events[0].frame - hit) < 1.0
    assert abs(events[1].frame - (hit + bounce)) < 1.0


def _player_rows(cam, foot, side, n):
    corners = cam.project(np.array([foot + (-0.35, 0, 0), foot + (0.35, 0, 0), foot + (-0.35, 0, 1.85),
                                    foot + (0.35, 0, 1.85)]))
    (x1, y1), (x2, y2) = corners.min(axis=0), corners.max(axis=0)
    return [(f, side, 1 if side == "near" else 2, x1, y1, x2, y2, foot[0], foot[1]) for f in range(n)]


@pytest.mark.parametrize("seed", range(4))
def test_far_return_timed_at_60fps(broadcast_camera, seed):
    """Settings are spans in seconds: at 60 fps, frame counts tuned at 25 put this hit 7-11 frames early."""
    fps = 59.94
    X1, _ = simulate_shot((0.5, -11.5, 1.0), (-0.5, 24.0, 4.0), round(50 * fps / FPS), fps=fps)
    hit = int(np.argmin(np.abs(X1[:, 1] - 11.0)))
    X2, _ = simulate_shot(X1[hit], (0.8, -23.0, 4.5), round(40 * fps / FPS), fps=fps)
    X = np.vstack([X1[:hit], X2])
    rng = np.random.default_rng(seed)
    obs = broadcast_camera.project(X) + rng.normal(0, 1.5, (len(X), 2))
    obs[rng.random(len(X)) < 0.15] = np.nan
    rows = (_player_rows(broadcast_camera, np.array([0.5, -11.7, 0.0]), "near", len(X))
            + _player_rows(broadcast_camera, X1[hit] * (1, 1, 0) + (0.5, 0.2, 0), "far", len(X)))
    players = pd.DataFrame(rows, columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"])
    _, events = reconstruct(obs, broadcast_camera, fps, players)
    assert [(e.kind, e.player) for e in events] == [("hit", "near"), ("bounce", None), ("hit", "far"), ("bounce", None)]
    assert abs(events[2].frame - hit) <= 0.08 * fps
