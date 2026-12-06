from itertools import pairwise

import numpy as np
import pandas as pd

from tennis8.trajectory import choose_observations, reconstruct

FPS = 25.0


def simulate_shot(p0, v0, n_frames, restitution=0.75, drag=0.0205):
    """Ball with quadratic air drag; returns (positions, first bounce frame as a float)."""
    steps = 40
    dt = 1 / FPS / steps
    p, v = np.array(p0, float), np.array(v0, float)
    out, bounce = [], None
    for frame in range(n_frames):
        out.append(p.copy())
        for s in range(steps):
            acc = np.array([0, 0, -9.81]) - drag * np.linalg.norm(v) * v
            v = v + acc * dt
            p = p + v * dt
            if p[2] < 0 and v[2] < 0:
                p[2] = -p[2]
                v[2] = -restitution * v[2]
                v[:2] *= 0.8
                if bounce is None:
                    bounce = frame + (s + 1) / steps
    return np.array(out), bounce


def test_recovers_heights_and_bounce(broadcast_camera):
    # Far player hits from 1 m high, ball lands near the near service line and kicks up.
    X, bounce = simulate_shot((1.0, 11.0, 1.0), (-1.0, -22.0, 3.0), 36)
    assert bounce is not None
    uv = broadcast_camera.project(X)
    rng = np.random.default_rng(1)
    obs = uv + rng.normal(0, 1.5, uv.shape)
    obs[rng.choice(36, 7, replace=False)] = np.nan  # detector misses

    flights, events = reconstruct(obs, broadcast_camera, FPS)
    assert [e.kind for e in events] == ["bounce"]
    assert abs(events[0].frame - bounce) < 1.0
    true_bounce_xy = X[int(bounce), :2]
    assert np.linalg.norm(events[0].position[:2] - true_bounce_xy) < 0.8

    for fl in flights:
        frames = np.arange(fl.first, fl.last + 1)
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.3


def test_return_is_a_hit_and_prior_bounce_is_a_bounce(broadcast_camera):
    # Ball comes in from the far side, near player returns it at ~1 m.
    X1, _ = simulate_shot((0.0, 11.0, 1.2), (0.0, -24.0, 4.0), 60)
    hit_frame = int(np.argmin(np.abs(X1[:, 1] + 11.0)))  # reaches the near baseline
    X2, _ = simulate_shot(X1[hit_frame], (0.5, 22.0, 4.5), 20)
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
    flights, events = reconstruct(uv, broadcast_camera, FPS, players)
    assert [(e.kind, e.player) for e in events] == [("bounce", None), ("hit", "near")]
    hit = events[1]
    assert abs(hit.frame - hit_frame) < 1.5
    assert np.linalg.norm(hit.position - X1[hit_frame]) < 0.5
    # Arcs with an anchor (bounce or hit) at both ends are tight. The first arc starts mid-flight with
    # nothing to pin its start, so only its anchored end is checked.
    for fl in flights[1:]:
        frames = np.arange(fl.first, fl.last + 1)
        assert np.abs(fl.position(frames)[:, 2] - X[frames, 2]).max() < 0.3
    end = np.arange(flights[0].last - 5, flights[0].last + 1)
    assert np.abs(flights[0].position(end)[:, 2] - X[end, 2]).max() < 0.3


def test_outliers_and_static_blobs_are_ignored(broadcast_camera):
    X, _ = simulate_shot((0.0, -11.5, 1.2), (0.5, 25.0, 4.0), 30)
    uv = broadcast_camera.project(X)
    rows = [(f, *uv[f], 10, 200.0) for f in range(30)]
    rows += [(f, 1026.0, 235.0, 10, 200.0) for f in range(0, 30, 2)]  # static logo blob
    rows += [(7, 300.0, 900.0, 10, 200.0), (19, 1600.0, 100.0, 10, 200.0)]  # stray detections
    cands = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
    obs = choose_observations(cands, 30)
    np.testing.assert_allclose(obs, uv, atol=1e-6)



def test_racket_tracklet_does_not_take_the_ball(broadcast_camera):
    # A racket head is tracked from 8 frames before the ball appears, then passes close to the ball's
    # path. The longer tracklet must not take the ball's detections.
    X, _ = simulate_shot((0.0, 11.0, 1.0), (-1.0, -20.0, 2.0), 20)
    uv = broadcast_camera.project(X)
    rows = [(f + 8, *uv[f], 10, 200.0) for f in range(20)]
    rows += [(f, uv[0, 0] + 92 - 4 * f, uv[0, 1] - 64 + 3 * f, 10, 200.0) for f in range(14)]
    cands = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
    obs = choose_observations(cands, 28)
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
    # A flat ball skimming the tape (1 cm clearance), first seen just before the net, so that end of
    # its flight has no anchor and depth from one camera is weak: without the net constraint the fit
    # passes 0.18 m under the tape.
    from tennis8.trajectory import BALL_R, _net_crossing, net_height

    X, bounce = simulate_shot((2.5, 11.0, 1.0), (-3.0, -26.0, 2.4), 34)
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
