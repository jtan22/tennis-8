"""3D ball trajectory from 2D detections and a calibrated camera.

Two passes:

1. Segmentation. Between two events (hit / bounce) the ball flies freely. With
   a fixed acceleration (gravity plus an estimated drag), a flight projects
   linearly in its start position and velocity, so a candidate arc is a cheap
   least-squares fit. Dynamic programming picks the split of the rally into
   arcs that best explains the detections; the split points are the events.

2. Refinement. One camera leaves each arc's depth weakly determined (a slower,
   nearer, higher ball looks almost the same), so arcs are refined jointly:
   consecutive arcs share the event point, flights are integrated with real
   quadratic drag, and at a bounce the ball is on the ground, which pins its 3D
   position from the image alone, and at a hit it is within reach of the
   hitter, whose feet the camera locates on the court. With an anchor at each
   end, every arc's depth is fixed. A ball that crosses the net clears it; that
   is enforced in a refit, only for crossings the first solve puts under the tape.

Events are labelled from what is reliable in the image (which player box the
ball is next to, which way it moves on screen afterwards, where it would touch
the court), combined with the order of a rally (hit, bounce on the other side,
hit by the other player) by Viterbi decoding.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from .camera import Camera, CameraTrack
from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, NET_CENTRE_HEIGHT, NET_POST_HEIGHT, NET_POST_X

G = 9.81
# Drag per unit speed^2: rho * Cd * A / (2 m) for a tennis ball (1.225 kg/m3, Cd 0.55, r 33 mm, 57 g).
K_DRAG = 1.225 * 0.55 * np.pi * 0.033**2 / (2 * 0.057)
INLIER_PX = 25.0  # residual cap: detections further than this from an arc count as outliers
SEGMENT_PENALTY = 2 * INLIER_PX**2
MIN_OBS = 6
MIN_LEN, MAX_LEN = 6, 100
GROUND_LEAD_FRAMES = 0.5  # fallback arcs touch the ground this long before their first observation
GROUND_RETRY_PENALTY = SEGMENT_PENALTY


@dataclass
class Segment:
    """First-pass arc from the linear fit (constant acceleration)."""

    start: int  # first frame (inclusive)
    end: int  # last frame (inclusive)
    params: np.ndarray  # p0(3), v(3), a(3), with t = 0 at frame `start`
    t0: int
    bridge: bool = False  # spans unobserved frames between two arcs; has no observations of its own

    def position(self, frames: np.ndarray, fps: float) -> np.ndarray:
        return _positions(self.params, (np.asarray(frames, float) - self.t0) / fps)

    def velocity(self, frame: float, fps: float) -> np.ndarray:
        return self.params[3:6] + self.params[6:9] * (frame - self.t0) / fps


# --- candidate selection -------------------------------------------------------------------


def drop_static(cands: pd.DataFrame, radius: float = 4.0, min_repeats: int = 4, min_frame_gap: int = 4) -> pd.DataFrame:
    """Remove blobs that sit still across many frames (logos, a ball lying on court).

    Only repeats at least min_frame_gap frames apart count, so a distant ball that
    moves just a few pixels per frame is not mistaken for a static blob.
    """
    if cands.empty:
        return cands
    xy = cands[["x", "y"]].to_numpy()
    fr = cands.frame.to_numpy()
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    repeats = ((d < radius) & (np.abs(fr[:, None] - fr[None, :]) >= min_frame_gap)).sum(axis=1)
    return cands.loc[repeats < min_repeats]


def link_tracklets(cands: pd.DataFrame, max_gap: int = 3, max_step_px: float = 150.0) -> pd.Series:
    """Greedy constant-velocity linking; returns a tracklet id per candidate row."""
    ids = pd.Series(-1, index=cands.index)
    active: list[dict] = []  # {id, frame, pos, vel}
    next_id = 0
    for frame, grp in cands.groupby("frame"):
        active = [a for a in active if frame - a["frame"] <= max_gap]
        free = list(grp.index)
        pts = grp[["x", "y"]].to_numpy(float)
        # Closest prediction first, not longest tracklet first: otherwise a long tracklet on a racket
        # takes the ball's detection whenever it is within the gate, and the ball's tracklet dies.
        pairs = []
        for i, a in enumerate(active):
            gap = frame - a["frame"]
            d = np.hypot(*(pts - (a["pos"] + a["vel"] * gap)).T)
            pairs += [(d[j], i, j) for j in range(len(pts)) if d[j] <= max_step_px * gap]
        taken_a, taken_c = set(), set()
        for _, i, j in sorted(pairs):
            if i in taken_a or j in taken_c:
                continue
            taken_a.add(i)
            taken_c.add(j)
            a = active[i]
            gap = frame - a["frame"]
            a["vel"] = (pts[j] - a["pos"]) / gap
            a["pos"], a["frame"], a["len"] = pts[j], frame, a["len"] + 1
            ids[free[j]] = a["id"]
        free = [row for j, row in enumerate(free) if j not in taken_c]
        for row in free:
            ids[row] = next_id
            active.append({"id": next_id, "frame": frame, "pos": cands.loc[row, ["x", "y"]].to_numpy(float),
                           "vel": np.zeros(2), "len": 1})
            next_id += 1
    return ids


def choose_observations(cands: pd.DataFrame, n_frames: int) -> np.ndarray:
    """One (x, y) per frame (NaN if none): the candidate on the longest tracklet."""
    obs = np.full((n_frames, 2), np.nan)
    cands = drop_static(cands)
    if cands.empty:
        return obs
    cands = cands.assign(tracklet=link_tracklets(cands))
    length = cands.groupby("tracklet").frame.transform("size")
    cands = cands[length >= 3].assign(length=length)
    for frame, grp in cands.groupby("frame"):
        f = int(frame)  # type: ignore[arg-type]
        if f < n_frames:
            best = grp.sort_values(["length", "score"], ascending=False).iloc[0]
            obs[f] = best.x, best.y
    return obs


# --- arc fitting ---------------------------------------------------------------------------


def fit_arc(
    frames: np.ndarray, uv: np.ndarray, P: np.ndarray, fps: float, t0: int, ground_at: float | None = None
) -> np.ndarray | None:
    """Arc parameters p0(3), v(3), a(3) for observations uv (N, 2) at the given frames.

    P is one projection matrix (3, 4) or one per observation (N, 3, 4). With ground_at (seconds from
    t0), the arc is constrained to touch the ground then (z = 0).
    """
    P = np.broadcast_to(P, (len(frames), 3, 4))
    t = (frames - t0) / fps
    t_mid = (t[0] + t[-1]) / 2
    accel = np.array([0.0, 0.0, -G])
    params = np.zeros(9)
    for _ in range(3):
        offset = 0.5 * np.outer(t**2, accel)  # known part of the position
        rows, rhs = [], []
        for axis in (0, 1):
            a = uv[:, axis : axis + 1] * P[:, 2, :3] - P[:, axis, :3]  # (N, 3)
            rows.append(np.hstack([a, a * t[:, None]]))
            rhs.append(-(uv[:, axis] * P[:, 2, 3] - P[:, axis, 3]) - (a * offset).sum(axis=1))
        A, b = np.vstack(rows), np.concatenate(rhs)
        if ground_at is not None:
            # Substitute p0z = -vz * tg - az * tg^2 / 2, which drops p0z from the unknowns.
            tg = ground_at
            b = b + A[:, 2] * 0.5 * accel[2] * tg**2
            A = A.copy()
            A[:, 5] -= tg * A[:, 2]
            A = np.delete(A, 2, axis=1)
        weights = np.ones(len(b))
        for _ in range(2):
            # Algebraic error scales with depth; reweighting by 1/depth approximates pixel error.
            sol, *_ = np.linalg.lstsq(A * weights[:, None], b * weights, rcond=None)
            if ground_at is not None:
                sol = np.insert(sol, 2, -sol[4] * ground_at - 0.5 * accel[2] * ground_at**2)
            params = np.r_[sol, accel]
            depth = np.einsum("nj,nj->n", _positions(params, t), P[:, 2, :3]) + P[:, 2, 3]
            if (depth <= 0).any():
                return None
            weights = np.tile(1.0 / depth, 2)
        v_mid = params[3:6] + accel * t_mid
        accel = np.array([0.0, 0.0, -G]) - K_DRAG * np.linalg.norm(v_mid) * v_mid
    return params


def _positions(params: np.ndarray, t: np.ndarray) -> np.ndarray:
    return params[:3] + np.outer(t, params[3:6]) + 0.5 * np.outer(t**2, params[6:9])


def _plausible(params: np.ndarray, t: np.ndarray) -> bool:
    X = _positions(params, t)
    if X[:, 2].min() < -0.3 or X[:, 2].max() > 20:
        return False
    if np.abs(X[:, 0]).max() > 25 or np.abs(X[:, 1]).max() > 30:
        return False
    return float(np.linalg.norm(params[3:6])) < 75


def _segment_cost(frames: np.ndarray, uv: np.ndarray, cam: CameraTrack, fps: float) -> tuple[float, np.ndarray | None]:
    cost, params = _segment_cost_fit(frames, uv, cam, fps, None)
    if params is None:
        # A short arc heading at the camera has almost no depth signal, and the free fit can put it
        # behind the camera. Try it as an arc that starts with a bounce, which pins depth. Only arcs the
        # free fit rejects get this, at a price, so arcs that fit freely keep their segmentation.
        cost, params = _segment_cost_fit(frames, uv, cam, fps, -GROUND_LEAD_FRAMES / fps)
        cost += GROUND_RETRY_PENALTY
    return cost, params


def _segment_cost_fit(
    frames: np.ndarray, uv: np.ndarray, cam: CameraTrack, fps: float, ground_at: float | None
) -> tuple[float, np.ndarray | None]:
    t0 = int(frames[0])
    keep = np.ones(len(frames), bool)
    params = np.zeros(9)
    for _ in range(2):
        if keep.sum() < MIN_OBS:
            return np.inf, None
        fitted = fit_arc(frames[keep], uv[keep], cam.P(frames[keep]), fps, t0, ground_at)
        if fitted is None or not _plausible(fitted, (frames - t0) / fps):
            return np.inf, None
        params = fitted
        res = np.linalg.norm(cam.project(_positions(params, (frames - t0) / fps), frames) - uv, axis=1)
        new_keep = res < INLIER_PX
        if (new_keep == keep).all():
            break
        keep = new_keep
    res = np.linalg.norm(cam.project(_positions(params, (frames - t0) / fps), frames) - uv, axis=1)
    return float(np.minimum(res, INLIER_PX) ** 2 @ np.ones(len(res))), params


def segment_rally(obs: np.ndarray, cam: CameraTrack, fps: float, offset: int = 0) -> list[Segment]:
    """Optimal split of one camera shot's observations into free-flight arcs."""
    n = len(obs)
    seen = ~np.isnan(obs[:, 0])
    outlier_cost = INLIER_PX**2
    best = np.zeros(n + 1)
    choice: list[tuple[int, np.ndarray] | None] = [None] * (n + 1)
    for k in range(1, n + 1):
        best[k] = best[k - 1] + (outlier_cost if seen[k - 1] else 0.0)
        choice[k] = None
        if not seen[k - 1]:
            continue  # arcs end on an observed frame
        for length in range(MIN_LEN, min(MAX_LEN, k) + 1):
            s = k - length
            if not seen[s]:
                continue
            idx = np.nonzero(seen[s:k])[0] + s
            if len(idx) < MIN_OBS or len(idx) < 0.5 * length:
                continue
            cost, params = _segment_cost((idx + offset).astype(float), obs[idx], cam, fps)
            total = best[s] + SEGMENT_PENALTY + cost
            if total < best[k]:
                best[k] = total
                choice[k] = (s, params)  # type: ignore[assignment]
    arcs = []
    k = n
    while k > 0:
        c = choice[k]
        if c is None:
            k -= 1
            continue
        s, params = c
        arcs.append(Segment(s + offset, k - 1 + offset, params, s + offset))
        k = s
    return arcs[::-1]


# --- event labelling -----------------------------------------------------------------------

# States: who hit last / where the ball bounced. A rally alternates HN -> BF -> HF -> BN -> HN.
# Each also has a "nothing happened" twin (suffix "~") for false splits from noisy detections:
# it keeps the rally context, carries no evidence and no anchor, and costs NONE_COST.
HN, HF, BF, BN = "hit_near", "hit_far", "bounce_far", "bounce_near"
EVENTS = [HN, HF, BF, BN]
STATES = EVENTS + [e + "~" for e in EVENTS]
NONE_COST = -4.0
_EVENT_TRANSITION = {  # log-probabilities; anything not listed is effectively impossible
    HN: {BF: 0.0, HF: -2.5},  # far side bounce, or the far player volleys
    HF: {BN: 0.0, HN: -2.5},
    BF: {HF: 0.0},
    BN: {HN: 0.0},
}


def _transition(a: str, b: str) -> float:
    context = a.rstrip("~")
    if b.endswith("~"):
        return NONE_COST if b.rstrip("~") == context else -50.0
    return _EVENT_TRANSITION[context].get(b, -50.0)
MISS = -6.0  # log-likelihood when the image contradicts a state
REACH_W, REACH_H = 0.8, 0.45  # racket reach around a player box, in box widths / heights
MIN_REACH_PX = 30.0
AWAY_PX_PER_FRAME = 2.0  # on-screen vertical speed that says the ball heads to the other end
BOUNCE_VX_N = 5  # observations each side for the on-screen vx check at a bounce
BOUNCE_VX_TOL_PX = 5.0  # px/frame of noise allowed in that check
BOUNCE_VX_GAIN = 1.3  # a bounce does not speed the ball up (allowing for perspective)
BOUNCE_DVY_PX = 5.0  # drop in on-screen vertical speed (px/frame) a bounce must show; seen: 10-50
BOUNCE_IN_M = 1.0  # margin around the court lines for an "in" bounce (image point is a frame or so off)


def _image_point(frame: int, obs: np.ndarray) -> np.ndarray | None:
    for d in (0, -1, 1, -2, 2):
        f = frame + d
        if 0 <= f < len(obs) and not np.isnan(obs[f, 0]):
            return obs[f]
    return None


def _screen_dv(start: int, obs: np.ndarray, n: int = 6) -> float:
    """Mean on-screen vertical speed (px/frame, + = down) over the first observations after start."""
    idx = [f for f in range(start, min(start + 3 * n, len(obs))) if not np.isnan(obs[f, 1])][:n]
    if len(idx) < 2:
        return 0.0
    return float(np.polyfit(idx, obs[idx, 1], 1)[0])


def _screen_vx(frames: range, obs: np.ndarray, n: int = 6) -> float | None:
    """On-screen horizontal speed (px/frame) over up to n observations in frames."""
    idx = [f for f in frames if 0 <= f < len(obs) and not np.isnan(obs[f, 0])][:n]
    return float(np.polyfit(idx, obs[idx, 0], 1)[0]) if len(idx) >= 2 else None


def _bounce_keeps_vx(a: Segment, b: Segment, obs: np.ndarray) -> bool:
    """A bounce keeps the ball's horizontal direction and slows it; on screen, vx keeps its sign.

    Hits usually reverse it. Only used to rule a bounce out: a hit can keep vx by chance.
    """
    before = _screen_vx(range(a.end, a.end - 3 * BOUNCE_VX_N, -1), obs, BOUNCE_VX_N)
    after = _screen_vx(range(b.start, b.start + 3 * BOUNCE_VX_N), obs, BOUNCE_VX_N)
    if before is None or after is None:
        return True
    tol = BOUNCE_VX_TOL_PX
    return -tol <= after * np.sign(before) <= abs(before) * BOUNCE_VX_GAIN + tol


def _reach_score(point: np.ndarray, box: pd.Series) -> float | None:
    """Log-likelihood of a hit at point by the player in box: 0 inside the box, falling to -1 at the
    edge of racket reach; None beyond it.

    The grading picks the right break when two nearby breaks (either end of a short bridge) are
    both within reach.
    """
    w, h = box.x2 - box.x1, box.y2 - box.y1
    mx, my = max(REACH_W * w, MIN_REACH_PX), max(REACH_H * h, MIN_REACH_PX)
    dx = max(box.x1 - point[0], point[0] - box.x2, 0.0) / mx
    dy = max(box.y1 - point[1], 0.0) / my
    if dx > 1 or dy > 1 or point[1] > box.y2 + 0.1 * h:
        return None
    return -max(dx, dy)


def split_at_hits(
    segments: list[Segment], obs: np.ndarray, cam: CameraTrack, fps: float, players: pd.DataFrame | None
) -> list[Segment]:
    """Split arcs at a hit the segmentation merged away.

    After a bounce near a player the ball can rise, be hit and come back in what is, on screen, one
    smooth arc (depth is too weak to object), leaving the rally one break short. A hit shows as the
    ball within reach of a player while its on-screen vertical direction turns towards the other end.
    A split that is no event costs little: it is labelled "nothing" and keeps the velocity.
    """
    if players is None:
        return segments
    out = []
    for seg in segments:
        best: tuple[float, Segment, Segment] | None = None
        for f in range(seg.start + MIN_LEN - 1, seg.end - MIN_LEN + 1):
            if np.isnan(obs[f, 0]) or np.isnan(obs[f + 1, 0]):
                continue  # both halves start and end on observed frames, like the segmentation's arcs
            before = _screen_dy_before(f, obs)
            after = _screen_dv(f + 1, obs)
            boxes = {r.side: r for _, r in players[players.frame == f].iterrows()}
            turns = {"near": before > 0 and after < -AWAY_PX_PER_FRAME, "far": before < 0 and after > AWAY_PX_PER_FRAME}
            if not any(turns[s] and s in boxes and _reach_score(obs[f], boxes[s]) is not None for s in turns):
                continue
            halves = []
            for lo, hi in ((seg.start, f), (f + 1, seg.end)):
                idx = np.nonzero(~np.isnan(obs[lo : hi + 1, 0]))[0] + lo
                if len(idx) < MIN_OBS:
                    break
                cost, params = _segment_cost(idx.astype(float), obs[idx], cam, fps)
                if params is None:
                    break
                halves.append((cost, Segment(lo, hi, params, lo)))
            if len(halves) == 2 and (best is None or halves[0][0] + halves[1][0] < best[0]):
                best = (halves[0][0] + halves[1][0], halves[0][1], halves[1][1])
        out += [best[1], best[2]] if best else [seg]
    return out


def _screen_dy_before(end: int, obs: np.ndarray, n: int = 5) -> float:
    """Mean on-screen vertical speed (px/frame, + = down) over the last observations up to end."""
    idx = [f for f in range(end, max(end - 3 * n, -1), -1) if not np.isnan(obs[f, 1])][:n]
    if len(idx) < 2:
        return 0.0
    return float(np.polyfit(idx, obs[idx, 1], 1)[0])


def label_breaks(
    segments: list[Segment], obs: np.ndarray, cam: CameraTrack, players: pd.DataFrame | None
) -> list[str]:
    """Most likely event at each break between consecutive arcs (Viterbi over the rally grammar)."""
    n = len(segments) - 1
    if n <= 0:
        return []
    emit = np.full((n, len(STATES)), MISS)
    emit[:, len(EVENTS) :] = 0.0
    for k, (a, b) in enumerate(pairwise(segments)):
        frame = b.start if a.bridge else a.end  # a bridge's end is unobserved: look where the ball reappears
        point = _image_point(frame, obs)
        if point is None:
            continue
        dv = _screen_dv(b.start, obs)
        boxes = {} if players is None else {r.side: r for _, r in players[players.frame == frame].iterrows()}
        for side, state, away in (("near", HN, dv < -AWAY_PX_PER_FRAME), ("far", HF, dv > AWAY_PX_PER_FRAME)):
            score = _reach_score(point, boxes[side]) if side in boxes and away else None
            if score is not None:
                emit[k, STATES.index(state)] = score
        g = cam.at(frame).image_to_ground(point[None])[0]
        # A bounce turns the ball upwards, so its on-screen vertical speed drops sharply. A split in the
        # middle of a flight (the first-pass arc cannot follow drag over a long flight) shows no drop:
        # gravity keeps pulling the ball down the screen.
        before = _screen_dy_before(a.end if not a.bridge else b.start - 1, obs)
        kink = dv - before < -BOUNCE_DVY_PX
        if abs(g[0]) < DOUBLES_HALF_WIDTH + 3 and abs(g[1]) < HALF_LENGTH + 4 and kink and _bounce_keeps_vx(a, b, obs):
            inside = abs(g[0]) < DOUBLES_HALF_WIDTH + BOUNCE_IN_M and abs(g[1]) < HALF_LENGTH + BOUNCE_IN_M
            # Slight preference for hits when both fit. A bounce outside the court ends the rally, so it
            # is unlikely anywhere but the last break.
            emit[k, STATES.index(BF if g[1] > 0 else BN)] = -0.5 if inside else -2.5

    score = emit[0].copy()
    score[len(EVENTS) :] += NONE_COST  # a first break that is "nothing" pays for it too
    back = np.zeros((n, len(STATES)), int)
    for k in range(1, n):
        new = np.full(len(STATES), -np.inf)
        for j, sj in enumerate(STATES):
            for i, si in enumerate(STATES):
                cand = score[i] + _transition(si, sj)
                if cand > new[j]:
                    new[j], back[k, j] = cand, i
        score = new + emit[k]
    path = [int(np.argmax(score))]
    for k in range(n - 1, 0, -1):
        path.append(back[k, path[-1]])
    return [STATES[i] for i in path[::-1]]


# --- refinement with drag ------------------------------------------------------------------


def _accel(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    k = K_DRAG * math.sqrt(vx * vx + vy * vy + vz * vz)
    return -k * vx, -k * vy, -G - k * vz


def propagate(p0: np.ndarray, v0: np.ndarray, times: np.ndarray, max_step: float) -> tuple[np.ndarray, np.ndarray]:
    """RK4-integrate a ball under gravity and quadratic drag; positions and velocities at times >= 0."""
    # Plain floats, not numpy 3-vectors: this is the inner loop of the chain fit, and numpy's per-call
    # overhead on tiny arrays made it several times slower.
    times = np.asarray(times, float)
    pos, vel = np.empty((len(times), 3)), np.empty((len(times), 3))
    px, py, pz = (float(c) for c in p0)
    vx, vy, vz = (float(c) for c in v0)
    t = 0.0
    for i in np.argsort(times):
        target = float(times[i])
        while t < target - 1e-9:
            h = min(max_step, target - t)
            a1 = _accel(vx, vy, vz)
            a2 = _accel(vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2])
            a3 = _accel(vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2])
            a4 = _accel(vx + h * a3[0], vy + h * a3[1], vz + h * a3[2])
            px += h * (vx + h / 6 * (a1[0] + a2[0] + a3[0]))
            py += h * (vy + h / 6 * (a1[1] + a2[1] + a3[1]))
            pz += h * (vz + h / 6 * (a1[2] + a2[2] + a3[2]))
            vx += h / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
            vy += h / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
            vz += h / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
            t += h
        pos[i] = px, py, pz
        vel[i] = vx, vy, vz
    return pos, vel


@dataclass
class Flight:
    """Ball in free flight from t_start (a fractional frame) with state (p0, v0)."""

    t_start: float
    p0: np.ndarray
    v0: np.ndarray
    first: int  # first frame this flight is drawn for
    last: int  # last frame (inclusive)
    fps: float

    def state(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dt = (np.asarray(frames, float) - self.t_start) / self.fps
        return propagate(self.p0, self.v0, np.maximum(dt, 0.0), 1.0 / self.fps)

    def position(self, frames: np.ndarray) -> np.ndarray:
        return self.state(frames)[0]


@dataclass
class Event:
    frame: float
    kind: str  # "bounce" | "hit"
    position: np.ndarray  # world (x, y, z)
    player: str | None = None  # hitter: "near" | "far"


CONTINUITY_W = 100.0  # px of residual per metre of gap between consecutive arcs at their event
BOUNCE_W = 200.0  # px per metre the ball misses the ground at a bounce
GROUND_W = 200.0  # px per metre below ground
REACH_M = 1.5  # metres a hit may be from the hitter's feet (racket + arm)
REACH_W = 100.0  # px of residual per metre beyond that
HIT_Z = (0.1, 3.3)  # plausible contact heights (serve at the top)
MAX_SPEED = 75.0
VCONT_W = 10.0  # px of residual per m/s of velocity jump at a break that is not an event
# What a bounce does to the velocity: horizontal speed kept at this ratio, same direction (friction and
# court pace), and vertical speed reversed at this ratio (restitution). The term only acts outside these
# ranges. It is what holds up an arc after a bounce that has no anchor at its far end: the image alone
# lets that arc come out too slow and too flat, so in practice it sits on the lower bounds, and those
# matter. 0.6 suits hard and grass courts; a slow clay court can keep less horizontal speed.
BOUNCE_VH = (0.6, 0.9)
BOUNCE_VZ = (0.6, 0.9)
BOUNCE_SIDE = 0.15  # sideways speed a bounce may add, as a fraction of the incoming horizontal speed
BVEL_W = 10.0  # px of residual per m/s outside those ranges
ORDER_W = 100.0  # px per frame two event times cross
NET_REFIT_NFEV = 100  # the refit for net clearance starts close to its answer
NET_W = 200.0  # px per metre the ball's centre is below the top of the net plus its radius
BALL_R = 0.033


def net_height(x: float) -> float:
    """Height of the net's top at x (straight between the centre strap and the posts)."""
    return NET_CENTRE_HEIGHT + (NET_POST_HEIGHT - NET_CENTRE_HEIGHT) * min(abs(x) / NET_POST_X, 1.0)


def _net_crossing(X: np.ndarray) -> np.ndarray | None:
    """Where a flight sampled at successive times X (N, 3) first crosses y = 0, if it does."""
    i = np.nonzero(np.sign(X[:-1, 1]) != np.sign(X[1:, 1]))[0]
    if len(i) == 0:
        return None
    a, b = X[i[0]], X[i[0] + 1]
    return a + (b - a) * a[1] / (a[1] - b[1])


def _hinge(x: float, lo: float, hi: float) -> float:
    return max(0.0, lo - x) + max(0.0, x - hi)


def _bounce_velocity_excess(v_in: np.ndarray, v_out: np.ndarray) -> np.ndarray:
    """How far (m/s) the velocity after a bounce is outside what a bounce does to v_in."""
    h_in = float(np.hypot(v_in[0], v_in[1]))
    if h_in < 1e-6:
        return np.zeros(3)
    u = v_in[:2] / h_in
    along = float(v_out[:2] @ u)
    side = float(u[0] * v_out[1] - u[1] * v_out[0])
    vz_in = max(-float(v_in[2]), 0.0)  # downward speed at impact
    return np.array([
        _hinge(along, BOUNCE_VH[0] * h_in, BOUNCE_VH[1] * h_in),
        max(0.0, abs(side) - BOUNCE_SIDE * h_in),
        _hinge(float(v_out[2]), BOUNCE_VZ[0] * vz_in, BOUNCE_VZ[1] * vz_in),
    ])


def _hitter_ground(players: pd.DataFrame | None, frame: int, side: str) -> np.ndarray | None:
    if players is None:
        return None
    rows = players[(players.side == side) & (players.frame.between(frame - 2, frame + 2))]
    xy = np.asarray(rows[["gx", "gy"]], float)
    xy = xy[~np.isnan(xy).any(axis=1)]
    return xy.mean(axis=0) if len(xy) else None


def refine_chain(
    segments: list[Segment],
    labels: list[str],
    obs: np.ndarray,
    cam: CameraTrack,
    fps: float,
    players: pd.DataFrame | None,
) -> tuple[list[Flight], list[Event]]:
    """Jointly fit a chain of arcs with drag, soft continuity at events, and bounce / reach anchors."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    m = len(segments)
    nb = m - 1
    # Parameters: per flight p0(3), v0(3); then per break its time te.
    x0, lb, ub = [], [], []
    for seg in segments:
        p = _positions(seg.params, np.array([0.0]))[0]
        v = np.clip(seg.params[3:6], -MAX_SPEED + 1, MAX_SPEED - 1)
        x0 += [*p, *v]
        lb += [-30, -40, -1, -MAX_SPEED, -MAX_SPEED, -MAX_SPEED]
        ub += [30, 40, 25, MAX_SPEED, MAX_SPEED, MAX_SPEED]
    for k, (a, b) in enumerate(pairwise(segments)):
        # Events next to a bridge may be anywhere in the unobserved gap it spans.
        lo = float(segments[k - 1].end if a.bridge and k > 0 else a.end)
        hi = float(segments[k + 2].start if b.bridge and k + 2 < m else b.start)
        hi = max(hi, lo + 1e-3)
        # Start a bridge's two events at thirds of its gap, so neither starts stuck at an edge.
        x0.append(lo + (hi - lo) / 3 if b.bridge else hi - (hi - lo) / 3 if a.bridge else (lo + hi) / 2)
        lb.append(lo)
        ub.append(hi)
    x0 = np.clip(np.array(x0, float), np.array(lb) + 1e-6, np.array(ub) - 1e-6)

    def t_start(x: np.ndarray, k: int) -> float:
        return float(segments[0].start) if k == 0 else float(x[6 * m + k - 1])

    def flight(x: np.ndarray, k: int) -> Flight:
        seg = segments[k]
        return Flight(t_start(x, k), x[6 * k : 6 * k + 3], x[6 * k + 3 : 6 * k + 6], seg.start, seg.end, fps)

    obs_frames = [np.nonzero(~np.isnan(obs[s.start : s.end + 1, 0]))[0] + s.start for s in segments]
    hitters = []
    for k in range(nb):
        side = "near" if labels[k] == HN else "far" if labels[k] == HF else None
        frame = round((segments[k].end + segments[k + 1].start) / 2)
        hitters.append((side, _hitter_ground(players, frame, side) if side else None))

    # Residual layout, so the Jacobian sparsity can be declared (each block touches few parameters).
    blocks: list[tuple[str, int, int]] = []  # (kind, index, size)
    for k in range(m):
        blocks.append(("obs", k, 2 * len(obs_frames[k])))
        blocks.append(("ground", k, len(obs_frames[k])))
    for k in range(nb):
        blocks.append(("cont", k, 3))
        if labels[k].endswith("~"):
            blocks.append(("vcont", k, 3))  # no event: the same flight goes on, velocity included
        if labels[k] in (BF, BN):
            blocks.append(("bounce", k, 1))
            blocks.append(("bvel", k, 3))
        elif labels[k] in (HN, HF):
            blocks.append(("reach", k, 2) if hitters[k][1] is not None else ("hitz", k, 1))
        if segments[k + 1].bridge and k + 1 < nb:
            blocks.append(("order", k, 1))  # the bridge's two event times must not cross
    def sample(flights: list[Flight]) -> list[dict[str, np.ndarray]]:
        """Each flight's states at every time a residual needs, from one integration per flight."""
        out = []
        for k, fl in enumerate(flights):
            end = flights[k + 1].t_start if k + 1 < m else float(segments[k].end)
            grid = np.r_[fl.t_start, np.arange(np.floor(fl.t_start) + 1, end), end]
            times = np.r_[obs_frames[k], end, grid]
            P, V = fl.state(times)
            n = len(obs_frames[k])
            out.append({"obs": P[:n], "end_p": P[n], "end_v": V[n], "grid": P[n + 1 :]})
        return out

    def residuals(x: np.ndarray, blocks: list[tuple[str, int, int]]) -> np.ndarray:
        flights = [flight(x, k) for k in range(m)]
        states = sample(flights)
        out = []
        for kind, k, _ in blocks:
            if kind == "obs":
                out.append((cam.project(states[k]["obs"], obs_frames[k]) - obs[obs_frames[k]]).ravel())
            elif kind == "ground":
                out.append(GROUND_W * np.minimum(states[k]["obs"][:, 2], 0.0))
            elif kind == "cont":
                out.append(CONTINUITY_W * (states[k]["end_p"] - flights[k + 1].p0))
            elif kind == "vcont":
                out.append(VCONT_W * (states[k]["end_v"] - flights[k + 1].v0))
            elif kind == "bounce":
                out.append(np.array([BOUNCE_W * flights[k + 1].p0[2]]))
            elif kind == "bvel":
                out.append(BVEL_W * _bounce_velocity_excess(states[k]["end_v"], flights[k + 1].v0))
            elif kind == "reach":
                p = flights[k + 1].p0
                foot = hitters[k][1]
                assert foot is not None
                d = np.hypot(p[0] - foot[0], p[1] - foot[1])
                z = p[2]
                out.append(np.array([
                    REACH_W * max(0.0, d - REACH_M),
                    BOUNCE_W * (max(0.0, HIT_Z[0] - z) + max(0.0, z - HIT_Z[1])),
                ]))
            elif kind == "order":
                out.append(np.array([ORDER_W * max(0.0, flights[k + 1].t_start - flights[k + 2].t_start)]))
            elif kind == "net":
                c = _net_crossing(states[k]["grid"])
                gap = 0.0 if c is None else net_height(c[0]) + BALL_R - c[2]
                out.append(np.array([NET_W * max(0.0, gap)]))
            else:  # hitz
                z = flights[k + 1].p0[2]
                out.append(np.array([BOUNCE_W * (max(0.0, HIT_Z[0] - z) + max(0.0, z - HIT_Z[1]))]))
        r = np.concatenate(out)
        return np.nan_to_num(r, nan=1e4, posinf=1e4, neginf=-1e4)

    def solve(x_start: np.ndarray, blocks: list[tuple[str, int, int]], max_nfev: int) -> np.ndarray:
        n_res = sum(size for *_, size in blocks)
        sparsity = lil_matrix((n_res, len(x_start)), dtype=int)
        row = 0
        for kind, k, size in blocks:
            cols = list(range(6 * k, 6 * k + 6)) if kind in ("obs", "ground") else list(range(6 * k, 6 * k + 12))
            if kind in ("bounce", "reach", "hitz"):
                cols = list(range(6 * (k + 1), 6 * (k + 1) + 3))
            tk = [6 * m + k - 1] if kind in ("obs", "ground") and k > 0 else []
            if kind in ("cont", "vcont", "bvel"):
                tk = [6 * m + k] + ([6 * m + k - 1] if k > 0 else [])
            if kind == "order":
                cols, tk = [], [6 * m + k, 6 * m + k + 1]
            if kind == "net":
                cols = list(range(6 * k, 6 * k + 6))
                tk = ([6 * m + k - 1] if k > 0 else []) + ([6 * m + k] if k + 1 < m else [])
            for c in cols + tk:
                sparsity[row : row + size, c] = 1
            row += size
        sol = least_squares(residuals, x_start, bounds=(lb, ub), jac_sparsity=sparsity, loss="soft_l1",
                            f_scale=3.0, x_scale="jac", max_nfev=max_nfev, args=(blocks,))
        return sol.x

    x = solve(x0, blocks, 400)
    # A ball that crosses the net clears it (a ball into the net ends the rally, and its flight stops
    # short of y = 0). Depth from one camera is weak, so a crossing can come out below the tape. The
    # check is added only where the fit above breaks it, and refit from there: from the first-pass
    # depths, a net term in every flight pushed the solver into wrong minima (a bounce slid to the net
    # so that its flight no longer crossed).
    states = sample([flight(x, k) for k in range(m)])
    low = [k for k in range(m) if (c := _net_crossing(states[k]["grid"])) is not None
           and c[2] < net_height(c[0]) + BALL_R]
    if low:
        x = solve(x, blocks + [("net", k, 1) for k in low], NET_REFIT_NFEV)
    flights = [flight(x, k) for k in range(m)]

    # Hand over between flights at the event so every frame of the chain is drawn.
    for k in range(m - 1):
        te = flights[k + 1].t_start
        flights[k].last = int(np.floor(te))
        flights[k + 1].first = int(np.floor(te)) + 1
    events = []
    for k, label in enumerate(labels):
        fl = flights[k + 1]
        if label in (BF, BN):
            events.append(Event(fl.t_start, "bounce", fl.p0 * (1, 1, 0)))
        elif label in (HN, HF):
            events.append(Event(fl.t_start, "hit", fl.p0.copy(), "near" if label == HN else "far"))
    return flights, events


MAX_CONTIGUOUS_GAP = 2  # unexplained frames allowed between arcs that still meet at one event
MAX_BRIDGE_S = 0.5  # longer gaps up to this get a bridging flight (e.g. a hit hidden behind the player)


def _bridge(a: Segment, b: Segment, fps: float) -> Segment:
    """A short arc spanning the frames between a and b, initialised from their ends."""
    pa = _positions(a.params, np.array([(a.end - a.t0) / fps]))[0]
    pb = _positions(b.params, np.array([(b.start - b.t0) / fps]))[0]
    dt = (b.start - a.end) / fps
    v = (pb - pa) / dt + np.array([0.0, 0.0, 0.5 * G * dt])
    return Segment(a.end + 1, b.start - 1, np.r_[pa, v, 0.0, 0.0, -G], a.end + 1, bridge=True)


def chains(segments: list[Segment], fps: float) -> list[list[Segment]]:
    """Group arcs that follow each other closely enough to share events."""
    out: list[list[Segment]] = []
    for seg in segments:
        gap = seg.start - out[-1][-1].end - 1 if out else None
        if gap is not None and gap <= MAX_CONTIGUOUS_GAP:
            out[-1].append(seg)
        elif gap is not None and gap <= MAX_BRIDGE_S * fps:
            out[-1] += [_bridge(out[-1][-1], seg, fps), seg]
        else:
            out.append([seg])
    return out


GAP_OUTLIER_PX = INLIER_PX  # distance from the straight path across a gap that marks a detection as not the ball


def _drop_gap_outliers(segments: list[Segment], obs: np.ndarray) -> np.ndarray:
    """Blank detections between arcs that are off the ball's path (a racket, a ball lying by the fence).

    Gaps too short to be an arc of their own (a bounce just before a hit) hold real detections, and a
    bridge across the gap needs them to time its events, so only those far from the straight line
    between the gap's two ends go; detections outside every chain go too.
    """
    out = np.full_like(obs, np.nan)
    for seg in segments:
        out[seg.start : seg.end + 1] = obs[seg.start : seg.end + 1]
    for a, b in pairwise(segments):
        p, q = obs[a.end], obs[b.start]
        for f in range(a.end + 1, b.start):
            chord = p + (q - p) * (f - a.end) / (b.start - a.end)
            if np.hypot(*(obs[f] - chord)) <= GAP_OUTLIER_PX:
                out[f] = obs[f]
    return out


def reconstruct(
    obs: np.ndarray, cam: Camera | CameraTrack, fps: float, players: pd.DataFrame | None = None, offset: int = 0
) -> tuple[list[Flight], list[Event]]:
    """Full 3D reconstruction of one camera shot. obs is indexed from `offset`."""
    if isinstance(cam, Camera):
        cam = CameraTrack.static(cam, offset, len(obs))
    segments = segment_rally(obs, cam, fps, offset)
    padded = np.full((offset + len(obs), 2), np.nan)
    padded[offset:] = obs
    padded = _drop_gap_outliers(segments, padded)
    flights, events = [], []
    segments = split_at_hits(segments, padded, cam, fps, players)
    for chain in chains(segments, fps):
        labels = label_breaks(chain, padded, cam, players)
        f, e = refine_chain(chain, labels, padded, cam, fps, players)
        flights += f
        events += e
    return flights, events


def ball_per_frame(flights: list[Flight], obs: np.ndarray, cameras: list[Camera | None]) -> pd.DataFrame:
    """Per frame: observed image point, fitted 3D position, and its projection (when in flight)."""
    n = len(obs)
    out = pd.DataFrame({"frame": np.arange(n), "obs_x": obs[:, 0], "obs_y": obs[:, 1]})
    for col in ("X", "Y", "Z", "u", "v", "speed_kmh"):
        out[col] = np.nan
    out["flight"] = -1
    for i, fl in enumerate(flights):
        frames = np.arange(max(fl.first, 0), min(fl.last, n - 1) + 1)
        if len(frames) == 0:
            continue
        X, V = fl.state(frames)
        out.loc[frames, ["X", "Y", "Z"]] = X
        for j, f in enumerate(frames):
            cam = cameras[f]
            if cam is not None:
                out.loc[f, ["u", "v"]] = cam.project(X[j])[0]
        out.loc[frames, "speed_kmh"] = np.linalg.norm(V, axis=1) * 3.6
        out.loc[frames, "flight"] = i
    return out
