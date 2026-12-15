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

from .camera import Camera, CameraTrack, Lens
from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, NET_CENTRE_HEIGHT, NET_POST_HEIGHT, NET_POST_X

G = 9.81
# Air force per unit coefficient and speed^2: rho * A / (2 m) for a tennis ball (1.225 kg/m3, r 33 mm, 57 g).
AIR_K = 1.225 * np.pi * 0.033**2 / (2 * 0.057)
# Drag, Cd 0.69: the textbook smooth-ball 0.55 left bounces on broadcast footage too slow and flat; with
# spin fitted per flight, 1.25x that kept every event and gave the lowest reprojection on the sample
# clips. Fuzzy tennis balls measure 0.55-0.75.
K_DRAG = 0.69 * AIR_K
INLIER_PX = 25.0  # residual cap: detections further than this from an arc count as outliers
SEGMENT_PENALTY = 2 * INLIER_PX**2
# Spans in seconds and on-screen speeds in px/s, so 60 fps video gets the same spans as the 25 fps
# broadcast clips these were tuned on (the values are those clips' frame counts / 25).
MIN_OBS_S = 0.24  # an arc needs as many detections as this long a run has
MIN_LEN_S, MAX_LEN_S = 0.24, 4.0
GROUND_LEAD_S = 0.02  # fallback arcs touch the ground this long before their first (or after their last) observation
GROUND_RETRY_PENALTY = SEGMENT_PENALTY


def _n(seconds: float, fps: float) -> int:
    """Frames (or detections) in a run this long."""
    return max(1, round(seconds * fps))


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


def drop_static(
    cands: pd.DataFrame,
    fps: float,
    tracks: list[CameraTrack] | None = None,
    radius: float = 4.0,
    min_repeats_s: float = 0.16,
    min_gap_s: float = 0.16,
) -> pd.DataFrame:
    """Remove blobs that sit still across many frames (logos, a ball lying on court).

    Only repeats at least min_gap_s apart count, so a distant ball that
    moves just a few pixels per frame is not mistaken for a static blob. With the shots'
    camera tracks, a blob also counts as static when it is still in its shot's reference view: a
    ball lying on court slides across the screen while the camera pans, but TV graphics do not.
    """
    if cands.empty:
        return cands
    fr = cands.frame.to_numpy()
    far_apart = np.abs(fr[:, None] - fr[None, :]) >= _n(min_gap_s, fps)
    min_repeats = _n(min_repeats_s, fps)

    def repeats(xy: np.ndarray) -> np.ndarray:
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        return ((d < radius) & far_apart).sum(axis=1)

    screen = cands[["x", "y"]].to_numpy(float)
    world = screen.copy()
    for t in tracks or []:
        sel = (fr >= t.start) & (fr < t.start + len(t))
        if sel.any():
            world[sel] = t.to_reference(screen[sel], fr[sel])
    static = repeats(screen) >= min_repeats
    if tracks:
        static |= repeats(world) >= min_repeats
    return cands.loc[~static]


def link_tracklets(cands: pd.DataFrame, fps: float, max_gap_s: float = 0.12, max_speed_px_s: float = 3750.0
                   ) -> pd.Series:
    """Greedy constant-velocity linking; returns a tracklet id per candidate row."""
    max_gap, max_step_px = _n(max_gap_s, fps), max_speed_px_s / fps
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


def choose_observations(cands: pd.DataFrame, n_frames: int, fps: float, tracks: list[CameraTrack] | None = None
                        ) -> np.ndarray:
    """One (x, y) per frame (NaN if none): the candidate on the longest tracklet."""
    obs = np.full((n_frames, 2), np.nan)
    cands = drop_static(cands, fps, tracks)
    if cands.empty:
        return obs
    cands = cands.assign(tracklet=link_tracklets(cands, fps))
    length = cands.groupby("tracklet").frame.transform("size")
    cands = cands[length >= _n(0.12, fps)].assign(length=length)
    for frame, grp in cands.groupby("frame"):
        f = int(frame)  # type: ignore[arg-type]
        if f < n_frames:
            best = grp.sort_values(["length", "score"], ascending=False).iloc[0]
            obs[f] = best.x, best.y
    return obs


# --- arc fitting ---------------------------------------------------------------------------


def fit_arc(
    frames: np.ndarray, uv: np.ndarray, P: np.ndarray, fps: float, t0: int, ground_at: float | None = None,
    start_xy: np.ndarray | None = None,
) -> np.ndarray | None:
    """Arc parameters p0(3), v(3), a(3) for observations uv (N, 2) at the given frames.

    P is one projection matrix (3, 4) or one per observation (N, 3, 4). With ground_at (seconds from
    t0), the arc is constrained to touch the ground then (z = 0). With start_xy, it starts (at t0)
    above that ground point.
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
        free = np.ones(6, bool)
        if start_xy is not None:
            b = b - A[:, 0] * start_xy[0] - A[:, 1] * start_xy[1]
            free[:2] = False
        if ground_at is not None:
            # Substitute p0z = -vz * tg - az * tg^2 / 2, which drops p0z from the unknowns.
            tg = ground_at
            b = b + A[:, 2] * 0.5 * accel[2] * tg**2
            A = A.copy()
            A[:, 5] -= tg * A[:, 2]
            free[2] = False
        weights = np.ones(len(b))
        for _ in range(2):
            # Algebraic error scales with depth; reweighting by 1/depth approximates pixel error.
            sol, *_ = np.linalg.lstsq(A[:, free] * weights[:, None], b * weights, rcond=None)
            full = np.zeros(6)
            full[free] = sol
            if start_xy is not None:
                full[:2] = start_xy
            if ground_at is not None:
                full[2] = -full[5] * ground_at - 0.5 * accel[2] * ground_at**2
            params = np.r_[full, accel]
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
        # behind the camera. Try it as an arc that starts with a bounce, or ends with one (a serve
        # starts high, so only its landing can pin it), which pins depth. Only arcs the free fit rejects
        # get this, at a price, so arcs that fit freely keep their segmentation.
        cost, params = _segment_cost_fit(frames, uv, cam, fps, -GROUND_LEAD_S)
        t_end = (frames[-1] - frames[0]) / fps + GROUND_LEAD_S
        end_cost, end_params = _segment_cost_fit(frames, uv, cam, fps, t_end)
        # Pinning the end lets loose detections (a dead ball, a fault into the net, a volley the fit
        # moves) pass as arcs. On the clips, only serve-shaped ones were right.
        if end_params is not None and end_cost < cost and _serve_shaped(end_params, t_end):
            cost, params = end_cost, end_params
        cost += GROUND_RETRY_PENALTY
    return cost, params


SERVE_Z = (1.5, 3.3)  # contact height of a serve or smash
SERVE_FROM_BASELINE_M = 3.0  # how far from the baseline (either way) a serve can start


def _serve_shaped(params: np.ndarray, t_land: float) -> bool:
    """Starts at serve height near a baseline and lands on the other side of the net."""
    start, land = params[:3], _positions(params, np.array([t_land]))[0]
    near_baseline = abs(abs(start[1]) - HALF_LENGTH) <= SERVE_FROM_BASELINE_M
    return SERVE_Z[0] <= start[2] <= SERVE_Z[1] and near_baseline and start[1] * land[1] < 0


def _segment_cost_fit(
    frames: np.ndarray, uv: np.ndarray, cam: CameraTrack, fps: float, ground_at: float | None
) -> tuple[float, np.ndarray | None]:
    t0 = int(frames[0])
    keep = np.ones(len(frames), bool)
    params = np.zeros(9)
    for _ in range(2):
        if keep.sum() < _n(MIN_OBS_S, fps):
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
    min_len, max_len, min_obs = _n(MIN_LEN_S, fps), _n(MAX_LEN_S, fps), _n(MIN_OBS_S, fps)
    best = np.zeros(n + 1)
    choice: list[tuple[int, np.ndarray] | None] = [None] * (n + 1)
    for k in range(1, n + 1):
        best[k] = best[k - 1] + (outlier_cost if seen[k - 1] else 0.0)
        choice[k] = None
        if not seen[k - 1]:
            continue  # arcs end on an observed frame
        for length in range(min_len, min(max_len, k) + 1):
            s = k - length
            if not seen[s]:
                continue
            idx = np.nonzero(seen[s:k])[0] + s
            if len(idx) < min_obs or len(idx) < 0.5 * length:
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


ISLAND_JUMP_K = 3.0  # an arc entered and left by on-screen jumps this many times its own speed is not the ball
ISLAND_MIN_JUMP_PX_S = 1000.0  # ... and at least this fast (px/s)


def _island_frames(segments: list[Segment], obs: np.ndarray, offset: int, fps: float) -> list[int]:
    """Frames (local) of arcs that the ball's detections on both sides jump into and out of.

    Near a hitter the detector can follow the racket or arm for several frames while missing the ball:
    a smooth, short arc that the segmentation happily takes, which pushes the real hit to its end. The
    ball reappears where it left off, so the arc is cut off from the detections just before and after
    it by jumps much larger than its own on-screen speed. Each neighbour must be a run of at least two
    detections that move less than the jump, so one stray detection cannot cut a real arc out.
    """
    def seen(f: int) -> bool:
        return 0 <= f < len(obs) and not np.isnan(obs[f, 0])

    def cut_off(edge: int, inner: int, outer: int) -> bool:
        if not (seen(edge) and seen(inner) and seen(outer) and seen(outer + (outer - edge))):
            return False
        jump = np.hypot(*(obs[outer] - obs[edge]))
        own = np.hypot(*(obs[inner] - obs[edge]))
        step = np.hypot(*(obs[outer + (outer - edge)] - obs[outer]))
        return jump > max(ISLAND_JUMP_K * own, ISLAND_MIN_JUMP_PX_S / fps) and step < jump / 2

    out: list[int] = []
    for seg in segments:
        s, e = seg.start - offset, seg.end - offset
        if cut_off(s, s + 1, s - 1) and cut_off(e, e - 1, e + 1):
            out += range(s, e + 1)
    return out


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
# A ball nobody returns bounces again on the same side (point_22 354, then 370 behind the baseline).
# Without this the two bounces tie and the later one can win. Only at the end of a rally.
DOUBLE_BOUNCE = -3.0


def _transition(a: str, b: str, double_bounce: bool = False) -> float:
    context = a.rstrip("~")
    if b.endswith("~"):
        return NONE_COST if b.rstrip("~") == context else -50.0
    if double_bounce and b == context in (BF, BN):
        return DOUBLE_BOUNCE
    return _EVENT_TRANSITION[context].get(b, -50.0)
MISS = -6.0  # log-likelihood when the image contradicts a state
# Racket reach around a player box, in box widths / heights. Labelled hits are within 0.64 widths at
# contact, but a break can sit a frame or two off it; at 0.8, real hits were lost on other clips.
BOX_REACH_W, BOX_REACH_H = 1.5, 0.45
MIN_REACH_PX = 30.0
AWAY_PX_S = 50.0  # on-screen vertical speed that says the ball heads to the other end
BOUNCE_VX_S = 0.2  # run of observations each side for the on-screen vx check at a bounce
BOUNCE_VX_TOL_PX_S = 125.0  # noise allowed in that check
TURN_VX_PX_S = 25.0  # on-screen sideways speed each side of a hit that reverses it
BOUNCE_VX_GAIN = 1.3  # a bounce does not speed the ball up (allowing for perspective)
BOUNCE_DVY_PX_S = 125.0  # drop in on-screen vertical speed a bounce must show; seen: 250-1250
BOUNCE_IN_M = 1.0  # margin around the court lines for an "in" bounce (image point is a frame or so off)


def _image_point(frame: int, obs: np.ndarray, fps: float) -> np.ndarray | None:
    reach = _n(0.08, fps)
    for d in sorted(range(-reach, reach + 1), key=lambda d: (abs(d), d)):
        f = frame + d
        if 0 <= f < len(obs) and not np.isnan(obs[f, 0]):
            return obs[f]
    return None


def _screen_dv(start: int, obs: np.ndarray, fps: float, span_s: float = 0.24) -> float:
    """Mean on-screen vertical speed (px/frame, + = down) over the first observations after start."""
    n = _n(span_s, fps)
    idx = [f for f in range(start, min(start + 3 * n, len(obs))) if not np.isnan(obs[f, 1])][:n]
    if len(idx) < 2:
        return 0.0
    return float(np.polyfit(idx, obs[idx, 1], 1)[0])


def _screen_vx(frames: range, obs: np.ndarray, n: int = 6) -> float | None:
    """On-screen horizontal speed (px/frame) over up to n observations in frames."""
    idx = [f for f in frames if 0 <= f < len(obs) and not np.isnan(obs[f, 0])][:n]
    return float(np.polyfit(idx, obs[idx, 0], 1)[0]) if len(idx) >= 2 else None


def _bounce_keeps_vx(a: Segment, b: Segment, obs: np.ndarray, fps: float) -> bool:
    """A bounce keeps the ball's horizontal direction and slows it; on screen, vx keeps its sign.

    Hits usually reverse it. Only used to rule a bounce out: a hit can keep vx by chance.
    """
    n = _n(BOUNCE_VX_S, fps)
    before = _screen_vx(range(a.end, a.end - 3 * n, -1), obs, n)
    after = _screen_vx(range(b.start, b.start + 3 * n), obs, n)
    if before is None or after is None:
        return True
    tol = BOUNCE_VX_TOL_PX_S / fps
    return -tol <= after * np.sign(before) <= abs(before) * BOUNCE_VX_GAIN + tol


def _reach_score(point: np.ndarray, box: pd.Series) -> float | None:
    """Log-likelihood of a hit at point by the player in box: 0 inside the box, falling to -1 at the
    edge of racket reach; None beyond it.

    The grading picks the right break when two nearby breaks (either end of a short bridge) are
    both within reach.
    """
    w, h = box.x2 - box.x1, box.y2 - box.y1
    mx, my = max(BOX_REACH_W * w, MIN_REACH_PX), max(BOX_REACH_H * h, MIN_REACH_PX)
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
    min_len, min_obs, away = _n(MIN_LEN_S, fps), _n(MIN_OBS_S, fps), AWAY_PX_S / fps
    for seg in segments:
        best: tuple[float, Segment, Segment] | None = None
        for f in range(seg.start + min_len - 1, seg.end - min_len + 1):
            if np.isnan(obs[f, 0]) or np.isnan(obs[f + 1, 0]):
                continue  # both halves start and end on observed frames, like the segmentation's arcs
            before = _screen_dy_before(f, obs, fps)
            after = _screen_dv(f + 1, obs, fps)
            boxes = {r.side: r for _, r in players[players.frame == f].iterrows()}
            turns = {"near": before > 0 and after < -away, "far": before < 0 and after > away}
            if not any(turns[s] and s in boxes and _reach_score(obs[f], boxes[s]) is not None for s in turns):
                continue
            halves = []
            for lo, hi in ((seg.start, f), (f + 1, seg.end)):
                idx = np.nonzero(~np.isnan(obs[lo : hi + 1, 0]))[0] + lo
                if len(idx) < min_obs:
                    break
                cost, params = _segment_cost(idx.astype(float), obs[idx], cam, fps)
                if params is None:
                    break
                halves.append((cost, Segment(lo, hi, params, lo)))
            if len(halves) == 2 and (best is None or halves[0][0] + halves[1][0] < best[0]):
                best = (halves[0][0] + halves[1][0], halves[0][1], halves[1][1])
        out += [best[1], best[2]] if best else [seg]
    return out


def _screen_dy_before(end: int, obs: np.ndarray, fps: float, span_s: float = 0.2) -> float:
    """Mean on-screen vertical speed (px/frame, + = down) over the last observations up to end."""
    n = _n(span_s, fps)
    idx = [f for f in range(end, max(end - 3 * n, -1), -1) if not np.isnan(obs[f, 1])][:n]
    if len(idx) < 2:
        return 0.0
    return float(np.polyfit(idx, obs[idx, 1], 1)[0])


def label_breaks(
    segments: list[Segment], obs: np.ndarray, cam: CameraTrack, fps: float, players: pd.DataFrame | None,
    forced: dict[int, str] | None = None,
) -> list[str]:
    """Most likely event at each break between consecutive arcs (Viterbi over the rally grammar).

    forced maps break indices to labels decided elsewhere (split_half_volleys)."""
    if len(segments) < 2:
        return []
    return _rally_path(_break_emissions(segments, obs, cam, fps, players, forced))


def label_chain(
    segments: list[Segment], obs: np.ndarray, cam: CameraTrack, fps: float, players: pd.DataFrame | None,
    forced: dict[int, str] | None = None,
) -> tuple[str | None, list[str]]:
    """label_breaks, plus a hit at the chain's start (HN, HF) or None.

    A chain's first arc can start with a hit: a serve whose toss is too short for an arc of its own
    (point_11 4), or a shot after a gap too long to bridge. It shows as at any break: the ball within
    a player's reach and heading to the other end on screen. Decoded with the breaks, so the rally
    grammar sees it.
    """
    emit = np.vstack([_start_emissions(segments[0], obs, fps, players),
                      _break_emissions(segments, obs, cam, fps, players, forced)])
    path = _rally_path(emit)
    return (path[0] if path[0] in (HN, HF) else None), path[1:]


START_MIN_VH = 5.0  # m/s along the ground a chain's first arc needs to start with a hit (tosses: 0.3-1.6)
TOSS_FALL_PX = 30.0  # on-screen fall from the top of a chain's first arc to its end that marks a toss
TOSS_SIDEWAYS_PX = 40.0  # ... with at most this much sideways travel on screen


def _start_emissions(seg: Segment, obs: np.ndarray, fps: float, players: pd.DataFrame | None) -> np.ndarray:
    row = np.full(len(STATES), MISS)
    row[len(EVENTS) :] = 0.0
    point = _image_point(seg.start, obs, fps)
    # A serve's toss also leaves the server's hand heading up the screen. It goes almost straight up
    # (point_07), and on screen it comes back down within the arc without moving sideways (point_26,
    # whose first-pass depth gave it 12 m/s along the ground). Tosses on the clips fall back 43-53 px
    # and move 5-18 px sideways; serves fall back 0-20 px (descending steeply just before they land)
    # and move 90-377 px sideways. Only the near player's: the far player's starting hit needs the ball
    # heading down the screen, and a toss starts upwards (their shots then fall back as a matter of course).
    uv = obs[seg.start : seg.end + 1]
    uv = uv[~np.isnan(uv[:, 1])]
    toss = len(uv) > 0 and (uv[-1, 1] - uv[:, 1].min() > TOSS_FALL_PX and abs(uv[-1, 0] - uv[0, 0]) < TOSS_SIDEWAYS_PX)
    if point is None or players is None or np.hypot(*seg.velocity(seg.start, fps)[:2]) < START_MIN_VH:
        return row
    dv = _screen_dv(seg.start, obs, fps)
    boxes = {r.side: r for _, r in players[players.frame == seg.start].iterrows()}
    for side, state, away in (("near", HN, dv < -AWAY_PX_S / fps), ("far", HF, dv > AWAY_PX_S / fps)):
        score = _reach_score(point, boxes[side]) if side in boxes and away else None
        if score is not None and not (toss and side == "near"):
            row[STATES.index(state)] = score
    return row


def _break_emissions(
    segments: list[Segment], obs: np.ndarray, cam: CameraTrack, fps: float, players: pd.DataFrame | None,
    forced: dict[int, str] | None,
) -> np.ndarray:
    n = len(segments) - 1
    emit = np.full((max(n, 0), len(STATES)), MISS)
    emit[:, len(EVENTS) :] = 0.0
    forced = forced or {}
    for k, (a, b) in enumerate(pairwise(segments)):
        if k in forced:
            emit[k] = -50.0
            emit[k, STATES.index(forced[k])] = 0.0
            continue
        frame = b.start if a.bridge else a.end  # a bridge's end is unobserved: look where the ball reappears
        point = _image_point(frame, obs, fps)
        if point is None:
            continue
        dv = _screen_dv(b.start, obs, fps)
        boxes = {} if players is None else {r.side: r for _, r in players[players.frame == frame].iterrows()}
        # A shot hit high from the far end (or low from the near end) can keep the ball's on-screen
        # vertical direction for a while, but a hit that sends it back across reverses its sideways
        # motion on screen. A bounce keeps that direction.
        n = _n(BOUNCE_VX_S, fps)
        vx_in = _screen_vx(range(a.end, a.end - 3 * n, -1), obs, n)
        vx_out = _screen_vx(range(b.start, b.start + 3 * n), obs, n)
        turned = (vx_in is not None and vx_out is not None and vx_in * vx_out < 0
                  and min(abs(vx_in), abs(vx_out)) > TURN_VX_PX_S / fps)
        for side, state, away in (("near", HN, dv < -AWAY_PX_S / fps), ("far", HF, dv > AWAY_PX_S / fps)):
            score = _reach_score(point, boxes[side]) if side in boxes and (away or turned) else None
            if score is not None:
                emit[k, STATES.index(state)] = score
        g = cam.at(frame).image_to_ground(point[None])[0]
        # A bounce turns the ball upwards, so its on-screen vertical speed drops sharply. A split in the
        # middle of a flight (the first-pass arc cannot follow drag over a long flight) shows no drop:
        # gravity keeps pulling the ball down the screen.
        before = _screen_dy_before(a.end if not a.bridge else b.start - 1, obs, fps)
        after = dv
        if b.bridge:
            # A bridge spans a gap with an event at each end; the detections past it belong to the next
            # shot. Measure from the bounce point over the bridge's own detections.
            idx = [f for f in range(a.end, b.end + 1) if not np.isnan(obs[f, 1])]
            after = float(np.polyfit(idx, obs[idx, 1], 1)[0]) if len(idx) >= 2 else dv
        kink = after - before < -BOUNCE_DVY_PX_S / fps
        if abs(g[0]) < DOUBLES_HALF_WIDTH + 3 and abs(g[1]) < HALF_LENGTH + 4 and kink and _bounce_keeps_vx(a, b, obs, fps):
            inside = abs(g[0]) < DOUBLES_HALF_WIDTH + BOUNCE_IN_M and abs(g[1]) < HALF_LENGTH + BOUNCE_IN_M
            # Slight preference for hits when both fit. A bounce outside the court ends the rally, so it
            # is unlikely anywhere but the last break.
            emit[k, STATES.index(BF if g[1] > 0 else BN)] = -0.5 if inside else -2.5
    return emit


def _rally_path(emit: np.ndarray) -> list[str]:
    """Best labels for the breaks' emission log-likelihoods (breaks x STATES)."""
    path = _viterbi(emit, double_bounce=True)
    events = [(k, lab) for k, lab in enumerate(path) if lab in EVENTS]
    doubles = [k for (k, a), (_, b) in pairwise(events) if a == b]
    if doubles and any(lab in (HN, HF) for k, lab in events if k > doubles[0]):
        path = _viterbi(emit)  # the rally went on, so the ball did not bounce twice
    return path


def _viterbi(emit: np.ndarray, double_bounce: bool = False) -> list[str]:
    n = len(emit)
    score = emit[0].copy()
    score[len(EVENTS) :] += NONE_COST  # a first break that is "nothing" pays for it too
    back = np.zeros((n, len(STATES)), int)
    for k in range(1, n):
        new = np.full(len(STATES), -np.inf)
        for j, sj in enumerate(STATES):
            for i, si in enumerate(STATES):
                cand = score[i] + _transition(si, sj, double_bounce)
                if cand > new[j]:
                    new[j], back[k, j] = cand, i
        score = new + emit[k]
    path = [int(np.argmax(score))]
    for k in range(n - 1, 0, -1):
        path.append(back[k, path[-1]])
    return [STATES[i] for i in path[::-1]]


# --- refinement with drag ------------------------------------------------------------------


def _accel(vx: float, vy: float, vz: float, lift: float) -> tuple[float, float, float]:
    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    k = K_DRAG * speed
    h = math.sqrt(vx * vx + vy * vy)
    if h < 1e-9:
        return -k * vx, -k * vy, -G - k * vz
    # Magnus force from spin about a horizontal axis across the flight: perpendicular to the velocity in
    # its vertical plane, turning it down for topspin (lift > 0) and up for slice.
    s = AIR_K * lift * speed / h
    return -k * vx + s * vx * vz, -k * vy + s * vy * vz, -G - k * vz - s * h * h


def propagate(
    p0: np.ndarray, v0: np.ndarray, times: np.ndarray, max_step: float, lift: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """RK4-integrate a ball under gravity, quadratic drag and spin (lift coefficient, + for topspin);
    positions and velocities at times >= 0."""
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
            a1 = _accel(vx, vy, vz, lift)
            a2 = _accel(vx + 0.5 * h * a1[0], vy + 0.5 * h * a1[1], vz + 0.5 * h * a1[2], lift)
            a3 = _accel(vx + 0.5 * h * a2[0], vy + 0.5 * h * a2[1], vz + 0.5 * h * a2[2], lift)
            a4 = _accel(vx + h * a3[0], vy + h * a3[1], vz + h * a3[2], lift)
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
    lift: float = 0.0  # spin as a lift coefficient: + topspin, - slice

    def state(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dt = (np.asarray(frames, float) - self.t_start) / self.fps
        return propagate(self.p0, self.v0, np.maximum(dt, 0.0), 1.0 / self.fps, self.lift)

    def position(self, frames: np.ndarray) -> np.ndarray:
        return self.state(frames)[0]


@dataclass
class Event:
    frame: float
    kind: str  # "bounce" | "hit"
    position: np.ndarray  # world (x, y, z)
    player: str | None = None  # hitter: "near" | "far"
    speed_kmh: float | None = None  # hits: speed off the racket (see launch_speed)


CONTINUITY_W = 100.0  # px of residual per metre of gap between consecutive arcs at their event
BOUNCE_W = 200.0  # px per metre the ball misses the ground at a bounce
GROUND_W = 200.0  # px per metre below ground
REACH_M = 1.5  # metres a hit may be from the hitter's feet (racket + arm)
REACH_W = 100.0  # px of residual per metre beyond that
HIT_Z = (0.1, 3.3)  # plausible contact heights (serve at the top)
MAX_SPEED = 75.0
NP = 7  # parameters per flight in the chain fit
# Spin, as a lift coefficient per flight (+ topspin, - slice): the range measured for tennis balls. Each
# ball has its own spin, but from one camera spin trades against depth, so it is pulled towards 0, and
# hard where a flight has no event at one end and the image alone would set it.
LIFT_RANGE = (-0.25, 0.35)
LIFT_W = 20.0  # px of residual per unit lift, for a flight with an event at both ends
LIFT_W_LOOSE = 200.0
LIFT_CONT_W = 100.0  # px per unit lift change at a break that is not an event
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
ORDER_W_S = 2500.0  # px per second two event times cross
START_LEAD_S = 0.04  # how long before its first detection a chain's starting hit may be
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


def _hitter_ground(players: pd.DataFrame | None, frame: int, side: str, fps: float) -> np.ndarray | None:
    if players is None:
        return None
    reach = _n(0.08, fps)
    rows = players[(players.side == side) & (players.frame.between(frame - reach, frame + reach))]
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
    start: str | None = None,
) -> tuple[list[Flight], list[Event]]:
    """Jointly fit a chain of arcs with drag, soft continuity at events, and bounce / reach anchors.

    start is a hit at the chain's start (label_chain): its time is then free, up to START_LEAD_S
    before the first detection, and the hitter's reach anchors the first flight's start."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    m = len(segments)
    nb = m - 1
    # Parameters: per flight p0(3), v0(3), lift; then per break its time te.
    x0, lb, ub = [], [], []
    for seg in segments:
        p = _positions(seg.params, np.array([0.0]))[0]
        v = np.clip(seg.params[3:6], -MAX_SPEED + 1, MAX_SPEED - 1)
        x0 += [*p, *v, 0.0]
        lb += [-30, -40, -1, -MAX_SPEED, -MAX_SPEED, -MAX_SPEED, LIFT_RANGE[0]]
        ub += [30, 40, 25, MAX_SPEED, MAX_SPEED, MAX_SPEED, LIFT_RANGE[1]]
    for k, (a, b) in enumerate(pairwise(segments)):
        # Events next to a bridge may be anywhere in the unobserved gap it spans.
        lo = float(segments[k - 1].end if a.bridge and k > 0 else a.end)
        hi = float(segments[k + 2].start if b.bridge and k + 2 < m else b.start)
        hi = max(hi, lo + 1e-3)
        # Start a bridge's two events at thirds of its gap, so neither starts stuck at an edge.
        x0.append(lo + (hi - lo) / 3 if b.bridge else hi - (hi - lo) / 3 if a.bridge else (lo + hi) / 2)
        lb.append(lo)
        ub.append(hi)
    ts_col = NP * m + nb  # the first flight's start time, when it is a hit
    if start:
        x0.append(segments[0].start - 0.5 * START_LEAD_S * fps)
        lb.append(segments[0].start - START_LEAD_S * fps)
        ub.append(float(segments[0].start))
    x0 = np.clip(np.array(x0, float), np.array(lb) + 1e-6, np.array(ub) - 1e-6)

    def t_start(x: np.ndarray, k: int) -> float:
        if k == 0:
            return float(x[ts_col]) if start else float(segments[0].start)
        return float(x[NP * m + k - 1])

    def tcols(k: int) -> list[int]:
        """Parameter column of flight k's start time, if it is free."""
        return [NP * m + k - 1] if k > 0 else [ts_col] if start else []

    def flight(x: np.ndarray, k: int) -> Flight:
        seg = segments[k]
        o = NP * k
        return Flight(t_start(x, k), x[o : o + 3], x[o + 3 : o + 6], seg.start, seg.end, fps, float(x[o + 6]))

    obs_frames = [np.nonzero(~np.isnan(obs[s.start : s.end + 1, 0]))[0] + s.start for s in segments]
    hitters = []
    for k in range(nb):
        side = "near" if labels[k] == HN else "far" if labels[k] == HF else None
        frame = round((segments[k].end + segments[k + 1].start) / 2)
        hitters.append((side, _hitter_ground(players, frame, side, fps) if side else None))
    start_foot = _hitter_ground(players, segments[0].start, "near" if start == HN else "far", fps) if start else None

    # Residual layout, so the Jacobian sparsity can be declared (each block touches few parameters).
    blocks: list[tuple[str, int, int]] = []  # (kind, index, size)
    is_event = [lab in EVENTS for lab in labels]
    anchored = [(is_event[k - 1] if k > 0 else start is not None) and k < nb and is_event[k] for k in range(m)]
    for k in range(m):
        blocks.append(("obs", k, 2 * len(obs_frames[k])))
        blocks.append(("ground", k, len(obs_frames[k])))
        blocks.append(("lift", k, 1))
    for k in range(nb):
        blocks.append(("cont", k, 3))
        if labels[k].endswith("~"):
            blocks.append(("vcont", k, 4))  # no event: the same flight goes on, velocity and spin included
        if labels[k] in (BF, BN):
            blocks.append(("bounce", k, 1))
            blocks.append(("bvel", k, 3))
        elif labels[k] in (HN, HF):
            blocks.append(("reach", k, 2) if hitters[k][1] is not None else ("hitz", k, 1))
        if segments[k + 1].bridge and k + 1 < nb:
            blocks.append(("order", k, 1))  # the bridge's two event times must not cross
    if start:
        blocks.append(("sreach", 0, 2) if start_foot is not None else ("shitz", 0, 1))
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
                out.append(np.r_[VCONT_W * (states[k]["end_v"] - flights[k + 1].v0),
                                 LIFT_CONT_W * (flights[k].lift - flights[k + 1].lift)])
            elif kind == "lift":
                out.append(np.array([(LIFT_W if anchored[k] else LIFT_W_LOOSE) * flights[k].lift]))
            elif kind == "bounce":
                out.append(np.array([BOUNCE_W * flights[k + 1].p0[2]]))
            elif kind == "bvel":
                out.append(BVEL_W * _bounce_velocity_excess(states[k]["end_v"], flights[k + 1].v0))
            elif kind in ("reach", "sreach"):
                p, foot = (flights[k + 1].p0, hitters[k][1]) if kind == "reach" else (flights[0].p0, start_foot)
                assert foot is not None
                d = np.hypot(p[0] - foot[0], p[1] - foot[1])
                z = p[2]
                out.append(np.array([
                    REACH_W * max(0.0, d - REACH_M),
                    BOUNCE_W * (max(0.0, HIT_Z[0] - z) + max(0.0, z - HIT_Z[1])),
                ]))
            elif kind == "order":
                out.append(np.array([ORDER_W_S / fps * max(0.0, flights[k + 1].t_start - flights[k + 2].t_start)]))
            elif kind == "net":
                c = _net_crossing(states[k]["grid"])
                gap = 0.0 if c is None else net_height(c[0]) + BALL_R - c[2]
                out.append(np.array([NET_W * max(0.0, gap)]))
            else:  # hitz, shitz
                z = flights[k + 1 if kind == "hitz" else 0].p0[2]
                out.append(np.array([BOUNCE_W * (max(0.0, HIT_Z[0] - z) + max(0.0, z - HIT_Z[1]))]))
        r = np.concatenate(out)
        return np.nan_to_num(r, nan=1e4, posinf=1e4, neginf=-1e4)

    def solve(x_start: np.ndarray, blocks: list[tuple[str, int, int]], max_nfev: int) -> np.ndarray:
        n_res = sum(size for *_, size in blocks)
        sparsity = lil_matrix((n_res, len(x_start)), dtype=int)
        row = 0
        for kind, k, size in blocks:
            own = list(range(NP * k, NP * k + NP))
            cols = own if kind in ("obs", "ground") else list(range(NP * k, NP * k + 2 * NP))
            if kind in ("bounce", "reach", "hitz"):
                cols = list(range(NP * (k + 1), NP * (k + 1) + 3))
            if kind in ("sreach", "shitz"):
                cols = [0, 1, 2]
            tk = tcols(k) if kind in ("obs", "ground") else []
            if kind in ("cont", "vcont", "bvel"):
                tk = [NP * m + k] + tcols(k)
            if kind == "order":
                cols, tk = [], [NP * m + k, NP * m + k + 1]
            if kind == "net":
                cols = own
                tk = tcols(k) + ([NP * m + k] if k + 1 < m else [])
            if kind == "lift":
                cols, tk = [NP * k + 6], []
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
    if start:
        flights[0].first = int(np.ceil(flights[0].t_start))
        events.append(Event(flights[0].t_start, "hit", flights[0].p0.copy(), "near" if start == HN else "far"))
    for k, label in enumerate(labels):
        fl = flights[k + 1]
        if label in (BF, BN):
            events.append(Event(fl.t_start, "bounce", fl.p0 * (1, 1, 0)))
        elif label in (HN, HF):
            events.append(Event(fl.t_start, "hit", fl.p0.copy(), "near" if label == HN else "far"))
    return flights, events


LEAD_IN_S = 0.6  # how far before a chain to look for a flight into it too short to be an arc
LEAD_IN_MIN_S = 0.12
LEAD_IN_SPEEDUP = 2.0  # on-screen speed after a lead-in flight's start, over the speed into it


def _screen_speed(obs: np.ndarray, a: int, b: int) -> float:
    return float(np.hypot(*(obs[b] - obs[a]))) / (b - a)


def _lead_in_flight(
    first: Segment, obs: np.ndarray, prev_end: int, cam: CameraTrack, fps: float, players: pd.DataFrame | None
) -> tuple[Segment, np.ndarray] | None:
    """A flight into a chain with too few detections for an arc of its own, landing where it starts.

    point_17's serve has four detections before its bounce (TrackNet misses the rest), fewer than
    an arc needs (MIN_OBS_S), so the chain started at the bounce with no serve and no bounce. Detections up to LEAD_IN_S
    before the chain (after the one before it) are fitted as one flight that lands half a frame
    before the chain's first frame. The longest run ending at the chain that fits is kept, which
    leaves out a toss before the serve; stray detections in it (another tracklet's, in frames the
    ball's own has none) are dropped worst first. It must start where a player can hit it, and land
    on the other side of the net. Returns the flight and the detections it explains.
    """
    if players is None:
        return None
    lo = max(prev_end + 1, first.start - int(LEAD_IN_S * fps), 0)
    seen = np.nonzero(~np.isnan(obs[lo : first.start, 0]))[0] + lo
    t_land = (first.start - 0.5) / fps

    def fit(idx: np.ndarray, run: np.ndarray, foot: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The flight from above foot through idx (t = 0 at idx[0]) landing at t_land, and the
        detections of run it explains."""
        t0 = int(idx[0])
        params = fit_arc(idx.astype(float), obs[idx], cam.P(idx.astype(float)), fps, t0,
                         ground_at=t_land - t0 / fps, start_xy=foot)
        if params is None:
            return run[:0], None
        X = _positions(params, (run - t0) / fps)
        return run[np.linalg.norm(cam.project(X, run.astype(float)) - obs[run], axis=1) <= INLIER_PX], params

    min_obs = _n(LEAD_IN_MIN_S, fps)
    for i in range(len(seen) - min_obs + 1):
        t0 = int(seen[i])
        for side in ("near", "far"):
            # Depth along the camera's rays is free with so few detections (a start high up mid-court
            # projects like one at the server), so the flight starts above the hitter's feet.
            foot = _hitter_ground(players, t0, side, fps)
            box = players[(players.frame == t0) & (players.side == side)]
            # On screen too: the end of a toss, dropping to the contact point, fits the serve's flight
            # (point_17 4-6) but is above the server's reach on screen.
            if foot is None or box.empty or _reach_score(obs[t0], box.iloc[0]) is None:
                continue
            # With start and landing pinned, two detections fix the flight: try the start with each
            # other one and keep the flight most detections agree with (a stray can make a fit
            # through all of them fail outright).
            run = seen[i:]
            idx = max((fit(np.array([t0, j]), run, foot)[0] for j in run[1:]), key=len)
            if len(idx) < min_obs or idx[0] != t0:
                continue
            idx, params = fit(idx, idx, foot)
            if len(idx) < min_obs or idx[0] != t0 or params is None:
                continue
            # The end of the toss fits too (point_17 5-6, dropping slowly to the contact point at the
            # server). The hit speeds the ball up on screen (there 6 and 11 px/frame, then 66), and
            # the first detection after it starts the flight.
            if i >= 2 and (_screen_speed(obs, seen[i - 1], t0)
                           < LEAD_IN_SPEEDUP * _screen_speed(obs, seen[i - 2], seen[i - 1])):
                continue
            land = _positions(params, np.array([t_land - t0 / fps]))[0]
            if HIT_Z[0] <= params[2] <= HIT_Z[1] and foot[1] * land[1] < 0:
                return Segment(t0, first.start - 1, params, t0), idx
    return None


HALF_VOLLEY_MAX_S = 0.24  # a hit this soon after a bounce shows as one turn on screen
HALF_VOLLEY_GAIN_PX2 = 50.0  # squared px a detection must cost the arc after the hit to count as before it
REVERSE_VY = 1.0  # m/s down the court each side of a bounce, below which direction is not trusted


def split_half_volleys(
    segments: list[Segment], labels: list[str], obs: np.ndarray, cam: CameraTrack, fps: float,
    players: pd.DataFrame | None,
) -> tuple[list[Segment], dict[int, str]]:
    """Split a hit off the start of the arc after a bounce when that arc heads back down the court.

    A bounce keeps the ball going the same way along the court, so an arc after it that comes back
    was hit, and so soon (a half-volley, 3 frames later in point_22) that bounce and hit are one turn
    on screen and the first frames are too few for an arc of their own. They become a bridge, with
    the bounce at its start and the hit at its end, by the player on the bounce's side. Returns the
    new chain and the labels it fixes, by break index.
    """
    out, forced = [segments[0]], {}
    for k, b in enumerate(segments[1:]):
        a, label = out[-1], labels[k]
        split = None
        if players is not None and label in (BF, BN) and not a.bridge and not b.bridge:
            vy_in, vy_out = a.velocity(a.end, fps)[1], b.velocity(b.start, fps)[1]
            if vy_in * vy_out < 0 and min(abs(vy_in), abs(vy_out)) > REVERSE_VY:
                split = _half_volley_split(a, b, "far" if label == BF else "near", obs, cam, fps, players)
        if split is None:
            out.append(b)
            continue
        forced[len(out) - 1] = label
        forced[len(out)] = HF if label == BF else HN
        out += list(split)
    return out, forced


def _half_volley_split(
    a: Segment, b: Segment, side: str, obs: np.ndarray, cam: CameraTrack, fps: float, players: pd.DataFrame
) -> tuple[Segment, Segment] | None:
    seen = np.nonzero(~np.isnan(obs[b.start : b.end + 1, 0]))[0] + b.start
    cost, _ = _segment_cost(seen.astype(float), obs[seen], cam, fps)
    best: tuple[int, np.ndarray] | None = None
    # Drop detections from the start while each takes more than the gain off the rest's fit: the
    # saving falls sharply at the hit (point_22: 600, 321, then 69, 65, 18).
    for i in range(1, len(seen) - _n(MIN_OBS_S, fps) + 1):
        if seen[i] - b.start > _n(HALF_VOLLEY_MAX_S, fps):
            break
        idx = seen[i:]
        c, params = _segment_cost(idx.astype(float), obs[idx], cam, fps)
        if params is None or cost - c < HALF_VOLLEY_GAIN_PX2:
            break
        cost, best = c, (int(idx[0]), params)
    if best is None:
        return None
    start, params = best

    def in_reach(frame: int) -> bool:
        box = players[(players.frame == frame) & (players.side == side)]
        point = _image_point(frame, obs, fps)
        return not box.empty and point is not None and _reach_score(point, box.iloc[0]) is not None

    # An arc that ends where the same player can hit it is the ball on its way to that hit: its
    # direction is a first-pass depth error (short arcs after a bounce often come out reversed).
    if not in_reach(start - 1) or in_reach(b.end):
        return None
    rest = Segment(start, b.end, params, start)
    return _bridge(a, rest, fps), rest


MIN_BOUNCE_TO_HIT_S = 0.02


def _squeezed_bounces(segments: list[Segment], labels: list[str], flights: list[Flight]) -> dict[int, str]:
    """Bounces at one end of a bridge that the chain fit pressed against the hit at its other end.

    The rally grammar prefers a bounce next to a hit to a volley alone when both fall in one unseen gap,
    so a volley there (point_22 336: the ball drops over the net into a 7-frame gap) gets a bounce
    too, before or after it. The fit finds no time for it and the order term stops the two passing.
    Returns those breaks relabelled as nothing, so the flight goes straight on to (or from) the hit.
    """
    out = {}
    for j in range(1, len(labels)):
        if not segments[j].bridge:
            continue
        a, b = labels[j - 1], labels[j]
        if flights[j + 1].t_start - flights[j].t_start >= MIN_BOUNCE_TO_HIT_S * flights[j].fps:
            continue
        if a in (BF, BN) and b in (HN, HF):
            out[j - 1] = (HF if b == HN else HN) + "~"  # the other player hit last
        elif a in (HN, HF) and b in (BF, BN):
            out[j] = a + "~"
    return out


TAIL_FIT_PX = INLIER_PX / 2  # how closely the shot after a hit must explain detections moved to it


def move_tails_to_hits(
    segments: list[Segment], labels: list[str], obs: np.ndarray, cam: CameraTrack, fps: float
) -> list[Segment]:
    """Move a hit that sits in a gap in the detections to that gap.

    A hit inside a gap leaves a few detections on the wrong side of the break: the first-pass arc into
    the hit can bend to take the ones after it (depth is free), or the shot after the hit can take the
    ones before it, and refinement keeps the hit on the far side of them, off by the gap. Detections
    after the gap move forward when the shot after the hit explains them well; detections before it
    move back when they head the wrong way on screen for that shot.
    """
    out = list(segments)
    for k, label in enumerate(labels):
        if label not in (HN, HF) or out[k + 1].bridge:
            continue
        moved = None if out[k].bridge else _move_tail_forward(out[k], out[k + 1], obs, cam, fps)
        out[k], out[k + 1] = moved or _move_head_back(out[k], out[k + 1], label, obs, fps)
    return out


def _move_tail_forward(
    a: Segment, b: Segment, obs: np.ndarray, cam: CameraTrack, fps: float
) -> tuple[Segment, Segment] | None:
    seen = np.nonzero(~np.isnan(obs[a.start : a.end + 1, 0]))[0] + a.start
    b_seen = np.nonzero(~np.isnan(obs[b.start : b.end + 1, 0]))[0] + b.start
    b_cost, _ = _segment_cost(b_seen.astype(float), obs[b_seen], cam, fps)
    # Earliest cut first: the most detections moved that the next shot still explains.
    for i in range(_n(MIN_OBS_S, fps) - 1, len(seen) - 1):
        cut = seen[i]
        if not np.isnan(obs[cut + 1, 0]):
            continue  # the hit is in a gap
        moved = seen[i + 1 :]
        idx = np.r_[moved, b_seen]
        cost, params = _segment_cost(idx.astype(float), obs[idx], cam, fps)
        if params is None:
            continue
        X = _positions(params, (moved - idx[0]) / fps)
        res = np.linalg.norm(cam.project(X, moved.astype(float)) - obs[moved], axis=1)
        if res.max() < TAIL_FIT_PX and cost <= b_cost + len(moved) * TAIL_FIT_PX**2:
            return Segment(a.start, int(cut), a.params, a.t0), Segment(int(moved[0]), b.end, params, int(moved[0]))
    return None


def _move_head_back(a: Segment, b: Segment, label: str, obs: np.ndarray, fps: float) -> tuple[Segment, Segment]:
    """Detections before a gap at the start of the shot after a hit, moving the wrong
    way on screen for that hit (up for the far player's shot, which comes towards the camera), are the
    ball before the hit. They go back to the arc (or bridge) before it."""
    seen = np.nonzero(~np.isnan(obs[b.start : b.end + 1, 0]))[0] + b.start
    gaps = np.nonzero(np.diff(seen) > 1)[0]
    if len(gaps) == 0 or len(seen) - gaps[0] - 1 < _n(MIN_OBS_S, fps):
        return a, b
    last, nxt = seen[gaps[0]], seen[gaps[0] + 1]
    if gaps[0] + 1 > _n(MIN_LEN_S, fps) // 2:
        return a, b  # a long run is not a stray few detections before the hit
    dv = (obs[nxt, 1] - obs[last, 1]) / (nxt - last)
    wrong_way = dv < -AWAY_PX_S / fps if label == HF else dv > AWAY_PX_S / fps
    if not wrong_way:
        return a, b
    return (Segment(a.start, int(nxt) - 1, a.params, a.t0, a.bridge),
            Segment(int(nxt), b.end, b.params, b.t0))


MAX_CONTIGUOUS_GAP_S = 0.08  # unexplained gap allowed between arcs that still meet at one event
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
        if gap is not None and gap <= _n(MAX_CONTIGUOUS_GAP_S, fps):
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
    if islands := _island_frames(segments, obs, offset, fps):
        obs = obs.copy()
        obs[islands] = np.nan
        segments = segment_rally(obs, cam, fps, offset)
    padded = np.full((offset + len(obs), 2), np.nan)
    padded[offset:] = obs
    raw = padded
    padded = _drop_gap_outliers(segments, padded)
    flights, events = [], []
    segments = split_at_hits(segments, padded, cam, fps, players)
    prev_end = offset - 1
    for chain in chains(segments, fps):
        if lead := _lead_in_flight(chain[0], raw, prev_end, cam, fps, players):
            padded[lead[1]] = raw[lead[1]]
            chain = [lead[0], *chain]
        prev_end = chain[-1].end
        start, labels = label_chain(chain, padded, cam, fps, players)
        chain, forced = split_half_volleys(chain, labels, padded, cam, fps, players)
        if forced:
            start, labels = label_chain(chain, padded, cam, fps, players, forced)
        moved = move_tails_to_hits(chain, labels, padded, cam, fps)
        if any((m.start, m.end) != (c.start, c.end) for m, c in zip(moved, chain)):
            start, labels = label_chain(moved, padded, cam, fps, players, forced)  # the cues look at new ends
            chain = moved
        f, e = refine_chain(chain, labels, padded, cam, fps, players, start)
        if squeezed := _squeezed_bounces(chain, labels, f):
            for k, label in squeezed.items():
                labels[k] = label
            f, e = refine_chain(chain, labels, padded, cam, fps, players, start)
        _set_shot_speeds(f, e, fps)
        flights += f
        events += e
    return flights, events


def launch_speed(start: np.ndarray, end: np.ndarray, duration: float, fps: float, lift: float = 0.0) -> float:
    """Speed (m/s) a ball must leave `start` with to reach `end` `duration` seconds later.

    The fitted velocity right at a hit is poorly pinned (nothing fixes the depth there), but the two
    event positions and the time between them are the best-measured things in a shot. Drag then
    fixes how fast the ball must have started to cover that distance in that time.
    """
    from scipy.optimize import least_squares

    def miss(v: np.ndarray) -> np.ndarray:
        return propagate(start, v, np.array([duration]), 1.0 / fps, lift)[0][0] - end

    return float(np.linalg.norm(least_squares(miss, (end - start) / duration).x))


def _set_shot_speeds(flights: list[Flight], events: list[Event], fps: float) -> None:
    """Speed off the racket for each hit in one chain, from the hit to the chain's next event."""
    events = sorted(events, key=lambda e: e.frame)
    for hit, nxt in pairwise(events):
        duration = (nxt.frame - hit.frame) / fps
        if hit.kind != "hit" or duration <= 0 or not flights:
            continue
        after = min(flights, key=lambda fl: abs(fl.t_start - hit.frame))
        hit.speed_kmh = launch_speed(hit.position, nxt.position, duration, fps, after.lift) * 3.6


def ball_per_frame(flights: list[Flight], obs: np.ndarray, cameras: list[Camera | None],
                   lens: Lens | None = None) -> pd.DataFrame:
    """Per frame: observed image point, fitted 3D position, and its projection (when in flight).

    With a lens, obs and the cameras are in the ideal image; the image points written out are raw pixels.
    """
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
    if lens is not None:
        for x, y in (("obs_x", "obs_y"), ("u", "v")):
            out[[x, y]] = lens.distort(out[[x, y]].to_numpy())
    return out
