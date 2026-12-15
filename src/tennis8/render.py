"""Draw court, players and ball on the video, plus bird's-eye and side views."""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .camera import Camera, Lens
from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, LINES, NET_3D, NET_CENTRE_HEIGHT, NET_POST_X, SERVICE_LINE_Y
from .detect_court import Scene
from .trajectory import Event

# BGR
COURT = (80, 230, 255)
NET = (255, 255, 120)
KEYPOINT = (40, 120, 255)
NEAR = (255, 170, 60)
FAR = (90, 90, 255)
BALL = (40, 255, 230)
BOUNCE = (255, 255, 255)
HIT = (0, 165, 255)
PANEL_BG = (35, 30, 25)
SURFACE = (140, 95, 50)
WHITE = (245, 245, 245)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TRAIL = 14
EVENT_HOLD_S = 2.0


def _pt(p: np.ndarray) -> tuple[int, int]:
    return round(p[0]), round(p[1])


def _blend_panel(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.82) -> None:
    roi = frame[y : y + h, x : x + w]
    bg = np.full_like(roi, PANEL_BG)
    cv2.addWeighted(bg, alpha, roi, 1 - alpha, 0, roi)


@dataclass
class FrameData:
    frame: int
    camera: Camera | None
    keypoints: np.ndarray | None
    players: pd.DataFrame  # rows for this frame
    ball: pd.Series | None  # row of the per-frame ball table
    trail: np.ndarray  # (N, 2) image points, oldest first
    trail_world: np.ndarray  # (N, 3)
    events: list[Event]  # recent events, for markers
    shot_kmh: float | None  # speed off the racket of the shot in play


class Renderer:
    def __init__(self, width: int, height: int, lens: Lens | None = None) -> None:
        self.w, self.h = width, height
        self.lens = lens  # cameras are in the ideal image; drawing goes back to raw pixels
        self.s = height / 1080  # scale everything relative to 1080p
        # Bird's-eye panel: top right, far baseline at the top.
        self.be_ppm = 15 * self.s
        self.be_hw, self.be_hl = DOUBLES_HALF_WIDTH + 3.0, HALF_LENGTH + 4.5
        self.be_w, self.be_h = int(2 * self.be_hw * self.be_ppm), int(2 * self.be_hl * self.be_ppm)
        self.be_x, self.be_y = width - self.be_w - int(30 * self.s), int(30 * self.s)
        # Side panel: bottom right, near baseline on the left, height up.
        self.sv_ppm = 17 * self.s
        self.sv_hl, self.sv_hmax = HALF_LENGTH + 4.5, 5.0
        self.sv_pad = int(22 * self.s)
        self.sv_w = int(2 * self.sv_hl * self.sv_ppm) + 2 * self.sv_pad
        self.sv_h = int(self.sv_hmax * self.sv_ppm) + 2 * self.sv_pad
        self.sv_x, self.sv_y = width - self.sv_w - int(30 * self.s), height - self.sv_h - int(30 * self.s)

    # --- overlays on the camera image ------------------------------------------------------

    def _project(self, cam: Camera, points: np.ndarray) -> np.ndarray:
        """World points -> raw image points; NaN for points behind the camera (a bad fit can put the ball there)."""
        p = cam.project(points)
        p[(np.atleast_2d(points) @ cam.R.T + cam.t)[:, 2] <= 0.1] = np.nan
        return self.lens.distort(p) if self.lens is not None else p

    def _court(self, img: np.ndarray, cam: Camera, kps: np.ndarray | None) -> None:
        layer = img.copy()
        if self.lens is None:
            for a, b in LINES:
                p = cam.project(np.array([[*a, 0.0], [*b, 0.0]]))
                cv2.line(layer, _pt(p[0]), _pt(p[1]), COURT, max(2, int(3 * self.s)), cv2.LINE_AA)
            net = cam.project(NET_3D)
        else:  # straight lines bow through a wide-angle lens
            s = np.linspace(0, 1, 40)[:, None]
            for a, b in LINES:
                ground = np.column_stack([np.add(a, s * np.subtract(b, a)), np.zeros(len(s))])
                p = self._project(cam, ground)
                cv2.polylines(layer, [p.round().astype(np.int32)], False, COURT, max(2, int(3 * self.s)), cv2.LINE_AA)
            net = self._project(cam, np.concatenate([NET_3D[i] + s * (NET_3D[i + 1] - NET_3D[i])
                                                     for i in range(len(NET_3D) - 1)]))
        cv2.polylines(layer, [net.round().astype(np.int32)], False, NET, max(2, int(3 * self.s)), cv2.LINE_AA)
        cv2.addWeighted(layer, 0.7, img, 0.3, 0, img)
        if kps is not None:
            for i, p in enumerate(kps):
                if np.isnan(p).any():
                    continue
                cv2.circle(img, _pt(p), int(7 * self.s), KEYPOINT, 2, cv2.LINE_AA)
                cv2.putText(img, str(i), _pt(p + 10 * self.s), FONT, 0.5 * self.s, KEYPOINT, 1, cv2.LINE_AA)

    def _players(self, img: np.ndarray, players: pd.DataFrame) -> None:
        for _, p in players.iterrows():
            colour = NEAR if p.side == "near" else FAR
            cv2.rectangle(img, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), colour, 2, cv2.LINE_AA)
            label = f"{p.side.upper()}"
            cv2.putText(img, label, (int(p.x1), int(p.y1 - 8 * self.s)), FONT, 0.6 * self.s, colour, 2, cv2.LINE_AA)
            cv2.circle(img, (int((p.x1 + p.x2) / 2), int(p.y2)), int(5 * self.s), colour, -1, cv2.LINE_AA)

    def _ball(self, img: np.ndarray, d: FrameData) -> None:
        if len(d.trail) > 1:
            for i in range(1, len(d.trail)):
                a, b = d.trail[i - 1], d.trail[i]
                if np.isnan(a).any() or np.isnan(b).any():
                    continue
                t = i / len(d.trail)
                colour = tuple(int(c * t) for c in BALL)
                cv2.line(img, _pt(a), _pt(b), colour, max(1, int(3 * self.s * t)), cv2.LINE_AA)
        b = d.ball
        if b is None:
            return
        if not np.isnan(b.u):
            cv2.circle(img, (int(b.u), int(b.v)), int(11 * self.s), BALL, 2, cv2.LINE_AA)
            if d.camera is not None and not np.isnan(b.Z):
                # Shadow: where the ball is above the ground, so its height is visible in the picture.
                shadow = self._project(d.camera, np.array([[b.X, b.Y, 0.0]]))[0]
                if not np.isnan(shadow).any():
                    cv2.line(img, (int(b.u), int(b.v)), _pt(shadow), BALL, 1, cv2.LINE_AA)
                    cv2.circle(img, _pt(shadow), int(4 * self.s), BALL, -1, cv2.LINE_AA)
                # The shot's speed off the racket: the fitted speed at any one frame is too loose to show.
                text = f"{b.Z:.1f} m" + (f"  {d.shot_kmh:.0f} km/h" if d.shot_kmh is not None else "")
                cv2.putText(img, text, (int(b.u + 16 * self.s), int(b.v - 12 * self.s)), FONT, 0.55 * self.s, BALL, 2,
                            cv2.LINE_AA)
        elif not np.isnan(b.obs_x):
            cv2.circle(img, (int(b.obs_x), int(b.obs_y)), int(11 * self.s), BALL, 1, cv2.LINE_AA)

    def _events_on_image(self, img: np.ndarray, d: FrameData) -> None:
        if d.camera is None:
            return
        for e in d.events:
            p = self._project(d.camera, e.position[None])[0]
            if np.isnan(p).any():
                continue
            if e.kind == "bounce":
                cv2.ellipse(img, _pt(p), (int(14 * self.s), int(6 * self.s)), 0, 0, 360, BOUNCE, 2, cv2.LINE_AA)
            else:
                cv2.drawMarker(img, _pt(p), HIT, cv2.MARKER_STAR, int(18 * self.s), 2, cv2.LINE_AA)

    # --- bird's-eye view ------------------------------------------------------------------

    def _be(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(self.be_x + (x + self.be_hw) * self.be_ppm),
            int(self.be_y + (self.be_hl - y) * self.be_ppm),
        )

    def _birds_eye(self, img: np.ndarray, d: FrameData) -> None:
        _blend_panel(img, self.be_x, self.be_y, self.be_w, self.be_h)
        cv2.rectangle(img, self._be(-DOUBLES_HALF_WIDTH, HALF_LENGTH), self._be(DOUBLES_HALF_WIDTH, -HALF_LENGTH),
                      SURFACE, -1)
        for a, b in LINES:
            cv2.line(img, self._be(*a), self._be(*b), WHITE, 1, cv2.LINE_AA)
        cv2.line(img, self._be(-NET_POST_X, 0), self._be(NET_POST_X, 0), NET, 2, cv2.LINE_AA)
        cv2.putText(img, "BIRD'S-EYE", (self.be_x + 6, self.be_y + int(16 * self.s)), FONT, 0.45 * self.s, WHITE, 1,
                    cv2.LINE_AA)
        for e in d.events:
            p = self._be(e.position[0], e.position[1])
            if e.kind == "bounce":
                cv2.drawMarker(img, p, BOUNCE, cv2.MARKER_TILTED_CROSS, int(10 * self.s), 2, cv2.LINE_AA)
            else:
                cv2.drawMarker(img, p, HIT, cv2.MARKER_STAR, int(10 * self.s), 1, cv2.LINE_AA)
        for _, p in d.players.iterrows():
            if np.isnan(p.gx):
                continue
            colour = NEAR if p.side == "near" else FAR
            cv2.circle(img, self._be(p.gx, p.gy), int(7 * self.s), colour, -1, cv2.LINE_AA)
            cv2.circle(img, self._be(p.gx, p.gy), int(7 * self.s), WHITE, 1, cv2.LINE_AA)
        pts = [self._be(x, y) for x, y, _ in d.trail_world if not np.isnan(x)]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, BALL, 1, cv2.LINE_AA)
        b = d.ball
        if b is not None and not np.isnan(b.X):
            cv2.circle(img, self._be(b.X, b.Y), int(5 * self.s), BALL, -1, cv2.LINE_AA)

    # --- side view --------------------------------------------------------------------------

    def _sv(self, y: float, z: float) -> tuple[int, int]:
        z = min(max(z, 0.0), self.sv_hmax)
        return (
            int(self.sv_x + self.sv_pad + (y + self.sv_hl) * self.sv_ppm),
            int(self.sv_y + self.sv_pad + (self.sv_hmax - z) * self.sv_ppm),
        )

    def _side_view(self, img: np.ndarray, d: FrameData) -> None:
        _blend_panel(img, self.sv_x, self.sv_y, self.sv_w, self.sv_h)
        cv2.rectangle(img, self._sv(-HALF_LENGTH, 0), (self._sv(HALF_LENGTH, 0)[0], self._sv(0, 0)[1] + 3), SURFACE, -1)
        cv2.line(img, self._sv(-self.sv_hl, 0), self._sv(self.sv_hl, 0), WHITE, 1, cv2.LINE_AA)
        for y in (-HALF_LENGTH, -SERVICE_LINE_Y, SERVICE_LINE_Y, HALF_LENGTH):
            x0, y0 = self._sv(y, 0)
            cv2.line(img, (x0, y0), (x0, y0 + int(6 * self.s)), WHITE, 1)
        cv2.line(img, self._sv(0, 0), self._sv(0, NET_CENTRE_HEIGHT), NET, 3, cv2.LINE_AA)
        for z in (1, 2, 3, 4):
            x0, y0 = self._sv(-self.sv_hl, z)
            cv2.putText(img, f"{z}m", (x0 - int(20 * self.s), y0 + 4), FONT, 0.35 * self.s, WHITE, 1, cv2.LINE_AA)
            cv2.line(img, (x0, y0), (x0 + int(4 * self.s), y0), WHITE, 1)
        label_y = self.sv_y + int(16 * self.s)
        cv2.putText(img, "SIDE VIEW", (self.sv_x + 6, label_y), FONT, 0.45 * self.s, WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, "NEAR", (self._sv(-HALF_LENGTH, 0)[0], label_y), FONT, 0.4 * self.s, NEAR, 1, cv2.LINE_AA)
        cv2.putText(img, "FAR", (self._sv(HALF_LENGTH, 0)[0] - int(28 * self.s), label_y), FONT, 0.4 * self.s, FAR, 1,
                    cv2.LINE_AA)
        for _, p in d.players.iterrows():
            if np.isnan(p.gy):
                continue
            colour = NEAR if p.side == "near" else FAR
            cv2.line(img, self._sv(p.gy, 0), self._sv(p.gy, 1.85), colour, max(3, int(6 * self.s)), cv2.LINE_AA)
            cv2.circle(img, self._sv(p.gy, 1.85), int(5 * self.s), colour, -1, cv2.LINE_AA)
        for e in d.events:
            if e.kind == "bounce":
                cv2.drawMarker(img, self._sv(e.position[1], 0), BOUNCE, cv2.MARKER_TRIANGLE_UP, int(9 * self.s), 1)
        pts = [self._sv(y, z) for _, y, z in d.trail_world if not np.isnan(y)]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, BALL, 1, cv2.LINE_AA)
        b = d.ball
        if b is not None and not np.isnan(b.Y):
            cv2.circle(img, self._sv(b.Y, b.Z), int(5 * self.s), BALL, -1, cv2.LINE_AA)

    def _frame_number(self, img: np.ndarray, frame: int) -> None:
        text = f"frame {frame}"
        scale, thick = 0.7 * self.s, max(1, round(2 * self.s))
        (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
        pad = int(8 * self.s)
        x, y = int(20 * self.s), int(20 * self.s)
        _blend_panel(img, x, y, tw + 2 * pad, th + base + 2 * pad)
        cv2.putText(img, text, (x + pad, y + pad + th), FONT, scale, WHITE, thick, cv2.LINE_AA)

    def draw(self, img: np.ndarray, d: FrameData) -> np.ndarray:
        if d.camera is not None:
            self._court(img, d.camera, d.keypoints)
            self._events_on_image(img, d)
        self._players(img, d.players)
        self._ball(img, d)
        if d.camera is not None:
            self._birds_eye(img, d)
            self._side_view(img, d)
        self._frame_number(img, d.frame)
        return img


def frame_data_iter(
    n_frames: int,
    scenes: list[Scene],
    players: pd.DataFrame,
    ball: pd.DataFrame,
    events: list[Event],
    fps: float,
):
    """Yields the FrameData for each frame index in order."""
    scene_of = np.full(n_frames, -1)
    for i, s in enumerate(scenes):
        scene_of[s.start : min(s.end, n_frames)] = i
    players_by_frame: dict[int, pd.DataFrame] = {int(f): g for f, g in players.groupby("frame")}  # type: ignore[arg-type]
    empty: pd.DataFrame = players.iloc[0:0]
    uv = ball[["u", "v"]].to_numpy()
    xyz = ball[["X", "Y", "Z"]].to_numpy()
    hits = sorted((e for e in events if e.kind == "hit"), key=lambda e: e.frame)
    for f in range(n_frames):
        s = scenes[scene_of[f]] if scene_of[f] >= 0 else None
        lo = max(0, f - TRAIL + 1, s.start if s else 0)
        recent = [e for e in events if f - EVENT_HOLD_S * fps <= e.frame <= f]
        last_hit = next((e for e in reversed(hits) if e.frame <= f), None)
        yield FrameData(
            frame=f,
            camera=s.camera_at(f) if s else None,
            keypoints=s.keypoints_at(f) if s else None,
            players=players_by_frame.get(f, empty),
            ball=ball.iloc[f] if f < len(ball) else None,
            trail=uv[lo : f + 1],
            trail_world=xyz[lo : f + 1],
            events=recent,
            shot_kmh=last_hit.speed_kmh if last_hit else None,
        )
