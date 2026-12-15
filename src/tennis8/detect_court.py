"""Court keypoints per frame of each camera shot, and the cameras fitted to them."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import Camera, CameraTrack, Lens, calibrate, fit_to_lines, fit_track
from .court import DOUBLES_HALF_WIDTH
from .tracknet import best_device, load_tracknet
from .video import VideoInfo, iter_frames

MODEL_W, MODEL_H = 640, 360


@dataclass
class Scene:
    start: int
    end: int  # exclusive
    keypoints: np.ndarray  # (14, 2) median over the shot, NaN where not found
    camera: Camera | None  # fitted to the median keypoints; None if the shot is no court view
    track: CameraTrack | None = None  # per-frame cameras (the camera pans and zooms)
    frame_keypoints: np.ndarray | None = None  # (end - start, 14, 2)
    lens: Lens | None = None  # fixed wide-angle camera: cameras are in the undistorted (ideal) image

    def camera_at(self, frame: int) -> Camera | None:
        return self.track.at(frame) if self.track is not None else self.camera

    def keypoints_at(self, frame: int) -> np.ndarray:
        if self.frame_keypoints is not None and 0 <= frame - self.start < len(self.frame_keypoints):
            return self.frame_keypoints[frame - self.start]
        return self.keypoints

    def to_dict(self) -> dict:
        def pts(a: np.ndarray) -> list:
            return [None if np.isnan(p).any() else [round(float(p[0]), 1), round(float(p[1]), 1)] for p in a]

        return {
            "start": self.start,
            "end": self.end,
            "keypoints": pts(self.keypoints),
            "camera": self.camera.to_dict() if self.camera else None,
            "track": self.track.to_dict() if self.track else None,
            "frame_keypoints": [pts(k) for k in self.frame_keypoints] if self.frame_keypoints is not None else None,
            "lens": self.lens.to_dict() if self.lens else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        def arr(ps: list) -> np.ndarray:
            return np.array([[np.nan, np.nan] if p is None else p for p in ps], float)

        camera = Camera.from_dict(d["camera"]) if d["camera"] else None
        track = CameraTrack.from_dict(d["track"]) if d.get("track") else None
        if track is None and camera is not None:  # cache from before per-frame cameras
            track = CameraTrack.static(camera, d["start"], d["end"] - d["start"])
        fk = d.get("frame_keypoints")
        lens = Lens.from_dict(d["lens"]) if d.get("lens") else None
        return cls(d["start"], d["end"], arr(d["keypoints"]), camera, track,
                   np.stack([arr(k) for k in fk]) if fk else None, lens)


def _decode(heatmaps: np.ndarray, sx: float, sy: float) -> np.ndarray:
    pts = np.full((14, 2), np.nan)
    for k in range(14):
        mask = (heatmaps[k] > 0.5).astype(np.uint8)
        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        # Heatmap peaks are flat-topped blobs; the centroid of the largest one is far less biased than argmax.
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        pts[k] = centroids[best] * (sx, sy)
    return pts


@torch.no_grad()
def detect_keypoints(model: torch.nn.Module, frame: np.ndarray, device: torch.device) -> np.ndarray:
    h, w = frame.shape[:2]
    x = cv2.resize(frame, (MODEL_W, MODEL_H)).astype(np.float32) / 255.0
    t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(device)
    heatmaps = torch.sigmoid(model(t))[0].cpu().numpy()
    return _decode(heatmaps, w / MODEL_W, h / MODEL_H)


def detect_court(
    info: VideoInfo,
    cuts: list[int],
    weights: Path,
    max_frames: int | None = None,
) -> list[Scene]:
    """Court keypoints on every frame; per shot, a camera fitted to their median, and per-frame cameras.

    The shot camera decides whether a shot is a court view at all. The main broadcast camera pans
    and zooms to follow play, so the cameras used downstream are fitted frame by frame (`fit_track`).
    """
    device = best_device()
    model = load_tracknet(weights, 3, 15, device)
    n_frames = min(info.frame_count, max_frames) if max_frames else info.frame_count
    bounds = list(zip(cuts, cuts[1:] + [n_frames]))
    per_frame: list[np.ndarray] = []
    for frame in iter_frames(info.path, n_frames):
        per_frame.append(detect_keypoints(model, frame, device))
    last_frame = len(per_frame) - 1

    scenes = []
    for a, b in bounds:
        b = min(b, last_frame + 1)
        if a >= b:
            continue
        frame_kps = np.stack(per_frame[a:b])
        # The shot camera only gates court views; 15 frames spread over the shot are enough for it.
        dets = list(frame_kps[np.unique(np.linspace(0, b - a - 1, min(15, b - a)).astype(int))])
        if dets:
            stack = np.stack(dets)
            # Points must be seen in at least a third of samples to count; median rejects jitter and misfires.
            seen = (~np.isnan(stack[:, :, 0])).sum(axis=0)
            kps = np.nanmedian(np.where(seen[None, :, None] * 3 >= len(dets), stack, np.nan), axis=0)
        else:
            kps = np.full((14, 2), np.nan)
        camera = calibrate(kps, info.width, info.height)
        if camera is not None and camera.rms_px > 15:
            camera = None  # not a court view (close-up, crowd, replay graphic)
        track = fit_track(frame_kps, camera, a) if camera is not None else None
        scenes.append(Scene(a, b, kps, camera, track, frame_kps if camera is not None else None))
    return scenes


def background(path: Path, n_frames: int, samples: int = 41) -> np.ndarray:
    """Median of frames spread over the video: a fixed camera's empty court, players and ball gone."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for i in np.linspace(0, n_frames - 1, samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    finally:
        cap.release()
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def line_distance(img: np.ndarray) -> np.ndarray:
    """Distance (px) from each pixel to the nearest painted court line: thin, bright and unsaturated."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    paint = ((tophat > 25) & (sat < 90) & (gray > 150)).astype(np.uint8)
    return cv2.distanceTransform(1 - paint, cv2.DIST_L2, 5)


def read_corners(path: Path) -> np.ndarray:
    """Court file: {"corners": {"<keypoint index>": [x, y], ...}} in raw pixels of the video."""
    corners = np.full((14, 2), np.nan)
    for k, xy in json.loads(path.read_text())["corners"].items():
        corners[int(k)] = xy
    return corners


def fixed_court(info: VideoInfo, corners: np.ndarray, max_frames: int | None = None) -> list[Scene]:
    """One scene for a fixed camera, fitted with its lens to the court lines of the background frame."""
    n_frames = min(info.frame_count, max_frames) if max_frames else info.frame_count
    camera, lens, _ = fit_to_lines(line_distance(background(info.path, n_frames)), corners)
    return [Scene(0, n_frames, corners, camera, CameraTrack.static(camera, 0, n_frames), None, lens)]


# Run-off beside the doubles lines where our ball can still be low. On rally_5950 our candidates' lines
# of sight reach the ground within 8.5 m of the centre line and the court alongside's from 12.5 m.
SIDE_MARGIN_M = 5.0
HIGH_M = 2.5  # beyond that margin, only a ball at least this high can still be over our side


def on_our_court(camera: Camera, uv: np.ndarray) -> np.ndarray:
    """Whether each ideal-image point (N, 2) can be our ball rather than one on a court alongside.

    From one camera a point is only a line of sight. Our ball is somewhere on it above the ground: if the
    line reaches the ground within the side margin, it can be ours. If it reaches the ground beyond, our
    ball would have to be on it before it leaves the margin, so at least as high as the line is there;
    a court alongside sits low on such lines (about 1 m on rally_5950's), our lobs high on them.
    """
    uv = np.atleast_2d(uv)
    rays = (np.linalg.inv(camera.K) @ np.vstack([uv.T, np.ones(len(uv))])).T @ camera.R
    c = camera.centre
    side = DOUBLES_HALF_WIDTH + SIDE_MARGIN_M
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ground = -c[2] / rays[:, 2]
        ground_x = c[0] + s_ground * rays[:, 0]
        s_side = (np.sign(rays[:, 0]) * side - c[0]) / rays[:, 0]
        z_side = c[2] + s_side * rays[:, 2]
    upward = rays[:, 2] >= 0
    return upward | (np.abs(ground_x) <= side) | (z_side >= HIGH_M)


def camera_per_frame(scenes: list[Scene]) -> list[Camera | None]:
    cams: list[Camera | None] = []
    for s in scenes:
        cams.extend(s.camera_at(f) for f in range(s.start, s.end))
    return cams
