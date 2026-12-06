"""Court keypoints per frame of each camera shot, and the cameras fitted to them."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import Camera, CameraTrack, calibrate, fit_track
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
        return cls(d["start"], d["end"], arr(d["keypoints"]), camera, track,
                   np.stack([arr(k) for k in fk]) if fk else None)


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


def camera_per_frame(scenes: list[Scene]) -> list[Camera | None]:
    cams: list[Camera | None] = []
    for s in scenes:
        cams.extend(s.camera_at(f) for f in range(s.start, s.end))
    return cams
