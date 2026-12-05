"""Court keypoints per camera shot, and the camera fitted to them."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .camera import Camera, calibrate
from .tracknet import best_device, load_tracknet
from .video import VideoInfo, iter_frames

MODEL_W, MODEL_H = 640, 360


@dataclass
class Scene:
    start: int
    end: int  # exclusive
    keypoints: np.ndarray  # (14, 2), NaN where not found
    camera: Camera | None

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "keypoints": [None if np.isnan(p).any() else p.tolist() for p in self.keypoints],
            "camera": self.camera.to_dict() if self.camera else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        kps = np.array([[np.nan, np.nan] if p is None else p for p in d["keypoints"]], float)
        return cls(d["start"], d["end"], kps, Camera.from_dict(d["camera"]) if d["camera"] else None)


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
    samples_per_scene: int = 15,
    max_frames: int | None = None,
) -> list[Scene]:
    """Median keypoints over sampled frames of each shot, then a camera fit.

    Assumes the camera holds still within a shot, which is true for the main
    broadcast view during rallies.
    """
    device = best_device()
    model = load_tracknet(weights, 3, 15, device)
    n_frames = min(info.frame_count, max_frames) if max_frames else info.frame_count
    bounds = list(zip(cuts, cuts[1:] + [n_frames]))
    wanted: dict[int, int] = {}
    for s, (a, b) in enumerate(bounds):
        for i in np.unique(np.linspace(a, b - 1, min(samples_per_scene, b - a)).astype(int)):
            wanted[int(i)] = s

    per_scene: list[list[np.ndarray]] = [[] for _ in bounds]
    last_frame = -1
    for i, frame in enumerate(iter_frames(info.path, n_frames)):
        last_frame = i
        if i in wanted:
            per_scene[wanted[i]].append(detect_keypoints(model, frame, device))

    scenes = []
    for (a, b), dets in zip(bounds, per_scene):
        b = min(b, last_frame + 1)
        if a >= b:
            continue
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
        scenes.append(Scene(a, b, kps, camera))
    return scenes


def camera_per_frame(scenes: list[Scene]) -> list[Camera | None]:
    cams: list[Camera | None] = []
    for s in scenes:
        cams.extend([s.camera] * (s.end - s.start))
    return cams
