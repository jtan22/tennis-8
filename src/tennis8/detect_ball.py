"""Ball candidates per frame from TrackNet (3-frame input)."""

from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .tracknet import best_device, load_tracknet
from .video import iter_frames

MODEL_W, MODEL_H = 640, 360


def detect_ball_candidates(video: Path, weights: Path, max_frames: int | None = None) -> pd.DataFrame:
    """All heatmap blobs per frame (frame, x, y, area, score) in source pixels.

    Several blobs per frame are kept on purpose: the trajectory fit decides which
    one is the ball, which beats any per-frame rule.
    """
    return pd.DataFrame(list(ball_candidates(iter_frames(video, max_frames), weights)),
                        columns=["frame", "x", "y", "area", "score"])


@torch.no_grad()
def ball_candidates(frames: Iterable[np.ndarray], weights: Path) -> Iterator[tuple[int, float, float, int, float]]:
    """(frame, x, y, area, score) for each heatmap blob, frame by frame, in the given frames' pixels."""
    device = best_device()
    model = load_tracknet(weights, 9, 256, device)
    window: deque[np.ndarray] = deque(maxlen=3)
    for i, frame in enumerate(frames):
        h, w = frame.shape[:2]
        window.append(cv2.resize(frame, (MODEL_W, MODEL_H)).astype(np.float32) / 255.0)
        if len(window) < 3:
            continue
        # Channel order the weights were trained with: current, previous, the one before.
        x = np.concatenate([window[2], window[1], window[0]], axis=2).transpose(2, 0, 1)[None]
        logits = model(torch.from_numpy(x).to(device))  # (1, 256, H, W): per-pixel heatmap level
        level = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        mask = (level > 127).astype(np.uint8)
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            score = float(level[labels == k].mean())
            cx, cy = centroids[k]
            yield i, cx * w / MODEL_W, cy * h / MODEL_H, area, score
