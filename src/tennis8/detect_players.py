"""Person detection and tracking, then picking the near and far player using the court."""

from pathlib import Path

import numpy as np
import pandas as pd

from .camera import Camera, Lens
from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH
from .tracknet import best_device
from .video import iter_frames

# Beyond the court the players stay within a few metres of the lines; ball kids,
# umpires and line judges sit outside this or on the net line.
PLAY_HALF_WIDTH = DOUBLES_HALF_WIDTH + 4.5
PLAY_HALF_LENGTH = HALF_LENGTH + 8.0
NET_EXCLUSION_Y = 1.0
NET_EXCLUSION_X = DOUBLES_HALF_WIDTH + 0.5


def detect_people(
    video: Path, model_name: str = "yolo26x.pt", imgsz: int = 1280, max_frames: int | None = None
) -> pd.DataFrame:
    """One row per tracked person per frame: frame, track_id, x1, y1, x2, y2, conf."""
    from ultralytics import YOLO

    model = YOLO(model_name)
    device = best_device()
    rows = []
    for i, frame in enumerate(iter_frames(video, max_frames)):
        result = next(iter(model.track(
            frame, persist=True, classes=[0], imgsz=imgsz, conf=0.2, device=device, verbose=False,
            tracker="bytetrack.yaml",
        )))
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue
        for tid, xyxy, conf in zip(boxes.id.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist()):
            rows.append((i, int(tid), *xyxy, conf))
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf"])


def _in_half(gx: float, gy: float, side: str) -> bool:
    if abs(gx) > PLAY_HALF_WIDTH or abs(gy) > PLAY_HALF_LENGTH:
        return False
    if abs(gy) < NET_EXCLUSION_Y and abs(gx) > NET_EXCLUSION_X:
        return False
    return gy < 0 if side == "near" else gy > 0


def select_players(people: pd.DataFrame, cameras: list[Camera | None], lens: Lens | None = None) -> pd.DataFrame:
    """Per frame, the near and far player: frame, side, track_id, box (raw pixels), ground gx/gy (metres)."""
    if people.empty:
        return pd.DataFrame(columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"])
    people = people.copy()
    feet = np.column_stack([(people.x1 + people.x2) / 2, people.y2])
    if lens is not None:
        feet = lens.undistort(feet)
    gx = np.full(len(people), np.nan)
    gy = np.full(len(people), np.nan)
    for frame, idx in people.groupby("frame").indices.items():
        f = int(frame)  # type: ignore[arg-type]
        cam = cameras[f] if f < len(cameras) else None
        if cam is not None:
            g = cam.image_to_ground(feet[idx])
            gx[idx], gy[idx] = g[:, 0], g[:, 1]
    people["gx"], people["gy"] = gx, gy

    out = []
    for side, home in (("near", -HALF_LENGTH), ("far", HALF_LENGTH)):
        prev_tid: int | None = None
        prev_pos: np.ndarray | None = None
        for frame, grp in people.groupby("frame"):
            cand = grp.loc[[_in_half(x, y, side) for x, y in zip(grp.gx, grp.gy, strict=True)]]
            if cand.empty:
                continue
            same = cand.loc[cand.track_id == prev_tid]
            if len(same):
                pick = same.iloc[0]
            else:
                # Tracker IDs break on occlusion; fall back to the nearest candidate to where the player was.
                ref = prev_pos if prev_pos is not None else np.array([0.0, home])
                d = np.hypot(cand.gx - ref[0], cand.gy - ref[1])
                pick = cand.iloc[int(np.argmin(d.to_numpy()))]
            prev_tid, prev_pos = int(pick.track_id), np.array([pick.gx, pick.gy])
            out.append((frame, side, prev_tid, pick.x1, pick.y1, pick.x2, pick.y2, pick.gx, pick.gy))
    return pd.DataFrame(out, columns=["frame", "side", "track_id", "x1", "y1", "x2", "y2", "gx", "gy"]).sort_values(
        ["frame", "side"], ignore_index=True
    )
