"""Ball candidates over a whole long recording, for finding points (not for trajectories).

    uv run python scripts/scan_ball.py SOURCE.mp4 OUT.parquet [--fps 30]

Frames come from ffmpeg's hardware decoder already at the ball model's input size, so a 4K source
costs little more than the model itself. Every --fps frame is used (30 of a 60 fps source is closer
to what the model was trained on). Writes frame (at --fps), t (seconds), x, y (1080p pixels), area,
score; rewrites OUT every 5000 frames so a crash loses little.
"""

import argparse
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from tennis8.detect_ball import MODEL_H, MODEL_W, ball_candidates
from tennis8.weights import ensure_weights

ROOT = Path(__file__).resolve().parent.parent


def frames(source: Path, fps: float) -> Iterator[np.ndarray]:
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-i", str(source), "-an",
           "-vf", f"fps={fps},scale={MODEL_W}:{MODEL_H}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert p.stdout is not None
    size = MODEL_W * MODEL_H * 3
    try:
        while len(buf := p.stdout.read(size)) == size:
            yield np.frombuffer(buf, np.uint8).reshape(MODEL_H, MODEL_W, 3)
    finally:
        p.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    weights = ensure_weights(ROOT / "models")["tracknet_ball.pt"]
    scale = 1080 / MODEL_H
    rows: list[tuple] = []
    last, start = -1, time.monotonic()

    def save() -> None:
        df = pd.DataFrame(rows, columns=["frame", "x", "y", "area", "score"])
        df.insert(1, "t", df.frame / args.fps)
        df[["x", "y"]] *= scale
        df.to_parquet(args.out)

    for row in ball_candidates(frames(args.source, args.fps), weights):
        rows.append(row)
        if row[0] // 5000 > last // 5000:
            save()
            print(f"{time.strftime('%H:%M:%S')} frame {row[0]} ({row[0] / args.fps / 60:.1f} min of video), "
                  f"{(time.monotonic() - start) / max(row[0], 1):.3f} s/frame", file=sys.stderr, flush=True)
        last = row[0]
    save()
    print(f"done: {len(rows)} candidates, last frame {last}", file=sys.stderr)


if __name__ == "__main__":
    main()
