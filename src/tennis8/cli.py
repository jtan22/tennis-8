import argparse
import logging
from pathlib import Path

from .pipeline import STAGES, run

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="tennis8",
        description="Overlay court, players and 3D ball tracking on a broadcast tennis video, "
        "with bird's-eye and side views.",
    )
    ap.add_argument("video", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="default: runs/<video name>/annotated.mp4")
    ap.add_argument("--run-dir", type=Path, help="where stage results are cached (default: runs/<video name>)")
    ap.add_argument("--from", dest="rerun_from", choices=STAGES, help="recompute this stage and everything after it")
    ap.add_argument("--max-frames", type=int, help="only process the first N frames")
    ap.add_argument("--court", type=Path,
                    help="fixed camera: JSON of rough court corners ({\"corners\": {\"<keypoint>\": [x, y]}}); "
                    "fits the camera and lens to the court lines instead of detecting the court per frame")
    ap.add_argument("--yolo", default="yolo26x.pt", help="Ultralytics person model (default: %(default)s)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run_dir = args.run_dir or PROJECT_ROOT / "runs" / args.video.stem
    output = args.output or run_dir / "annotated.mp4"
    out = run(args.video, output, run_dir, PROJECT_ROOT / "models", args.rerun_from, args.max_frames, args.yolo,
              args.court)
    print(out)
