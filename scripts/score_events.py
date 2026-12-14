"""Score runs/<clip>/events.json against hand labels in labels/<clip>.csv.

    uv run python scripts/score_events.py                 # every labelled clip
    uv run python scripts/score_events.py point_11 -v     # one clip, list misses and extras
    uv run python scripts/score_events.py --runs DIR      # score another copy of runs/ (e.g. a baseline)

Labels: frame,kind,note with kind "hit" or "bounce" (blank = either, for the older frame-only list).
Other kinds (e.g. "net") are ignored. An event matches a label of its kind within --tol frames,
one to one, closest pairs first.
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def score(labels: list[tuple[int, str]], events: list[tuple[float, str]], tol: float):
    pairs = sorted(
        (abs(e - f), i, j)
        for i, (f, k) in enumerate(labels)
        for j, (e, ek) in enumerate(events)
        if (not k or k == ek) and abs(e - f) <= tol
    )
    used_l: set[int] = set()
    used_e: set[int] = set()
    errors = []
    for d, i, j in pairs:
        if i not in used_l and j not in used_e:
            used_l.add(i)
            used_e.add(j)
            errors.append(d)
    missed = [labels[i] for i in range(len(labels)) if i not in used_l]
    extra = [events[j] for j in range(len(events)) if j not in used_e]
    return errors, missed, extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--tol", type=float, default=2.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    clips = args.clips or sorted(p.stem for p in (ROOT / "labels").glob("*.csv"))
    total_l = total_m = 0
    for clip in clips:
        with open(ROOT / "labels" / f"{clip}.csv") as f:
            labels = [(int(r["frame"]), r["kind"].strip()) for r in csv.DictReader(f)
                      if r["kind"].strip() in ("", "hit", "bounce")]
        events = [(e["frame"], e["kind"]) for e in json.loads((args.runs / clip / "events.json").read_text())]
        errors, missed, extra = score(labels, events, args.tol)
        total_l += len(labels)
        total_m += len(errors)
        mean = sum(errors) / len(errors) if errors else float("nan")
        print(f"{clip:10s} matched {len(errors):3d}/{len(labels):3d}  extra {len(extra):2d}  mean err {mean:.2f}")
        if args.verbose:
            print("   missed:", " ".join(f"{f}{k[:1]}" for f, k in missed))
            print("   extra: ", " ".join(f"{e:.1f}{k[:1]}" for e, k in extra))
    if len(clips) > 1:
        print(f"{'total':10s} matched {total_m:3d}/{total_l:3d}")


if __name__ == "__main__":
    main()
