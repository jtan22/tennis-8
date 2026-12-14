# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Goal

Overlay a broadcast tennis video with:

- court lines and key points
- player positions
- ball tracking
- a bird's-eye view and a side view showing players and ball

The user said explicitly **not** to copy or match tennis-6 (`../tennis-6`). Only the output matters. `../tennis-6/input_videos/sample001.mp4` is the test video.

## Commands

```bash
uv run tennis8 ../tennis-6/input_videos/sample001.mp4               # full run -> runs/sample001/annotated.mp4
uv run tennis8 ../tennis-6/input_videos/sample001.mp4 --from trajectory  # rerun one stage onward (court|people|ball|trajectory|render)
uv run tennis8 "/Volumes/T7 Shield/project-tennis/tennis/clips/rally_5950.mp4" --court courts/raymond-20250605.json  # fixed wide-angle camera (user's own video, on the T7 drive)
uv run pytest                                  # all tests (synthetic camera + simulated ball flights, ~25 s)
uv run pytest tests/test_trajectory.py -k hit  # single test
uv run ruff check src tests scripts && uv run pyright  # lint + types (both clean; keep them clean)
uv run python scripts/score_events.py -v       # events vs hand labels in labels/<clip>.csv (needs runs/<clip>/events.json)
```

On sample001, a full run takes about 5 minutes. Most of it is YOLO26x at about 0.27 s/frame, TrackNet ball detection at about 0.13 s/frame and the court model on every frame at about 0.11 s/frame. Iterate on the trajectory and render stages with `--from`, which reuse the cached Parquet/JSON files in `runs/<video>/`.

## Architecture

The stages in `pipeline.py` run in order and each caches its output in `runs/<video>/`:

| Stage | Output file | Code |
|---|---|---|
| court | `court.json` (per-frame key points and cameras) | `video.find_scene_cuts`, `detect_court.detect_court`, `camera.fit_track` |
| people | `people.parquet`, `players.parquet` | `detect_players` |
| ball | `ball_candidates.parquet` | `detect_ball` |
| trajectory | `ball.parquet`, `events.json` | `trajectory.reconstruct` |
| render | `annotated.mp4` | `render` |

Non-obvious things that span files:

- **World frame** (`court.py`): metres, right-handed. The origin is the net centre on the ground; x points right as seen from the near baseline, y points towards the *far* baseline, z points up. Making y point towards the camera made the frame left-handed, and the camera fit then put the camera underground.
- **Camera** (`camera.py`): assumes square pixels, no skew, no lens distortion, and the principal point at the image centre. It fits focal length and pose to the 14 key points. The projected net (`court.NET_3D`) is the visual check: it is not used in the fit.
  - Per shot, `calibrate` on the median key points only decides whether the shot is a court view.
  - **Fixed wide-angle camera** (`--court FILE`, the user's own recordings): the court model mislabels this view and the lens bows lines, so `fit_to_lines` fits one camera plus radial distortion (`Lens`) to the painted lines of a median background frame, anchored weakly by rough corners from the court file. Cameras stay pinhole in an undistorted *ideal* image; only the pipeline edges apply the lens (candidates and feet in, `ball_per_frame` and `Renderer` out). With no lens every path is unchanged.
  - The main broadcast camera zooms (and could pan) within a point, so downstream code uses a `CameraTrack`: one camera position for the shot, with rotation and focal length fitted on every frame (`fit_track`), then smoothed by a local line fit. Use `Scene.camera_at(frame)`; trajectory code takes the track and projects each observation with its own frame's camera.
- **Keypoint order** follows the pretrained court model (`court.KEYPOINTS`, with "far" at the top of the frame). `tracknet.py` must keep the upstream layer names, or the checkpoints won't load.
- **TrackNet inputs:**
  - frames resized to 640x360, BGR, divided by 255
  - ball model: 3 frames in the order `[current, previous, previous-2]`, 256 output classes per pixel
  - court model: 15 sigmoid heatmaps (the 15th is unused)
  - decode with blob centroids, not argmax: the heatmap peaks are flat-topped, and argmax lands about 75 px off
  - always load with `torch.load(..., weights_only=True)`
- **Trajectory** (`trajectory.py`) is the core. Read its module docstring first.
  - From one camera, an arc's *speed and depth* are poorly constrained, but the *signs* of on-screen motion are reliable. That is why event labelling uses screen cues plus the rally order (Viterbi over `STATES`) rather than 3D velocities.
  - Depth comes from the anchors in `refine_chain`:
    - bounce → z = 0
    - hit → within `REACH_M` of the hitter's feet
    - soft continuity where consecutive arcs meet (velocity too, where nothing happened)
    - net → a crossing clears the tape (refit only where the first solve breaks it)
  - An arc without an anchor (the start of a chain) can be about 1 m off in height.
  - Events sit at breaks between arcs, plus a hit at a chain's start (`label_chain`: a serve, or a shot after a long gap; tosses are gated out). A serve with too few detections for an arc is fitted in front of its chain by `_lead_in_flight`.
- **Flight model** (`_accel`):
  - gravity, then drag `K_DRAG` ≈ 0.025 m⁻¹ (Cd 0.69, terminal speed about 20 m/s), then spin per flight
  - spin is a lift coefficient (`Flight.lift`, + topspin), fitted in `refine_chain` and pulled towards 0
  - from one camera, spin trades against depth: the pull sets it more than the image, hard where a flight has an end with no event
  - the tests simulate with this same model (`simulate_shot` calls `_accel`)
- **Shot speed** (`launch_speed`): each hit's speed off the racket is solved from the hit and next-event positions and the time between, through the flight model. The overlay shows it (`Event.speed_kmh`), not the per-frame fitted speed. Checked against the court's serve-speed board: right when the events are right, so serve contact timing at 25 fps is the limit.

## Conventions

- Colours are BGR (OpenCV).
- Drawing sizes scale with `height / 1080`.
- Dependencies are managed with `uv`. Ultralytics tries to pip-install missing packages at runtime; add them with `uv add` instead (this already happened with `lap`).
- Weights live in `models/` and outputs in `runs/`. Both are gitignored, and the TrackNet weights have no licence, so never commit them.
- `labels/` holds hand labels of hits and bounces (frame,kind,note). Score every change against them; hand-tuned fixes have traded errors between clips.
- `PROGRESS.md` holds current state and next steps.
