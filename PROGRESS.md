# PROGRESS

## Goal (user, 2026-12-03)

Overlay the given video with:

- court lines and key points
- player positions
- ball tracking
- a bird's-eye view and a side view of the court with player and ball positions

Do **not** copy or match tennis-6. Only this output matters.

## State (2026-12-05, end of session 2)

Working end to end on `../tennis-6/input_videos/sample001.mp4`. The output is `runs/sample001/annotated.mp4`; a full run takes about 5 minutes (trajectory stage about 31 s). Every frame shows its frame number at the top left.

- **Court / players:** unchanged from session 1 (camera fit median 2.1 px; both players found in every frame).
- **Ball:** detected in 515 of 591 frames.
- **Events:** 17 bounces and 17 hits, a complete rally. 33 of tennis-6's 34 hand-corrected events match within 2 frames. The one miss (ref 144, ours 146.0) was checked on the frames: contact is at about 146, so the reference is early.
- **Speeds:** peak 139 km/h, just after a hit (was 283).
- **Net:** all 17 crossings clear the tape (0.00–0.70 m); frame 215 was 0.08 m under before.
- **Checks:** 11 tests pass, and ruff and pyright are clean.
- **Git:** nothing committed (the user commits).

### Session 2 changes

`render.py`: frame number panel at the top left (`FrameData.frame`).

`trajectory.py`:

- **Linking:** `link_tracklets` assigns detections in order of nearest prediction, not longest tracklet. Before this, a racket tracklet took the ball's detections (frames 406–415).
- **Gaps:**
  - `_drop_gap_outliers` drops gap detections more than `GAP_OUTLIER_PX` off the straight path across the gap (the racket, a static blob). Real ones (≤16 px off) are kept.
  - Bridges span up to `MAX_BRIDGE_S` = 0.5 s. Their event times float inside the gap, with an order penalty.
- **Splits:** `split_at_hits` splits an arc where the ball is in a player's reach and its on-screen vertical direction turns (the bounce-then-hit at 474/484).
- **Labelling:**
  - a bounce needs an on-screen vertical speed drop of `BOUNCE_DVY_PX` (observed: 10–50 px/frame; mid-flight splits rise instead), keeps screen vx (`_bounce_keeps_vx`), and costs more outside the court
  - hits are graded by distance to the player box (`_reach_score`)
- **Refinement:**
  - velocity continuity at "nothing" breaks (`VCONT_W`): this fixed the speed spikes and the false mid-flight bounces
  - `max_nfev` 400
  - each flight is integrated once per evaluation (`sample`)
  - `propagate` uses scalar floats (about 5x faster)
  - net clearance: after the main solve, flights crossing under the tape (plus `BALL_R`) get a `net` term and a short refit (`NET_REFIT_NFEV`). Adding it to every flight from the start pushed the solver into wrong minima (a bounce slid to the net).
- **Tests:**
  - the racket tracklet doesn't take the ball's detections
  - a hidden hit with a racket decoy is found
  - a split without a bounce is not an event and keeps the velocity
  - a low ball clears the net

  Each new test fails when its fix is removed.

## Known issues / next steps

1. **Short arcs heading at the camera fail the first-pass fit** (`fit_arc` puts them behind the camera). Example: a near bounce followed by 8 frames toward the camera; the bounce is missed and the post-bounce frames go unexplained. A weak height prior on retry fixed that case but changed the segmentation elsewhere (the bounce-before-hit test lost its bounce), so it was reverted. Needs a narrower fix.
2. **Unanchored chain starts:** these can still be 0.2–0.6 m too high in simulation; net clearance only bounds them from below.
3. **Fully hidden bounce and hit:** a bounce and a hit both inside one unseen gap get only one event. Not seen in the sample.
4. **Claude fill for missing detections** (agreed earlier, not built): send frames where TrackNet found no ball to `claude-opus-5-5`, with a cost cap. A test found a median error of 3.5 px at $0.016/frame. Add `anthropic` back with `uv add anthropic`. Needs the user's OK first (dependency and cost). TrackNet misses the clearly visible ball at 401–410.
5. **Untested beyond the sample:**
   - camera cuts (`find_scene_cuts` is untuned)
   - 720p: pixel thresholds such as `AWAY_PX_PER_FRAME`, `BOUNCE_DVY_PX` and `GAP_OUTLIER_PX` are unscaled
   - long matches: one rally is one joint solve, about 30 s for 23 s of play
6. **Later goal** (`../notes.txt`): cut dead time and score automatically.

## Plan for next session

Items 1–3 from session 1 are done. Candidates: known issue 1 (short arcs), then a second test video (cuts, 720p). Item 4 waits for the user's OK.

## Resume

From `tennis-8/`, say "resume per PROGRESS.md". Read `CLAUDE.md` first.
