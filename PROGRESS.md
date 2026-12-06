# PROGRESS

## Goal (user, 2026-12-03)

Overlay the given video with:

- court lines and key points
- player positions
- ball tracking
- a bird's-eye view and a side view of the court with player and ball positions

Do **not** copy or match tennis-6. Only this output matters.

## State (2026-12-05, session 3)

Working end to end on `../tennis-6/input_videos/sample001.mp4`. The output is `runs/sample001/annotated.mp4`; a full run takes about 5 minutes (trajectory stage about 31 s). Every frame shows its frame number at the top left.

- **Court / players:** unchanged from session 1 (camera fit median 2.1 px; both players found in every frame).
- **Ball:** detected in 515 of 591 frames.
- **Events:** 17 bounces and 17 hits, a complete rally. 33 of tennis-6's 34 hand-corrected events match within 2 frames. The one miss (ref 144, ours 146.0) was checked on the frames: contact is at about 146, so the reference is early.
- **Speeds:** peak 139 km/h, just after a hit (was 283).
- **Net:** all 17 crossings clear the tape (0.00–0.70 m); frame 215 was 0.08 m under before.
- **Checks:** 12 tests pass, and ruff and pyright are clean.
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

### Session 3 changes

`trajectory.py`: **ground-anchored fallback for arcs the free fit rejects.** `_segment_cost` retries a failed arc (behind the camera, or implausible) with `fit_arc(..., ground_at=...)`, constrained to touch the ground `GROUND_LEAD_FRAMES` (0.5) before its first observation. It costs an extra `GROUND_RETRY_PENALTY` (= `SEGMENT_PENALTY`). Only failed arcs are retried, so arcs that fit freely keep their segmentation. This was known issue 1.

- Test `test_short_arc_towards_camera_after_bounce`: a near bounce plus 8 frames towards the camera. It fails without the fix.
- `test_split_without_bounce_is_not_an_event` now skips flights that start after the bounce: those frames now get their own flight.
- sample001: same 34 events, kinds and players. 33/34 match the reference within 2 frames; mean error 0.46 → 0.43 frames (196.59→196.0, 444.27→444.07, 474.17→474.0, all closer to the reference). Reprojection p95 14.5 → 12.1 px; peak speed unchanged at 139 km/h.

`trajectory.py`: **bounce velocity prior** (`bvel` block in `refine_chain`, `_bounce_velocity_excess`). At each bounce the outgoing horizontal speed along the incoming direction must lie within `BOUNCE_VH` (0.6–0.9) of the incoming speed, sideways speed within `BOUNCE_SIDE` (0.15), and the outgoing vz within `BOUNCE_VZ` (0.6–0.9) of the incoming downward speed. These are hinge residuals (`BVEL_W` 10 px per m/s), zero inside the ranges.

- The image pushes unanchored post-bounce arcs to the lower bounds (tested 0.5/0.6/0.65 lower bounds: always binding), so 0.6 is a choice, not a fit. A slow clay court may keep less than 0.6 horizontally.
- The session 3 test now checks height (< 0.3 m; error 0.57 → about 0.23 m) and fails without the prior. In the split test, the post-bounce flight also went from 0.25 m to 0.04 m low.
- sample001: same 34 events, 33/34 within 2 frames, mean 0.43. Moved: 348.49→348.38, 402.17→401.94, 485.0→484.51. Peak 136 km/h. Horizontal bounce ratios were 0.22–0.89 (four below 0.45); now 0.57–0.86, 7 of 17 at the lower bound.

### Test clips (2026-12-05)

Cut from the full highlights video (`~/Movies/4K Video Downloader+/Novak Djokovic vs Jakub Mensik For The Title   Miami 2025 Final Highlights.mp4`, 8:10, 1080p25): 26 clips, one per point, main broadcast camera only, in `../input_videos/miami2025-final/point_NN.mp4`. `index.csv` there maps each clip to source frames. sample001 is source frames 1415–2005, inside point_05 (1413–2006).

- Shots were found with `find_scene_cuts` + `detect_court`, kept when the camera sits at the main position (about (−0.1, −32.2, 7.8) m; replays come from a low camera at about (−0.2, −25, 3.6) m), then trimmed per frame against the shot's median view (longest run with correlation > 0.7, then up to 10 dissolve frames < 0.97 shaved off each end).
- `find_scene_cuts` misses dissolves and some hard cuts (side camera at the start of point_01's shot, close-ups at 3614 and 7124).
- **The main camera moves** inside some points (in source frames: 4104–4280 in point_11, 5277–5345 in point_15, 9818–9875 in point_24). In point_11 this is a zoom, handled by the per-frame camera; point_15 and point_24 are not checked yet.
- **Runs (2026-12-06):** point_05 matches sample001: 32 of its 34 events agree within 0.15 frame. The first hit is at 21 instead of 14, because two extra frames at the start change how the opening arc is split, and one bounce is at 136 instead of 137. Against the reference, 32/34 are within 2 frames. point_11: 17 bounces and 16 hits, but **no events from 430 to 595** (the pan, clip frames ~445–621). The overlay is visibly off during the pan and slightly off after it (frame 640).
- point_18 and point_19 are probably one point (a fault, a cutaway, then the second serve).

### Per-frame camera (2026-12-06)

- `camera.CameraTrack`: one camera position per shot, with per-frame rotation and focal length. `fit_track` gets the position from the median of full fits on frames with ≥ 10 keypoints, then fits each frame (≥ 5 keypoints, rms ≤ 8 px) and smooths with a local line fit over 5 frames (a running median lagged a pan by about a frame, ~9 px). Frames it cannot fit are interpolated.
- `detect_court` runs the court model on every frame (about 0.11 s/frame); `Scene` stores `track` and `frame_keypoints`. Old `court.json` caches load as static tracks.
- Trajectory takes the track: `fit_arc` uses one projection matrix per observation, and all projections use the observation's frame. `reconstruct` still accepts a plain `Camera`.
- Tests: a simulated pan and zoom (track within 3 px everywhere), and a bounce filmed while panning. With a single camera the ground position is up to 3.2 m off and the test fails; with the track it is ≤ 1.0 m.
- **point_11's "pan" is a zoom:** f 2888 → 2622 → 2793, while the court centre stays at about x = 956 px. The overlay now lines up through it (checked at frame 520, full resolution). Per-frame fit rms is 2.2 px median through the zoom.
- **The gap in point_11's events (430–595) is the ball detector:** TrackNet has candidates on 54 of 161 frames there (vs 392 of 431 before the zoom), because the ball is smaller on screen when zoomed out. The events are unchanged.
- sample001 and point_05 are unchanged (same events and reference matches; corner jitter 0.02 px per frame median).

## Known issues / next steps

1. **Post-bounce arcs with no far anchor** still sit on the bounce prior's lower bounds (about 0.2 m low in the test). The image's preference for slow, flat arcs here is unexplained; check for a bias (drag constant, camera focal length) before tightening the bounds.
2. **Unanchored chain starts:** these can still be 0.2–0.6 m too high in simulation; net clearance only bounds them from below.
3. **Fully hidden bounce and hit:** a bounce and a hit both inside one unseen gap get only one event. Not seen in the sample.
4. **Claude fill for missing detections** (agreed earlier, not built): send frames where TrackNet found no ball to `claude-opus-5-5`, with a cost cap. A test found a median error of 3.5 px at $0.016/frame. Add `anthropic` back with `uv add anthropic`. Needs the user's OK first (dependency and cost). TrackNet misses the clearly visible ball at 401–410.
5. **Untested beyond the sample:**
   - camera cuts (`find_scene_cuts` is untuned)
   - 720p: pixel thresholds such as `AWAY_PX_PER_FRAME`, `BOUNCE_DVY_PX` and `GAP_OUTLIER_PX` are unscaled
   - long matches: one rally is one joint solve, about 30 s for 23 s of play
6. **Later goal** (`../notes.txt`): cut dead time and score automatically.

## Plan for next session

Candidates: ball detection when zoomed out (point_11 430–595; maybe item 4, Claude fill), point_05's first hit (21 vs 14 in sample001), known issue 1 (why unanchored arcs prefer slow), then run the other clips (`../input_videos/miami2025-final/`); they will exercise camera pans. 720p is still untested. Item 4 waits for the user's OK.

## Resume

From `tennis-8/`, say "resume per PROGRESS.md". Read `CLAUDE.md` first.
