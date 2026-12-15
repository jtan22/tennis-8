# PROGRESS

## Goal (user, 2026-12-03)

Overlay the given video with:

- court lines and key points
- player positions
- ball tracking
- a bird's-eye view and a side view of the court with player and ball positions

Do **not** copy or match tennis-6. Only this output matters.

## State (2026-12-13, session 7)

Working end to end on `../tennis-6/input_videos/sample001.mp4`. The output is `runs/sample001/annotated.mp4`; a full run takes about 5 minutes (trajectory stage about 31 s). Every frame shows its frame number at the top left.

- **Court / players:** unchanged from session 1 (camera fit median 2.1 px; both players found in every frame).
- **Ball:** detected in 515 of 591 frames.
- **Events:** 17 bounces and 17 hits, a complete rally. 33 of tennis-6's 34 hand-corrected events match within 2 frames. The one miss (ref 144, ours 146.0) was checked on the frames: contact is at about 146, so the reference is early.
- **Speeds:** each hit carries its speed off the racket (`Event.speed_kmh`), which the overlay shows for the shot. See session 5.
- **Net:** all 17 crossings clear the tape (0.00–0.70 m); frame 215 was 0.08 m under before.
- **Labelled clips:** `labels/<clip>.csv` (frame,kind,note) for point_11, point_17 and point_22 (user, 2026-12-11), plus sample001 and point_05 from tennis-6's frame-only list. `uv run python scripts/score_events.py -v` scores every labelled clip: 169/175 within 2 frames (session 7).
- **Checks:** 31 tests pass (~30 s on an idle machine), and ruff and pyright are clean.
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

### Session 4 changes (2026-12-06)

Diagnostic scripts are in the session scratchpad, `diag/` (not in the repo).

**Static blobs under a pan** (`drop_static`, `CameraTrack.to_reference`, `choose_observations(..., tracks)`):
- A blob now counts as static if it is still on screen (TV graphics) **or** still in its shot's reference view. The head is fixed, so the mapping between views is exact at any depth.
- This fixes point_15: a spare ball lying near the near baseline slid across the screen during a pan and became fake 52 m/s flights.
- Test: `test_ball_lying_on_court_is_ignored_while_panning`. It fails without the fix.
- sample001 and point_05 are unchanged; point_24 has one event moved 2.8 frames.

**Spin per flight + drag Cd 0.69** (`_accel`, `propagate(..., lift)`, `Flight.lift`, `refine_chain` with `NP` = 7 parameters per flight):
- Magnus lift coefficient per flight, bounded to `LIFT_RANGE` (−0.25, 0.35).
- The pull towards 0 is `LIFT_W` 20 for flights with an event at both ends and `LIFT_W_LOOSE` 200 otherwise; at a split that isn't an event, spin carries over (`LIFT_CONT_W`).
- Why: on real footage, the textbook model (9.81, Cd 0.55, no spin) left bounces too slow and flat. With the prior off, vertical bounce ratios had a median of 0.96, and a quarter came out above 1. With exact physics, the simulation showed no such bias.
- A global gravity and drag setting (best: g 12, 1.75× drag) was tried and reverted: little gain, p95 got worse, and unanchored starts picked up a +0.5 m bias.
- Results, against the reference (`diag/grid_spin.py`):

  | | Reprojection median / p95 | Reference matches | Mean error |
  |---|---|---|---|
  | sample001 | 2.84/12.4 → **2.19/7.8** px | 33/34 | 0.38 → 0.32 |
  | point_05 | 2.96/11.9 → **2.22/8.3** px | 32/34 | 0.37 → 0.33 |

  - The event sequences are unchanged on all four rerun clips (shifts ≤ 0.94 frame).
  - Bounces pinned on the prior's bounds: 16 → 10.
  - Fitted lift p10/50/90 is −0.01/0/+0.20: mostly none or topspin.
  - The trajectory stage takes 23 s on sample001 (was 31 s).
- **Limit, from simulation:** spin is not identifiable from one camera. A slightly nearer hit (within `REACH_M`) with more spin reprojects as well as the truth (0.5 px rms, noise-free). So the fitted spin is set mostly by the pull, not the image.
  - In the anchored topspin test, heights stay within 0.45 m (0.51 m with spin locked).
  - Unanchored starts with real topspin are 0.5–0.8 m off whatever the pull weight (tried 5–200).
- Tests:
  - `simulate_shot` now uses `_accel` with an optional `lift`.
  - The net scene's vz went 2.4 → 2.5 to keep a 0.7 cm clearance; it still fails without the net term (0.18 m under).
  - New: `test_spin_bends_the_flight_the_right_way` (signs) and `test_heavy_topspin_rally_shot` (fails with spin locked).
  - 18 tests pass in ~13 s; ruff and pyright are clean.
- CLAUDE.md: the flight-model notes and the test time are updated.

### Session 5 changes (2026-12-07)

**Serve fallback (old known issue 1).**
- `_segment_cost`: when both the free fit and the ground-at-start fit fail, an arc may also be anchored to the ground 0.5 frame after its last observation. The end-anchored fit is used only if it is cheaper and `_serve_shaped`: it starts at 1.5–3.3 m (`SERVE_Z`), within 3 m of a baseline (`SERVE_FROM_BASELINE_M`), and lands on the other side of the net.
- That gate came from checking frames:
  - Without any gate, 6 clips changed. Better: point_09 (serve bounce at 21), point_15 (serve bounce at 29) and point_20 (a volley at 123 in place of a false bounce and hit). Worse: point_23 lost a real bounce (492) for one on a dead ball (511), point_11 gained Mensik's pre-serve ball bounce, and point_22 was wrong a different way.
  - A "hittable start" gate (z ≤ 3.3, |y| ≤ 14.9) fixed 23 and 11 but added 3 false events in point_14, where a serve into the net was fitted as starting at the net.
  - The serve-shaped gate, against the old fallback on all 26 clips: only point_09 and point_15 change (both right), and sample001's hit at 329 moves to 328 (the reference says 329; still 33/34, mean 0.35). point_05: 32/34, mean 0.33. point_20's volley fix is lost.
- Test: `test_serve_at_camera_seen_only_near_its_bounce` (fails without the fix).

**Speed off the racket.**
- `launch_speed`: solve for the start velocity that carries the ball from the hit position to the next event's position in the time between, under the flight model (drag, gravity, the flight's spin). `_set_shot_speeds` sets it on each hit with a next event in the same chain. It is saved in `events.json`. The overlay shows it for the whole shot, in place of the per-frame speed. `ball.parquet` still has per-frame `speed_kmh`.
- Tests: `test_launch_speed_undoes_drag_and_spin` (within 2%, and the flight average is < 85% of it) and a check in `test_heavy_topspin_rally_shot` (within 10%).
- **Checked against the court's serve-speed board** (mph, read by hand about 40 frames after each clip's first hit). On the 11 clips whose first hit is serve-shaped:

  | clip | board km/h | ours | | clip | board | ours |
  |---|---|---|---|---|---|---|
  | 18 | 191 | 190 | | 10 | 193 | 233 |
  | 21 | 193 | 192 | | 08 | 140 | 176 |
  | 22 | 166 | 171 | | 20 | 190 | 241 |
  | 19 | 145 | 138 | | 24 | 190 | 278 |
  | 15 | 164 | 182 | | 13 | 198 | 142 |
  | | | | | 09 | 190 | 36 |

  - Five are within 11%, three are 21–27% high, and three are badly off.
  - `launch_speed` is within about 5% of the fitted start velocity on every clip. So the fitted velocity was not what made these wrong. The errors come from the events themselves:
    - A fast serve takes about 10 frames at 25 fps, so a contact time 1 frame off is a 10% error. point_24's hit is at y 9.6 rather than about 12, so the contact is probably late.
    - point_09's bounce is at the right time but on the wrong side (y −9.9; the frames show the far service line), and point_13's bounce at y 1.6 is too short.
  - The board reading may belong to a different serve in point_08 (114 then 87 mph) and point_24 (118 then 65 mph).
- Research: SwingVision (single phone at 60 fps, fixed camera, optional second phone) reports average speed over the flight and spin only as topspin or slice. The ITF approval (PAT-25-037, 31 Oct 2025) does not assess accuracy. Details are in the conversation of 2026-12-06.

### Session 6 changes (2026-12-11)

- The user labelled point_11, point_17 and point_22 and flagged a wrong path in each: point_11 596–614, point_17 176–187, point_22 333–340. Baseline score: 158/175.
- **Hit in a detection gap** (`move_tails_to_hits`, after labelling):
  - point_17: the far hit (181) fell in a 1-frame gap, then one detection, then a 4-frame gap. The short arc before the hit (rising away from the camera) has no linear fit, so the first pass took the two detections after the hit into it, and the hit came out at 187. Detections after the gap now move to the shot after the hit when that shot explains them within 12.5 px. Now 180.
  - Mirror case: detections before a gap at the start of the shot after a hit, moving the wrong way on screen for that shot, move back to the arc or bridge before it.
- **Racket followed instead of the ball** (`_island_frames`, before labelling): point_11 605–613 was the far player's racket (checked on the frames), a smooth 9-frame arc reached and left by jumps of 80 and 145 px. Such arcs are blanked and the segmentation reruns. Only this one is flagged on the 5 labelled clips. point_11's hit is now 600.5 (label 602; was 613).
- Scores 158 → 159/175 (point_17 +1; point_11 hit fixed, but the bounce at 596 is still labelled "nothing": the on-screen kink check looks across the hit). sample001 and point_05 are unchanged.
- Other clips (all 26 rerun): 3 hits moved, checked on the frames. point_15 81 → 72.4 (true about 74) and point_04 42 → 30 (true about 24) are better. point_21 84.3 → 89 (true about 86.5) is as far off as before, now late.
- Tests for the three new functions are direct (hand-built arcs, as in the clips): synthetic rallies with the same gaps did not reproduce the failures, because the first pass handled them.
- **Bug: the labeller's reach was unbounded sideways.** `REACH_W` was defined twice; the chain fit's weight (100) replaced the labeller's 0.8 box widths, so a ball 100 box widths to the side of a player counted as within reach. Renamed to `BOX_REACH_W` / `BOX_REACH_H`. At 0.8 (the old value, never in effect): 159 → 160 (point_05's first hit at 16 is now found), but it dropped real hits on 6 unlabelled clips (e.g. point_15 72.4). Labelled hits are within 0.64 box widths of the hitter at contact, but the labeller looks at the break frame. Set to 1.5: same labelled score, and on all 26 clips (checked on the frames) it removes 3 false hits (point_04 30 on an unreturned serve, point_13 110 on a winner, point_15 304 on a ball already past the player) and makes 1 worse (point_09: contact at about 32, was 29, now 40).
- **Sideways turn as hit evidence** (`label_breaks`, `TURN_VX_PX`): point_22 220, a far hit that keeps the ball rising on screen for 10 frames, was put at the top of the rise (230, 3.3 m up). A break within reach where the on-screen sideways motion reverses now counts as a hit, like a vertical turn. 160 → 161.
- **Bounce into a bridge** (point_11 596): the bounce check measured the ball's on-screen vertical speed over the next 6 detections, which ran past the hit after the bridge. For a bridge it now uses the bounce point and the bridge's own detections, and breaks are relabelled after `move_tails_to_hits` moves detections. 161 → 162.
- Other clips with all three changes, checked on the frames (point_21 and point_25 did not change):
  - Better: point_01 far hit 231 → 220.4 (contact about 220); point_06 serve 19 → 18 with its bounce at 22; point_16 serve 14.8/26.4 found and far hit 140 → 134.2 (contact about 133); point_23 false hit at 439.8 gone.
  - Worse, both from the turn cue: point_06 224/236 became hit/bounce (the ball comes off the net cord at about 224 and the net player hits it at about 235); point_23's far forehand is at about 324, was 328, is now 318 (the ball's sideways turn as it rises after the bounce).
  - Both false turns look like the real ones in vx and vy, so no threshold separates them; left as is. Labelling point_06 and point_23 would put them in the score.
  - Missed before and after: point_23's far lob at about 396.
- Not fixed: point_09's far hit at about 32 (now 40), and point_15's far hit just before 296 (missing).
- **Not fixed (point_22):**
  - 294–354: a half-volley 3 frames after a bounce (297) merges with it; the lob after it has no event at its end and comes out heading away from the camera; the near player's low backhand volley (336, just behind the service line; not a smash, user 2026-12-13, checked on the frames) is in a gap. That gives a false bounce (338.7) and a hit at 353 for the bounce at 354.

### Session 7 changes (2026-12-13)

- **Half-volley just after a bounce** (`split_half_volleys`, `_half_volley_split`; `label_breaks(..., forced)`): point_22's far player half-volleys at 297, 3 frames after the bounce at 294, and lobs it back. On screen the ball keeps rising and moving left, so no hit cue fires, and 3 frames are too few for an arc. The arc after the bounce heads back down the court (first-pass vy +15 -> -4.8), which a bounce can't do. When that happens, detections are dropped from the arc's start while each takes more than `HALF_VOLLEY_GAIN_PX2` (50 px^2) off the rest's fit cost (point_22: 600, 321, then 69, 65, 18), up to `HALF_VOLLEY_MAX_FRAMES` (6). They become a bridge labelled bounce -> hit (forced through the relabel), with the hitter on the bounce's side.
  - Gate: the bounce-side player is in reach at the split, and **not** at the arc's end. Without the second half it fired on 3 more clips, all wrong (point_17 180 -> 177, point_15 72.4 -> 69, point_06 five events): short arcs on the way from a bounce to the hitter often come out reversed in the first fit.
  - Score 162 -> 164 (point_22 297h and the 336 volley found). Only point_22 changes on all 27 clips.
  - Test: `test_half_volley_just_after_a_bounce_is_a_hit` (fails without the fix). The simulated lob has to drift sideways away from the hitter, as on point_22: straight back, it passes over the far player on screen and `split_at_hits` cuts it at its top instead.
- **Volley in a gap** (`_squeezed_bounces`, `MIN_BOUNCE_TO_HIT_FRAMES`): with the lob now hit by the far player, point_22's volley at 336 (low backhand, just behind the service line, in a 7-frame gap) got a near bounce too: the rally grammar prefers a bounce next to a hit to a volley alone. The fit put both at 335.8 (the order term stopped the bounce passing the hit), and the shot speed came out at 7232 km/h. A bounce at one end of a bridge less than 0.5 frame from the hit at the other end, in either order, is relabelled "nothing" and the chain refitted (one extra refit, only when it fires). The volley is now 336.0, 0.9 m up, 70 km/h. Also fixes point_03: a stacked bounce + far volley at 138.0 is now the volley alone (checked on the frames: a stretched forehand volley inside the service line, no bounce).
- **Second bounce of an unreturned ball** (`DOUBLE_BOUNCE`, `_rally_path`): point_22's bounce at 354 lost to the ball's second bounce at 370, 0.8 m behind the baseline (checked on the frames). Both emit -0.5 and the grammar had room for one, so the paths tied exactly. Bounce -> bounce on the same side now costs -3, only when no hit follows later in the chain (the Viterbi reruns without it otherwise; without that rule it put two bounces 0.2 frame apart mid-rally in point_05 and sample001). Also finds point_20's bounce at about 176 (in the player's shadow, then the ball runs off court), which was missing.
  - Tried instead: breaking exact ties towards earlier events, or earlier bounces only. Ties are common at the two ends of a bridge, so either moved events on 6 clips and lost point_17's 649.
  - Known weakness, from simulation: a volley winner in a gap, with the landing seen and no hit after, can gain a false bounce at the bridge's spare end (the double bounce at -3 beats "nothing" at -4). Not seen on the clips.
- Score 164 -> 165 (point_22 21/21; its only extra is the real second bounce at 370). On all 27 clips only point_03, point_20 and point_22 change, all checked on the frames.
- Tests: `test_unreturned_ball_bounces_twice` (direct, on `_rally_path`) and `test_volley_in_a_gap_gets_no_bounce` (simulated; about 9 s, and trimming the flight past the landing changes what it tests). Both fail without their fix.

- **Serves: a hit at a chain's start** (`label_chain`, `_start_emissions`, `refine_chain(..., start)`). Events used to exist only at breaks, so a chain's first arc never started with one. point_11's serve (4) has two toss detections, too few for an arc, so the serve was the first arc. The chain's start is now decoded with its breaks (same Viterbi): a hit when the ball is within on-screen reach and heading away, as at any break. The fit then frees the first flight's start time (up to `START_LEAD_FRAMES` = 1 before the first detection) and anchors it to the hitter's reach.
  - Tosses look like a near player's shot (leaving the hand up the screen) and took the serve's place (point_07, 18, 20, 22, 26). Gates: the first arc's first-pass speed along the ground ≥ `START_MIN_VH` (5 m/s; tosses 0.3-1.6, shots 14-53), and for the near player not a toss on screen: falls back > `TOSS_FALL_PX` (30) from its top while moving < `TOSS_SIDEWAYS_PX` (40) sideways (tosses fall 43-53 and move 5-18; serves fall 0-20, descending just before landing, and move 90-377). Tried and dropped: the arc ending back in the server's reach (on screen, above a near player's head covers the far court) and a 3D start within 3 m of the hitter (first-pass depth put point_11's serve 7 m behind the server).
- **Serves: a flight too short for an arc** (`_lead_in_flight`, `fit_arc(..., start_xy)`). point_17's far serve has 4 detections before its bounce (16), plus 2 strays from another tracklet, so it was never an arc and the chain started at the bounce. Detections up to `LEAD_IN_S` (0.6 s) before a chain are fitted as one flight from above a player's feet landing half a frame before the chain: with so few detections depth along the rays is free (a simulated serve's free fit started 3.8 m up at mid-court). RANSAC over pairs with the start drops strays (greedy leave-one-out kept a stray and dropped the serve). It must start within the player's on-screen reach, at hit height, land across the net, and, with two detections before it, start where the screen speed at least doubles (`LEAD_IN_SPEEDUP`; the toss end fits the flight too: 6 and 11 px/frame, then 66).
- Score 165 -> 169: point_11 serve 3.8 and a hit at 540.4 (a chain start after a gap), point_17 serve 6.3 and bounce 15.8. Other clips, all checked on the frames: serves found at point_01 (1.0; contact at about the clip's first frame), point_14 (5.0) and point_25 (4.0); point_13 gains the far player's retrieval from outside the sideline (129.8) and the bounce before the near player's lunge (138.8); point_24 gains a dead-ball hit back between points (528). point_23: the near hit at 370.3 (real) replaces the smash at 432.8 (also real): the far lob at about 396 between them is still missed, so the grammar keeps one of the two near hits. Its double bounce at 491.3/491.5 is now one at 491.8.
- **point_17's serve comes out at 1.8 m and 243 km/h** (contact is about 2.8 m): the chain fit only bounds a hit's height to `HIT_Z` (0.1-3.3). Known issue 1.
- Tests: `test_serve_starts_a_chain_and_its_toss_does_not`, `test_toss_seen_from_behind_is_not_a_shot` (direct, the point_26 toss) and `test_serve_seen_in_too_few_frames_for_an_arc`; each fails without its part. The simulated server's box is 2.7 m tall (`_player_box(..., height)`): YOLO's box of a serving player includes the raised arm, and at 1.85 m a 2.8 m contact is out of on-screen reach.

## Known issues / next steps

1. **Serve events are where speed goes wrong** (see the session 5 table): the serve contact time (blurred at the top of the toss, 25 fps) and some serve bounce positions (point_09 on the wrong side, point_13 too short). A serve's contact point is well known (about 3 m up, at the baseline), and could be an anchor of its own.
2. **Unanchored chain starts:** these are 0.2–0.6 m off in simulation, and 0.5–0.8 m with real topspin (spin is locked near 0 there). Net clearance only bounds them from below.
3. **Speeds of 250–280 km/h after some far hits** (point_23 frame 16 at 273, point_24 frame 22 at 278; earlier point_05 frame 24). `launch_speed` did not fix these: the hit and its next event are too close in time for the distance, so a hit time or position is off. Depth at a hit is only pinned to within `REACH_M`.
4. **The screen cue misses a high far shot** (found while building the topspin test): a far shot leaving at vz 5 m/s barely moves on screen at first, so the far hit is labelled about 6 frames early, and the real break is labelled "~" (not an event).
5. **Fully hidden bounce and hit:** a bounce and a hit both inside one unseen gap get only one event. Not seen in the sample.
6. **Claude fill for missing detections** (agreed earlier, not built): send frames where TrackNet found no ball to `claude-opus-5-5`, with a cost cap. A test found a median error of 3.5 px at $0.016/frame. Add `anthropic` back with `uv add anthropic`. Needs the user's OK first (dependency and cost). TrackNet misses the clearly visible ball at 401–410.
7. **Untested beyond the sample:**
   - camera cuts (`find_scene_cuts` is untuned)
   - 720p: pixel thresholds such as `AWAY_PX_PER_FRAME`, `BOUNCE_DVY_PX` and `GAP_OUTLIER_PX` are unscaled
   - long matches: one rally is one joint solve, about 30 s for 23 s of play
8. **Later goal** (`../notes.txt`): cut dead time and score automatically.

## Batch run (2026-12-06)

Done 14:21–15:24 (about 2.5 min per clip): all 24 clips ran without errors. All clips were rerun from the trajectory stage with the session 5 code on 2026-12-07 (about 10 min for all; scratchpad `batch/rerun_traj.sh`).

- **Camera:** each clip is one shot, and every frame is fitted (median rms 1.8–3.1 px). point_15 and point_24 pan up to 2.4° and 1.9°.
- **Events:** most clips follow clean H-B-h-B order. Every bounce count is close to the hit count.
- **Checked:**
  - **point_24 is OK:** a lob at about 443, tracked until about 488. The landing is unseen, and the point ends there.
  - **point_15:** the lying ball is fixed, and the serve bounce is found since session 5.
- **Not checked yet:**
  - **point_26:** the ball is seen on only 60 of 124 frames, giving one bounce and no hits.
  - **point_23:** a 68-frame gap (328–396).
  - **point_11:** a bounce-bounce pair near the end.
  - **Hit-hit with no bounce between:** points 06, 13, 14, 19, 23 and 25. These may be volleys; point_19's may be the fault and second serve.

## Plan for next session

1. Score first (`scripts/score_events.py`), and score again after every change. If the user has labelled point_06 and point_23, add them to the score (they hold the turn cue's two known false hits, see session 6).
2. Serve height and speed (known issue 1): a starting hit near a baseline could take a serve-height anchor (about 2.5-3.1 m) instead of `HIT_Z`; check against the serve-speed board table (session 5) and point_17 (243 km/h now).
   - Findings (end of session 7, not started): the serves that are too fast have their contact 1-1.3 m behind the baseline at the 3.3 m cap (08 176 vs board 140, 10 233/193, 20 241/190) or inside the court (24 at y 9.6: 278/190; 06 and 23 at y 5-6, 1.5 m up, 272-273; no board reading). Contacts at about y ±10 (18, 19, 21, 22) match the board within 4%.
   - Proposed plan: a clip's first hit is a serve when the hitter's feet are within 3 m of a baseline and the next event is a bounce across the net with |y| ≤ about 7.5. Give it a contact window (z 2.4-3.1, from 1.0 m inside to 0.5 m behind the baseline, sideways within reach) in `refine_chain` (both "reach" and "sreach") and in `_lead_in_flight` (in place of fixing its start to the feet: point_17's far feet are 2 m behind the baseline). Keep 169/175, compare speeds with the board, add a test that fails without it. 06 and 23 may be wrong contact times, not just depth.
3. point_23's far lob at about 396 (missed; it now costs the smash at 432.8, see session 7).
4. Then ball detection when zoomed out (point_11 443-573; maybe item 6, Claude fill).

Diagnostics this session (scratchpad, not in the repo): `traj.py CLIP...` reruns only the trajectory stage (no render, ~25 s a clip; 5 in parallel did all 27 in a few minutes); `diff.py BASE` lists events that changed against a copy of `runs/*/events.json`.

## Own video (2026-12-14, started session 8)

**Step 1 done:** `/Volumes/T7 Shield/project-tennis/tennis/clips/rally_5950.mp4` (on the T7 drive: the internal disk is nearly full) = source 59:50–61:00, 1080p, 4196 frames. The source is variable frame rate (avg 59.97, `r_frame_rate` 59/1), so it was cut with `fps=60000/1001` to a constant 59.94; without that, ffmpeg wrote 59 fps and dropped 67 frames. Step 2 (unchanged run, session 8, before the fixed-camera mode): the court stage found no court view in any frame (pretrained court model fails on this view); the people stage then crashed with the internal disk full (torch had no temp dir). Rerun after freeing space. (Disk: 10 GB of `qa-timing-*` temp folders left by knowledge-base `lib/qa.py` were deleted with the user's OK.)

**Court diagnosis (session 8):** the court model *does* return points, but calibration rejects them (rms 76 px): 0, 4 and 8 sit on the wrong lines (8 is on the near service line, 269 px off), and the lens bows the near baseline about 35 px, which a pinhole camera can't fit. Undistorting won't fix the labels. From this camera height the far service line projects onto the net tape (ray angles 0.128 vs 0.132 rad), so 8, 9 and 12 are unusable anyway.

**Prototype that works (scratchpad, not in the repo):** fit one fixed camera with radial distortion to the painted lines. Median of 41 frames -> white-line mask (top-hat > 25, S < 90, V > 150) -> distance transform; least squares over f, rvec, tvec, k1, k2 (principal point at centre) on samples along `court.LINES` minus the far service line, plus a weak anchor (/3) to corners read by eye off the background frame (1080p): 0 (698,234), 4 (750,234), 6 (1106,235), 1 (1158,235), 2 (63,765), 5 (230,778), 7 (1612,780), 3 (1778,765), 10 (497,486), 11 (1345,488), 13 (922,486). Result: f 1304 px, k1 -0.274, k2 0.037, centre (0.11, -17.89, 3.75) m, line median 1.05 px; the projected net posts (not fitted) land within about 10 px of the real ones. Starting from the court model's points instead falls into a wrong minimum (court shrunk by one line).

**Steps 1-2 of that plan done (session 8, user OK):**

- `camera.Lens` (k1, k2): cameras stay pinhole in an *ideal* (undistorted) image. Lens is applied only at the edges: ball candidates and player feet are undistorted on the way in (`pipeline`, `select_players`), `ball_per_frame` writes raw pixels, and `Renderer` distorts what it projects (court lines sampled densely so they bow). The trajectory code is untouched (it fits through linear `cam.P`, which can't carry distortion).
- `camera.fit_to_lines` + `detect_court.fixed_court`: median background (41 frames) -> `line_distance` -> fit f, pose, k1, k2, with the rough corners as a weak anchor. `--court courts/raymond-20250605.json` turns it on; `Scene.lens` is cached in `court.json`. The court stage takes 14 s instead of 8 min.
- On rally_5950: lines median 1.00 px, f 1320, k1 -0.313, k2 0.076, centre (0.10, -17.93, 3.73) m. k1 differs from the prototype's -0.274 (all lines now, denser samples): the lines fit both, as focal length, distance and k1 trade off along the paint; the corners settle that to about 2-3 px between the lines (see `test_fits_fixed_wide_angle_camera_to_lines`). Render of frame 600 checked: lines on the paint, net on the net.
- Broadcast unchanged: trajectory rerun on all 5 labelled clips gives byte-identical `events.json`, 169/175. 34 tests pass; ruff and pyright clean.

**Point clips (user, 2026-12-14):** the recording is modified match play: points start with a serve, about 6 serves per game, no score kept. Cut the whole video into one clip per point (between points only: a rally needs every frame) to the *internal* disk (`../input_videos/raymond/`, not the T7: space was freed), with an `index.csv` to source times. Finder: racket-hit transients in the audio (stereo AAC 48 kHz; the neighbouring court on the right is audible too), checked against motion inside our court; the user reviews the index and a contact sheet before cutting.

**Step 3 done (session 8):** full run with `--court` on rally_5950: people 21 min, ball 12 min, trajectory 3 min, render 1.5 min.
- Players: far player in 4196/4196 frames (box median 77 px), near in 3908 (gaps: walks out of the bottom of the frame).
- Ball: candidates in 56% of frames over the whole clip, 60-100% in most seconds of play.
- Trajectory: only 12 bounces and 14 hits in about 70 s of mostly play, and one fit put the ball behind the camera (y -22.8 m). Expected: settings are frame counts tuned for 25 fps.
- Render crashed on that point behind the camera (its shadow projected to a huge value through the lens). Fixed: `Renderer._project` returns NaN behind the camera and skips it, and `Lens.distort` stops growing past twice the corner radius.

**Point finding (session 8):** in-court motion (1/30 s, low res) and audio transients don't separate play from dead time: motion is dominated by how close the near player is to the camera, and audio gives 3700 transients over 63 min. Ball candidates do (rally_5950: 60-100% of each second in play, 0-15% between). So `scripts/scan_ball.py` (new; `detect_ball.ball_candidates` now takes any frame iterator) runs TrackNet over the whole recording at 30 fps via ffmpeg hardware decode at 640x360: `runs/raymond-full/ball_candidates_30fps.parquet` (frame, t, x, y in 1080p pixels, area, score), checkpointed every 5000 frames. Started 23:08 on 2026-12-14, about 0.157 s/frame, so done about 04:10 on 2026-12-15. Then: points = runs of in-court ball flight split at gaps over about 4 s, refined with audio hits for the serve, then index.csv and a contact sheet for the user, then cut to `../input_videos/raymond/`.

**Step 4 done (session 8, user OK):** `trajectory.py` settings are spans in seconds and on-screen speeds in px/s (the old values = frame counts at 25 fps), via `_n(seconds, fps)`; `fps` now reaches the screen-speed helpers, `choose_observations`, `link_tracklets`, `drop_static`, `label_breaks`, `_island_frames`, `_hitter_ground`, `_move_head_back`.
- Broadcast: point_05/11/17/22 byte-identical; sample001 is really 24.96 fps, so its events moved by at most 0.21 frame (one shot speed by 0.6 km/h), same kinds and order; 169/175.
- Tests: two rally tests also run at 59.94 fps, plus `test_far_return_timed_at_60fps` (noisy far return: the old frame counts put the hit 7-11 frames early and fail 3 of 4 seeds; now within 4). 40 tests pass, ruff and pyright clean.
- rally_5950: 58 flights (was 97), 14 hits, 8 bounces, nothing behind the camera any more. Still far too few events: from frame 1332 to about 1850 the chosen detections are **the neighbouring court's ball** (x 1550-1870, y 120-430). Some shot speeds are implausible (228 km/h at 552).

**Court filter (session 8, user OK):** `detect_court.on_our_court` drops candidates in fixed-camera mode whose line of sight reaches the ground beyond the doubles line + `SIDE_MARGIN_M` (5 m) *and* leaves that margin below `HIGH_M` (2.5 m): our lobs stay, the court alongside goes (on rally_5950 our lines of sight reach the ground within 8.5 m of the centre line, theirs from 12.5 m). Drops 539 of 3097 candidates on rally_5950; seconds 17-28, which looked like play, were mostly their ball. Result: 51 flights, 16 hits, 8 bounces, still sparse, and some speeds impossible (228, 274 km/h). 41 tests pass.

**Next:** the user corrects `labels/drafts/rally_5950.csv` (the pipeline's 24 events, each marked DRAFT; frame numbers are the clip's at 59.94 fps, as on the overlay) and moves it to `labels/`. Then tune at 60 fps against it with `score_events.py`. A draft stays out of `labels/` because the scorer would take it as truth. The point finder must apply `on_our_court` to the overnight scan too.

**Points found (2026-12-15):** scan done 03:55 (54141 candidates, 113955 frames at 30 fps). Of these, 40900 pass `on_our_court` (undistorted with rally_5950's camera and lens; the camera is fixed). Only *moving* ones count, meaning one with a candidate 4–120 px/frame away 1–2 frames earlier, which drops balls lying on the court. A second is active at ≥0.3 moving detections per frame. Gaps ≤4 s are merged, runs need ≥3 s and ≥40 detections, padded 2 s before and 1.5 s after. That gives 131 points, 32 of 63 min. Output: `runs/raymond-full/points/index.csv` (start/end, `keep`, `note` columns for the user) and `contact_sheet.jpg`. Scratch scripts were `points2.py` and `index.py` in the session scratchpad; if this becomes permanent, move them into `scripts/find_points.py`. Known gap: a first serve followed by a gap over 4 s (fault, then second serve) can fall outside its point (rally_5950 at 60:45.5). Next: the user reviews index.csv, then cut kept rows to `../input_videos/raymond/point_NNN.mp4` (1080p, `fps=60000/1001`).

`/Volumes/T7 Shield/project-tennis/tennis/20250605-TennisWithRaymond.mp4` (external drive, 29 GB): 4K HEVC about 60 fps, 63 min, fixed camera high behind the near baseline. Ball about 30 px mid-court and 15 px at the far baseline, sharp: much better for tracking than the broadcast clips. Assessed in session `08fa155d`; preview frames in `/tmp/ai-only-test/raymond/`.

Needs: lens distortion (wide angle, the near baseline bows; `camera.py` assumes none), a mask for the second court on the right, a rally clip (60 min is about 30 h at the current speed), the far player is about 90 px tall at 4K (YOLO input size or crop), frame-count settings tuned for 25 fps, and hand labels.

Proposed plan, waiting for the user's OK: (1) cut about 59:50-61:00 to 1080p60 into `../clips/`; (2) run the pipeline unchanged to see what breaks; (3) fit k1(/k2) lens distortion once and treat the clip as one fixed shot; (4) court mask on detections; (5) frame counts to seconds; (6) labels (draft from output, user corrects); keep 169/175 and the checks green.

## Resume

From `tennis-8/`, say "resume per PROGRESS.md". Read `CLAUDE.md` first.
