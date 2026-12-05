# tennis8

Takes a broadcast tennis video and overlays:

- the court lines, net and the 14 court key points
- the near and far player, boxed and labelled
- the ball, with a trail, its ground shadow, and its height and speed
- markers where it bounced and where it was hit
- a bird's-eye view and a side view of the court, showing the players and the ball

Ball height comes from a 3D reconstruction, not a guess.

## Run

```bash
uv sync
uv run tennis8 path/to/video.mp4            # writes runs/<video name>/annotated.mp4
uv run tennis8 video.mp4 --from trajectory  # recompute from one stage, reusing cached earlier stages
uv run tennis8 video.mp4 --max-frames 200   # quick look at the start of a long video
```

Model weights download into `models/` on first use: the TrackNet ball and court models and YOLO26x. The pipeline runs on the Apple GPU (MPS) when available, otherwise CUDA or CPU.

## How it works

1. **Court:** the video is split into camera shots. The 14 court key points are detected on sampled frames of each shot (TrackNet court model), and a pinhole camera is fitted to them (focal length and pose). Shots where the fit is poor are treated as non-court views and get no overlay.
2. **Players:** YOLO26x and ByteTrack find and track people. Each person's feet are placed on the court with the camera, and the near and far player are chosen from where they stand. This leaves out umpires, ball kids and line judges.
3. **Ball:** TrackNet takes 3 consecutive frames and produces candidate blobs. Static blobs (logos, a ball lying on the court) are dropped, and the rest are linked into tracklets.
4. **3D trajectory:**
   - **Split:** dynamic programming splits the ball track into free-flight arcs. Each arc fit is linear: gravity fixes depth along the camera's line of sight.
   - **Label:** each break is labelled hit (near or far), bounce, or nothing. The decision uses screen evidence plus the order of a rally (Viterbi decoding).
   - **Refine:** all arcs are refined together with quadratic air drag. Consecutive arcs meet at their event, a bounce touches the ground, and a hit happens within reach of the hitter's feet. Those anchors fix each arc's depth.
5. **Render:** overlays are drawn and encoded to H.264 with ffmpeg.

## Licences

- The TrackNet weights come from `yastrebksv/TrackNet` and `yastrebksv/TennisCourtDetector`. Neither repository has a licence, so the weights are for personal use only and are never committed.
- Ultralytics (YOLO) is AGPL-3.0.
