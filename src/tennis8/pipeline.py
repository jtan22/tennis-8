"""Stage orchestration with on-disk caching, so any stage can be rerun alone."""

import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .camera import Lens
from .detect_ball import detect_ball_candidates
from .detect_court import Scene, camera_per_frame, detect_court, fixed_court, on_our_court, read_corners
from .detect_players import detect_people, select_players
from .render import Renderer, frame_data_iter
from .trajectory import Event, ball_per_frame, choose_observations, reconstruct
from .video import VideoInfo, VideoWriter, find_scene_cuts, iter_frames
from .weights import ensure_weights

log = logging.getLogger("tennis8")

STAGES = ["court", "people", "ball", "trajectory", "render"]


class Run:
    def __init__(self, video: Path, run_dir: Path, models_dir: Path, rerun_from: str | None,
                 max_frames: int | None, yolo_model: str, court_file: Path | None = None) -> None:
        self.video = video
        self.dir = run_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = models_dir
        self.force = set(STAGES[STAGES.index(rerun_from):]) if rerun_from else set()
        self.max_frames = max_frames
        self.yolo_model = yolo_model
        self.court_file = court_file
        self.info = VideoInfo.read(video)

    def _stale(self, stage: str, *outputs: Path) -> bool:
        return stage in self.force or not all(p.exists() for p in outputs)

    def _timed(self, stage: str):
        start = time.monotonic()
        log.info("%s ...", stage)
        return lambda: log.info("%s done in %.1fs", stage, time.monotonic() - start)

    def court(self) -> list[Scene]:
        out = self.dir / "court.json"
        if self._stale("court", out):
            done = self._timed("court")
            if self.court_file is not None:
                scenes = fixed_court(self.info, read_corners(self.court_file), self.max_frames)
                out.write_text(json.dumps([s.to_dict() for s in scenes], indent=1))
                s = scenes[0]
                assert s.camera is not None and s.lens is not None
                log.info("  fixed camera: lines median %.2fpx, f %.0f, k1 %.3f, k2 %.3f, centre %s m", s.camera.rms_px,
                         s.camera.K[0, 0], s.lens.k1, s.lens.k2, np.round(s.camera.centre, 2).tolist())
                done()
                return scenes
            weights = ensure_weights(self.models_dir)["tracknet_court.pt"]
            cuts = find_scene_cuts(self.video, self.max_frames)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # nanmedian over keypoints never seen
                scenes = detect_court(self.info, cuts, weights, max_frames=self.max_frames)
            out.write_text(json.dumps([s.to_dict() for s in scenes], indent=1))
            for s in scenes:
                cam = f"rms {s.camera.rms_px:.1f}px" if s.camera else "no court view"
                if s.track is not None:
                    t = s.track
                    # How far the view turns within the shot: angle of each frame's axis from the median one.
                    axes = t.R[:, 2]
                    mid = np.median(axes, axis=0)
                    turn = np.degrees(np.arccos(np.clip(axes @ (mid / np.linalg.norm(mid)), -1, 1))).max()
                    fitted = ~np.isnan(t.rms_px)
                    cam += (f"; per frame: fitted {fitted.sum()}/{len(t)}, median rms "
                            f"{np.nanmedian(t.rms_px) if fitted.any() else float('nan'):.1f}px, "
                            f"pan up to {turn:.1f} deg, f {t.f.min():.0f}-{t.f.max():.0f}")
                log.info("  shot %d-%d: %s", s.start, s.end - 1, cam)
            done()
        return [Scene.from_dict(d) for d in json.loads(out.read_text())]

    def players(self, scenes: list[Scene]) -> pd.DataFrame:
        people_path, players_path = self.dir / "people.parquet", self.dir / "players.parquet"
        if self._stale("people", people_path):
            done = self._timed("people (YOLO + tracking)")
            model = self.models_dir / self.yolo_model  # Ultralytics downloads known model names to this path
            detect_people(self.video, str(model), max_frames=self.max_frames).to_parquet(people_path)
            done()
        if self._stale("people", players_path) or "court" in self.force:
            people = pd.read_parquet(people_path)
            select_players(people, camera_per_frame(scenes), lens_of(scenes)).to_parquet(players_path)
        return pd.read_parquet(players_path)

    def ball(self) -> pd.DataFrame:
        out = self.dir / "ball_candidates.parquet"
        if self._stale("ball", out):
            done = self._timed("ball (TrackNet)")
            weights = ensure_weights(self.models_dir)["tracknet_ball.pt"]
            detect_ball_candidates(self.video, weights, self.max_frames).to_parquet(out)
            done()
        return pd.read_parquet(out)

    def trajectory(
        self, scenes: list[Scene], candidates: pd.DataFrame, players: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[Event]]:
        ball_path, events_path = self.dir / "ball.parquet", self.dir / "events.json"
        if self._stale("trajectory", ball_path, events_path) or self.force & {"court", "people", "ball"}:
            done = self._timed("trajectory (3D fit)")
            n = scenes[-1].end
            if lens := lens_of(scenes):
                candidates = candidates.copy()
                candidates[["x", "y"]] = lens.undistort(candidates[["x", "y"]].to_numpy())
                camera = scenes[0].camera
                assert camera is not None
                # A fixed wide view also sees the court alongside, whose ball can outlast ours as a tracklet.
                candidates = candidates.loc[on_our_court(camera, candidates[["x", "y"]].to_numpy())]
            obs = choose_observations(candidates, n, self.info.fps, [s.track for s in scenes if s.track is not None])
            flights, events = [], []
            for s in scenes:
                if s.track is None:
                    continue
                f, e = reconstruct(obs[s.start : s.end], s.track, self.info.fps, players, offset=s.start)
                flights += f
                events += e
            ball_per_frame(flights, obs, camera_per_frame(scenes), lens_of(scenes)).to_parquet(ball_path)
            events_path.write_text(json.dumps(
                [{"frame": e.frame, "kind": e.kind, "player": e.player, "position": e.position.tolist(),
                  "speed_kmh": e.speed_kmh} for e in events], indent=1))
            seen = int((~np.isnan(obs[:, 0])).sum())
            log.info("  ball seen in %d/%d frames; %d flights, %d bounces, %d hits", seen, n, len(flights),
                     sum(e.kind == "bounce" for e in events), sum(e.kind == "hit" for e in events))
            done()
        events = [Event(d["frame"], d["kind"], np.array(d["position"]), d.get("player"), d.get("speed_kmh"))
                  for d in json.loads(events_path.read_text())]
        return pd.read_parquet(ball_path), events

    def render(self, scenes, players, ball, events, output: Path) -> None:
        if not self._stale("render", output):
            return
        done = self._timed("render")
        n = scenes[-1].end
        renderer = Renderer(self.info.width, self.info.height, lens_of(scenes))
        with VideoWriter(output, self.info.fps, self.info.width, self.info.height) as writer:
            data = frame_data_iter(n, scenes, players, ball, events, self.info.fps)
            for frame, d in zip(iter_frames(self.video, n), data):
                writer.write(renderer.draw(frame, d))
        done()


def lens_of(scenes: list[Scene]) -> Lens | None:
    """The lens of a fixed-camera video (a single scene); broadcast video has none."""
    return next((s.lens for s in scenes if s.lens is not None), None)


def run(video: Path, output: Path, run_dir: Path, models_dir: Path, rerun_from: str | None = None,
        max_frames: int | None = None, yolo_model: str = "yolo26x.pt", court_file: Path | None = None) -> Path:
    r = Run(video, run_dir, models_dir, rerun_from, max_frames, yolo_model, court_file)
    scenes = r.court()
    players = r.players(scenes)
    candidates = r.ball()
    ball, events = r.trajectory(scenes, candidates, players)
    r.render(scenes, players, ball, events, output)
    return output
