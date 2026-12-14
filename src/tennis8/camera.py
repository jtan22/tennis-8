"""Pinhole camera recovered from detected court keypoints.

A single view of a planar court fixes the camera if we assume square pixels, no
skew, no lens distortion and the principal point at the image centre; only the
focal length and pose are then unknown.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .court import KEYPOINTS_3D


@dataclass
class Camera:
    K: np.ndarray  # 3x3
    R: np.ndarray  # 3x3 world -> camera
    t: np.ndarray  # 3
    width: int
    height: int
    rms_px: float = float("nan")

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.column_stack([self.R, self.t])

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, points: np.ndarray) -> np.ndarray:
        """World points (N, 3) -> image points (N, 2)."""
        pts = np.atleast_2d(points)
        cam = pts @ self.R.T + self.t
        uvw = cam @ self.K.T
        return uvw[:, :2] / uvw[:, 2:3]

    def image_to_ground(self, points: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Image points (N, 2) -> world points (N, 3) on the plane at height z."""
        pts = np.atleast_2d(points).astype(float)
        rays = np.linalg.inv(self.K) @ np.vstack([pts.T, np.ones(len(pts))])
        rays_world = self.R.T @ rays
        c = self.centre
        s = (z - c[2]) / rays_world[2]
        return (c[:, None] + rays_world * s).T

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "width": self.width,
            "height": self.height,
            "rms_px": self.rms_px,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(
            np.array(d["K"]), np.array(d["R"]), np.array(d["t"]), d["width"], d["height"], d["rms_px"]
        )


def _intrinsics(f: float, width: int, height: int) -> np.ndarray:
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def _residuals(params: np.ndarray, obj: np.ndarray, img: np.ndarray, width: int, height: int) -> np.ndarray:
    f, rvec, tvec = params[0], params[1:4], params[4:7]
    proj, _ = cv2.projectPoints(obj, rvec, tvec, _intrinsics(f, width, height), None)
    return (proj.reshape(-1, 2) - img).ravel()


def calibrate(image_points: np.ndarray, width: int, height: int, outlier_px: float = 12.0) -> Camera | None:
    """Fit a camera to the 14 court keypoints (rows of NaN = not detected)."""
    valid = ~np.isnan(image_points).any(axis=1)
    if valid.sum() < 6:
        return None
    obj = KEYPOINTS_3D[valid].astype(np.float64)
    img = image_points[valid].astype(np.float64)

    best = None
    # Coarse focal search: solvePnP needs intrinsics, and a broadcast lens can be anywhere from wide to long.
    for f in np.geomspace(0.5 * width, 8 * width, 40):
        ok, rvec, tvec = cv2.solvePnP(obj, img, _intrinsics(f, width, height), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        err = np.abs(_residuals(np.r_[f, rvec.ravel(), tvec.ravel()], obj, img, width, height)).mean()
        if best is None or err < best[0]:
            best = (err, np.r_[f, rvec.ravel(), tvec.ravel()])
    if best is None:
        return None

    params = best[1]
    keep = np.ones(len(obj), bool)
    for _ in range(2):
        res = least_squares(
            _residuals, params, args=(obj[keep], img[keep], width, height), loss="soft_l1", f_scale=3.0
        )
        params = res.x
        per_point = np.linalg.norm(_residuals(params, obj, img, width, height).reshape(-1, 2), axis=1)
        new_keep = per_point < outlier_px
        if new_keep.sum() < 6 or (new_keep == keep).all():
            break
        keep = new_keep

    per_point = np.linalg.norm(_residuals(params, obj[keep], img[keep], width, height).reshape(-1, 2), axis=1)
    R, _ = cv2.Rodrigues(params[1:4])
    return Camera(
        _intrinsics(params[0], width, height), R, params[4:7].copy(), width, height, float(np.sqrt((per_point**2).mean()))
    )


@dataclass
class CameraTrack:
    """Cameras of one shot, frame by frame.

    A broadcast camera pans and zooms on a fixed head, so the position is shared and only the rotation
    and focal length change per frame. Frames are absolute indices from `start`; frames outside the
    track use its nearest end.
    """

    start: int
    centre: np.ndarray  # (3,) world
    R: np.ndarray  # (n, 3, 3) world -> camera
    f: np.ndarray  # (n,) focal length, px
    width: int
    height: int
    rms_px: np.ndarray  # (n,) keypoint fit per frame; NaN where filled in from neighbours

    def __len__(self) -> int:
        return len(self.f)

    def _index(self, frames) -> np.ndarray:
        i = np.rint(np.asarray(frames, float)).astype(int) - self.start
        return np.clip(i, 0, len(self) - 1)

    def at(self, frame: float) -> Camera:
        i = int(self._index(frame))
        R = self.R[i]
        rms = float(self.rms_px[i])
        return Camera(_intrinsics(float(self.f[i]), self.width, self.height), R, -R @ self.centre, self.width,
                      self.height, rms)

    def P(self, frames) -> np.ndarray:
        """Projection matrices (N, 3, 4) for the given frames."""
        i = self._index(frames)
        R = self.R[i]
        t = -R @ self.centre
        K = np.zeros((len(i), 3, 3))
        K[:, 0, 0] = K[:, 1, 1] = self.f[i]
        K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = self.width / 2, self.height / 2, 1.0
        return K @ np.concatenate([R, t[:, :, None]], axis=2)

    def project(self, points: np.ndarray, frames) -> np.ndarray:
        """World points (N, 3), each seen at the matching frame, -> image points (N, 2)."""
        pts = np.atleast_2d(points)
        i = self._index(np.broadcast_to(np.asarray(frames, float), (len(pts),)))
        cam = np.einsum("nij,nj->ni", self.R[i], pts - self.centre)
        u = self.f[i] * cam[:, 0] / cam[:, 2] + self.width / 2
        v = self.f[i] * cam[:, 1] / cam[:, 2] + self.height / 2
        return np.column_stack([u, v])

    def to_reference(self, uv: np.ndarray, frames) -> np.ndarray:
        """Image points (N, 2), each seen at the matching frame, -> where the shot's middle frame sees them.

        The head is fixed, so this is exact at any depth: something still in the world stays put here
        while the camera pans and zooms.
        """
        uv = np.atleast_2d(uv)
        i = self._index(np.broadcast_to(np.asarray(frames, float), (len(uv),)))
        ray = np.column_stack([(uv[:, 0] - self.width / 2) / self.f[i], (uv[:, 1] - self.height / 2) / self.f[i],
                               np.ones(len(uv))])
        ref = len(self) // 2
        cam = np.einsum("nji,nj->ni", self.R[i], ray) @ self.R[ref].T
        return np.column_stack([self.f[ref] * cam[:, 0] / cam[:, 2] + self.width / 2,
                                self.f[ref] * cam[:, 1] / cam[:, 2] + self.height / 2])

    @classmethod
    def static(cls, cam: Camera, start: int, n: int) -> "CameraTrack":
        return cls(start, cam.centre, np.repeat(cam.R[None], n, axis=0), np.full(n, cam.K[0, 0]), cam.width,
                   cam.height, np.full(n, cam.rms_px))

    def to_dict(self) -> dict:
        rvecs = [cv2.Rodrigues(R)[0].ravel().tolist() for R in self.R]
        return {"start": self.start, "centre": self.centre.tolist(), "rvec": rvecs, "f": self.f.tolist(),
                "width": self.width, "height": self.height,
                "rms_px": [None if np.isnan(r) else float(r) for r in self.rms_px]}

    @classmethod
    def from_dict(cls, d: dict) -> "CameraTrack":
        R = np.stack([cv2.Rodrigues(np.array(r, float))[0] for r in d["rvec"]])
        rms = np.array([np.nan if r is None else r for r in d["rms_px"]], float)
        return cls(d["start"], np.array(d["centre"], float), R, np.array(d["f"], float), d["width"], d["height"], rms)


TRACK_MIN_POINTS = 5  # keypoints a frame needs for its own fit (4 unknowns: rotation and focal length)
TRACK_MAX_RMS = 8.0  # px; a worse frame fit is treated as missing and filled in from its neighbours
TRACK_SMOOTH = 5  # frames in the local line fit over rotation and focal length (keypoint jitter)


def _rotation_residuals(params: np.ndarray, centre: np.ndarray, obj: np.ndarray, img: np.ndarray, width: int,
                        height: int) -> np.ndarray:
    R, _ = cv2.Rodrigues(params[:3])
    t = -R @ centre
    return _residuals(np.r_[params[3], params[:3], t], obj, img, width, height)


def fit_track(keypoints: np.ndarray, shot: Camera, start: int, outlier_px: float = 12.0) -> CameraTrack:
    """Per-frame cameras from per-frame court keypoints (n, 14, 2), sharing one position.

    The position comes from full fits on frames with many keypoints (falling back to the shot's
    camera); each frame then fits its rotation and focal length only, which a handful of keypoints
    pins well. Frames that cannot be fitted take their neighbours' values.
    """
    n = len(keypoints)
    width, height = shot.width, shot.height
    centres = []
    for i in range(0, n, max(1, n // 30)):
        if (~np.isnan(keypoints[i, :, 0])).sum() >= 10:
            cam = calibrate(keypoints[i], width, height, outlier_px)
            if cam is not None and cam.rms_px < 4.0:
                centres.append(cam.centre)
    centre = np.median(centres, axis=0) if len(centres) >= 3 else shot.centre

    rvecs = np.full((n, 3), np.nan)
    f = np.full(n, np.nan)
    rms = np.full(n, np.nan)
    prev = np.r_[cv2.Rodrigues(shot.R)[0].ravel(), shot.K[0, 0]]
    for i in range(n):
        valid = ~np.isnan(keypoints[i]).any(axis=1)
        if valid.sum() < TRACK_MIN_POINTS:
            continue
        obj, img = KEYPOINTS_3D[valid].astype(np.float64), keypoints[i, valid].astype(np.float64)
        params = prev.copy()
        keep = np.ones(len(obj), bool)
        for _ in range(2):
            params = least_squares(_rotation_residuals, params, args=(centre, obj[keep], img[keep], width, height),
                                   loss="soft_l1", f_scale=3.0).x
            per_point = np.linalg.norm(
                _rotation_residuals(params, centre, obj, img, width, height).reshape(-1, 2), axis=1)
            new_keep = per_point < outlier_px
            if new_keep.sum() < TRACK_MIN_POINTS or (new_keep == keep).all():
                break
            keep = new_keep
        per_point = np.linalg.norm(
            _rotation_residuals(params, centre, obj[keep], img[keep], width, height).reshape(-1, 2), axis=1)
        r = float(np.sqrt((per_point**2).mean()))
        if r > TRACK_MAX_RMS:
            continue
        rvecs[i], f[i], rms[i] = params[:3], params[3], r
        prev = params

    fitted = ~np.isnan(f)
    if not fitted.any():
        return CameraTrack.static(shot, start, n)
    # A local straight-line fit against keypoint jitter: unlike a running mean or median it does not lag a
    # pan where the window is cut short (the ends of the shot, frames without keypoints).
    half = TRACK_SMOOTH // 2
    smooth = np.column_stack([rvecs, f])
    out = smooth.copy()
    for i in np.nonzero(fitted)[0]:
        w = np.nonzero(fitted[max(0, i - half) : i + half + 1])[0] + max(0, i - half)
        if len(w) >= 3:
            A = np.column_stack([np.ones(len(w)), w - i])
            out[i] = np.linalg.lstsq(A, smooth[w], rcond=None)[0][0]
    idx = np.arange(n)
    for c in range(4):
        out[:, c] = np.interp(idx, idx[fitted], out[fitted, c])
    R = np.stack([cv2.Rodrigues(r)[0] for r in out[:, :3]])
    return CameraTrack(start, centre, R, out[:, 3], width, height, rms)
