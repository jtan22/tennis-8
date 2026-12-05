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
