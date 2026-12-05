"""Pretrained TrackNet weights (yastrebksv/TrackNet and yastrebksv/TennisCourtDetector).

Neither upstream repository has a licence file, so these are fetched for personal
use only and are never committed.
"""

import urllib.request
from pathlib import Path

_DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download"
WEIGHTS = {
    "tracknet_ball.pt": ("1XEYZ4myUN7QT-NeBYJI0xteLsvs-ZAOl", 42_886_919),
    "tracknet_court.pt": ("1f-Co64ehgq4uddcQm1aFBDtbnyZhQvgG", 42_312_975),
}


def ensure_weights(models_dir: Path) -> dict[str, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (drive_id, size) in WEIGHTS.items():
        path = models_dir / name
        if not path.exists() or path.stat().st_size != size:
            print(f"downloading {name} ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(_DRIVE.format(drive_id), tmp)
            if tmp.stat().st_size != size:
                tmp.unlink()
                raise RuntimeError(f"{name}: unexpected download size, the upstream file may have changed")
            tmp.rename(path)
        paths[name] = path
    return paths
