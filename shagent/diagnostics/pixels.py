"""Cheap per-image statistics that do not depend on any model.

They catch corruptions whose CLIP embeddings would cluster together when many
images are broken the same way (e.g. 30% blank images look "normal" to a kNN check).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

STAT_COLUMNS = [
    "std",
    "log_lap_var",
    "flat_noise",
    "blockiness",
    "corner_dev",
    "corner_std",
    # generic appearance stats for the reference profile (week 4)
    "brightness",
    "r",
    "g",
    "b",
    "saturation",
    "width",
    "height",
]
CORNER = 10


def _laplacian(gray: np.ndarray) -> np.ndarray:
    return (
        -4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    )


def _blockiness(gray: np.ndarray) -> float:
    """Mean jump across 8-px JPEG block edges divided by the mean jump elsewhere."""
    dx = np.abs(np.diff(gray, axis=1))
    edge = np.zeros(dx.shape[1], dtype=bool)
    edge[7::8] = True
    inside = dx[:, ~edge].mean() + 1e-3
    return float(dx[:, edge].mean() / inside)


def image_stats(path: str | Path | None) -> dict[str, float]:
    if path is None:
        return dict.fromkeys(STAT_COLUMNS, np.nan)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(axis=2)
    lap = _laplacian(gray)
    corner = rgb[:CORNER, :CORNER].reshape(-1, 3)
    # the background next to the corner patch (a strip right of and below it)
    ring = np.concatenate(
        [
            rgb[:CORNER, CORNER : 2 * CORNER].reshape(-1, 3),
            rgb[CORNER : 2 * CORNER, :CORNER].reshape(-1, 3),
        ]
    )
    return {
        "std": float(gray.std()),
        "log_lap_var": float(np.log1p(lap.var())),
        # product photos are mostly flat background: the median |laplacian| is ~0
        # unless noise covers the whole frame
        "flat_noise": float(np.median(np.abs(lap))),
        "blockiness": _blockiness(gray),
        "corner_dev": float(np.abs(corner.mean(0) - np.median(ring, axis=0)).max()),
        "corner_std": float(corner.std(0).mean()),
        "brightness": float(gray.mean()),
        "r": float(rgb[..., 0].mean()),
        "g": float(rgb[..., 1].mean()),
        "b": float(rgb[..., 2].mean()),
        "saturation": float(((rgb.max(2) - rgb.min(2)) / (rgb.max(2) + 1)).mean()),
        "width": float(rgb.shape[1]),
        "height": float(rgb.shape[0]),
    }


_MEMO: dict[tuple, dict[str, float]] = {}


def _cached_stats(path: Path) -> dict[str, float]:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _MEMO:
        _MEMO[key] = image_stats(path)
    return _MEMO[key]


def stats_table(base_dir: Path, image_paths: pd.Series) -> pd.DataFrame:
    """Stats per image; memoised by (path, mtime, size) so an agent loop that
    re-diagnoses the same files does not re-read them."""
    rows = []
    for rel in image_paths:
        path = base_dir / rel if isinstance(rel, str) and rel else None
        ok = path is not None and path.is_file()
        rows.append(_cached_stats(path) if ok else image_stats(None))
    return pd.DataFrame(rows, index=image_paths.index, columns=STAT_COLUMNS)


def robust_z(values: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    ref = values if reference is None else reference
    ref = ref[~np.isnan(ref)]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + 1e-9
    return (values - med) / mad
