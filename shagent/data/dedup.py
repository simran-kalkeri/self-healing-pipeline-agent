"""Near-duplicate items: the same product listed twice under different ids.

The public catalogue contains such re-listings (same title, a re-saved or slightly
re-cropped photo). If a random split puts the twins in train and val, validation
scores are inflated: the leakage fault F5, occurring naturally. We therefore

  * group near-duplicates before splitting, so a group never crosses splits, and
  * reuse the same matcher in the ``leakage`` diagnostic.

Two items match when their (masked) titles are equal, their 64-bit difference
hashes differ in at most ``max_hamming`` bits, and their 15x20 grayscale thumbnails
correlate at ``min_corr`` or more. Title equality alone is not enough: plain
products ("Puma Men White") share titles but are different photos.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

MAX_HAMMING = 10
MIN_CORR = 0.97
_THUMB = (15, 20)  # coarse enough to absorb a 1-2 px re-crop


def fingerprint(path: str | Path | None) -> tuple[int, np.ndarray] | None:
    """(dhash, normalised thumbnail) or None for a missing image."""
    if path is None or not Path(path).is_file():
        return None
    with Image.open(path) as im:
        gray = im.convert("L")
        small = np.asarray(gray.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        thumb = np.asarray(gray.resize(_THUMB, Image.BILINEAR), dtype=np.float32).reshape(-1)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    dhash = int(np.packbits(bits).view(">u8")[0])
    thumb = thumb - thumb.mean()
    return dhash, thumb / (np.linalg.norm(thumb) + 1e-6)


def fingerprints(paths: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(paths)
    hashes = np.zeros(n, dtype=np.uint64)
    thumbs = np.zeros((n, _THUMB[0] * _THUMB[1]), dtype=np.float32)
    present = np.zeros(n, dtype=bool)
    for i, p in enumerate(paths):
        fp = fingerprint(p)
        if fp is not None:
            hashes[i], thumbs[i], present[i] = fp[0], fp[1], True
    return hashes, thumbs, present


def match_pairs(
    texts: np.ndarray,
    hashes: np.ndarray,
    thumbs: np.ndarray,
    present: np.ndarray,
    left: np.ndarray,
    right: np.ndarray | None = None,
    max_hamming: int = MAX_HAMMING,
    min_corr: float = MIN_CORR,
) -> list[tuple[int, int]]:
    """Index pairs (i in left, j in right) that are near-duplicates.

    With ``right=None`` pairs are searched within ``left`` (i < j).
    """
    buckets: dict[str, list[int]] = defaultdict(list)
    for j in right if right is not None else left:
        if present[j] and texts[j]:
            buckets[texts[j]].append(int(j))
    by_text: dict[str, list[int]] = defaultdict(list)
    for i in left:
        if present[i] and texts[i] in buckets:
            by_text[texts[i]].append(int(i))

    pairs = []
    for text, a in by_text.items():
        a = np.asarray(a)
        b = np.asarray(buckets[text])
        ham = np.bitwise_count(hashes[a][:, None] ^ hashes[b][None, :])
        corr = thumbs[a] @ thumbs[b].T
        hit = (ham <= max_hamming) & (corr >= min_corr)
        if right is None:
            hit &= a[:, None] < b[None, :]
        for x, y in zip(*np.nonzero(hit), strict=True):
            pairs.append((int(a[x]), int(b[y])))
    return pairs


def duplicate_groups(texts: np.ndarray, paths: list) -> np.ndarray:
    """Group id per row; near-duplicates share a group (union-find over matched pairs)."""
    hashes, thumbs, present = fingerprints(paths)
    parent = np.arange(len(paths))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in match_pairs(texts, hashes, thumbs, present, np.arange(len(paths))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(len(paths))])
