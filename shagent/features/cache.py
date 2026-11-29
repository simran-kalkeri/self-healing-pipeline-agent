"""Content-addressed embedding cache.

Vectors are keyed by a hash of the *content* (image bytes or text), not by row id.
When a fault or a repair changes an image or a description, its hash changes and
only that row is re-embedded; identical content is embedded once.

Vectors are stored as append-only ``.npz`` shards, so an interrupted run resumes
where it stopped.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def hash_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def hash_file(path: str | Path) -> str:
    return hash_bytes(Path(path).read_bytes())


class ContentCache:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, np.ndarray] = {}
        for shard in sorted(self.dir.glob("shard_*.npz")):
            with np.load(shard) as data:
                for key, vec in zip(data["keys"], data["vectors"], strict=True):
                    self._index[str(key)] = vec

    @property
    def dim(self) -> int | None:
        return len(next(iter(self._index.values()))) if self._index else None

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def missing(self, keys) -> list[str]:
        """Unique keys not yet in the cache, in first-seen order."""
        seen: set[str] = set()
        out = []
        for k in keys:
            if k not in self._index and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def add(self, keys: list[str], vectors: np.ndarray) -> None:
        if len(keys) != len(vectors):
            raise ValueError("keys and vectors must have the same length")
        if not keys:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        n = len(list(self.dir.glob("shard_*.npz")))
        tmp = self.dir / f"tmp_{n:05d}.npz"  # not matched by the shard_*.npz loader
        np.savez(tmp, keys=np.array(keys), vectors=vectors)
        tmp.replace(self.dir / f"shard_{n:05d}.npz")  # atomic: no half-written shards
        for k, v in zip(keys, vectors, strict=True):
            self._index[k] = v

    def lookup(self, keys) -> np.ndarray:
        keys = list(keys)
        absent = [k for k in keys if k not in self._index]
        if absent:
            raise KeyError(f"{len(absent)} keys not in cache, e.g. {absent[0]}")
        return np.stack([self._index[k] for k in keys])
