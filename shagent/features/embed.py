"""Image and text embeddings with open_clip, cached by content hash."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from shagent import config
from shagent.features.cache import ContentCache, hash_file, hash_text

# Any function mapping a batch of inputs to an (n, d) array. Tests pass fakes.
EncodeFn = Callable[[Sequence], np.ndarray]


class ClipEmbedder:
    """Wraps an open_clip model. Outputs L2-normalised float32 vectors."""

    def __init__(
        self,
        model_name: str = config.CLIP_MODEL,
        pretrained: str = config.CLIP_PRETRAINED,
        device: str = "cpu",
    ) -> None:
        import open_clip
        import torch

        self._torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def encode_images(self, paths: Sequence[str | Path]) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        batch = []
        for p in paths:
            with Image.open(p) as im:
                batch.append(self.preprocess(im.convert("RGB")))
        with torch.inference_mode():
            feats = self.model.encode_image(torch.stack(batch).to(self.device))
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            tokens = self.tokenizer(list(texts)).to(self.device)
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)


def _fill_cache(
    cache: ContentCache,
    keys: list[str],
    inputs: list,
    encode: EncodeFn,
    batch_size: int,
    shard_size: int,
    desc: str,
) -> None:
    first_input = dict(zip(keys, inputs, strict=True))
    todo = cache.missing(keys)
    if not todo:
        print(f"[embed] {desc}: all {len(set(keys))} cached")
        return
    pending_keys: list[str] = []
    pending_vecs: list[np.ndarray] = []
    for start in tqdm(range(0, len(todo), batch_size), desc=f"embed {desc}", unit="batch"):
        chunk = todo[start : start + batch_size]
        pending_keys += chunk
        pending_vecs.append(encode([first_input[k] for k in chunk]))
        if len(pending_keys) >= shard_size:
            cache.add(pending_keys, np.concatenate(pending_vecs))
            pending_keys, pending_vecs = [], []
    if pending_keys:
        cache.add(pending_keys, np.concatenate(pending_vecs))


def cache_dirs(cache_root: Path = config.CACHE_DIR, model_tag: str | None = None) -> dict:
    tag = model_tag or f"{config.CLIP_MODEL}-{config.CLIP_PRETRAINED}"
    return {"image": cache_root / tag / "image", "text": cache_root / tag / "text"}


def embed_items(
    items: pd.DataFrame,
    base_dir: Path,
    encode_images: EncodeFn,
    encode_texts: EncodeFn,
    cache_root: Path = config.CACHE_DIR,
    model_tag: str | None = None,
    image_col: str = "image_path",
    text_col: str = "text",
    batch_size: int = 64,
    shard_size: int = 2048,
) -> dict[str, np.ndarray]:
    """Embed every row (reusing cached content) and return arrays aligned with *items*."""
    dirs = cache_dirs(cache_root, model_tag)
    img_paths = [str(base_dir / p) for p in items[image_col]]
    img_keys = [hash_file(p) for p in img_paths]
    texts = items[text_col].astype(str).tolist()
    txt_keys = [hash_text(t) for t in texts]

    img_cache, txt_cache = ContentCache(dirs["image"]), ContentCache(dirs["text"])
    _fill_cache(img_cache, img_keys, img_paths, encode_images, batch_size, shard_size, "images")
    _fill_cache(txt_cache, txt_keys, texts, encode_texts, batch_size * 4, shard_size, "texts")
    return {"image": img_cache.lookup(img_keys), "text": txt_cache.lookup(txt_keys)}
