"""Pixel-level image corruptions used by the image faults (F2, F5, F6, F8)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def blur(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(3, 5))))


def noise(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32)
    arr = arr + rng.normal(0, rng.uniform(50, 80), size=arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jpeg(im: Image.Image, rng: np.random.Generator, quality: int | None = None) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality or int(rng.integers(2, 6)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def blank(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    value = int(rng.choice([0, 128, 255]))
    return Image.new("RGB", im.size, (value, value, value))


def colour_cast(im: Image.Image, gains=(1.35, 1.0, 0.65)) -> Image.Image:
    arr = np.asarray(im, dtype=np.float32) * np.asarray(gains, dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def near_duplicate(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Same product photo, re-saved: 1-2 px crop and mild recompression."""
    w, h = im.size
    dx, dy = (int(v) for v in rng.integers(1, 3, size=2))
    cropped = im.crop((dx, dy, w - dx, h - dy)).resize((w, h))
    return jpeg(cropped, rng, quality=int(rng.integers(70, 85)))


def watermark(im: Image.Image, colour: tuple[int, int, int], size: int = 10) -> Image.Image:
    """Solid square in the top-left corner: a shortcut a model can latch onto."""
    out = im.copy()
    ImageDraw.Draw(out).rectangle([0, 0, size - 1, size - 1], fill=colour)
    return out


CORRUPTIONS = {"blur": blur, "noise": noise, "jpeg": jpeg, "blank": blank}


def class_colour(index: int) -> tuple[int, int, int]:
    """A distinct, saturated colour per class index (for watermarks)."""
    hue = (index * 0.618034) % 1.0
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 0.9)
    return int(r * 255), int(g * 255), int(b * 255)
