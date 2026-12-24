"""Deterministic procedural noise, blur and resampling helpers (NumPy + Pillow)."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def smooth_noise(h: int, w: int, cells_y: float, cells_x: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth value noise in [0, 1] with roughly ``cells_y`` x ``cells_x`` lattice cells."""
    gy = max(2, round(cells_y) + 2)
    gx = max(2, round(cells_x) + 2)
    lattice = rng.random((gy, gx)).astype(np.float32)
    img = Image.fromarray(lattice, mode="F").resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.full((h, w), 0.5, dtype=np.float32)
    return (arr - lo) / (hi - lo)


def fbm(
    h: int,
    w: int,
    rng: np.random.Generator,
    *,
    cells: float = 3.0,
    octaves: int = 5,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """Fractal Brownian motion noise normalised to [0, 1]."""
    aspect = w / max(h, 1)
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    freq = cells
    for _ in range(octaves):
        total += amp * smooth_noise(h, w, freq, freq * aspect, rng)
        norm += amp
        amp *= persistence
        freq *= lacunarity
    total /= max(norm, 1e-6)
    lo, hi = float(total.min()), float(total.max())
    return (total - lo) / max(hi - lo, 1e-6)


def _blur1(a: np.ndarray, radius: float) -> np.ndarray:
    """Separable Gaussian blur on a single float channel (reflect padding)."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    sigma = float(radius)
    r = max(1, math.ceil(sigma * 3.0))
    k = np.exp(-0.5 * (np.arange(-r, r + 1, dtype=np.float32) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    tmp = np.zeros_like(a)
    for i, kv in enumerate(k):
        tmp += kv * p[:, i : i + a.shape[1]]
    p = np.pad(tmp, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(a)
    for i, kv in enumerate(k):
        out += kv * p[i : i + a.shape[0], :]
    return out


def blur(arr: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur for float arrays (2-D or HxWxC)."""
    if radius <= 0.05:
        return arr
    if arr.ndim == 2:
        return _blur1(arr, radius)
    return np.stack([_blur1(arr[..., c], radius) for c in range(arr.shape[2])], axis=-1)


def bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, fill: float | None = 0.0) -> np.ndarray:
    """Sample ``img`` (HxW or HxWxC) at float coordinates with bilinear interpolation.

    Coordinates outside the source return ``fill``; ``fill=None`` clamps to the edge.
    """
    h, w = img.shape[:2]
    if fill is None:
        xs = np.clip(xs, 0, w - 1)
        ys = np.clip(ys, 0, h - 1)
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0).astype(np.float32)
    fy = (ys - y0).astype(np.float32)
    inside = (xs >= -0.5) & (xs <= w - 0.5) & (ys >= -0.5) & (ys <= h - 0.5)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
        inside = inside[..., None]
    top = img[y0c, x0c] * (1 - fx) + img[y0c, x1c] * fx
    bot = img[y1c, x0c] * (1 - fx) + img[y1c, x1c] * fx
    out = top * (1 - fy) + bot * fy
    if fill is not None:
        out = np.where(inside, out, fill)
    return out.astype(np.float32)


def shift_channels(img: np.ndarray, offsets: tuple[float, float, float], axis: int = 1) -> np.ndarray:
    """Shift R, G, B channels along ``axis`` (1 = horizontal, 0 = vertical) by pixels."""
    out = np.empty_like(img)
    for c, off in enumerate(offsets):
        out[..., c] = np.roll(img[..., c], round(off), axis=axis) if off else img[..., c]
    return out


def directional_blur(img: np.ndarray, dx: float, dy: float, taps: int = 21) -> np.ndarray:
    """Box motion blur along vector (dx, dy) in pixels."""
    length = math.hypot(dx, dy)
    if length < 0.75:
        return img
    taps = int(max(3, min(taps, round(length) + 1)))
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    acc = np.zeros_like(img)
    for i in range(taps):
        s = (i / (taps - 1)) - 0.5
        acc += bilinear(img, xx - dx * s, yy - dy * s, fill=None)
    return acc / taps


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """High-quality resize of a float RGB image."""
    pil = Image.fromarray((np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    pil = pil.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


def cover_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize preserving aspect ratio and centre-crop to exactly ``w`` x ``h``."""
    ih, iw = img.shape[:2]
    if (ih, iw) == (h, w):
        return img
    scale = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * scale)), max(h, round(ih * scale))
    big = resize(img, nw, nh)
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return big[y0 : y0 + h, x0 : x0 + w]
