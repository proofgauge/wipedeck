"""Built-in procedural documentary demo scenes (no external assets required)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wipedeck.noise import blur, fbm, smooth_noise

SCENE_NAMES = ("coast", "city", "desert", "forest")

_SANS = [
    "/usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
_SERIF = [
    "/usr/share/fonts/truetype/sand-box/google/Noto Serif Display/NotoSerifDisplay-VariableFont_wdth,wght.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]


def font(size: int, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _SERIF if serif else _SANS:
        try:
            return ImageFont.truetype(path, max(1, size))
        except OSError:
            continue
    return ImageFont.load_default()


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    return np.broadcast_to(y, (h, w)).copy(), np.broadcast_to(x, (h, w)).copy()


def _gradient(stops: list[tuple[float, tuple[float, float, float]]], t: np.ndarray) -> np.ndarray:
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty(t.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, pos, cols[:, c])
    return out


def _ridge(w: int, rng: np.random.Generator, base: float, amp: float, rough: float) -> np.ndarray:
    xs = np.linspace(0, 1, w, dtype=np.float32)
    line = np.full(w, base, dtype=np.float32)
    for k, a in ((1.3, 1.0), (2.7, 0.55), (5.1, 0.3), (11.0, 0.14 * rough), (23.0, 0.06 * rough)):
        phase = rng.random() * 6.283
        line -= amp * a * np.sin(xs * k * 6.283 + phase) * 0.5
        line -= amp * a * 0.35 * np.sin(xs * k * 1.7 * 6.283 + phase * 2.1)
    return line


def _fill_below(y: np.ndarray, line: np.ndarray, softness: float = 0.003) -> np.ndarray:
    edge = line[None, :]
    return np.clip((y - edge) / softness + 0.5, 0.0, 1.0).astype(np.float32)


def _sun(x: np.ndarray, y: np.ndarray, cx: float, cy: float, r: float, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    d = np.sqrt(((x - cx) * aspect) ** 2 + (y - cy) ** 2)
    disc = np.clip((r - d) / (r * 0.12) + 0.5, 0, 1)
    glow = np.exp(-d / (r * 4.5))
    return disc.astype(np.float32), glow.astype(np.float32)


def _grain(img: np.ndarray, rng: np.random.Generator, amount: float) -> np.ndarray:
    h, w = img.shape[:2]
    g = rng.normal(0, 1, (h, w)).astype(np.float32)
    g = blur(g, 0.6)
    g /= max(float(g.std()), 1e-6)
    lum = img.mean(axis=-1, keepdims=True)
    return img + g[..., None] * amount * (0.35 + 0.65 * (1 - lum))


def _vignette(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = _grid(h, w)
    d = np.sqrt((x - 0.5) ** 2 * 1.2 + (y - 0.5) ** 2)
    v = 1.0 - strength * np.clip((d - 0.25) / 0.55, 0, 1) ** 1.6
    return img * v[..., None]


def _caption(img: np.ndarray, kicker: str, title: str, sub: str, accent: tuple[int, int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    pil = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").convert("RGBA")
    # Keep the complete lower third inside portrait and square compositions.
    s = min(h / 720.0, w / 1280.0)
    x0 = int(w * 0.065)
    y0 = int(h * 0.70)
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    gh = int(h * 0.42)
    for i in range(gh):
        a = int(125 * (i / gh) ** 1.5)
        gd.line([(0, h - gh + i), (w, h - gh + i)], fill=(6, 8, 12, a))
    pil = Image.alpha_composite(pil, grad)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rectangle([x0, y0, x0 + int(46 * s), y0 + max(2, int(4 * s))], fill=accent + (255,))
    d.text((x0, y0 + int(14 * s)), kicker, font=font(int(20 * s)), fill=accent + (235,))
    d.text((x0 - int(2 * s), y0 + int(40 * s)), title, font=font(int(62 * s), serif=True), fill=(246, 242, 232, 255))
    d.text((x0, y0 + int(116 * s)), sub, font=font(int(21 * s)), fill=(222, 224, 226, 215))
    pil = Image.alpha_composite(pil, overlay)
    return np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0


def coast(h: int, w: int, seed: int = 7) -> np.ndarray:
    """Golden-hour sea cliffs with a low sun and layered headlands."""
    rng = np.random.default_rng(seed)
    y, x = _grid(h, w)
    aspect = w / h
    img = _gradient(
        [(0.0, (0.16, 0.25, 0.40)), (0.35, (0.55, 0.47, 0.50)), (0.55, (0.96, 0.66, 0.40)),
         (0.64, (1.0, 0.80, 0.52)), (1.0, (0.20, 0.26, 0.34))],
        y,
    )
    disc, glow = _sun(x, y, 0.70, 0.47, 0.055, aspect)
    img += glow[..., None] * np.array([0.55, 0.36, 0.16], np.float32)
    img = img * (1 - disc[..., None]) + disc[..., None] * np.array([1.0, 0.94, 0.78], np.float32)
    clouds = fbm(h, w, rng, cells=2.5, octaves=5)
    band = np.clip(1 - np.abs(y - 0.33) / 0.22, 0, 1)
    img += (clouds - 0.5)[..., None] * band[..., None] * 0.22
    horizon = 0.62
    sea = y > horizon
    refl = np.exp(-np.abs(x - 0.70) * aspect / 0.06) * np.exp(-(y - horizon) * 3.0)
    shimmer = 0.5 + 0.5 * np.sin(y * h * 0.9 + smooth_noise(h, w, 40, 8, rng) * 9)
    img = np.where(sea[..., None], img + (refl * shimmer)[..., None] * np.array([0.55, 0.38, 0.18], np.float32), img)
    for i, (base, amp, shade) in enumerate(
        [(0.60, 0.10, (0.36, 0.30, 0.36)), (0.70, 0.16, (0.20, 0.17, 0.22)), (0.84, 0.18, (0.07, 0.06, 0.09))]
    ):
        line = _ridge(w, np.random.default_rng(seed + 11 * i + 3), base, amp, 1.0)
        if i == 0:
            line = line * 0.5 + 0.33
        m = _fill_below(y, line)
        tex = fbm(h, w, np.random.default_rng(seed + i), cells=6, octaves=4)
        col = np.array(shade, np.float32)[None, None, :] * (0.85 + 0.3 * tex[..., None])
        img = img * (1 - m[..., None]) + m[..., None] * col
    img = _vignette(img, 0.45)
    img = _grain(img, rng, 0.018)
    return _caption(np.clip(img, 0, 1), "CHAPTER 01  ·  THE ATLANTIC EDGE", "Where the Land Ends",
                    "A documentary on coastlines, tides and the people who keep the light", (232, 178, 92))


def city(h: int, w: int, seed: int = 21) -> np.ndarray:
    """Blue-hour skyline with lit windows reflected in a river."""
    rng = np.random.default_rng(seed)
    y, x = _grid(h, w)
    aspect = w / h
    img = _gradient(
        [(0.0, (0.04, 0.07, 0.16)), (0.40, (0.10, 0.16, 0.32)), (0.62, (0.36, 0.30, 0.42)),
         (0.70, (0.62, 0.40, 0.38)), (1.0, (0.05, 0.07, 0.12))],
        y,
    )
    _, glow = _sun(x, y, 0.24, 0.58, 0.035, aspect)
    img += glow[..., None] * np.array([0.35, 0.20, 0.20], np.float32)
    haze = fbm(h, w, rng, cells=2.0, octaves=4)
    img += (haze - 0.5)[..., None] * np.clip(1 - np.abs(y - 0.55) / 0.3, 0, 1)[..., None] * 0.12
    river = 0.80
    skyline = np.ones(w, np.float32)
    px = 0
    buildings: list[tuple[int, int, float]] = []
    while px < w:
        bw = int(rng.integers(int(w * 0.025), int(w * 0.07)))
        top = float(rng.uniform(0.36, 0.72))
        buildings.append((px, min(w, px + bw), top))
        skyline[px : px + bw] = top
        px += bw + int(rng.integers(1, int(w * 0.008) + 2))
    bm = (y >= skyline[None, :]) & (y < river)
    img = np.where(bm[..., None], np.array([0.05, 0.06, 0.10], np.float32), img)
    step_x = max(3, int(w * 0.0075))
    step_y = max(4, int(h * 0.016))
    for bx0, bx1, top in buildings:
        for wy in range(int(top * h) + step_y, int(river * h) - step_y // 2, step_y):
            for wx in range(bx0 + step_x, bx1 - step_x, step_x):
                if rng.random() < 0.42:
                    col = (1.0, 0.80, 0.48) if rng.random() < 0.75 else (0.62, 0.82, 1.0)
                    val = float(rng.uniform(0.55, 1.0))
                    ww, wh = max(1, step_x // 2), max(1, step_y // 2)
                    img[wy : wy + wh, wx : wx + ww] = np.array(col, np.float32) * val
    watermask = y >= river
    water = _gradient([(river, (0.10, 0.11, 0.18)), (1.0, (0.03, 0.04, 0.08))], y)
    wob = (smooth_noise(h, w, 60, 6, rng) - 0.5) * w * 0.012
    src_y = np.clip((2 * river - y) * (h - 1), 0, h - 1)
    xx = np.clip(np.arange(w)[None, :] + wob, 0, w - 1)
    reflected = bilinear_rows(img, src_y, xx)
    reflected = blur(reflected, 2.0)
    fade = np.exp(-(y - river) * 4.0)[..., None]
    water = water * (1 - 0.6 * fade) + reflected * 0.6 * fade
    img = np.where(watermask[..., None], water, img)
    img = _vignette(img, 0.5)
    img = _grain(img, rng, 0.016)
    return _caption(np.clip(img, 0, 1), "CHAPTER 02  ·  CITIES AFTER DARK", "The Night Shift",
                    "Inside the hidden economy that keeps a metropolis running until dawn", (110, 190, 235))


def bilinear_rows(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    from wipedeck.noise import bilinear

    return bilinear(img, xs, ys, fill=None)


def desert(h: int, w: int, seed: int = 33) -> np.ndarray:
    """High-noon dunes under a pale sky, warm sand with wind ripples."""
    rng = np.random.default_rng(seed)
    y, x = _grid(h, w)
    img = _gradient([(0.0, (0.30, 0.52, 0.74)), (0.45, (0.66, 0.76, 0.84)), (0.62, (0.90, 0.86, 0.76))], y)
    out = img.copy()
    for i, (base, amp, shade) in enumerate(
        [(0.52, 0.06, (0.80, 0.62, 0.40)), (0.62, 0.10, (0.74, 0.52, 0.30)), (0.78, 0.12, (0.58, 0.37, 0.20))]
    ):
        line = _ridge(w, np.random.default_rng(seed + 7 * i), base, amp, 0.3)
        m = _fill_below(y, line, 0.004)
        ripple = np.sin((x * 40 + y * 18 + smooth_noise(h, w, 3, 3, rng) * 6) * 3.1415) * 0.5 + 0.5
        shade_grad = np.clip((y - line[None, :]) * 2.5, 0, 1)
        col = np.array(shade, np.float32)[None, None] * (1.05 - 0.25 * shade_grad[..., None])
        col = col * (0.94 + 0.08 * ripple[..., None])
        out = out * (1 - m[..., None]) + m[..., None] * col
    out = _vignette(out, 0.35)
    out = _grain(out, rng, 0.015)
    return _caption(np.clip(out, 0, 1), "CHAPTER 03  ·  SANDS OF THE INTERIOR", "Caravans of Salt",
                    "Following the old trade routes across the great dune sea", (250, 214, 140))


def forest(h: int, w: int, seed: int = 45) -> np.ndarray:
    """Misty conifer forest at dawn, layered silhouettes with god rays."""
    rng = np.random.default_rng(seed)
    y, x = _grid(h, w)
    img = _gradient([(0.0, (0.62, 0.70, 0.66)), (0.5, (0.80, 0.80, 0.66)), (1.0, (0.30, 0.36, 0.30))], y)
    rays = np.clip(np.sin((x * 1.4 - y * 0.6) * 28.0) * 0.5 + 0.5, 0, 1) ** 3
    img += rays[..., None] * np.array([0.12, 0.11, 0.06], np.float32) * np.clip(1 - y, 0, 1)[..., None]
    for i, (base, shade) in enumerate(
        [(0.40, (0.42, 0.50, 0.48)), (0.52, (0.26, 0.34, 0.32)),
         (0.66, (0.13, 0.19, 0.17)), (0.82, (0.05, 0.08, 0.07))]
    ):
        trees = np.ones(w, np.float32)
        px = 0
        while px < w:
            tw = int(rng.integers(int(w * 0.018), max(1, int(w * 0.045)))) + 2
            th = float(rng.uniform(0.16, 0.30))
            cx = px + tw / 2
            for xx in range(px, min(w, px + tw)):
                rel = abs(xx - cx) / (tw / 2)
                jag = 0.03 * np.sin(xx * 1.7 + i)
                trees[xx] = min(trees[xx], base - th * (1 - rel) + jag + 0.02 * rel)
            px += int(tw * rng.uniform(0.55, 0.9))
        m = _fill_below(y, trees, 0.0025)
        col = np.array(shade, np.float32)[None, None] * np.ones((h, w, 1), np.float32)
        img = img * (1 - m[..., None]) + m[..., None] * col
        mist = np.exp(-((y - (base + 0.06)) ** 2) / 0.004) * (0.35 - 0.07 * i)
        img = img * (1 - mist[..., None]) + mist[..., None] * np.array([0.80, 0.82, 0.74], np.float32)
    img = _vignette(img, 0.45)
    img = _grain(img, rng, 0.016)
    return _caption(np.clip(img, 0, 1), "CHAPTER 04  ·  THE OLD GROWTH", "Silent Canopy",
                    "One year inside a forest that has stood for a thousand", (168, 214, 160))


SCENES: dict[str, Callable[..., np.ndarray]] = {
    "coast": coast,
    "city": city,
    "desert": desert,
    "forest": forest,
}


def render_scene(name: str, h: int, w: int, seed: int | None = None) -> np.ndarray:
    """Render a built-in scene as float32 RGB in [0, 1]."""
    if name not in SCENES:
        raise ValueError(f"unknown scene {name!r}; choose from {', '.join(SCENES)}")
    if seed is None:
        return SCENES[name](h, w)
    return SCENES[name](h, w, seed)
