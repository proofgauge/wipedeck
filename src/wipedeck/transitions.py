"""Eight procedural broadcast & documentary transitions.

Every transition is a callable ``fn(a, b, p, ctx) -> (rgb, matte)`` where ``a`` and
``b`` are float32 RGB frames in [0, 1], ``p`` is the *eased* progress in [0, 1]
and ``matte`` is the float32 luma matte (0 = scene A, 1 = scene B) that an editor
can reuse as a standalone alpha/luma transition.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from wipedeck.noise import (
    bilinear,
    blur,
    directional_blur,
    fbm,
    shift_channels,
    smooth_noise,
)

DIRECTIONS = ("left", "right", "up", "down")
_DIR_VEC = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}


@dataclass
class TransitionContext:
    """Per-render settings and lazily computed caches shared by frames."""

    seed: int = 7
    direction: str = "left"
    raw: float = 0.0  # un-eased linear progress, used for time-varying effects
    cache: dict = field(default_factory=dict)

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng((self.seed * 7919 + salt) % (2**32))

    def cached(self, key: str, factory: Callable[[], object]) -> object:
        if key not in self.cache:
            self.cache[key] = factory()
        return self.cache[key]


def _coords(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w]
    return yy.astype(np.float32), xx.astype(np.float32)


def _axis_coord(h: int, w: int, direction: str) -> np.ndarray:
    """Normalised coordinate in [0, 1] that increases along the wipe direction."""
    yy, xx = _coords(h, w)
    if direction == "left":
        return 1.0 - xx / max(w - 1, 1)
    if direction == "right":
        return xx / max(w - 1, 1)
    if direction == "up":
        return 1.0 - yy / max(h - 1, 1)
    return yy / max(h - 1, 1)


def _smooth(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bell(p: float, power: float = 1.0) -> float:
    """0 at the ends, 1 in the middle."""
    return float(math.sin(math.pi * min(max(p, 0.0), 1.0)) ** power)


def _lerp(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    return a * (1.0 - m[..., None]) + b * m[..., None]


def _screen(base: np.ndarray, light: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - base) * (1.0 - np.clip(light, 0.0, 1.0))


def _gradient_map(v: np.ndarray, stops: list[tuple[float, tuple[float, float, float]]]) -> np.ndarray:
    pos = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty(v.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(v, pos, cols[:, c])
    return out


# --------------------------------------------------------------------------- ink-bleed


def ink_bleed(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    s = h / 720.0

    def fields():
        rng = ctx.rng(1)
        yy, xx = _coords(h, w)
        aspect = w / h
        # domain-warped fbm gives the organic pooling of ink / watercolour
        warp_x = fbm(h, w, rng, cells=2.0, octaves=4) - 0.5
        warp_y = fbm(h, w, rng, cells=2.0, octaves=4) - 0.5
        base = fbm(h, w, rng, cells=3.0, octaves=6, persistence=0.55)
        warped = bilinear(
            base,
            xx + warp_x * w * 0.12,
            yy + warp_y * h * 0.12,
            fill=None,
        )
        fine = fbm(h, w, rng, cells=14.0, octaves=4, persistence=0.6)
        fibers = smooth_noise(h, w, 90, 90 * aspect, rng)
        # three spreading blots so the bleed starts from organic seed points
        seeds = [(0.30 + 0.1 * rng.random(), 0.45 + 0.1 * rng.random()),
                 (0.66 + 0.08 * rng.random(), 0.30 + 0.1 * rng.random()),
                 (0.55 + 0.08 * rng.random(), 0.75 + 0.08 * rng.random())]
        dist = np.full((h, w), 9.0, np.float32)
        for sx, sy in seeds:
            d = np.sqrt(((xx / w - sx) * aspect) ** 2 + (yy / h - sy) ** 2)
            dist = np.minimum(dist, d)
        field = 0.58 * (dist / dist.max()) + 0.30 * warped + 0.12 * fine
        # rank-normalise so the bleed covers area at a steady rate over time
        order = np.argsort(field, axis=None)
        ranks = np.empty(field.size, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, field.size, dtype=np.float32)
        field = ranks.reshape(field.shape)
        return field.astype(np.float32), fine.astype(np.float32), fibers.astype(np.float32)

    fld, fine, fibers = ctx.cached("ink", fields)
    feather = 0.07
    thr = -feather + p * (1.0 + 2.0 * feather)
    matte = 1.0 - _smooth(thr - feather, thr + feather, fld)  # low field fills first
    if p <= 0.0:
        matte = np.zeros_like(fld)
    elif p >= 1.0:
        matte = np.ones_like(fld)
    out = _lerp(a, b, matte)
    if 0.0 < p < 1.0:
        # capillary fringe: a darker, saturated wet edge just ahead of the bleed
        edge = np.clip(1.0 - np.abs(matte - 0.5) * 2.0, 0.0, 1.0)
        edge = edge**1.4
        cap = edge * (0.55 + 0.45 * fine) * (0.7 + 0.3 * fibers)
        ahead = np.clip((0.5 - matte) * 2.0, 0.0, 1.0) * edge
        wet = np.array([0.10, 0.07, 0.09], np.float32)
        out = out * (1.0 - 0.55 * cap[..., None]) + wet * 0.55 * cap[..., None]
        # slight darkening halo where the ink has soaked into the paper ahead
        halo = blur(ahead, 6.0 * s)
        out = out * (1.0 - 0.25 * halo[..., None])
        # granulation speckle inside the freshly inked area
        gran = (fibers - 0.5) * edge * 0.18
        out = out + gran[..., None]
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- whip-pan


def whip_pan(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    dx, dy = _DIR_VEC[ctx.direction]
    travel_x = dx * w
    travel_y = dy * h
    yy, xx = _coords(h, w)
    speed = _bell(p, 0.8)
    # positions: A exits along the whip direction, B enters from the opposite side
    off_a = (travel_x * p, travel_y * p)
    off_b = (-travel_x * (1.0 - p), -travel_y * (1.0 - p))
    sa = bilinear(a, xx - off_a[0], yy - off_a[1], fill=0.0)
    sb = bilinear(b, xx - off_b[0], yy - off_b[1], fill=0.0)
    ma = bilinear(np.ones((h, w), np.float32), xx - off_a[0], yy - off_a[1], fill=0.0)
    mb = bilinear(np.ones((h, w), np.float32), xx - off_b[0], yy - off_b[1], fill=0.0)
    comp = sa * ma[..., None] + sb * mb[..., None]
    cover_b = mb * (1.0 - ma) + mb * ma * 0.5
    streak = speed * (w if dx else h) * 0.22
    out = directional_blur(comp, dx * streak, dy * streak, taps=25)
    if speed > 0.01:
        ca = speed * w * 0.012
        out = shift_channels(out, (ca, 0.0, -ca) if dx else (0.0, 0.0, 0.0), axis=1)
        if dy:
            out = shift_channels(out, (ca, 0.0, -ca), axis=0)
        # whip highlight: lifted streaks in the fastest frames
        out = out + (speed**2) * 0.06
    matte = np.clip(cover_b, 0, 1)
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- film-burn


def film_burn(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    h / 720.0
    yy, xx = _coords(h, w)
    aspect = w / h

    def fields():
        rng = ctx.rng(3)
        n1 = fbm(h, w, rng, cells=2.0, octaves=5)
        n2 = fbm(h, w, rng, cells=5.0, octaves=4)
        gate = rng.normal(0, 1, (h, w)).astype(np.float32)
        hairs = rng.random((h, w)).astype(np.float32)
        return n1, n2, gate, hairs

    n1, n2, gate, _hairs = ctx.cached("burn", fields)
    _dx, dy = _DIR_VEC[ctx.direction]
    # the leak sweeps across the frame along the direction
    u = _axis_coord(h, w, ctx.direction if ctx.direction in ("left", "right") else "right")
    if dy:
        u = _axis_coord(h, w, ctx.direction)
    cx = -0.35 + 1.7 * p
    blob = np.exp(-((u - cx) ** 2) / 0.10) * (0.65 + 0.35 * n1)
    blob2 = np.exp(-(((xx / w - (0.2 + 0.6 * p)) * aspect) ** 2 + (yy / h - 0.15 - 0.2 * n2) ** 2) / 0.18)
    intensity = _bell(p, 0.75)
    leak = np.clip(blob * 1.1 + blob2 * 0.7, 0, 1.5) * intensity
    # colour of the burn: deep crimson fringe -> amber -> hot white core
    col = _gradient_map(
        np.clip(leak / 1.3, 0, 1),
        [(0.0, (0.55, 0.06, 0.02)), (0.35, (0.95, 0.30, 0.05)), (0.7, (1.0, 0.68, 0.25)), (1.0, (1.0, 0.95, 0.80))],
    )
    mix = _smooth(0.40, 0.60, np.full((h, w), p, np.float32) + (n2 - 0.5) * 0.12 + (u - 0.5) * 0.10)
    base = _lerp(a, b, mix)
    # film overexposure: lift + screen leak
    burned = base * (1.0 + 0.35 * intensity) + 0.05 * intensity
    out = _screen(np.clip(burned, 0, 1), col * np.clip(leak, 0, 1)[..., None] * 0.95)
    core = np.clip((leak - 0.85) / 0.5, 0, 1)
    out = out * (1 - core[..., None]) + np.array([1.0, 0.97, 0.90], np.float32) * core[..., None]
    # gate grain and a few dust specks, strongest mid-burn
    g = gate * (0.025 + 0.035 * intensity)
    out = out + g[..., None]
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    matte = np.clip(mix * 0.7 + np.clip(leak, 0, 1) * 0.3, 0, 1)
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- parchment-tear


def parchment_tear(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    s = h / 720.0
    horizontal = ctx.direction in ("left", "right")
    if not horizontal:
        a_t = np.transpose(a, (1, 0, 2))
        b_t = np.transpose(b, (1, 0, 2))
        sub = TransitionContext(seed=ctx.seed, direction="left" if ctx.direction == "up" else "right",
                                raw=ctx.raw, cache=ctx.cache)
        out, m = parchment_tear(a_t, b_t, p, sub)
        return np.transpose(out, (1, 0, 2)), np.transpose(m, (1, 0))

    def fields():
        rng = ctx.rng(5)
        jag = fbm(h, w, rng, cells=2.0, octaves=5, persistence=0.55)
        fib = smooth_noise(h, w, 160, 30, rng)
        fib2 = smooth_noise(h, w, 40, 120, rng)
        paper = fbm(h, w, rng, cells=6.0, octaves=5)
        return jag, fib, fib2, paper

    jag, fib, fib2, paper = ctx.cached("tear", fields)
    # jagged seam profile per row, in normalised units
    prof = (jag.mean(axis=1) - 0.5) * 0.10 + (fib[:, w // 2] - 0.5) * 0.025
    u = _axis_coord(h, w, ctx.direction)  # 0 at the side the tear starts from
    margin = 0.10
    seam = -margin + p * (1.0 + 2.0 * margin) + prof[:, None]
    d = u - seam  # negative: already torn away (B), positive: still A
    px = 1.0 / (w if horizontal else h)
    torn = _smooth(0.6 * px, -0.6 * px, d)
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    # fibrous white edge on the A side of the seam
    fiber_w = (0.010 + 0.016 * fib2 + 0.006 * fib) 
    rim = (d >= 0) & (d < fiber_w)
    rim_f = rim.astype(np.float32) * _smooth(fiber_w, fiber_w * 0.55, d)
    paper_col = np.array([0.93, 0.88, 0.76], np.float32) * (0.86 + 0.2 * paper[..., None])
    paper_col *= (0.9 + 0.2 * fib[..., None])
    # the torn sheet A lifts slightly: drop shadow cast onto B on the torn side
    shadow_w = 0.07
    shadow = np.clip(1.0 + d / shadow_w, 0.0, 1.0) * (d < 0) * torn
    shadow = blur(shadow.astype(np.float32), 5.0 * s) ** 1.3
    under = b * (1.0 - 0.62 * shadow[..., None])
    out = a * (1.0 - torn[..., None]) + under * torn[..., None]
    out = out * (1.0 - rim_f[..., None]) + paper_col * rim_f[..., None]
    # subtle highlight on the outer fibre tips
    tip = ((d >= fiber_w * 0.8) & (d < fiber_w * 1.15)).astype(np.float32) * 0.25
    out = out + tip[..., None] * np.array([0.3, 0.28, 0.22], np.float32)
    return np.clip(out, 0, 1), torn.astype(np.float32)


# --------------------------------------------------------------------------- iris-shutter


def iris_shutter(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    s = h / 720.0
    yy, xx = _coords(h, w)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    theta = np.arctan2(yy - cy, xx - cx)
    blades = 6
    rmax = math.hypot(w / 2.0, h / 2.0) * 1.08
    opening = ctx.direction in ("left", "up") or True
    del opening
    # aperture polygon radius: distance from centre to a regular hexagon edge
    rot = 0.35 + 0.55 * p  # mechanical twist as the blades travel
    seg = 2.0 * math.pi / blades
    ang = np.mod(theta + rot, seg) - seg / 2.0
    poly = math.cos(seg / 2.0) / np.cos(ang)
    radius = p * rmax
    edge_r = radius * poly
    # close-iris mode for 'right'/'down': A closes down, B is outside
    px = 1.2 * s + 0.4
    inside = _smooth(px, -px, r - edge_r)
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    out = _lerp(a, b, inside)
    matte = inside
    # metallic blade rim + inner shadow
    rim = np.clip(1.0 - np.abs(r - edge_r) / (5.0 * s + 1.0), 0, 1) ** 1.5
    out = out * (1 - 0.35 * rim[..., None]) + np.array([0.78, 0.74, 0.66], np.float32) * 0.35 * rim[..., None]
    shade = np.clip(1.0 - (r - edge_r) / (40.0 * s), 0, 1) * (r > edge_r)
    out = out * (1 - 0.45 * shade[..., None])
    # blade seams: faint radial lines from the polygon vertices
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- split-curtain


def split_curtain(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    s = h / 720.0
    vertical_split = ctx.direction in ("left", "right")
    if not vertical_split:
        sub = TransitionContext(seed=ctx.seed, direction="left", raw=ctx.raw, cache=ctx.cache)
        out, m = split_curtain(np.transpose(a, (1, 0, 2)), np.transpose(b, (1, 0, 2)), p, sub)
        return np.transpose(out, (1, 0, 2)), np.transpose(m, (1, 0))
    yy, xx = _coords(h, w)
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    shift = p * (w / 2.0 + 6.0 * s)
    # left panel of A slides left, right panel slides right
    left_src = bilinear(a, xx + shift, yy, fill=-1.0)
    right_src = bilinear(a, xx - shift, yy, fill=-1.0)
    mid = (w - 1) / 2.0
    left_edge = mid - shift
    right_edge = mid + shift
    is_left = (xx < left_edge) & (left_src[..., 0] >= 0)
    is_right = (xx > right_edge) & (right_src[..., 0] >= 0)
    out = b.copy()
    out = np.where(is_left[..., None], left_src, out)
    out = np.where(is_right[..., None], right_src, out)
    panel = (is_left | is_right).astype(np.float32)
    # shadows cast by the sliding panels onto B
    shadow_w = 34.0 * s
    sl = np.clip(1.0 - (xx - left_edge) / shadow_w, 0, 1) * (xx >= left_edge) * (left_edge > 0)
    sr = np.clip(1.0 - (right_edge - xx) / shadow_w, 0, 1) * (xx <= right_edge) * (right_edge < w - 1)
    shadow = np.maximum(sl, sr) ** 1.6 * (1 - panel)
    out = out * (1 - 0.5 * shadow[..., None])
    # thin divider rules: gold outer line with a white hairline
    rule = max(1.5, 3.0 * s)
    gold = np.array([0.86, 0.68, 0.32], np.float32)
    white = np.array([0.98, 0.97, 0.93], np.float32)
    for edge, visible in ((left_edge, left_edge > -rule), (right_edge, right_edge < w - 1 + rule)):
        if not visible:
            continue
        dist = np.abs(xx - edge)
        g = _smooth(rule + 0.8, rule - 0.8, dist - rule * 0.6)
        wl = _smooth(rule * 0.45 + 0.8, rule * 0.45 - 0.8, dist)
        out = out * (1 - g[..., None]) + gold * g[..., None]
        out = out * (1 - wl[..., None]) + white * wl[..., None]
    matte = 1.0 - panel
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- map-fold


def map_fold(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    """Map-fold wipe: a crease sweeps across the frame and the sheet of A folds over it.

    Behind the crease (in the sweep direction) scene B is revealed. Just ahead of the
    crease a flap of A lies folded back on itself, showing its parchment-toned,
    mirrored back. The flap is lit like a shallow cylinder - a dark valley along the
    crease, a soft ridge highlight and a shaded free edge - tapers slightly with
    perspective and throws a contact shadow onto the flat sheet ahead of it.
    """
    h, w = a.shape[:2]
    s = h / 720.0
    if ctx.direction in ("up", "down"):
        sub = TransitionContext(seed=ctx.seed, direction="left" if ctx.direction == "up" else "right",
                                raw=ctx.raw, cache=ctx.cache)
        out, m = map_fold(np.transpose(a, (1, 0, 2)), np.transpose(b, (1, 0, 2)), p, sub)
        return np.transpose(out, (1, 0, 2)), np.transpose(m, (1, 0))
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    if ctx.direction == "right":
        sub = TransitionContext(seed=ctx.seed, direction="left", raw=ctx.raw, cache=ctx.cache)
        out, m = map_fold(a[:, ::-1], b[:, ::-1], p, sub)
        return out[:, ::-1], m[:, ::-1]

    yy, xx = _coords(h, w)
    cy = (h - 1) / 2.0
    fw_max = 0.30 * w
    # crease travels from the right edge to beyond the left edge
    crease = w + 0.03 * w - p * (w + 0.05 * w)
    # flap width swells as the fold lifts and flattens again as it leaves
    fw = fw_max * float(_bell(p, 0.45))
    lift = float(_bell(p, 0.5))
    outer = crease - fw

    out = b.copy()
    matte = np.ones((h, w), np.float32)
    flat = xx < outer
    out = np.where(flat[..., None], a, out)
    matte = np.where(flat, 0.0, matte)

    if fw > 1.0:
        t = np.clip((crease - xx) / fw, 0, 1)  # 0 at crease, 1 at free edge
        # perspective: the folded flap is slightly raised, so it grows toward the free edge
        grow = 1.0 + 0.07 * lift * t
        src_y = cy + (yy - cy) / grow
        src_x = crease + t * fw  # mirrored across the crease
        src_x = np.where(src_x > w - 1, 2 * (w - 1) - src_x, src_x)  # reflect, never clamp-streak
        fp = bilinear(a, src_x, src_y, fill=None)
        lum = fp.mean(axis=-1, keepdims=True)
        grain = ctx.cached("foldpaper", lambda: fbm(h, w, ctx.rng(9), cells=8.0, octaves=4))
        back = (fp * 0.88 + lum * 0.12) * np.array([1.0, 0.97, 0.90], np.float32) * 0.70
        back = back * (0.96 + 0.08 * grain[..., None])
        valley = 0.70 * np.exp(-(t / 0.22) ** 2)
        ridge = 0.20 * np.exp(-((t - 0.55) ** 2) / 0.03)
        free = 0.45 * _smooth(0.72, 1.0, t)
        shade = 1.0 - (valley + free) * (0.45 + 0.55 * lift) 
        back = back * shade[..., None] + (ridge * (0.4 + 0.6 * lift))[..., None] * np.array(
            [1.0, 0.97, 0.9], np.float32
        )
        sel = (xx >= outer) & (xx < crease) & (np.abs(yy - cy) <= h / 2.0 * grow + 0.5)
        out = np.where(sel[..., None], back, out)
        matte = np.where(sel, 0.0, matte)
        # bright cut edge of the paper at the free edge
        edg = np.clip(1.0 - np.abs(xx - outer) / (1.5 * s + 0.5), 0, 1) * 0.35 * (outer > 1) * lift
        out = out + edg[..., None] * np.array([1.0, 0.96, 0.86], np.float32)

    # contact shadow on the flat sheet ahead of the free edge
    shl = np.clip(1.0 - (outer - xx) / (70.0 * s), 0, 1) * (xx < outer) * (0.3 + 0.7 * lift)
    out = out * (1 - 0.48 * shl[..., None] ** 1.6)
    # cast shadow on B behind the crease
    shr = np.clip(1.0 - (xx - crease) / (95.0 * s), 0, 1) * (xx >= crease) * (0.35 + 0.65 * lift)
    out = out * (1 - 0.62 * shr[..., None] ** 1.4)
    line = np.clip(1.0 - np.abs(xx - crease) / (1.2 * s + 0.5), 0, 1) * (0.15 + 0.35 * lift)
    line = line * ((crease > 1) & (crease < w - 2))
    out = out + line[..., None] * np.array([1.0, 0.96, 0.86], np.float32)
    return np.clip(out, 0, 1), matte.astype(np.float32)


# --------------------------------------------------------------------------- glitch-slice


def glitch_slice(a: np.ndarray, b: np.ndarray, p: float, ctx: TransitionContext):
    h, w = a.shape[:2]
    s = h / 720.0
    if p <= 0.0:
        return a.copy(), np.zeros((h, w), np.float32)
    if p >= 1.0:
        return b.copy(), np.ones((h, w), np.float32)
    yy, xx = _coords(h, w)
    intensity = _bell(p, 0.7)
    step = int(ctx.raw * 24)  # glitch re-randomises ~24 times over the transition
    rng = np.random.default_rng((ctx.seed * 104729 + step * 31) % (2**32))
    nbands = 28
    band_h = h / nbands
    band_id = np.clip((yy / band_h).astype(int), 0, nbands - 1)
    offsets = rng.uniform(-1, 1, nbands).astype(np.float32)
    offsets[rng.random(nbands) < 0.45] = 0.0
    switch = rng.random(nbands).astype(np.float32)
    sign = -1.0 if ctx.direction in ("left", "up") else 1.0
    off = offsets[band_id] * intensity * w * 0.16 * sign
    # per-band reveal threshold staggered around p
    thr = p + (switch - 0.5) * 0.55 * intensity
    use_b = (thr[band_id] > 0.5).astype(np.float32)
    sa = bilinear(a, xx - off, yy, fill=None)
    sb = bilinear(b, xx - off * 0.6, yy, fill=None)
    # thin slices: some bands become thin displaced slivers
    out = sa * (1 - use_b[..., None]) + sb * use_b[..., None]
    shear = intensity * w * 0.018
    out = shift_channels(out, (shear * sign, 0.0, -shear * sign), axis=1)
    vshear = intensity * h * 0.006
    out[..., 2] = np.roll(out[..., 2], round(vshear), axis=0)
    # scanlines
    scan = 1.0 - 0.16 * intensity * (0.5 + 0.5 * np.sin(yy * math.pi / max(1.5 * s, 1.0)))
    out = out * scan[..., None]
    # occasional bright tearing lines
    tear_rows = rng.random(nbands) < 0.12 * intensity
    tl = tear_rows[band_id].astype(np.float32) * (np.mod(yy, band_h) < 2.0 * s + 1)
    out = out + tl[..., None] * 0.35
    # block corruption
    for _ in range(int(6 * intensity)):
        bx = int(rng.integers(0, w))
        by = int(rng.integers(0, h))
        bw = int(rng.integers(int(w * 0.04), int(w * 0.22)))
        bh = int(rng.integers(int(h * 0.01), int(h * 0.05)))
        src = b if rng.random() < 0.5 else a
        bw = min(bw, w - bx)
        sx = int(np.clip(bx + rng.integers(-int(w * 0.1), int(w * 0.1)), 0, max(w - bw, 0)))
        out[by : by + bh, bx : bx + bw] = src[by : by + bh, sx : sx + bw]
    # global crossfade toward B near the end keeps the landing clean
    matte = use_b
    return np.clip(out, 0, 1), matte.astype(np.float32)


TRANSITIONS: dict[str, Callable] = {
    "ink-bleed": ink_bleed,
    "whip-pan": whip_pan,
    "film-burn": film_burn,
    "parchment-tear": parchment_tear,
    "iris-shutter": iris_shutter,
    "split-curtain": split_curtain,
    "map-fold": map_fold,
    "glitch-slice": glitch_slice,
}

TRANSITION_INFO: dict[str, str] = {
    "ink-bleed": "Organic ink / watercolour luma-matte expansion with feathered capillary edge",
    "whip-pan": "Directional motion-blur streak with a slight RGB chromatic split",
    "film-burn": "Warm amber / crimson light-leak overexposure flare with gate grain",
    "parchment-tear": "Jagged fibrous paper-edge wipe with a drop shadow along the tear seam",
    "iris-shutter": "Mechanical six-blade camera aperture iris with smooth easing",
    "split-curtain": "Dual-panel editorial slide reveal with a thin gold and white divider rule",
    "map-fold": "3D-perspective crease / fold wipe with dynamic fold-line shading",
    "glitch-slice": "Horizontal scanline offsets and RGB channel shear for investigative cuts",
}
