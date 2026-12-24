"""Filmstrip proof sheet: all eight transitions at t = 0, 0.25, 0.5, 0.75, 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wipedeck.easing import get_easing
from wipedeck.render import RenderSpec, render_frame_at, to_uint8
from wipedeck.scenes import font
from wipedeck.transitions import TRANSITION_INFO, TRANSITIONS

KEYFRAMES = (0.0, 0.25, 0.5, 0.75, 1.0)

BG = (11, 13, 18)
PANEL = (18, 21, 29)
LINE = (40, 46, 60)
TEXT = (238, 236, 228)
MUTED = (150, 156, 170)
GOLD = (214, 170, 92)


def _tracked(draw: ImageDraw.ImageDraw, xy, text: str, fnt, fill, spacing: float = 2.0) -> float:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + spacing
    return x


def build_proof_sheet(
    output: str | Path,
    *,
    scene_a: str = "coast",
    scene_b: str = "city",
    source_a: str | None = None,
    source_b: str | None = None,
    easing: str = "ease-in-out",
    direction: str = "left",
    seed: int = 7,
    cell_width: int = 320,
) -> Path:
    """Render the 8-row keyframe filmstrip and save it as PNG."""
    get_easing(easing)
    cw = cell_width
    ch = round(cw * 9 / 16)
    label_w = 300
    gap = 10
    pad = 40
    header_h = 150
    col_head_h = 40
    row_gap = 14
    names = list(TRANSITIONS)
    width = pad * 2 + label_w + len(KEYFRAMES) * cw + (len(KEYFRAMES) - 1) * gap
    height = header_h + col_head_h + len(names) * ch + (len(names) - 1) * row_gap + pad + 34

    canvas = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(canvas)

    # header
    f_brand = font(22)
    f_title = font(54, serif=True)
    f_sub = font(19)
    _tracked(d, (pad, 30), "WIPEDECK  ·  PROOF SHEET", f_brand, GOLD, 3.0)
    d.text((pad - 2, 58), "Eight broadcast & documentary transitions", font=f_title, fill=TEXT)
    d.text(
        (pad, 122),
        f"Scene A → Scene B   ·   easing {easing}   ·   direction {direction}   ·   seed {seed}   ·   keyframes t = 0.00 … 1.00",
        font=f_sub,
        fill=MUTED,
    )
    d.line([(pad, header_h - 6), (width - pad, header_h - 6)], fill=LINE, width=1)

    # column headers
    f_col = font(16)
    x_start = pad + label_w
    for j, t in enumerate(KEYFRAMES):
        x = x_start + j * (cw + gap)
        label = f"t = {t:.2f}"
        tw = d.textlength(label, font=f_col)
        d.text((x + (cw - tw) / 2, header_h + 8), label, font=f_col, fill=MUTED if j in (0, 4) else GOLD)

    f_idx = font(15)
    f_name = font(27, serif=True)
    f_desc = font(14)
    y = header_h + col_head_h
    for i, name in enumerate(names):
        d.rounded_rectangle([pad - 12, y - 6, width - pad + 12, y + ch + 6], radius=8, fill=PANEL)
        # label block
        ly = y + ch / 2 - 50
        _tracked(d, (pad + 6, ly), f"{i + 1:02d} / 08", f_idx, GOLD, 2.0)
        d.text((pad + 4, ly + 20), name, font=f_name, fill=TEXT)
        desc = TRANSITION_INFO[name]
        words = desc.split()
        lines: list[str] = []
        cur = ""
        for wd in words:
            trial = (cur + " " + wd).strip()
            if d.textlength(trial, font=f_desc) > label_w - 24:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        for k, ln in enumerate(lines[:3]):
            d.text((pad + 6, ly + 58 + k * 19), ln, font=f_desc, fill=MUTED)

        spec = RenderSpec(
            transition=name,
            source_a=source_a,
            source_b=source_b,
            scene_a=scene_a,
            scene_b=scene_b,
            width=cw * 2,
            height=ch * 2,
            easing=easing,
            direction=direction,
            seed=seed,
            duration=1.0,
            fps=40,
        )
        for j, t in enumerate(KEYFRAMES):
            rgb, _ = render_frame_at(spec, t)
            tile = Image.fromarray(to_uint8(rgb), "RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            x = x_start + j * (cw + gap)
            canvas.paste(tile, (x, y))
            d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(60, 66, 82), width=1)
        y += ch + row_gap

    foot = "wipedeck  ·  procedural CPU transitions  ·  MP4 / GIF / PNG sequence / alpha luma matte"
    d.text((pad, height - pad - 10), foot, font=font(14), fill=(110, 116, 130))
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    return out


def build_demo_gif(
    output: str | Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
    transition_frames: int = 18,
    hold_frames: int = 8,
    seed: int = 7,
) -> Path:
    """Animated montage cycling through all eight transitions."""
    import subprocess
    import tempfile

    from wipedeck.render import _encode_gif

    pairs = [("coast", "city"), ("city", "desert"), ("desert", "forest"), ("forest", "coast")]
    frames: list[np.ndarray] = []
    names = list(TRANSITIONS)
    ease = get_easing("ease-in-out")
    for k, name in enumerate(names):
        sa, sb = pairs[k % len(pairs)]
        spec = RenderSpec(transition=name, scene_a=sa, scene_b=sb, width=width, height=height, seed=seed)
        from wipedeck.scenes import render_scene

        a = render_scene(sa, height, width)
        b = render_scene(sb, height, width)
        from wipedeck.transitions import TransitionContext

        ctx = TransitionContext(seed=seed, direction="left" if k % 2 == 0 else "right")
        frames.extend([a] * hold_frames)
        for i in range(1, transition_frames - 1):
            raw = i / (transition_frames - 1)
            ctx.raw = raw
            rgb, _ = TRANSITIONS[name](a, b, float(ease(raw)), ctx)
            frames.append(_label(rgb, name, k))
        del spec
    from wipedeck.scenes import render_scene

    frames.extend([render_scene(pairs[(len(names) - 1) % len(pairs)][1], height, width)] * hold_frames)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="wipedeck-gif-") as tmp:
        seq = Path(tmp)
        for i, f in enumerate(frames):
            Image.fromarray(to_uint8(f), "RGB").save(seq / f"frame_{i:05d}.png")
        _encode_gif(seq, out, fps)
    del subprocess
    return out


def _label(rgb: np.ndarray, name: str, idx: int) -> np.ndarray:
    """Small lower-right transition label for the demo montage."""
    h, w = rgb.shape[:2]
    im = Image.fromarray(to_uint8(rgb), "RGB").convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    s = h / 360.0
    f = font(int(15 * s))
    text = f"{idx + 1:02d}  {name}"
    tw = d.textlength(text, font=f)
    x1, y1 = w - int(18 * s), h - int(16 * s)
    x0, y0 = x1 - tw - int(22 * s), y1 - int(28 * s)
    d.rounded_rectangle([x0, y0, x1, y1], radius=int(6 * s), fill=(8, 10, 14, 190), outline=(214, 170, 92, 160))
    d.text((x0 + int(11 * s), y0 + int(5 * s)), text, font=f, fill=(240, 236, 226, 255))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"), dtype=np.float32) / 255.0
