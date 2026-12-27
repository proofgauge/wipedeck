"""Rendering pipeline: sources -> transition frames -> MP4 / GIF / PNG sequence / alpha matte."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from wipedeck._output import staged_output
from wipedeck._video import VideoFrames, video_frames
from wipedeck.easing import EASINGS, get_easing
from wipedeck.noise import cover_resize
from wipedeck.scenes import SCENE_NAMES, render_scene
from wipedeck.transitions import DIRECTIONS, TRANSITIONS, TransitionContext

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".gif"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FORMATS = ("mp4", "gif", "png-seq", "matte", "matte-webm")
FILE_EXTENSIONS = {"mp4": ".mp4", "gif": ".gif", "matte-webm": ".webm"}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for video input/output")


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def load_image(path: str | Path, h: int, w: int) -> np.ndarray:
    with Image.open(path) as im:
        # Apply camera orientation before selecting the crop in display coordinates.
        ImageOps.exif_transpose(im, in_place=True)
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return cover_resize(arr, w, h)


def probe_is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


class Source:
    """A still image, a video clip, or a built-in procedural scene."""

    def __init__(
        self, spec: str | None, h: int, w: int, fps: float, default_scene: str, *,
        open_clip: Callable[[Path], VideoFrames] | None = None,
    ):
        self.h, self.w, self.fps = h, w, fps
        self.frames: list[np.ndarray] | VideoFrames | None = None
        self.still: np.ndarray | None = None
        self.label = ""
        if spec is None or spec in SCENE_NAMES or spec.startswith("scene:"):
            name = default_scene if spec is None else spec.removeprefix("scene:")
            self.still = render_scene(name, h, w)
            self.label = f"scene:{name}"
            return
        p = Path(spec)
        if not p.exists():
            raise FileNotFoundError(f"source not found: {spec} (built-in scenes: {', '.join(SCENE_NAMES)})")
        if probe_is_video(p):
            self.frames = open_clip(p) if open_clip else decode_video(p, h, w, fps)
            self.label = p.name
        else:
            self.still = load_image(p, h, w)
            self.label = p.name

    def frame(self, index: int, from_end: bool = False) -> np.ndarray:
        if self.still is not None:
            return self.still
        assert self.frames is not None
        n = len(self.frames)
        if from_end:
            return self.frames[min(index, n - 1)]
        return self.frames[max(0, n - 1 - index)]


def decode_video(path: Path, h: int, w: int, fps: float) -> list[np.ndarray]:
    """Explicitly load all frames. Rendering uses bounded windows instead."""
    _require_ffmpeg()
    with video_frames(path, h, w, fps) as frames:
        return [frames[i] for i in range(len(frames))]


@dataclass
class RenderSpec:
    transition: str = "ink-bleed"
    source_a: str | None = None
    source_b: str | None = None
    scene_a: str = "coast"
    scene_b: str = "city"
    duration: float = 1.2
    fps: float = 30.0
    width: int = 1280
    height: int = 720
    easing: str = "ease-in-out"
    direction: str = "left"
    seed: int = 7

    def validate(self) -> None:
        if self.transition not in TRANSITIONS:
            raise ValueError(f"unknown transition {self.transition!r}; choose from {', '.join(TRANSITIONS)}")
        if self.easing not in EASINGS:
            raise ValueError(f"unknown easing {self.easing!r}; choose from {', '.join(EASINGS)}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"unknown direction {self.direction!r}; choose from {', '.join(DIRECTIONS)}")
        if not all(math.isfinite(value) and value > 0 for value in (self.duration, self.fps)):
            raise ValueError("duration and fps must be positive")
        if self.width < 16 or self.height < 16:
            raise ValueError("resolution must be at least 16x16")
        if self.width % 2 or self.height % 2:
            raise ValueError("width and height must be even (required by H.264 / VP9 4:2:0)")

    @property
    def frame_count(self) -> int:
        return max(2, round(self.duration * self.fps))


@contextmanager
def _resolve(spec: RenderSpec) -> Iterator[tuple[Source, Source]]:
    with ExitStack() as stack:
        def source(path: str | None, scene: str, *, tail: bool) -> Source:
            def open_clip(p: Path) -> VideoFrames:
                _require_ffmpeg()
                return stack.enter_context(video_frames(
                    p, spec.height, spec.width, spec.fps, spec.frame_count, tail=tail,
                ))

            return Source(path, spec.height, spec.width, spec.fps, scene, open_clip=open_clip)

        yield (
            source(spec.source_a, spec.scene_a, tail=True),
            source(spec.source_b, spec.scene_b, tail=False),
        )


def iter_frames(spec: RenderSpec, matte: bool = False) -> Iterator[np.ndarray]:
    """Yield transition frames (float RGB, or float matte when ``matte``)."""
    spec.validate()
    with _resolve(spec) as (src_a, src_b):
        n = spec.frame_count
        ease = get_easing(spec.easing)
        fn = TRANSITIONS[spec.transition]
        ctx = TransitionContext(seed=spec.seed, direction=spec.direction)
        for i in range(n):
            raw = i / (n - 1)
            ctx.raw = raw
            fa = src_a.frame(n - 1 - i)
            fb = src_b.frame(i, from_end=True)
            p = float(np.clip(ease(raw), 0.0, 1.0))
            rgb, m = fn(fa, fb, p, ctx)
            if i == 0:
                rgb, m = fa, np.zeros(fa.shape[:2], np.float32)
            elif i == n - 1:
                rgb, m = fb, np.ones(fb.shape[:2], np.float32)
            yield m if matte else rgb


def render_frames(spec: RenderSpec) -> list[np.ndarray]:
    return list(iter_frames(spec))


def render_frame_at(spec: RenderSpec, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Render a single frame at normalised time ``t`` in [0, 1]; returns (rgb, matte)."""
    spec.validate()
    with _resolve(spec) as sources:
        return _sample(spec, t, *sources)


def _sample(spec: RenderSpec, t: float, src_a: Source, src_b: Source) -> tuple[np.ndarray, np.ndarray]:
    """Sample an already opened pair, reusable across the proof sheet."""
    n = spec.frame_count
    i = round(float(np.clip(t, 0, 1)) * (n - 1))
    raw = i / (n - 1)
    fa = src_a.frame(n - 1 - i)
    fb = src_b.frame(i, from_end=True)
    if i == 0:
        return fa, np.zeros(fa.shape[:2], np.float32)
    if i == n - 1:
        return fb, np.ones(fb.shape[:2], np.float32)
    ctx = TransitionContext(seed=spec.seed, direction=spec.direction, raw=raw)
    p = float(np.clip(get_easing(spec.easing)(raw), 0.0, 1.0))
    return TRANSITIONS[spec.transition](fa, fb, p, ctx)


def matte_rgba(m: np.ndarray) -> np.ndarray:
    """Pack a luma matte as RGBA: white RGB with the matte in both luma and alpha."""
    g = to_uint8(m)
    return np.dstack([g, g, g, g])


def _write_png_sequence(frames: Iterator[np.ndarray], out_dir: Path, rgba: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, f in enumerate(frames):
        arr = matte_rgba(f) if rgba else to_uint8(f)
        Image.fromarray(arr, "RGBA" if rgba else "RGB").save(out_dir / f"frame_{i:05d}.png", optimize=False)
        count += 1
    return count


def _protect_sources(output: Path, *sources: str | None) -> None:
    if not output.exists():
        return
    for source in sources:
        if source is None or source in SCENE_NAMES or source.startswith("scene:"):
            continue
        if Path(source).is_file() and output.samefile(source):
            raise ValueError(f"Output would replace an input. Choose a separate path: {output}")


def _deliver_sequence(spec: RenderSpec, output: Path, matte: bool) -> int:
    """Stage all frames, then roll back replacements on a failed publish."""
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError("Choose a regular directory for the frame sequence")
    expected = {f"frame_{i:05d}.png" for i in range(spec.frame_count)}
    if output.exists():
        for path in output.glob("frame_*.png"):
            if path.is_symlink() or not path.is_file() or path.name not in expected:
                raise ValueError(f"Conflicting frame {path}. Choose a fresh output directory.")
            _protect_sources(path, spec.source_a, spec.source_b)

    with tempfile.TemporaryDirectory(prefix=".wipedeck-", dir=output.parent) as tmp:
        pending = Path(tmp) / "new"
        count = _write_png_sequence(iter_frames(spec, matte=matte), pending, rgba=matte)
        if count != spec.frame_count:
            raise RuntimeError(f"Expected {spec.frame_count} frames, rendered {count}")
        if not output.exists():
            pending.rename(output)
            return count

        old = Path(tmp) / "old"
        old.mkdir()
        replaced: list[Path] = []
        try:
            for name in sorted(expected):
                dest = output / name
                if dest.is_symlink():
                    raise ValueError(f"Refusing to replace a linked frame: {dest}")
                if dest.exists():
                    shutil.copy2(dest, old / name)
                    (pending / name).chmod(dest.stat().st_mode & 0o777)
                (pending / name).replace(dest)
                replaced.append(dest)
        except BaseException:
            for dest in reversed(replaced):
                backup = old / dest.name
                if backup.exists():
                    backup.replace(dest)
                else:
                    dest.unlink(missing_ok=True)
            raise
        return count


def _encode_mp4(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-f", "mp4", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _encode_gif(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    vf = ("split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
          "[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
           "-vf", vf, "-loop", "0", "-f", "gif", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)


def _encode_webm_alpha(seq_dir: Path, out: Path, fps: float) -> None:
    _require_ffmpeg()
    cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", str(seq_dir / "frame_%05d.png"),
           "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24", "-auto-alt-ref", "0",
           "-f", "webm", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)


def infer_format(output: str | Path, fmt: str | None) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        return fmt
    p = Path(output)
    ext = p.suffix.lower()
    for name, suffix in FILE_EXTENSIONS.items():
        if ext == suffix:
            return name
    if ext == "":
        return "png-seq"
    raise ValueError(f"cannot infer format from {output!r}; pass --format")


def _check_output_suffix(output: Path, fmt: str) -> None:
    suffix = FILE_EXTENSIONS.get(fmt)
    if suffix and output.suffix.lower() != suffix:
        raise ValueError(f"{fmt} requires an output filename ending in {suffix}, got {output}")


def render_to_file(spec: RenderSpec, output: str | Path, fmt: str | None = None) -> dict:
    """Render ``spec`` to ``output`` and return a small report dictionary."""
    spec.validate()
    fmt = infer_format(output, fmt)
    out = Path(output)
    _check_output_suffix(out, fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = spec.frame_count
    if fmt in {"png-seq", "matte"}:
        n = _deliver_sequence(spec, out, matte=fmt == "matte")
    else:
        _protect_sources(out, spec.source_a, spec.source_b)
        with staged_output(out) as encoded, tempfile.TemporaryDirectory(prefix="wipedeck-") as tmp:
            seq = Path(tmp)
            _write_png_sequence(iter_frames(spec, matte=(fmt == "matte-webm")), seq, rgba=(fmt == "matte-webm"))
            if fmt == "mp4":
                _encode_mp4(seq, encoded, spec.fps)
            elif fmt == "gif":
                _encode_gif(seq, encoded, spec.fps)
            else:
                _encode_webm_alpha(seq, encoded, spec.fps)
    return {
        "output": str(out),
        "format": fmt,
        "transition": spec.transition,
        "frames": n,
        "fps": spec.fps,
        "duration": round(n / spec.fps, 3),
        "resolution": f"{spec.width}x{spec.height}",
        "easing": spec.easing,
        "direction": spec.direction,
        "seed": spec.seed,
    }


def report_json(report: dict) -> str:
    return json.dumps(report, indent=2)
