"""Compare bounded clip reads against a complete FFmpeg conversion."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wipedeck import RenderSpec, iter_frames, render, render_frame_at, render_to_file
from wipedeck import _video as video

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_clip(path: Path, rate: int, seconds: float, variable: bool = False) -> None:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=64x48:rate={rate}:duration={seconds}",
    ]
    if variable:
        cmd += ["-vf", "select='mod(n,4)+eq(n,0)'", "-vsync", "vfr"]
    subprocess.run([*cmd, "-an", "-c:v", "ffv1", str(path)], check=True)


def reference(path: Path, spec: RenderSpec) -> np.ndarray:
    w, h = spec.width, spec.height
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={spec.fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(data, np.uint8).reshape(-1, h, w, 3).astype(np.float32) / 255.0


@needs_ffmpeg
@pytest.mark.parametrize(
    ("seconds", "fps", "variable"),
    [
        (3, 8, False),
        (0.4, 8, False),
        (2, 7.5, True),
        (1, 8, False),
    ],
)
def test_window_matches_full_decode_and_short_clip_hold(tmp_path, seconds, fps, variable):
    a, b = tmp_path / "前 #1.mkv", tmp_path / "後 [B].mkv"
    make_clip(a, 24, seconds, variable)
    make_clip(b, 15, seconds)
    spec = RenderSpec(source_a=str(a), source_b=str(b), width=42, height=26, fps=fps, duration=1)
    n = spec.frame_count
    left, right = reference(a, spec), reference(b, spec)
    with render._resolve(spec) as (outgoing, incoming):
        assert len(outgoing.frames) == min(len(left), n)
        assert len(incoming.frames) == min(len(right), n)
        for i in range(n):
            np.testing.assert_array_equal(
                outgoing.frame(n - 1 - i), left[max(0, len(left) - n + i)]
            )
            np.testing.assert_array_equal(
                incoming.frame(i, from_end=True), right[min(i, len(right) - 1)]
            )
        files = [src.frames.file for src in (outgoing, incoming)]
        assert all(f.seek(0, 2) <= n * 3 * spec.width * spec.height for f in files)
    assert all(f.closed for f in files)
    frames = list(iter_frames(spec))
    np.testing.assert_array_equal(frames[0], left[max(0, len(left) - n)])
    np.testing.assert_array_equal(frames[-1], right[min(len(right), n) - 1])
    i = n // 2
    np.testing.assert_array_equal(render_frame_at(spec, i / (n - 1))[0], frames[i])


@needs_ffmpeg
def test_closed_iterator_releases_both_clips(tmp_path, monkeypatch):
    path = tmp_path / "video.mkv"
    make_clip(path, 10, 1)
    opened = []
    create = video.tempfile.TemporaryFile

    def track(*args, **kwargs):
        f = create(*args, **kwargs)
        opened.append(f)
        return f

    monkeypatch.setattr(video.tempfile, "TemporaryFile", track)
    spec = RenderSpec(source_a=str(path), source_b=str(path), width=32, height=18, fps=8)
    frames = iter_frames(spec)
    next(frames)
    assert sum(not f.closed for f in opened) == 2
    frames.close()
    assert all(f.closed for f in opened)
    # If opening B fails, the already prepared A must be released as well.
    with pytest.raises(FileNotFoundError):
        next(iter_frames(replace(spec, source_b=str(tmp_path / "absent.mp4"))))
    assert all(f.closed for f in opened)


def test_short_raw_frame_fails_without_overwriting_export(tmp_path, monkeypatch):
    movie = tmp_path / "clip.mov"
    movie.touch()
    dest = tmp_path / "old.mp4"
    dest.write_bytes(b"approved cut")

    def truncate(path, args, output):
        output.write(b"not a full frame")

    monkeypatch.setattr(video, "_run", truncate)
    monkeypatch.setattr(render, "ffmpeg_available", lambda: True)
    spec = RenderSpec(source_b=str(movie), width=32, height=18, fps=8)
    with pytest.raises(RuntimeError, match="Incomplete video frame"):
        render_to_file(spec, dest)
    assert dest.read_bytes() == b"approved cut"
    assert set(tmp_path.iterdir()) == {movie, dest}


@pytest.mark.parametrize(
    "progress",
    [
        b"frame=4\nprogress=continue\n",
        b"progress=end\n",
        b"frame=bad\nprogress=end\n",
    ],
)
def test_incomplete_count_pass_is_not_the_end_of_the_clip(monkeypatch, progress):
    monkeypatch.setattr(video, "_run", lambda path, args, output: output.write(progress))
    with (
        pytest.raises(RuntimeError, match="final frame count"),
        video.video_frames(
            Path("source.mp4"),
            18,
            32,
            8,
            4,
            tail=True,
        ),
    ):
        pytest.fail("unreachable")


@pytest.mark.parametrize(("frames", "message"), [(0, "no frames"), (2, "Unexpected frame count")])
def test_decoder_ending_early_does_not_shift_the_cut(monkeypatch, frames, message):
    def short(path, args, output):
        output.write(
            b"frame=42\nprogress=end\n" if "-progress" in args else bytes(18 * 32 * 3 * frames)
        )

    monkeypatch.setattr(video, "_run", short)
    with (
        pytest.raises(RuntimeError, match=message),
        video.video_frames(
            Path("source.mp4"),
            18,
            32,
            8,
            4,
            tail=True,
        ),
    ):
        pytest.fail("unreachable")


def test_error_diagnostics_are_bounded(monkeypatch):
    def fail(cmd, *, stdout, stderr, check):
        stderr.write(b"decoder rejected input " + b"!" * 2_000_000)
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(video.subprocess, "run", fail)
    with (
        pytest.raises(RuntimeError, match="decoder rejected input") as exc,
        video.video_frames(
            Path("bad.mp4"),
            18,
            32,
            8,
            4,
        ),
    ):
        pytest.fail("unreachable")
    assert len(str(exc.value)) < 1000
