"""Decode a transition window without retaining the full video in memory."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np


def _run(path: Path, args: list[str], output: BinaryIO) -> None:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-nostats",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path.absolute()),
        "-an",
        "-sn",
        "-dn",
        *args,
    ]
    # A pipe for diagnostics can block the decoder. Keep only a short excerpt
    # in Python even when FFmpeg emits a long series of messages.
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.run(cmd, stdout=output, stderr=errors, check=False)
        if proc.returncode:
            errors.seek(0)
            message = errors.read(800).decode(errors="replace")
            raise RuntimeError(f"ffmpeg could not decode {path}: {message}")


def _count_frames(path: Path, fps: float) -> int:
    """Count *after* rate conversion. Container duration can include trailing audio."""
    with tempfile.TemporaryFile() as progress:
        _run(path, ["-progress", "pipe:1", "-vf", f"fps={fps}", "-f", "null", "-"], progress)
        progress.seek(0)
        count = None
        finished = False
        for line in progress:
            key, _, value = line.strip().partition(b"=")
            if key == b"frame" and value.strip().isdigit():
                count = int(value)
            if key == b"progress":
                finished = value == b"end"
        if not finished or count is None:
            raise RuntimeError(f"ffmpeg did not report a final frame count for {path}")
        return count


@dataclass
class VideoFrames:
    """An RGB24 file with the float32 conversion deferred to a single frame."""

    file: BinaryIO
    height: int
    width: int
    count: int

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> np.ndarray:
        if not 0 <= index < self.count:
            raise IndexError(index)
        size = self.height * self.width * 3
        self.file.seek(index * size)
        pixels = self.file.read(size)
        if len(pixels) != size:
            raise RuntimeError(f"Incomplete cached frame {index + 1}")
        frame = np.frombuffer(pixels, np.uint8).reshape(self.height, self.width, 3)
        return frame.astype(np.float32) / 255.0


@contextmanager
def video_frames(
    path: Path,
    h: int,
    w: int,
    fps: float,
    limit: int | None = None,
    *,
    tail: bool = False,
) -> Iterator[VideoFrames]:
    """Read the last transition frames of A or the first frames of B.

    A full count pass costs an extra decode for A but avoids guesses about
    variable frame rates, keyframes and how long the video stream runs.
    Only frames in the transition need scaling and RGB storage.
    """
    filters = [f"fps={fps}"]
    expected = None
    if tail and limit is not None:
        total = _count_frames(path, fps)
        expected = min(total, limit)
        filters.append(f"trim=start_frame={total - expected}")
    filters.extend(
        [
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos",
            f"crop={w}:{h}",
        ]
    )
    # Only the fps filter should resample. Rewriting timestamps after trim can
    # make FFmpeg duplicate frames at the original rate, especially for VFR.
    args = ["-vf", ",".join(filters), "-vsync", "0"]
    if limit is not None:
        args.extend(["-frames:v", str(limit)])
    args.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    with tempfile.TemporaryFile() as pixels:
        _run(path, args, pixels)
        count, extra = divmod(pixels.seek(0, 2), h * w * 3)
        if extra:
            raise RuntimeError(f"Incomplete video frame from {path}")
        if not count:
            raise RuntimeError(f"no frames decoded from {path}")
        if (expected is not None and count != expected) or (limit is not None and count > limit):
            raise RuntimeError(f"Unexpected frame count from {path}")
        yield VideoFrames(pixels, h, w, count)
