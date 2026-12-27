"""Check the actual frames and files delivered to an editor."""

import io
import json
import shutil
import subprocess
import zipfile
from urllib.parse import parse_qs, urlencode

import numpy as np
import pytest
from PIL import Image, ImageDraw

from wipedeck import RenderSpec, render_to_file, scenes, sheet, studio
from wipedeck.cli import main
from wipedeck.render import render_frame_at, to_uint8

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.mark.parametrize("fmt,filename", [
    ("gif", "timeline.mp4"), ("matte-webm", "timeline.mp4"),
    ("mp4", "timeline.gif"), ("gif", "timeline.png"),
])
def test_file_format_conflicts_keep_previous_delivery(tmp_path, fmt, filename):
    out = tmp_path / filename
    out.write_bytes(b"previous export")
    with pytest.raises(ValueError, match=rf"{fmt} requires"):
        render_to_file(RenderSpec(source_a="missing.png"), out, fmt)
    assert out.read_bytes() == b"previous export"
    assert list(tmp_path.iterdir()) == [out]


def test_demo_cannot_write_an_unrelated_file_type(tmp_path):
    out = tmp_path / "existing.mp4"
    out.write_bytes(b"keep")
    with pytest.raises(ValueError, match=r"\.gif"):
        sheet.build_demo_gif(out)
    assert out.read_bytes() == b"keep"


def test_cli_rejects_misleading_extension_and_default_source_collision(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "transition.webm"
    out.write_bytes(b"input clip")
    assert main(["render", "-f", "matte-webm", "-o", "sub/bad.mp4"]) == 2
    assert ".webm" in capsys.readouterr().err
    assert main(["render", "-f", "matte-webm", "-a", str(out)]) == 2
    assert "replace an input" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [out]
    assert out.read_bytes() == b"input clip"


@needs_ffmpeg
def test_default_webm_preserves_alpha_on_decode(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    mp4 = tmp_path / "transition.mp4"
    mp4.write_bytes(b"other edit")
    assert main([
        "render", "-f", "matte-webm", "-t", "split-curtain", "--easing", "linear",
        "--duration", "0.2", "--fps", "30", "--resolution", "96x54", "--json",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == "transition.webm" and report["format"] == "matte-webm"
    assert mp4.read_bytes() == b"other edit"
    # FFmpeg's native VP9 decoder may discard alpha. Decode explicitly with libvpx.
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-c:v", "libvpx-vp9", "-i", report["output"],
        "-pix_fmt", "rgba", "-f", "rawvideo", "-",
    ])
    alpha = np.frombuffer(raw, np.uint8).reshape(6, 54, 96, 4)[..., 3].mean(axis=(1, 2))
    assert alpha[0] < 3 and alpha[-1] > 252
    assert (np.diff(alpha) > 0).all()


@pytest.mark.parametrize("fmt,mode", [("png-seq", "RGB"), ("matte", "RGBA")])
def test_default_sequences_use_distinct_folders(tmp_path, monkeypatch, fmt, mode):
    monkeypatch.chdir(tmp_path)
    assert main(["render", "-f", fmt, "--resolution", "64x36", "--duration", "0.1"]) == 0
    with Image.open(tmp_path / f"transition-{fmt}" / "frame_00000.png") as frame:
        assert frame.mode == mode


@pytest.mark.parametrize("tag,op", [(6, Image.Transpose.ROTATE_270), (2, Image.Transpose.FLIP_LEFT_RIGHT)])
def test_camera_orientation_precedes_crop(tmp_path, tag, op):
    photo = tmp_path / "photo.jpg"
    image = Image.new("RGB", (96, 54), "red")
    image.paste("blue", (48, 0, 96, 54))
    exif = Image.Exif()
    exif[274] = tag
    image.save(photo, exif=exif)
    original = photo.read_bytes()
    with Image.open(photo) as source:
        expected = source.transpose(op)
    spec = RenderSpec(width=expected.width, height=expected.height, source_a=str(photo))
    first, _ = render_frame_at(spec, 0)
    np.testing.assert_array_equal(to_uint8(first), np.asarray(expected))
    assert photo.read_bytes() == original


def test_portrait_captions_stay_on_screen(monkeypatch):
    bounds = []
    draw = ImageDraw.ImageDraw.text

    def measure(self, xy, text, *args, **kwargs):
        bounds.append(self.textbbox(xy, text, font=kwargs["font"]))
        return draw(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", measure)
    scenes._caption(
        np.zeros((960, 540, 3), np.float32), "CHAPTER 01", "Where the Land Ends",
        "A documentary on coastlines, tides and the people who keep the light", (232, 178, 92),
    )
    assert len(bounds) == 3
    assert all(0 <= lft < right <= 540 and 0 <= top < bottom <= 960 for lft, top, right, bottom in bounds)


@pytest.mark.parametrize("resolution,fps,seconds,t,count,index", [
    ("96x54", 30, 0.2, 0.5, 6, 2),
    ("54x96", 24, 0.3, 0.25, 7, 2),
])
def test_matte_preview_matches_exported_alpha(resolution, fps, seconds, t, count, index):
    settings = dict(
        transition="split-curtain", easing="linear", fps=fps, duration=seconds,
        resolution=resolution, t=t, matte=1,
    )
    preview = studio.render_preview_png(parse_qs(urlencode(settings)))
    data, _, _ = studio.export_bytes({**settings, "format": "matte-zip"})
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert len(archive.namelist()) == count
        png = archive.read(f"frame_{index:05d}.png")
    with Image.open(io.BytesIO(png)) as frame, Image.open(io.BytesIO(preview)) as image:
        np.testing.assert_array_equal(np.asarray(image.convert("L")), np.asarray(frame.getchannel("A")))


@pytest.mark.parametrize("resolution,scaled", [
    ("1280x720", (960, 540)), ("1920x1080", (960, 540)),
    ("1080x1920", (540, 960)), ("854x480", (854, 480)),
])
def test_studio_bounds_only_preview_and_gif(monkeypatch, resolution, scaled):
    sizes = {}

    def record(spec, output, fmt):
        sizes[fmt] = (spec.width, spec.height)
        output.write_bytes(b"size probe")

    monkeypatch.setattr(studio, "render_to_file", record)
    for fmt in ("gif", "mp4", "matte-webm"):
        studio.export_bytes({"format": fmt, "resolution": resolution})
    assert sizes["gif"] == scaled
    assert sizes["mp4"] == sizes["matte-webm"] == tuple(map(int, resolution.split("x")))
    preview, *_ = studio._spec_from({"resolution": [resolution]})
    assert (preview.width, preview.height) == scaled


@needs_ffmpeg
def test_portrait_gif_and_preview_keep_matching_axes(monkeypatch):
    # Exercise the real encoder at one tenth of the normal Studio long edge.
    monkeypatch.setattr(studio, "PREVIEW_W", 96)
    settings = dict(transition="split-curtain", resolution="1080x1920", duration=0.2, fps=30)
    gif, _, _ = studio.export_bytes({**settings, "format": "gif"})
    with Image.open(io.BytesIO(gif)) as image, Image.open(io.BytesIO(studio.render_preview_png(settings))) as preview:
        assert image.format == "GIF" and image.n_frames == 6
        assert image.size == preview.size == (54, 96)
