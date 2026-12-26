from __future__ import annotations

import json
import shutil
import subprocess
import zipfile

import numpy as np
import pytest
from PIL import Image

from wipedeck.cli import main
from wipedeck.render import RenderSpec, infer_format, render_frame_at, render_frames, render_to_file
from wipedeck.scenes import SCENE_NAMES, render_scene

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _spec(**kw) -> RenderSpec:
    base = dict(width=160, height=90, duration=0.4, fps=20)
    base.update(kw)
    return RenderSpec(**base)


@pytest.mark.parametrize("name", SCENE_NAMES)
def test_builtin_scenes_render(name):
    img = render_scene(name, 90, 160)
    assert img.shape == (90, 160, 3)
    assert img.min() >= 0 and img.max() <= 1
    assert img.std() > 0.05


def test_unknown_scene_raises():
    with pytest.raises(ValueError):
        render_scene("ocean", 90, 160)


def test_render_frames_count_and_endpoints():
    spec = _spec(transition="iris-shutter")
    frames = render_frames(spec)
    assert len(frames) == 8
    assert np.array_equal(frames[0], render_scene("coast", 90, 160))
    assert np.array_equal(frames[-1], render_scene("city", 90, 160))


def test_frame_at_matches_sequence():
    spec = _spec(transition="split-curtain")
    frames = render_frames(spec)
    rgb, _ = render_frame_at(spec, 3 / 7)
    assert np.allclose(rgb, frames[3])


def test_user_images_as_sources(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.jpg"
    Image.new("RGB", (300, 200), (200, 40, 40)).save(a)
    Image.new("RGB", (100, 300), (20, 40, 200)).save(b)
    frames = render_frames(_spec(source_a=str(a), source_b=str(b)))
    assert frames[0].shape == (90, 160, 3)
    assert frames[0][..., 0].mean() > 0.7
    assert frames[-1][..., 2].mean() > 0.7


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        render_frames(_spec(source_a=str(tmp_path / "nope.png")))


@needs_ffmpeg
def test_video_clip_sources(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=20:duration=0.5",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    frames = render_frames(_spec(source_a=str(clip), scene_b="forest"))
    assert len(frames) == 8
    assert frames[0].std() > 0.05


def test_png_sequence_output(tmp_path):
    out = tmp_path / "seq"
    rep = render_to_file(_spec(), out, "png-seq")
    files = sorted(out.glob("*.png"))
    assert len(files) == rep["frames"] == 8
    with Image.open(files[0]) as image:
        assert image.mode == "RGB"


def test_matte_png_sequence_has_alpha(tmp_path):
    out = tmp_path / "matte"
    render_to_file(_spec(transition="parchment-tear"), out, "matte")
    files = sorted(out.glob("*.png"))
    with Image.open(files[0]) as first:
        assert first.mode == "RGBA"
        assert first.getchannel("A").getextrema() == (0, 0)
    with Image.open(files[-1]) as last:
        assert last.getchannel("A").getextrema() == (255, 255)
    with Image.open(files[len(files) // 2]) as mid:
        lo, hi = mid.getchannel("A").getextrema()
        assert lo < hi


@needs_ffmpeg
def test_mp4_output(tmp_path):
    out = tmp_path / "t.mp4"
    rep = render_to_file(_spec(transition="whip-pan"), out)
    assert rep["format"] == "mp4" and out.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,nb_frames",
         "-of", "json", str(out)], capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "h264"
    assert int(stream["nb_frames"]) == 8


@needs_ffmpeg
def test_gif_output(tmp_path):
    out = tmp_path / "t.gif"
    render_to_file(_spec(transition="film-burn"), out)
    with Image.open(out) as im:
        assert im.format == "GIF"
        assert im.n_frames == 8


@needs_ffmpeg
def test_webm_alpha_matte_output(tmp_path):
    out = tmp_path / "m.webm"
    render_to_file(_spec(transition="ink-bleed"), out, "matte-webm")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name:stream_tags=alpha_mode", "-of", "json", str(out)],
        capture_output=True, text=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "vp9"
    assert stream.get("tags", {}).get("alpha_mode") == "1"


def test_infer_format():
    assert infer_format("x.mp4", None) == "mp4"
    assert infer_format("x.gif", None) == "gif"
    assert infer_format("x.webm", None) == "matte-webm"
    assert infer_format("seqdir", None) == "png-seq"
    assert infer_format("x.mp4", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("x.xyz", None)


def test_spec_validation():
    with pytest.raises(ValueError):
        _spec(transition="nope").validate()
    with pytest.raises(ValueError):
        _spec(width=161).validate()
    with pytest.raises(ValueError):
        _spec(direction="diagonal").validate()
    with pytest.raises(ValueError):
        _spec(fps=0).validate()


def test_easing_changes_timing():
    lin = render_frames(_spec(transition="iris-shutter", easing="linear"))
    expo = render_frames(_spec(transition="iris-shutter", easing="expo"))
    assert not np.array_equal(lin[2], expo[2])


# --------------------------------------------------------------------------- CLI


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for name in ("ink-bleed", "map-fold", "glitch-slice"):
        assert name in out


def test_cli_render_png_seq_json(tmp_path, capsys):
    out = tmp_path / "seq"
    rc = main(["render", "-t", "map-fold", "-f", "png-seq", "-o", str(out), "--resolution", "160x90",
               "--duration", "0.3", "--fps", "20", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["transition"] == "map-fold" and rep["frames"] == 6


def test_cli_render_with_options(tmp_path):
    out = tmp_path / "seq"
    rc = main(["render", "-t", "glitch-slice", "-f", "matte", "-o", str(out), "--resolution", "128x72",
               "--duration", "0.25", "--fps", "16", "--easing", "expo", "--direction", "right",
               "--seed", "42", "--scene-a", "desert", "--scene-b", "forest"])
    assert rc == 0
    assert len(list(out.glob("*.png"))) == 4


def test_cli_bad_resolution_exits():
    with pytest.raises(SystemExit):
        main(["render", "--resolution", "wide"])


def test_cli_missing_source_returns_error(tmp_path, capsys):
    rc = main(["render", "-a", str(tmp_path / "missing.png"), "-f", "png-seq", "-o", str(tmp_path / "o"),
               "--resolution", "64x36"])
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    rc = main(["sheet", "-o", str(out), "--cell-width", "96"])
    assert rc == 0
    with Image.open(out) as im:
        assert im.size[0] > 500 and im.size[1] > 500


@needs_ffmpeg
def test_cli_demo_gif(tmp_path):
    out = tmp_path / "demo.gif"
    assert main(["demo", "-o", str(out), "--fps", "10"]) == 0
    with Image.open(out) as im:
        assert im.n_frames > 50


def test_zip_roundtrip_of_matte(tmp_path):
    out = tmp_path / "m"
    render_to_file(_spec(), out, "matte")
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in out.glob("*.png"):
            zf.write(p, p.name)
    assert len(zipfile.ZipFile(z).namelist()) == 8
