"""A proof sheet should reuse its inputs. Publishing must leave those inputs intact."""

from __future__ import annotations

import shutil

import pytest
from PIL import Image

from wipedeck import RenderSpec, render_to_file, sheet
from wipedeck import _video as video
from wipedeck.cli import main


def test_default_destination_cannot_replace_an_input(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "transition.mp4"
    source.write_bytes(b"the input")
    assert main(["render", "-a", str(source)]) == 2
    assert "replace an input" in capsys.readouterr().err
    assert source.read_bytes() == b"the input"


@pytest.mark.parametrize("fmt", ["matte", "png-seq"])
def test_sequence_refuses_to_replace_source_frame(tmp_path, fmt):
    picture = tmp_path / "frame_00001.png"
    Image.new("RGB", (64, 48), (21, 142, 209)).save(picture)
    previous = picture.read_bytes()
    spec = RenderSpec(source_b=str(picture), width=32, height=18, duration=1, fps=4)
    with pytest.raises(ValueError, match="replace an input"):
        render_to_file(spec, tmp_path, fmt)
    assert list(tmp_path.iterdir()) == [picture]
    assert picture.read_bytes() == previous


def test_sheet_refuses_alias_of_source(tmp_path):
    source = tmp_path / "picture.png"
    alias = tmp_path / "sheet.png"
    source.write_bytes(b"an image")
    try:
        alias.hardlink_to(source)
    except OSError as exc:
        pytest.skip(f"Hard links unavailable on this volume: {exc}")
    with pytest.raises(ValueError, match="replace an input"):
        sheet.build_proof_sheet(alias, source_b=str(source))
    assert alias.samefile(source)
    assert alias.read_bytes() == b"an image"


def test_disk_error_preserves_previous_sheet(tmp_path, monkeypatch, capsys):
    output = tmp_path / "sheet.png"
    output.write_bytes(b"earlier proof")

    def broken(self, path, **kwargs):
        path.write_bytes(b"partial image")
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", broken)
    assert main(["sheet", "-o", str(output), "--cell-width", "64"]) == 2
    assert "disk full" in capsys.readouterr().err
    assert output.read_bytes() == b"earlier proof"
    assert list(tmp_path.iterdir()) == [output]


def test_demo_is_written_incrementally_and_staged(tmp_path, monkeypatch):
    output = tmp_path / "demo.gif"
    output.write_bytes(b"approved")
    save = sheet._write_png_sequence

    def check(frames, seq):
        assert iter(frames) is frames
        return save(frames, seq)

    def broken(seq, pending, fps):
        assert len(list(seq.glob("frame_*.png"))) == 8 * (1 + 2) + 1
        pending.write_bytes(b"partial movie")
        assert output.read_bytes() == b"approved"
        raise RuntimeError("interrupted")

    monkeypatch.setattr(sheet, "_write_png_sequence", check)
    monkeypatch.setattr(sheet, "_encode_gif", broken)
    with pytest.raises(RuntimeError, match="interrupted"):
        sheet.build_demo_gif(output, width=96, height=54, transition_frames=4, hold_frames=1)
    assert output.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("fps", [0, 101])
def test_demo_rejects_unrepresentable_gif_rate_before_rendering(tmp_path, fps):
    output = tmp_path / "demo.gif"
    with pytest.raises(ValueError, match="GIF frame rate"):
        sheet.build_demo_gif(output, fps=fps)
    assert not output.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_proof_sheet_reuses_both_inputs(tmp_path, monkeypatch):
    import subprocess

    clip = tmp_path / "tiny.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x36:rate=20:duration=1.5",
            "-c:v",
            "ffv1",
            str(clip),
        ],
        check=True,
    )
    calls = []
    run = video._run

    def track(path, args, output):
        calls.append("count" if "-progress" in args else "frames")
        run(path, args, output)

    monkeypatch.setattr(video, "_run", track)
    out = sheet.build_proof_sheet(
        tmp_path / "sheet.png", cell_width=64, source_a=str(clip), source_b=str(clip)
    )
    assert calls == ["count", "frames", "frames"]
    with Image.open(out) as image:
        image.verify()
