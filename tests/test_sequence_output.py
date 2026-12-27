from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from wipedeck import render


@pytest.fixture
def spec():
    return render.RenderSpec(width=32, height=18, duration=1, fps=3)


def original(tmp_path):
    directory = tmp_path / "frames"
    directory.mkdir()
    (directory / "frame_00000.png").write_bytes(b"original")
    (directory / "notes.txt").write_bytes(b"notes")
    return directory


def contents(directory):
    return {f.name: f.read_bytes() for f in directory.iterdir()}


@pytest.mark.parametrize("fmt", ["png-seq", "matte"])
def test_interruption_never_publishes_partial_sequence(tmp_path, monkeypatch, spec, fmt):
    directory = original(tmp_path)
    before = contents(directory)

    def stop(spec, matte=False):
        yield np.zeros((18, 32) if matte else (18, 32, 3))
        raise KeyboardInterrupt

    monkeypatch.setattr(render, "iter_frames", stop)
    with pytest.raises(KeyboardInterrupt):
        render.render_to_file(spec, directory, fmt=fmt)
    assert before == contents(directory)
    assert list(tmp_path.iterdir()) == [directory]


def test_refuse_stale_tail(tmp_path, spec):
    directory = original(tmp_path)
    (directory / "frame_00003.png").write_bytes(b"old tail")
    before = contents(directory)
    with pytest.raises(ValueError, match="fresh"):
        render.render_to_file(spec, directory, fmt="matte")
    assert before == contents(directory)


def test_failed_publish_rolls_back_new_and_existing_frames(tmp_path, monkeypatch, spec):
    directory = original(tmp_path)
    before = contents(directory)
    replace = Path.replace

    def interrupted(source, dest):
        if Path(dest).name == "frame_00002.png":
            raise OSError("write interrupted")
        return replace(source, dest)

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        render.render_to_file(spec, directory, fmt="matte")
    assert before == contents(directory)


def test_preserve_unrelated_files_on_rerender(tmp_path, spec):
    directory = original(tmp_path)
    render.render_to_file(spec, directory, fmt="matte")
    assert (directory / "notes.txt").read_bytes() == b"notes"
    assert len(list(directory.glob("frame_*.png"))) == 3
    with Image.open(directory / "frame_00000.png") as result:
        assert result.mode == "RGBA" and result.size == (32, 18)


@pytest.mark.parametrize("scene", ["coast", "city", "forest", "desert"])
def test_minimum_preview_resolution(scene):
    assert render.render_scene(scene, 16, 16).shape == (16, 16, 3)
