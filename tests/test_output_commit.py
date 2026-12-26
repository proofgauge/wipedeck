"""Verify the publication boundary without requiring an encoder binary."""

import pytest

from wipedeck._output import staged_output


def test_interrupted_export_preserves_existing_result(tmp_path):
    out = tmp_path / "見本 1.mp4"
    out.write_bytes(b"approved")
    with pytest.raises(OSError, match="encoder interrupted"), staged_output(out) as stage:
        assert stage.name == out.name and stage != out
        stage.write_bytes(b"incomplete")
        assert out.read_bytes() == b"approved"
        raise OSError("encoder interrupted")
    assert out.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [out]


def test_empty_export_is_not_a_delivery(tmp_path):
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="No data"), staged_output(out) as stage:
        stage.touch()
    assert not list(tmp_path.iterdir())


def test_replace_only_on_success(tmp_path):
    out = tmp_path / "sub" / "result.mp4"
    with staged_output(out) as stage:
        stage.write_bytes(b"first")
        assert not out.exists()
    with staged_output(out) as stage:
        stage.write_bytes(b"second")
        assert out.read_bytes() == b"first"
    assert out.read_bytes() == b"second"
    assert list(out.parent.iterdir()) == [out]


def test_movie_error_does_not_replace_existing_video(tmp_path, monkeypatch):
    import wipedeck.render as writer

    out = tmp_path / "delivery.mp4"
    out.write_bytes(b"original")

    def interrupt(seq, path, fps):
        path.write_bytes(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(writer, "_write_png_sequence", lambda *a, **kw: 1)
    monkeypatch.setattr(writer, "_encode_mp4", interrupt)
    with pytest.raises(OSError, match="disk full"):
        writer.render_to_file(writer.RenderSpec(), out)
    assert out.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [out]
