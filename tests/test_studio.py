from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
import zipfile

import pytest
from PIL import Image

from wipedeck.studio import create_studio_server


@pytest.fixture(scope="module")
def studio_url():
    server = create_studio_server("127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_studio_index(studio_url):
    html = urllib.request.urlopen(studio_url + "/").read().decode()
    assert "WIPEDECK STUDIO" in html
    assert 'type="range"' in html


def test_studio_meta(studio_url):
    meta = json.loads(urllib.request.urlopen(studio_url + "/api/meta").read())
    assert len(meta["transitions"]) == 8
    assert "ease-in-out" in meta["easings"]


@pytest.mark.parametrize("query", [
    "transition=ink-bleed&t=0.5",
    "transition=glitch-slice&t=0.3&matte=1",
    "transition=iris-shutter&t=0.7&small=1&scene_a=desert&scene_b=forest&easing=back&direction=up",
])
def test_studio_frame(studio_url, query):
    data = urllib.request.urlopen(studio_url + "/api/frame?" + query).read()
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "PNG"
        if "small=1" in query:
            assert im.size == (320, 180)


def test_studio_bad_transition(studio_url):
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(studio_url + "/api/frame?transition=nope")
    with exc.value as response:
        assert response.code == 400


def test_studio_404(studio_url):
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(studio_url + "/nope")
    with exc.value as response:
        assert response.code == 404


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def test_studio_export_mp4(studio_url):
    res = _post(studio_url + "/api/export", {"format": "mp4", "transition": "whip-pan",
                                             "resolution": "320x180", "duration": "0.3", "fps": "20"})
    data = res.read()
    assert res.headers["Content-Type"] == "video/mp4"
    assert b"ftyp" in data[:32]


def test_studio_export_gif(studio_url):
    res = _post(studio_url + "/api/export", {"format": "gif", "transition": "film-burn",
                                             "resolution": "320x180", "duration": "0.3", "fps": "20"})
    assert res.read()[:6] in (b"GIF89a", b"GIF87a")


def test_studio_export_matte_zip(studio_url):
    res = _post(studio_url + "/api/export", {"format": "matte-zip", "transition": "split-curtain",
                                             "resolution": "320x180", "duration": "0.3", "fps": "20"})
    names = zipfile.ZipFile(io.BytesIO(res.read())).namelist()
    assert len(names) == 6
