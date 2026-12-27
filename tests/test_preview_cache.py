"""Check real frame requests without opening a network socket."""

import weakref
from urllib.parse import urlencode

import numpy as np

from wipedeck import TRANSITIONS, render, studio


def _studio(monkeypatch):
    monkeypatch.setattr(studio, "ThreadingHTTPServer", lambda address, handler: handler)
    handler = studio.create_studio_server()

    def get(**settings):
        request = object.__new__(handler)
        request.path = "/api/frame?" + urlencode(settings)
        responses = []
        request._send = lambda *args: responses.append(args)
        request.do_GET()
        return responses[0]

    return get


def test_portrait_preview_and_strip_build_only_two_stills(monkeypatch):
    calls = []

    def draw(name, h, w):
        calls.append((name, h, w))
        return np.full((h, w, 3), 0.1 if name == "coast" else 0.9, dtype=np.float32)

    monkeypatch.setattr(render, "render_scene", draw)
    settings = {"resolution": "180x324", "transition": "iris-shutter", "t": 0.5}
    queries = [settings] + [dict(settings, t=i / 4, small=1) for i in range(5)]
    expected = [studio.render_preview_png(q) for q in queries]
    assert len(calls) == 12
    calls.clear()
    get = _studio(monkeypatch)
    assert [get(**q) for q in queries] == [(png, "image/png") for png in expected]
    assert calls == [("coast", 324, 180), ("city", 324, 180)]
    assert _studio(monkeypatch)(**settings) == (expected[0], "image/png")
    assert len(calls) == 4  # Independent server.


def test_replacing_inputs_evicts_before_allocating(monkeypatch):
    live = []
    calls = []

    def draw(name, h, w):
        assert sum(ref() is not None for ref in live) < 2
        pixels = np.full((h, w, 3), studio.SCENE_NAMES.index(name) / 4, dtype=np.float32)
        live.append(weakref.ref(pixels))
        calls.append((name, h, w))
        return pixels

    monkeypatch.setattr(render, "render_scene", draw)
    get = _studio(monkeypatch)
    portrait = {"resolution": "36x64"}
    coast = get(**portrait, t=0)
    city = get(**portrait, t=1)
    assert city != coast
    assert get(**portrait, scene_a="city", scene_b="coast", t=0) == city
    assert get(**portrait, scene_a="city", scene_b="forest", t=1) not in (city, coast)
    assert get(**portrait, scene_a="city", t=1) == city
    assert get(resolution="64x36", t=0) != coast
    assert calls == [
        ("coast", 64, 36), ("city", 64, 36), ("forest", 64, 36),
        ("coast", 36, 64), ("city", 36, 64),
    ]


def test_warm_pair_still_validates_every_request(monkeypatch):
    get = _studio(monkeypatch)
    settings = {"resolution": "64x36", "t": 0}
    first = get(**settings)
    assert first[1] == "image/png"
    for key, value in [
        ("duration", "nan"), ("fps", 0), ("scene_a", "bad"), ("scene_b", "bad"),
        ("resolution", "65x36"), ("direction", "bad"), ("easing", "bad"), ("transition", "bad"),
    ]:
        assert get(**{**settings, key: value})[2] == 400
    assert get(**settings) == first


def test_all_transitions_match_uncached_frames(monkeypatch):
    get = _studio(monkeypatch)
    for i, name in enumerate(TRANSITIONS):
        for matte in (0, 1):
            q = dict(
                resolution="36x64", transition=name, t=0.45 + 0.15 * matte,
                duration=0.3 + i / 10, fps=24 + i, seed=12 + i, matte=matte,
                direction="right" if i % 2 else "up", easing="linear" if matte else "ease-in-out",
            )
            assert get(**q) == (studio.render_preview_png(q), "image/png"), (name, matte)
