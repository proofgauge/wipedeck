from __future__ import annotations

import numpy as np
import pytest

from wipedeck.easing import EASINGS, get_easing
from wipedeck.transitions import DIRECTIONS, TRANSITION_INFO, TRANSITIONS, TransitionContext

NAMES = list(TRANSITIONS)


def test_eight_transitions_registered():
    assert len(TRANSITIONS) == 8
    assert set(TRANSITIONS) == set(TRANSITION_INFO)
    assert set(NAMES) == {
        "ink-bleed", "whip-pan", "film-burn", "parchment-tear",
        "iris-shutter", "split-curtain", "map-fold", "glitch-slice",
    }


@pytest.mark.parametrize("name", NAMES)
def test_endpoints_are_exact_scenes(name, scene_a, scene_b):
    fn = TRANSITIONS[name]
    out0, m0 = fn(scene_a, scene_b, 0.0, TransitionContext())
    out1, m1 = fn(scene_a, scene_b, 1.0, TransitionContext())
    assert np.array_equal(out0, scene_a)
    assert np.array_equal(out1, scene_b)
    assert m0.max() == 0.0 and m1.min() == 1.0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
def test_mid_frames_valid(name, p, scene_a, scene_b):
    out, m = TRANSITIONS[name](scene_a, scene_b, p, TransitionContext(raw=p))
    assert out.shape == scene_a.shape and out.dtype == np.float32
    assert m.shape == scene_a.shape[:2]
    assert np.isfinite(out).all() and np.isfinite(m).all()
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert m.min() >= 0.0 and m.max() <= 1.0
    # mid-transition must differ from both endpoints
    assert np.abs(out - scene_a).mean() > 0.01
    assert np.abs(out - scene_b).mean() > 0.01


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("direction", DIRECTIONS)
def test_all_directions_render(name, direction, scene_a, scene_b):
    out, m = TRANSITIONS[name](scene_a, scene_b, 0.5, TransitionContext(direction=direction, raw=0.5))
    assert out.shape == scene_a.shape
    assert np.isfinite(out).all()
    assert m.shape == scene_a.shape[:2]


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_for_seed(name, scene_a, scene_b):
    a1, m1 = TRANSITIONS[name](scene_a, scene_b, 0.45, TransitionContext(seed=3, raw=0.45))
    a2, m2 = TRANSITIONS[name](scene_a, scene_b, 0.45, TransitionContext(seed=3, raw=0.45))
    assert np.array_equal(a1, a2) and np.array_equal(m1, m2)


@pytest.mark.parametrize("name", ["ink-bleed", "parchment-tear", "film-burn", "glitch-slice"])
def test_seed_changes_organic_patterns(name, scene_a, scene_b):
    a1, _ = TRANSITIONS[name](scene_a, scene_b, 0.5, TransitionContext(seed=1, raw=0.5))
    a2, _ = TRANSITIONS[name](scene_a, scene_b, 0.5, TransitionContext(seed=2, raw=0.5))
    assert not np.array_equal(a1, a2)


def test_direction_changes_wipe(scene_a, scene_b):
    left, _ = TRANSITIONS["parchment-tear"](scene_a, scene_b, 0.5, TransitionContext(direction="left"))
    right, _ = TRANSITIONS["parchment-tear"](scene_a, scene_b, 0.5, TransitionContext(direction="right"))
    up, _ = TRANSITIONS["parchment-tear"](scene_a, scene_b, 0.5, TransitionContext(direction="up"))
    assert not np.array_equal(left, right)
    assert not np.array_equal(left, up)


def test_matte_progresses_for_geometric_wipes(scene_a, scene_b):
    for name in ("iris-shutter", "split-curtain", "parchment-tear"):
        means = []
        for p in (0.25, 0.5, 0.75):
            _, m = TRANSITIONS[name](scene_a, scene_b, p, TransitionContext(raw=p))
            means.append(float(m.mean()))
        assert means[0] < means[1] < means[2], name


def test_iris_reveals_from_centre(scene_a, scene_b):
    _, m = TRANSITIONS["iris-shutter"](scene_a, scene_b, 0.4, TransitionContext())
    h, w = m.shape
    assert m[h // 2, w // 2] > 0.9
    assert m[0, 0] < 0.1 and m[-1, -1] < 0.1


def test_split_curtain_reveals_centre_first(scene_a, scene_b):
    _, m = TRANSITIONS["split-curtain"](scene_a, scene_b, 0.5, TransitionContext())
    h, w = m.shape
    assert m[h // 2, w // 2] > 0.9
    assert m[h // 2, 2] < 0.1 and m[h // 2, w - 3] < 0.1


def test_whip_pan_blurs_mid_transition(scene_a, scene_b):
    def sharpness(img):
        g = img.mean(axis=-1)
        return float(np.abs(np.diff(g, axis=1)).mean())

    mid, _ = TRANSITIONS["whip-pan"](scene_a, scene_b, 0.5, TransitionContext(raw=0.5))
    assert sharpness(mid) < 0.6 * sharpness(scene_a)


def test_film_burn_brightens_mid(scene_a, scene_b):
    mid, _ = TRANSITIONS["film-burn"](scene_a, scene_b, 0.5, TransitionContext(raw=0.5))
    assert mid.mean() > scene_a.mean() + 0.1


# --------------------------------------------------------------------------- easing


@pytest.mark.parametrize("name", list(EASINGS))
def test_easing_endpoints(name):
    f = get_easing(name)
    assert abs(f(0.0)) < 1e-9
    assert abs(f(1.0) - 1.0) < 1e-9


@pytest.mark.parametrize("name", ["linear", "ease-in-out", "cubic", "expo"])
def test_easing_monotonic(name):
    f = get_easing(name)
    vals = [f(t) for t in np.linspace(0, 1, 50)]
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:], strict=False))


def test_back_easing_overshoots():
    f = get_easing("back")
    vals = [f(t) for t in np.linspace(0, 1, 200)]
    assert min(vals) < 0.0 and max(vals) > 1.0


def test_unknown_easing_raises():
    with pytest.raises(ValueError):
        get_easing("bounce")
