"""Easing curves used to shape transition progress."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def linear(t: float) -> float:
    return t


def ease_in_out(t: float) -> float:
    """Smoothstep-style cubic ease-in-out (gentle start and landing)."""
    return t * t * (3.0 - 2.0 * t)


def cubic(t: float) -> float:
    """Cubic ease-in-out with a more pronounced acceleration."""
    if t < 0.5:
        return 4.0 * t * t * t
    u = -2.0 * t + 2.0
    return 1.0 - u * u * u / 2.0


def expo(t: float) -> float:
    """Exponential ease-in-out: slow build, fast whip through the middle."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    if t < 0.5:
        return math.pow(2.0, 20.0 * t - 10.0) / 2.0
    return (2.0 - math.pow(2.0, -20.0 * t + 10.0)) / 2.0


def back(t: float) -> float:
    """Ease-in-out with a small anticipation and overshoot (kept subtle)."""
    c1 = 1.2
    c2 = c1 * 1.525
    if t < 0.5:
        return ((2.0 * t) ** 2 * ((c2 + 1.0) * 2.0 * t - c2)) / 2.0
    u = 2.0 * t - 2.0
    return (u * u * ((c2 + 1.0) * u + c2) + 2.0) / 2.0


EASINGS: dict[str, Callable[[float], float]] = {
    "linear": linear,
    "ease-in-out": ease_in_out,
    "cubic": cubic,
    "expo": expo,
    "back": back,
}


def get_easing(name: str) -> Callable[[float], float]:
    try:
        return EASINGS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown easing {name!r}; choose from {', '.join(EASINGS)}"
        ) from exc


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Vectorised Hermite smoothstep from edge0 to edge1."""
    if edge1 == edge0:
        return (x >= edge1).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
