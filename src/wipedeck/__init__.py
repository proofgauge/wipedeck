"""wipedeck — procedural broadcast & documentary video transitions."""

from __future__ import annotations

from wipedeck.easing import EASINGS, get_easing
from wipedeck.render import (
    RenderSpec,
    iter_frames,
    render_frame_at,
    render_frames,
    render_to_file,
)
from wipedeck.scenes import SCENE_NAMES, render_scene
from wipedeck.transitions import (
    DIRECTIONS,
    TRANSITION_INFO,
    TRANSITIONS,
    TransitionContext,
)

__version__ = "1.0.0"

__all__ = [
    "DIRECTIONS",
    "EASINGS",
    "SCENE_NAMES",
    "TRANSITIONS",
    "TRANSITION_INFO",
    "RenderSpec",
    "TransitionContext",
    "__version__",
    "get_easing",
    "iter_frames",
    "render_frame_at",
    "render_frames",
    "render_scene",
    "render_to_file",
]
