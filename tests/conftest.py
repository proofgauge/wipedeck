from __future__ import annotations

import numpy as np
import pytest

from wipedeck.scenes import render_scene

H, W = 90, 160


@pytest.fixture(scope="session")
def scene_a() -> np.ndarray:
    return render_scene("coast", H, W)


@pytest.fixture(scope="session")
def scene_b() -> np.ndarray:
    return render_scene("city", H, W)
