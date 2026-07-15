from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def dummy_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def test_video_path(tmp_path: Path) -> Path:
    return tmp_path / "test.mp4"
