from pathlib import Path

import pytest
import tempfile

from src.video.source import VideoSource, SourceType


def test_detect_file_source():
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        src = VideoSource(f.name)
        assert src.source_type == SourceType.FILE


def test_detect_rtsp_source():
    src = VideoSource("rtsp://192.168.1.1:554/stream")
    assert src.source_type == SourceType.RTSP


def test_detect_webcam_source():
    src = VideoSource("0")
    assert src.source_type == SourceType.WEBCAM


def test_is_live_rtsp():
    src = VideoSource("rtsp://192.168.1.1:554/stream")
    assert src.is_live is True


def test_is_live_webcam():
    src = VideoSource("0")
    assert src.is_live is True


def test_is_live_file():
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        src = VideoSource(f.name)
        assert src.is_live is False


def test_invalid_source():
    with pytest.raises(ValueError, match="URI is empty"):
        VideoSource("")


def test_invalid_source_type():
    with pytest.raises(ValueError, match="Cannot determine source type"):
        VideoSource("\\\\nonexistent\\path\\video.mp4")
