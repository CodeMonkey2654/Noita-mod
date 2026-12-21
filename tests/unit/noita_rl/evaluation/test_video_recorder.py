# Copyright 2026 the Noita RL contributors.
"""PNG frame capture."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image
from tests.unit.noita_rl.evaluation.cases import MemoryTracker, check

from noita_rl.evaluation.video_recorder import VideoRecorder

if TYPE_CHECKING:
    from pathlib import Path

_PIXEL = 7


class TestVideoRecorder:
    """Eval-only RGB frames logged as files."""

    def test_writes_and_logs_frames(self, tmp_path: Path) -> None:
        """One frame produces a PNG and a manifest."""
        directory = tmp_path / "video"
        tracker = MemoryTracker()
        recorder = VideoRecorder(directory, tracker)
        recorder.add(np.zeros((2, 2, 3), dtype=np.uint8))
        recorder.finish()
        names = [name for name, _path in tracker.artifacts]
        check("expected", condition=(names == ["frame_00000.png", "manifest.json"]))

    def test_finish_without_frames_is_rejected(self, tmp_path: Path) -> None:
        """An empty recording is not an artifact."""
        recorder = VideoRecorder(tmp_path / "empty", MemoryTracker())
        with pytest.raises(ValueError, match="no frames"):
            recorder.finish()

    def test_sliced_frame_keeps_its_pixels(self, tmp_path: Path) -> None:
        """A non-contiguous render view is stored as the RGB PNG it shows."""
        wide = np.zeros((2, 4, 3), dtype=np.uint8)
        wide[0, 0, 0] = _PIXEL
        view = wide[:, ::2, :]
        check("expected", condition=(not view.flags.c_contiguous))
        directory = tmp_path / "video"
        VideoRecorder(directory, MemoryTracker()).add(view)
        saved = np.asarray(Image.open(directory / "frame_00000.png"))
        check("expected", condition=(int(saved[0, 0, 0]) == _PIXEL))
        check("expected", condition=(saved.shape == (2, 2, 3)))

    def test_bad_frame_is_rejected(self, tmp_path: Path) -> None:
        """A non-RGB array is not a frame."""
        recorder = VideoRecorder(tmp_path / "video", MemoryTracker())
        with pytest.raises(TypeError, match="uint8"):
            recorder.add(np.zeros((2, 2), dtype=np.uint8))
