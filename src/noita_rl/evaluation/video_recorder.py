# Copyright 2026 the Noita RL contributors.
"""Eval-only RGB frames written as PNG files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PIL import Image

if TYPE_CHECKING:
    from noita_rl.tracker import Tracker

_RANK = 3
_CHANNELS = 3
_ARTIFACT = "eval/video"


class VideoRecorder:
    """Write ``env.render()`` frames and log them through the tracker."""

    def __init__(self, directory: Path, tracker: Tracker) -> None:
        """Create an empty frame directory."""
        self.directory = Path(directory)
        self.tracker = tracker
        self._count = 0
        self._shape: tuple[int, int] | None = None
        self._closed = False
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            message = "video directory must be empty"
            raise ValueError(message)

    def add(self, frame: npt.NDArray[np.uint8]) -> None:
        """Validate one RGB frame and write it."""
        if self._closed:
            message = "video recorder is already closed"
            raise RuntimeError(message)
        if frame.dtype != np.uint8 or frame.ndim != _RANK or frame.shape[2] != _CHANNELS:
            message = "frame must be a uint8 HxWx3 array"
            raise TypeError(message)
        height = int(frame.shape[0])
        width = int(frame.shape[1])
        if height < 1 or width < 1:
            message = "frame must be non-empty"
            raise ValueError(message)
        shape = (height, width)
        if self._shape is None:
            self._shape = shape
        elif shape != self._shape:
            message = "frame shape changed during the recording"
            raise ValueError(message)
        path = self.directory / f"frame_{self._count:05d}.png"
        # A sliced render buffer is not C-contiguous. Pillow would reject it or scramble it.
        stored = np.ascontiguousarray(frame)
        Image.fromarray(stored, mode="RGB").save(path, format="PNG")
        self._count += 1

    def finish(self) -> Path:
        """Write the manifest and log every file. Returns the directory."""
        if self._closed:
            message = "video recorder is already closed"
            raise RuntimeError(message)
        if self._count < 1 or self._shape is None:
            message = "video recorder has no frames"
            raise ValueError(message)
        self._closed = True
        height, width = self._shape
        manifest = self.directory / "manifest.json"
        payload = {"frames": self._count, "height": height, "width": width}
        manifest.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        for path in sorted(self.directory.iterdir()):
            if path.is_file():
                self.tracker.log_artifact(path, _ARTIFACT)
        return self.directory
