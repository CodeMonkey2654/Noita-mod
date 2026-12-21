"""Module helpers."""

# Copyright 2026 the Noita RL contributors.
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(slots=True)
class WindowInfo:
    """Window bounds and title."""

    hwnd: int
    left: int
    top: int
    width: int
    height: int
    title: str


class ProcessController(ABC):
    """Start and stop a game process."""

    @abstractmethod
    def launch(self, executable: str, args: list[str] | None = None) -> None:
        """Start the process."""

    @abstractmethod
    def is_running(self) -> bool:
        """Return whether the process is alive."""

    @abstractmethod
    def terminate(self) -> None:
        """Stop the process."""

    @abstractmethod
    def find_window(self, title_substring: str) -> WindowInfo | None:
        """Return the matching window."""


class FrameCapture(ABC):
    """Read pixels from a window."""

    @abstractmethod
    def capture(self, window: WindowInfo) -> np.ndarray:
        """Return one RGB frame."""
