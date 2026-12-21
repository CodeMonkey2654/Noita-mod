"""Module helpers."""

# Copyright 2026 the Noita RL contributors.
from __future__ import annotations

import ctypes

import mss  # ty: ignore[import-not-found]
import numpy as np
import win32gui  # ty: ignore[import-not-found]
import win32ui  # ty: ignore[import-not-found]

from noita_rl.platform.base import FrameCapture, WindowInfo

PW_CLIENTONLY = 1
PW_RENDERFULLCONTENT = 2  # Windows 8.1+: also captures DirectX/OpenGL content


class MssFrameCapture(FrameCapture):
    """Copy the window's area of the screen. Only works while Noita is in front."""

    def capture(self, window: WindowInfo) -> np.ndarray:
        """Capture."""
        region = {
            "left": window.left,
            "top": window.top,
            "width": window.width,
            "height": window.height,
        }
        with mss.mss() as grabber:
            shot = grabber.grab(region)
            frame = np.asarray(shot)
            return frame[:, :, 2::-1].copy()  # BGRA -> RGB


class PrintWindowCapture(FrameCapture):
    """
    Ask Windows for the window's own contents, even when other windows cover it.

    A minimized window draws nothing, so Noita must stay open (it may be behind other
    windows). Returns RGB, H x W x 3, of the client area.
    """

    def capture(self, window: WindowInfo) -> np.ndarray:
        """Capture."""
        hwnd = window.hwnd
        _, _, width, height = win32gui.GetClientRect(hwnd)
        if width <= 0 or height <= 0:
            msg = "Noita's window is minimized: it must stay open (behind other windows is fine)"
            raise ValueError(msg)
        window_dc = win32gui.GetWindowDC(hwnd)
        source = win32ui.CreateDCFromHandle(window_dc)
        memory = source.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        try:
            bitmap.CreateCompatibleBitmap(source, width, height)
            memory.SelectObject(bitmap)
            ok = ctypes.windll.user32.PrintWindow(  # ty: ignore[missing-attribute]
                hwnd, memory.GetSafeHdc(), PW_CLIENTONLY | PW_RENDERFULLCONTENT
            )
            if not ok:
                msg = "PrintWindow failed for Noita's window"
                raise ValueError(msg)
            raw = np.frombuffer(bitmap.GetBitmapBits(True), dtype=np.uint8).reshape(  # noqa: FBT003
                height, width, 4
            )
            return raw[:, :, 2::-1].copy()  # BGRA -> RGB
        finally:
            win32gui.DeleteObject(bitmap.GetHandle())
            memory.DeleteDC()
            source.DeleteDC()
            win32gui.ReleaseDC(hwnd, window_dc)
