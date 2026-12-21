"""Module helpers."""

# Copyright 2026 the Noita RL contributors.
from __future__ import annotations

import contextlib
import ctypes
import subprocess
import time
from dataclasses import dataclass
from pathlib import PureWindowsPath

import win32api  # ty: ignore[import-not-found]
import win32con  # ty: ignore[import-not-found]
import win32gui  # ty: ignore[import-not-found]
import win32process  # ty: ignore[import-not-found]

from noita_rl.platform.base import ProcessController, WindowInfo

NOITA_EXE = "noita.exe"


def make_dpi_aware() -> None:
    """
    Use physical pixels for window rectangles, matching what screen capture sees.

    Without this, display scaling (e.g. 125%) makes window coordinates and screenshots
    disagree, so the capture lands in the wrong place.
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # ty: ignore[missing-attribute]
    except (AttributeError, OSError):
        with contextlib.suppress(AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()  # ty: ignore[missing-attribute]


def window_exe(hwnd: int) -> str:
    """Return the lower-case executable name of the process that owns a window."""
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        handle = win32api.OpenProcess(
            win32con.PROCESS_QUERY_LIMITED_INFORMATION,
            False,  # noqa: FBT003
            pid,
        )
        try:
            return PureWindowsPath(win32process.GetModuleFileNameEx(handle, 0)).name.lower()
        finally:
            win32api.CloseHandle(handle)
    except Exception:  # noqa: BLE001 - access denied, process gone, ...
        return ""


def client_area(hwnd: int, title: str = "") -> WindowInfo:
    """Return the window's drawable area in screen pixels."""
    _, _, width, height = win32gui.GetClientRect(hwnd)
    left, top = win32gui.ClientToScreen(hwnd, (0, 0))
    return WindowInfo(hwnd=hwnd, left=left, top=top, width=width, height=height, title=title)


def focus_window(hwnd: int, settle_s: float = 0.4) -> None:
    """Restore the window if minimized and bring it to the front (it then gets key presses)."""
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except win32gui.error:
        # Windows only lets the foreground process hand over focus; a tap of Alt
        # counts as user input and lifts that restriction.
        win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
        win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        win32gui.SetForegroundWindow(hwnd)
    time.sleep(settle_s)


@dataclass(slots=True)
class WindowsProcessController(ProcessController):
    """WindowsProcessController."""

    executable: str
    args: list[str]
    _process: subprocess.Popen | None = None

    def launch(self, executable: str | None = None, args: list[str] | None = None) -> None:
        """Launch."""
        if self._process and self.is_running():
            return
        cmd = [executable or self.executable, *(args or self.args)]
        self._process = subprocess.Popen(cmd)  # noqa: S603

    def is_running(self) -> bool:
        """Is running."""
        return self._process is not None and self._process.poll() is None

    def terminate(self) -> None:
        """Terminate."""
        if self._process and self.is_running():
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def find_window(self, title_substring: str) -> WindowInfo | None:
        """
        Find the Noita game window owned by noita.exe.

        A terminal or editor whose title merely mentions Noita does not match.
        """
        matches: list[tuple[int, str]] = []

        def callback(hwnd: int, _: int) -> None:
            """Visit one top-level window."""
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd)
            if title_substring.lower() in title.lower() and window_exe(hwnd) == NOITA_EXE:
                matches.append((hwnd, title))

        win32gui.EnumWindows(callback, 0)
        if not matches:
            return None
        hwnd, title = matches[0]
        return client_area(hwnd, title)

    def wait_for_window(self, title_substring: str, timeout_s: float = 60.0) -> WindowInfo:
        """Wait for window."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            window = self.find_window(title_substring)
            if window is not None:
                return window
            time.sleep(0.25)
        msg = f"Timed out waiting for window containing '{title_substring}'"
        raise TimeoutError(msg)
