# Copyright 2026 the Noita RL contributors.
"""Lockstep files. Linux prefers /dev/shm; macOS uses a temp directory."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

from noita_rl.environment.packet import MAGIC, Packet

if TYPE_CHECKING:
    from noita_rl.environment.command import Command
    from noita_rl.settings import EnvironmentSettings

OBS_NAME = "noita_rl_obs.bin"
ACT_NAME = "noita_rl_act.txt"
_ATTEMPTS = 200
_PREFIX = 8
_SEQ_END = 12


def channel_root(settings: EnvironmentSettings) -> Path:
    """Return the directory that holds per-env channel folders."""
    if settings.channel_dir is not None:
        return settings.channel_dir
    shared = Path("/dev") / "shm"
    if sys.platform == "linux" and shared.is_dir():
        return shared
    return Path(tempfile.gettempdir())


class FileChannel:
    """Exchange one command for the observation with the same sequence."""

    def __init__(self, settings: EnvironmentSettings, *, index: int = 0) -> None:
        """Create the channel directory for this environment index."""
        self.settings = settings
        self.directory = channel_root(settings) / f"noita_rl_env_{index}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.obs_path = self.directory / OBS_NAME
        self.act_path = self.directory / ACT_NAME
        self.seq = _resume_seq(self.obs_path)

    def exchange(self, command: Command) -> Packet:
        """Write the next sequence and wait for a CRC-valid observation."""
        self.seq += 1
        self._send(command.with_seq(self.seq))
        return self._wait(self.seq)

    def _send(self, command: Command) -> None:
        temporary = self.act_path.with_name(ACT_NAME + ".tmp")
        _write_lf(temporary, command.line())
        _replace(temporary, self.act_path)

    def _wait(self, seq: int) -> Packet:
        deadline = time.monotonic() + self.settings.step_timeout_s
        while time.monotonic() < deadline:
            found = self._try(seq)
            if found is not None:
                return found
            time.sleep(self.settings.poll_s)
        message = f"no observation arrived for sequence {seq}"
        raise TimeoutError(message)

    def _try(self, seq: int) -> Packet | None:
        try:
            data = self.obs_path.read_bytes()
        except OSError:
            return None
        if len(data) < _PREFIX or data[:4] != MAGIC or _seq_of(data) != seq:
            return None
        try:
            packet = Packet.decode(data)
        except ValueError:
            return None
        if packet.seq != seq:
            return None
        return packet


def _seq_of(data: bytes) -> int:
    if len(data) < _PREFIX:
        return -1
    return int.from_bytes(data[8:12], "little")


def _resume_seq(path: Path) -> int:
    """Continue after the sequence a running game has already published."""
    try:
        raw = path.read_bytes()
    except OSError:
        return 0
    if len(raw) < _SEQ_END or raw[:4] != MAGIC:
        return 0
    seq = _seq_of(raw)
    if seq < 0:
        return 0
    return seq


def _write_lf(path: Path, text: str) -> None:
    """Write one ASCII action line that ends in LF, never CR LF."""
    payload = text.encode("ascii")
    if b"\r" in payload or not payload.endswith(b"\n"):
        message = "action line must be LF-terminated ASCII without CR"
        raise ValueError(message)
    path.write_bytes(payload)


def _replace(source: Path, dest: Path) -> None:
    for attempt in range(_ATTEMPTS):
        try:
            source.replace(dest)
        except PermissionError:
            if attempt == _ATTEMPTS - 1:
                raise
            time.sleep(0.001)
        else:
            return
