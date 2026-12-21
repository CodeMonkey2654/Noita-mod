# Copyright 2026 the Noita RL contributors.
"""
The lockstep file channel to a headless Noita (mod/files/agent/agent.lua, A.exchange).

Unlike the screen strip, the game waits here for Python at every decision frame, so a
policy update or a slow neighbour never makes the game run ahead of the agent:

    mod -> Python  noita_rl_obs.bin  b"NRCH", u32 seq (LE), then the telemetry packet
    Python -> mod  noita_rl_act.txt  "seq move vert aim_bin aim_r fire alt wand cmd repeat"

An observation is tagged with the seq of the last action the mod applied. send() writes
the next action; read(seq) waits for the observation that follows it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from noita_rl.telemetry.agent_packet import (
    AgentPacket,
    combat_action_neutral,
    parse_packet,
)

_N3 = 199
_N2 = 7
_N1 = 8

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

OBS_FILE, ACT_FILE = "noita_rl_obs.bin", "noita_rl_act.txt"
MAGIC = b"NRCH"
NO_COMMAND, RESTART = -1, 0


class FileChannel:
    """FileChannel."""

    def __init__(self, directory: Path, poll_s: float = 0.0005) -> None:
        """Init ."""
        self.directory = Path(directory)
        self.obs_path = self.directory / OBS_FILE
        self.act_path = self.directory / ACT_FILE
        self.poll_s = poll_s
        self.seq = 0  # last action seq sent (or seen, after sync)
        self._last_action = combat_action_neutral()

    def _try_read(self) -> tuple[int, AgentPacket] | None:
        """Try read."""
        try:
            data = self.obs_path.read_bytes()
        except OSError:
            return None
        if len(data) < _N1 or data[:4] != MAGIC:
            return None
        try:  # a half-written file fails the packet length or checksum: read again
            return int.from_bytes(data[4:8], "little"), parse_packet(data[8:])
        except ValueError:
            return None

    def read(
        self,
        seq: int | None = None,
        timeout_s: float = 30.0,
        alive: Callable[[], bool] | None = None,
    ) -> tuple[int, AgentPacket]:
        """
        Wait for an observation tagged `seq` (any observation if None).

        alive: optional callable; when it returns False (the game exited), give up at once
        instead of waiting out the timeout.
        """
        deadline = time.monotonic() + timeout_s
        next_check = time.monotonic() + 0.5
        while True:
            found = self._try_read()
            if found and (seq is None or found[0] == seq):
                return found
            if alive is not None and time.monotonic() > next_check:
                next_check = time.monotonic() + 0.5
                if not alive():
                    msg = "the game process exited"
                    raise TimeoutError(msg)
            if time.monotonic() > deadline:
                state = f"last seq {found[0]}" if found else "no valid observation"
                msg = f"Noita did not answer action {seq} within {timeout_s:.0f} s ({state})"
                raise TimeoutError(msg)
            time.sleep(self.poll_s)

    def sync(self, timeout_s: float = 30.0, alive: Callable[[], bool] | None = None) -> AgentPacket:
        """Attach to a waiting game: continue from the seq it last applied."""
        self.seq, packet = self.read(None, timeout_s, alive)
        return packet

    def send(
        self,
        action: Sequence[int] | np.ndarray,
        command: int = NO_COMMAND,
        repeat: int = 1,
    ) -> int:
        """Send."""
        heads = [int(v) for v in np.asarray(action, dtype=np.int64).reshape(-1)]
        if len(heads) != _N2:
            msg = f"combat action needs 7 heads, got {heads}"
            raise ValueError(msg)
        self._last_action = np.asarray(heads, dtype=np.int64)
        self.seq += 1
        move, vert, aim_bin, aim_r, fire, alt, wand = heads
        line = (
            f"{self.seq} {move} {vert} {aim_bin} {aim_r} {fire} {alt} {wand} "
            f"{int(command)} {max(1, int(repeat))}\n"
        )
        tmp = self.act_path.with_name(ACT_FILE + ".tmp")
        # Text mode would translate the trailing LF to CR LF on Windows. The mod
        # reads this file in binary and would then reject the line.
        tmp.write_bytes(line.encode("ascii"))
        for attempt in range(200):  # the mod never sees a half-written action
            try:
                tmp.replace(self.act_path)
                break
            except PermissionError:  # Windows: the reader has the file open right now
                if attempt == _N3:
                    raise
                time.sleep(0.001)
        return self.seq

    def act(
        self,
        action: Sequence[int] | np.ndarray,
        command: int = NO_COMMAND,
        repeat: int = 1,
        timeout_s: float = 30.0,
        alive: Callable[[], bool] | None = None,
    ) -> AgentPacket:
        """Send an action and return the observation at the next decision frame."""
        return self.read(self.send(action, command, repeat), timeout_s, alive)[1]
