# Copyright 2026 the Noita RL contributors.
"""Noita adapter. One environment owns one file channel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.environment.action import Action
from noita_rl.environment.command import Command
from noita_rl.environment.environment import Environment
from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.environment.file_channel import FileChannel
from noita_rl.environment.step_info import StepInfo

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    import numpy.typing as npt

    from noita_rl.environment.packet import Packet
    from noita_rl.settings import Settings

_RESTART = -2


class NoitaEnvironment(Environment):
    """Step a live game through FileChannel."""

    def __init__(self, settings: Settings, *, index: int = 0) -> None:
        """Open the channel directory for this env index."""
        super().__init__(settings, index=index)
        self.channel = FileChannel(settings.environment, index=index)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, object]]:
        """Send a restart and wait for the first observation."""
        _observation, _info = super().reset(seed=seed, options=options)
        command = Command(
            seq=0,
            move=0,
            vert=0,
            aim_bin=0,
            aim_r=0,
            fire=0,
            alt=0,
            wand=0,
            cmd=_RESTART,
            repeat=0,
        )
        self._packet = self.channel.exchange(command)
        self._return = 0.0
        self._length = 0
        return self.encoder.encode(self._packet).tensors(), self._publish(None)

    def step(
        self,
        action: Mapping[str, npt.NDArray[np.int64]],
    ) -> tuple[dict[str, npt.NDArray[np.generic]], float, bool, bool, dict[str, object]]:
        """Exchange one command. A bad echo or frame delta is a desync."""
        if self._fault:
            self._fault = False
            return self._desync()
        command = self.decoder.decode(Action.from_mapping(action), self._packet)
        try:
            packet = self.channel.exchange(command)
        except TimeoutError:
            return self._desync()
        if not _applied(packet, command):
            return self._desync()
        previous = self._packet
        self._packet = packet
        self._length += 1
        shaped = self.reward.compute(previous, packet)
        self._return += shaped
        done = packet.outcome != ""
        summary = None
        if done:
            summary = EpisodeSummary.from_packet(
                packet,
                episode_return=self._return,
                length=max(self._length, 1),
                desyncs=0,
            )
        terminated = packet.outcome in {"death", "clear"}
        truncated = packet.outcome in {"timeout", "desync"}
        encoded = self.encoder.encode(packet).tensors()
        return encoded, shaped, terminated, truncated, self._publish(summary)

    def _publish(self, summary: EpisodeSummary | None) -> dict[str, object]:
        info = StepInfo(
            mode=self._packet.mode,
            action_mask=self.decoder.mask(self._packet),
            privileged_state=self.encoder.privileged(self._packet),
            outcome=self._packet.outcome,
            episode=summary,
            frame=self._packet.frame,
            frame_delta=self._packet.frame_delta,
            scenario_name=self._scenario,
        )
        return info.mapping()


def _applied(packet: Packet, command: Command) -> bool:
    return (
        packet.frame_delta == command.repeat
        and packet.echo_move == command.move
        and packet.echo_vert == command.vert
        and packet.echo_aim == command.aim_bin
        and packet.echo_radius == command.aim_r
        and packet.echo_fire == command.fire
        and packet.echo_alt == command.alt
        and packet.echo_wand == command.wand
        and packet.echo_repeat == command.repeat
        and packet.echo_cmd == command.cmd
    )
