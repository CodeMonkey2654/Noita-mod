# Copyright 2026 the Noita RL contributors.
"""Atomic lockstep exchange on a local directory."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from noita_rl.environment.command import Command
from noita_rl.environment.file_channel import FileChannel, channel_root
from noita_rl.environment.packet import Packet
from noita_rl.settings import EnvironmentSettings, Settings

if TYPE_CHECKING:
    import pytest


def test_exchange_round_trip(tmp_path: Path) -> None:
    """A peer that replaces the observation file is read after os.replace."""
    settings = Settings(
        _env_file=None,
        environment=EnvironmentSettings(channel_dir=tmp_path, step_timeout_s=2.0, poll_s=0.001),
    )
    channel = FileChannel(settings.environment, index=0)

    def respond() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if channel.act_path.is_file():
                parts = [int(item) for item in channel.act_path.read_text(encoding="ascii").split()]
                blank = Packet.zeros(seq=parts[0])
                packet = Packet(
                    seq=parts[0],
                    frame_delta=parts[9],
                    echo_move=parts[1],
                    echo_vert=parts[2],
                    echo_aim=parts[3],
                    echo_radius=parts[4],
                    echo_fire=parts[5],
                    echo_alt=parts[6],
                    echo_wand=parts[7],
                    echo_cmd=parts[8],
                    echo_repeat=parts[9],
                    grid_fine=blank.grid_fine,
                    grid_macro=blank.grid_macro,
                    entities=blank.entities,
                    entity_type=blank.entity_type,
                    entity_mask=blank.entity_mask,
                    entity_grid_pos=blank.entity_grid_pos,
                    wand_stats=blank.wand_stats,
                    wand_spells=blank.wand_spells,
                    wand_spell_charges=blank.wand_spell_charges,
                    items=blank.items,
                    item_material=blank.item_material,
                    player=blank.player,
                    workshop_spells=blank.workshop_spells,
                    workshop_spell_ids=blank.workshop_spell_ids,
                    workshop_perks=blank.workshop_perks,
                    workshop_perk_ids=blank.workshop_perk_ids,
                    owned_perks=blank.owned_perks,
                    privileged_state=blank.privileged_state,
                )
                temporary = channel.obs_path.with_suffix(".bin.tmp")
                temporary.write_bytes(packet.encode())
                temporary.replace(channel.obs_path)
                return
            time.sleep(0.001)

    thread = threading.Thread(target=respond)
    thread.start()
    command = Command(
        seq=0,
        move=2,
        vert=0,
        aim_bin=0,
        aim_r=0,
        fire=0,
        alt=0,
        wand=0,
        cmd=-1,
        repeat=4,
    )
    packet = channel.exchange(command)
    thread.join()
    assert packet.seq == command.seq + 1
    assert packet.echo_move == command.move
    assert channel.act_path.read_text(encoding="ascii") == command.with_seq(packet.seq).line()


def test_action_line_is_lf_bytes_not_text_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows text mode would append CR, and the mod would ignore the action."""

    def refuse_text(*_args: object, **_kwargs: object) -> int:
        message = "text mode would append CR on Windows"
        raise AssertionError(message)

    monkeypatch.setattr(Path, "write_text", refuse_text)
    settings = Settings(
        _env_file=None,
        environment=EnvironmentSettings(channel_dir=tmp_path, step_timeout_s=2.0, poll_s=0.001),
    )
    channel = FileChannel(settings.environment, index=0)
    command = Command(
        seq=1,
        move=2,
        vert=0,
        aim_bin=0,
        aim_r=0,
        fire=0,
        alt=0,
        wand=0,
        cmd=-1,
        repeat=4,
    )
    channel._send(command)  # noqa: SLF001
    assert channel.act_path.read_bytes() == command.line().encode("ascii")


def test_reconnects_when_the_observation_is_already_past_zero(tmp_path: Path) -> None:
    """A live game at seq 413 must see the next command, not seq 1."""
    resumed = 413
    directory = tmp_path / "noita_rl_env_0"
    directory.mkdir()
    observation = directory / "noita_rl_obs.bin"
    observation.write_bytes(Packet.zeros(seq=resumed).encode())
    settings = Settings(
        _env_file=None,
        environment=EnvironmentSettings(channel_dir=tmp_path, step_timeout_s=2.0, poll_s=0.001),
    )
    channel = FileChannel(settings.environment, index=0)
    assert channel.seq == resumed

    def respond() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if channel.act_path.is_file():
                seq = int(channel.act_path.read_text(encoding="ascii").split()[0])
                temporary = channel.obs_path.with_suffix(".bin.tmp")
                temporary.write_bytes(Packet.zeros(seq=seq).encode())
                temporary.replace(channel.obs_path)
                return
            time.sleep(0.001)

    thread = threading.Thread(target=respond)
    thread.start()
    command = Command(
        seq=0,
        move=0,
        vert=0,
        aim_bin=0,
        aim_r=0,
        fire=0,
        alt=0,
        wand=0,
        cmd=-1,
        repeat=4,
    )
    packet = channel.exchange(command)
    thread.join()
    assert packet.seq == resumed + 1
    assert channel.act_path.read_text(encoding="ascii").split()[0] == str(resumed + 1)


def test_a_missing_or_invalid_observation_starts_at_zero(tmp_path: Path) -> None:
    """No frame, or bytes that are not NRCH, does not invent a sequence."""
    settings = Settings(
        _env_file=None,
        environment=EnvironmentSettings(channel_dir=tmp_path, step_timeout_s=2.0, poll_s=0.001),
    )
    fresh = FileChannel(settings.environment, index=0)
    assert fresh.seq == 0
    fresh.obs_path.write_bytes(b"not-a-frame")
    again = FileChannel(settings.environment, index=0)
    assert again.seq == 0


def test_channel_root_honors_an_explicit_directory(tmp_path: Path) -> None:
    """An explicit channel directory wins over the platform default."""
    assert channel_root(EnvironmentSettings(channel_dir=tmp_path)) == tmp_path
    assert channel_root(EnvironmentSettings()).is_dir()
