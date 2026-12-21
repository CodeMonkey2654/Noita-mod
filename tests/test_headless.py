# Copyright 2026 the Noita RL contributors.
"""HeadlessNoitaEnv against a fake game that speaks the mod's file-channel protocol."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from lupa.lua51 import LuaRuntime  # ty: ignore[import-not-found]

from noita_rl.channel import ACT_FILE, MAGIC, OBS_FILE, FileChannel
from noita_rl.env import HeadlessNoitaEnv
from noita_rl.telemetry.agent_packet import observation_space
from test_agent import AGENT, BIT

_N7 = 104
_N6 = 100
_N5 = 2
_N4 = 2
_N3 = 24
_N2 = 2
_N1 = 2

GOAL_X = 216
RIGHT = np.array([2, 0, 0, 0, 0, 0, 0], dtype=np.int64)


class FakeGame(threading.Thread):
    """Moves 2 px per frame while "right" is held; reaching GOAL_X ends the episode."""

    def __init__(self, directory: Path, rooms: int = 2) -> None:
        """Init ."""
        super().__init__(daemon=True)
        self.dir, self.rooms = directory, rooms
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.lua.execute(BIT)
        self.lua.execute(AGENT.read_text())
        self.frame, self.episode, self.cmd_seq, self.room, self.x = 100, 1, 0, 1, 28.0
        self.ret, self.terminal, self.seq = 0.0, False, 0
        self.echo = [0, 0, 0, 0, 0, 0, 0]
        self.frozen = threading.Event()  # set: stop answering (a crashed game)
        self.stop = threading.Event()
        self.start()

    def write(self) -> None:
        """Write."""
        echo = "{" + ",".join(str(int(v)) for v in self.echo) + "}"
        dist = abs(GOAL_X - self.x)
        self.lua.execute(f"""
            s = {{frame = {self.frame}, episode = {self.episode}, cmd_seq = {self.cmd_seq},
                room_index = {self.room}, room_count = {self.rooms}, attempt = 1, objective = 1,
                terminal = {"true" if self.terminal else "false"},
                reason = {1 if self.terminal else 0},
                steps = 0, max_steps = 1800, reward = 0, episode_return = {self.ret},
                x = {self.x}, y = 140, vx = 0, vy = 0, hp = 4, max_hp = 4, gold = 0,
                on_ground = true, has_goal = true, in_goal = {"true" if self.terminal else "false"},
                overlay = false, buttons = {2 if self.echo[0] == _N1 else 0}, aim_x = 1, aim_y = 0,
                mana = 0, mana_max = 1, goal_dx = {GOAL_X - self.x}, goal_dy = 0,
                goal_dist = {dist},
                frame_delta = 4, echo = {echo}}}
            s.grid = {{}}; for i = 1, 1024 do s.grid[i] = 0 end
            s.rays_q = {{}}; for i = 1, 32 do s.rays_q[i] = 255 end
            s.entity_slots = {{}}
            s.player_q = NoitaAgent.build_player_q(s, 1800, 1)
            s.loadout_q = {{}}
        """)
        data = bytes(self.lua.globals().NoitaAgent.pack(self.lua.eval("s")).values())
        (self.dir / OBS_FILE).write_bytes(MAGIC + self.seq.to_bytes(4, "little") + data)

    def run(self) -> None:
        """Run."""
        self.write()
        while not self.stop.is_set():
            try:
                parts = list(map(int, (self.dir / ACT_FILE).read_text().split()))
                seq, move, vert, aim_bin, aim_r, fire, alt, wand, command, repeat = parts
            except (OSError, ValueError):
                time.sleep(0.001)
                continue
            if seq <= self.seq or self.frozen.is_set():
                time.sleep(0.001)
                continue
            self.seq = seq
            self.echo = [move, vert, aim_bin, aim_r, fire, alt, wand]
            if command >= 0:  # takes effect next frame, as in the mod
                self.frame += 1
                self.episode, self.cmd_seq, self.x, self.ret, self.terminal = (
                    self.episode + 1,
                    self.cmd_seq + 1,
                    28.0,
                    0.0,
                    False,
                )
                self.room = command or self.room
                self.write()
                continue
            for _ in range(repeat):
                self.frame += 1
                if move == _N2:
                    self.x += 2
                    self.ret += 0.02
                if self.x >= GOAL_X:
                    self.terminal, self.ret = True, self.ret + 5
                    break
            self.write()


class FakeInstance:
    """FakeInstance."""

    def __init__(self, directory: Path) -> None:
        """Init ."""
        self.channel_dir = self.workdir = directory
        self.game, self.starts = None, 0

    def start(self) -> None:
        """Start."""
        self.close()
        for name in (OBS_FILE, ACT_FILE):
            (self.channel_dir / name).unlink(missing_ok=True)
        self.game = FakeGame(self.channel_dir)
        self.starts += 1

    restart = start

    def running(self) -> bool:
        """Report whether the fake game thread is still alive."""
        return self.game is not None and self.game.is_alive()

    def close(self) -> None:
        """Close."""
        if self.game:
            self.game.stop.set()
            self.game.join()
            self.game = None


@pytest.fixture
def env(tmp_path: Path) -> Iterator[HeadlessNoitaEnv]:
    """Env."""
    env = HeadlessNoitaEnv(
        game_dir=tmp_path,
        workdir=tmp_path,
        instance=FakeInstance(tmp_path),
        step_timeout_s=0.5,
        launch_timeout_s=5,
    )
    yield env
    env.close()


def test_lockstep_episode_reaches_goal_and_advances_rooms(env: HeadlessNoitaEnv) -> None:
    """Test lockstep episode reaches goal and advances rooms."""
    obs, info = env.reset()
    assert observation_space().contains(obs)
    assert info["room"] == 1
    assert env.realtime is False
    total, steps = 0.0, 0
    while True:
        obs, reward, terminated, truncated, info = env.step(RIGHT)
        total += reward
        steps += 1
        assert info["elapsed_frames"] in (1, 2, 3, 4)
        if terminated or truncated:
            break
    assert terminated
    assert info["is_success"]
    assert steps == _N3
    assert total == pytest.approx(188 * 0.01 + 5)
    _, info = env.reset()
    assert info["room"] == _N4  # success advances the course


def test_a_crashed_game_is_restarted_and_the_episode_truncated(env: HeadlessNoitaEnv) -> None:
    """Test a crashed game is restarted and the episode truncated."""
    env.reset()
    env.step(RIGHT)
    assert isinstance(env.instance, FakeInstance)
    game = env.instance.game
    assert game is not None
    game.frozen.set()
    _, reward, terminated, truncated, info = env.step(RIGHT)
    assert (reward, terminated, truncated, info["reason"]) == (0.0, False, True, "crash")
    assert env.instance.starts == _N5
    assert env.restarts == 1
    env.reset()
    assert not env.step(RIGHT)[3]


def test_channel_waits_for_its_own_observation(tmp_path: Path) -> None:
    """Test channel waits for its own observation."""
    game = FakeGame(tmp_path)
    try:
        channel = FileChannel(tmp_path)
        assert channel.sync().frame == _N6
        assert channel.seq == 0
        packet = channel.act(RIGHT, repeat=4)
        assert packet.frame == _N7
        assert packet.x == pytest.approx(36)
        game.frozen.set()
        with pytest.raises(TimeoutError):
            channel.act(np.zeros(7, dtype=np.int64), timeout_s=0.2)
    finally:
        game.stop.set()
