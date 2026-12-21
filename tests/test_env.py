"""Module helpers."""

# Copyright 2026 the Noita RL contributors.
import ast
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from noita_rl.env import NoitaRLEnv
from noita_rl.settings import Settings
from noita_rl.telemetry.agent_packet import AgentPacket, Objective, Reason

_N7 = 3
_N6 = 2
_N5 = 2
_N4 = 2
_N3 = 7
_N2 = 3
_N1 = 2

IDLE = np.zeros(7, dtype=np.int64)
RIGHT = np.array([2, 0, 0, 0, 0, 0, 0], dtype=np.int64)
RIGHT_JUMP = np.array([2, 1, 0, 0, 0, 0, 0], dtype=np.int64)


def packet(**changes: object) -> AgentPacket:
    """Build one telemetry packet, overriding the named fields."""
    base = AgentPacket(
        frame=100,
        episode=1,
        cmd_seq=0,
        room_index=1,
        room_count=2,
        attempt=1,
        objective=Objective.REACH_GOAL,
        terminal=False,
        reason=Reason.NONE,
        steps=0,
        max_steps=600,
        reward=0,
        episode_return=0,
        x=16,
        y=120,
        vx=0,
        vy=0,
        hp=4,
        max_hp=4,
        gold=0,
        on_ground=True,
        has_goal=True,
        in_goal=False,
        overlay=False,
        buttons=frozenset(),
        aim_x=1,
        aim_y=0,
        mana=100,
        mana_max=100,
        goal_dx=200,
        goal_dy=0,
        goal_dist=200,
        enemies_alive=0,
        gold_left=0,
        rays=[160] * 16,
        liquid_rays=[160] * 16,
    )
    return replace(base, **changes)


class RecordingInput:
    """Records the keys the environment tries to send."""

    def __init__(self) -> None:
        """Start with no commands, holds, or releases."""
        self.commands: list[int] = []
        self.held: list[frozenset[str]] = []
        self.releases = 0

    def hold(self, buttons: set[str] | frozenset[str]) -> None:
        """Remember one hold."""
        self.held.append(frozenset(buttons))

    def release_all(self) -> None:
        """Remember one release."""
        self.releases += 1

    def send_agent_command(self, room: int) -> None:
        """Remember one room command."""
        self.commands.append(room)


@pytest.fixture
def controls() -> RecordingInput:
    """Input recorder shared with the environment fixture."""
    return RecordingInput()


@pytest.fixture
def env(controls: RecordingInput) -> Iterator[NoitaRLEnv]:
    """Env."""
    instance = NoitaRLEnv(settings=Settings(step_timeout_s=0.05, frame_wait_s=0.001))
    instance.bind_input(controls)
    instance.assume_connected()
    yield instance
    instance.close()


def feed(env: NoitaRLEnv, *packets: AgentPacket) -> None:
    """Queue telemetry packets for the next reads."""
    env.queue_observations(packets)


def start(env: NoitaRLEnv) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Start."""
    feed(env, packet(), packet(frame=105, episode=2, cmd_seq=1, episode_return=-0.005))
    return env.reset()


def test_reset_waits_for_command_ack_and_requested_room(
    env: NoitaRLEnv, controls: RecordingInput
) -> None:
    """Test reset waits for command ack and requested room."""
    feed(
        env,
        packet(cmd_seq=255),
        packet(frame=101, episode=2, cmd_seq=255, room_index=2),  # automatic advance
        packet(frame=102, episode=3, cmd_seq=0),  # wrong room
        packet(frame=103, episode=3, cmd_seq=0, room_index=2),
    )
    obs, info = env.reset(seed=42, options={"room": 2})
    assert controls.commands == [2]
    assert env.observation_space.contains(obs)
    assert obs["player"].dtype == np.float32
    assert info["room"] == _N1
    assert info["episode_id"] == _N2


def test_step_counts_game_frames_and_all_rewards_between_captures(
    env: NoitaRLEnv, controls: RecordingInput
) -> None:
    """Test step counts game frames and all rewards between captures."""
    start(env)
    feed(
        env,
        packet(frame=105, episode=2, cmd_seq=1),  # stale screenshot
        packet(frame=107, episode=2, cmd_seq=1),  # too early
        packet(frame=112, episode=2, cmd_seq=1, reward=-0.001, episode_return=-0.012),
    )
    obs, reward, terminated, truncated, info = env.step(RIGHT_JUMP)
    assert reward == pytest.approx(-0.007)
    assert info["elapsed_frames"] == _N3
    assert env.observation_space.contains(obs)
    assert not terminated
    assert not truncated
    assert frozenset({"right", "jump", "up", "aim_right"}) in controls.held
    assert controls.releases > 0


@pytest.mark.parametrize("reason", [Reason.SUCCESS, Reason.DIED, Reason.LEFT_ROOM, Reason.TIMEOUT])
def test_terminal_is_returned_early_and_only_once(env: NoitaRLEnv, reason: Reason) -> None:
    """Test terminal is returned early and only once."""
    start(env)
    feed(
        env,
        packet(frame=106, episode=2, cmd_seq=1, terminal=True, reason=reason, episode_return=10),
    )
    _, reward, terminated, truncated, info = env.step(IDLE)
    assert reward == pytest.approx(10.005)
    assert truncated == (reason == Reason.TIMEOUT)
    assert terminated == (reason != Reason.TIMEOUT)
    assert info["is_success"] == (reason == Reason.SUCCESS)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(IDLE)


def test_missed_terminal_never_returns_cross_episode_reward(
    env: NoitaRLEnv, controls: RecordingInput
) -> None:
    """Test missed terminal never returns cross episode reward."""
    start(env)
    feed(env, packet(frame=150, episode=3, cmd_seq=1, episode_return=99))
    with pytest.raises(RuntimeError, match="changed episodes"):
        env.step(RIGHT)
    assert controls.releases > 0
    with pytest.raises(gym.error.ResetNeeded):
        env.step(RIGHT)


def test_capture_timeout_releases_keys_and_requires_reset(
    env: NoitaRLEnv, controls: RecordingInput
) -> None:
    """Test capture timeout releases keys and requires reset."""
    start(env)
    env.queue_observations([ValueError("bad checksum")] * 100)
    with pytest.raises(TimeoutError):
        env.step(RIGHT)
    assert controls.releases > 0
    with pytest.raises(gym.error.ResetNeeded):
        env.step(RIGHT)


def test_reset_rejects_missing_room_before_sending_command(
    env: NoitaRLEnv, controls: RecordingInput
) -> None:
    """Test reset rejects missing room before sending command."""
    feed(env, packet())
    with pytest.raises(ValueError, match="Course has 2 rooms"):
        env.reset(options={"room": 3})
    assert controls.commands == []


def test_default_reset_returns_to_training_room(env: NoitaRLEnv, controls: RecordingInput) -> None:
    """Test default reset returns to training room."""
    start(env)
    feed(
        env,
        packet(frame=200, episode=3, cmd_seq=1, room_index=2),
        packet(frame=205, episode=4, cmd_seq=2),
    )
    _, info = env.reset()
    assert info["room"] == 1
    assert controls.commands[-1] == 1


def reset_to_target(
    env: NoitaRLEnv, *, game_room: int | None = None
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Simulate a reset after the game may already have auto-advanced."""
    previous = env.last_packet
    before = replace(
        previous,
        frame=previous.frame + 40,
        episode=previous.episode + 1,
        room_index=game_room or previous.room_index,
        terminal=False,
        reason=Reason.NONE,
    )
    ack = replace(
        before,
        frame=before.frame + 5,
        episode=before.episode + 1,
        cmd_seq=(before.cmd_seq + 1) % 256,
        room_index=env.room,
        episode_return=0,
    )
    feed(env, before, ack)
    return env.reset()


def finish_attempt(env: NoitaRLEnv, reason: Reason) -> dict[str, object]:
    """Finish attempt."""
    previous = env.last_packet
    feed(env, replace(previous, frame=previous.frame + 1, terminal=True, reason=reason))
    return env.step(IDLE)[-1]


def test_three_room_course_advances_retries_and_loops(env: NoitaRLEnv) -> None:
    """Test three room course advances retries and loops."""
    feed(env, packet(room_count=3), packet(frame=105, episode=2, cmd_seq=1, room_count=3))
    env.reset()
    info = finish_attempt(env, Reason.SUCCESS)
    assert info["room"] == 1
    assert not info["course_complete"]
    _, info = reset_to_target(env, game_room=2)
    assert info["room"] == _N4  # auto-advance must not skip room 2

    # PPO's reset after its update retries room 2, even if Noita advanced meanwhile.
    _, info = reset_to_target(env, game_room=3)
    assert info["room"] == _N5
    for reason in (Reason.DIED, Reason.TIMEOUT, Reason.LEFT_ROOM):
        finish_attempt(env, reason)
        _, info = reset_to_target(env)
        assert info["room"] == _N6
        assert info["completed_courses"] == 0

    finish_attempt(env, Reason.SUCCESS)
    _, info = reset_to_target(env)
    assert info["room"] == _N7
    info = finish_attempt(env, Reason.SUCCESS)
    assert info["course_complete"]
    assert info["completed_courses"] == 1
    _, info = reset_to_target(env, game_room=1)
    assert info["room"] == 1
    assert info["completed_courses"] == 1
    assert not info["course_complete"]
    reset_to_target(env)
    assert env.completed_courses == 1  # reset cannot count the same completion twice


def test_one_room_course_repeats(env: NoitaRLEnv) -> None:
    """Test one room course repeats."""
    feed(env, packet(room_count=1), packet(frame=105, episode=2, cmd_seq=1, room_count=1))
    env.reset()
    for completed in (1, 2):
        info = finish_attempt(env, Reason.SUCCESS)
        assert info["course_complete"]
        assert info["completed_courses"] == completed
        _, info = reset_to_target(env)
        assert info["room"] == 1


def test_posix_runners_are_not_imported_at_module_scope() -> None:
    """Importing the env must not load fcntl. Windows does not have that module."""
    source = Path(__file__).resolve().parents[1] / "src" / "noita_rl" / "env.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("noita_rl.platform.linux")
            assert not module.startswith("noita_rl.platform.darwin")
            assert module != "fcntl"
        elif isinstance(node, ast.Import):
            imported = {alias.name for alias in node.names}
            assert "fcntl" not in imported
    launcher = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_make_instance"
    )
    imported_inside = [
        node.module
        for node in ast.walk(launcher)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    ]
    assert "noita_rl.platform.linux.instance" in imported_inside
    assert "noita_rl.platform.darwin.instance" in imported_inside


def test_env_imports_when_fcntl_and_posix_runners_are_missing() -> None:
    """The Windows import failure is fcntl inside the Linux runner."""
    script = """
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        blocked = {
            "fcntl",
            "noita_rl.platform.linux",
            "noita_rl.platform.linux.instance",
            "noita_rl.platform.darwin",
            "noita_rl.platform.darwin.instance",
        }
        if fullname in blocked:
            message = "No module named " + fullname
            raise ModuleNotFoundError(message)
        return None

sys.meta_path.insert(0, Block())
import noita_rl.env
from noita_rl.env import HeadlessNoitaEnv, NoitaRLEnv
print(NoitaRLEnv.__name__)
print(HeadlessNoitaEnv.__name__)
"""
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    detail = completed.stderr or completed.stdout
    assert completed.returncode == 0, detail
    assert "NoitaRLEnv" in completed.stdout
    assert "HeadlessNoitaEnv" in completed.stdout


def test_step_requires_reset_and_valid_action(env: NoitaRLEnv, controls: RecordingInput) -> None:
    """Test step requires reset and valid action."""
    with pytest.raises(gym.error.ResetNeeded):
        env.step(IDLE)
    start(env)
    with pytest.raises(ValueError, match="outside"):
        env.step(np.array([0, 0, 0, 0, 2, 0, 0], dtype=np.int64))
    assert controls.held == []
