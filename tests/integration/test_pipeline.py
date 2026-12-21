# Copyright 2026 the Noita RL contributors.
"""The training pipeline, from a Lua frame through evaluation."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from noita_rl.agent.actor_critic import ActorCritic
from noita_rl.agent.ppo_agent import PPOAgent
from noita_rl.cli import main
from noita_rl.environment.action import NVEC, Action
from noita_rl.environment.action_decoder import ActionDecoder
from noita_rl.environment.environment import Environment
from noita_rl.environment.file_channel import FileChannel, channel_root
from noita_rl.environment.noita_environment import NoitaEnvironment
from noita_rl.environment.packet import Packet
from noita_rl.environment.vector_environment import VectorEnvironment
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.evaluator import Evaluator
from noita_rl.evaluation.gate import Gate
from noita_rl.evaluation.held_scenario import HeldScenario
from noita_rl.settings import (
    AgentSettings,
    EnvironmentSettings,
    EvaluationSettings,
    RunSettings,
    Settings,
    TrackerSettings,
)
from noita_rl.tracker import Tracker
from noita_rl.worker import Worker

if TYPE_CHECKING:
    import pytest

    from noita_rl.environment.command import Command

_FIXTURES = Path(__file__).resolve().parents[1] / "data" / "packet"
_PACKED = len(NVEC) + 1
_MOVE = 2
_REROLL = 4
_BUY = 5
_STAGES = (0, 1, 2, 3, 4)
_POLL = 0.001


def _settings(tmp_path: Path, *, kind: Literal["toy", "noita"] = "toy") -> Settings:
    return Settings(
        _env_file=None,
        run=RunSettings(total_steps=1, seed=0),
        environment=EnvironmentSettings(
            kind=kind,
            n_envs=1,
            max_steps=2,
            channel_dir=tmp_path,
            step_timeout_s=2.0,
            poll_s=_POLL,
        ),
        agent=AgentSettings(
            rollout_steps=1,
            sequence_length=1,
            ppo_epochs=1,
            device="cpu",
            auxiliary=False,
        ),
        evaluation=EvaluationSettings(suite="held_out", episodes=1, video=False, seed=0),
        tracker=TrackerSettings(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment="integration",
        ),
    )


def _frame(name: str) -> Packet:
    return Packet.decode((_FIXTURES / f"{name}.bin").read_bytes())


def _echo(template: Packet, line: str) -> Packet:
    parts = [int(item) for item in line.split()]
    return replace(
        template,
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
    )


def _serve(channel: FileChannel, template: Packet, stop: threading.Event) -> None:
    seen = -1
    while not stop.is_set():
        if not channel.act_path.is_file():
            time.sleep(_POLL)
            continue
        line = channel.act_path.read_text(encoding="ascii")
        parts = line.split()
        if not parts:
            time.sleep(_POLL)
            continue
        seq = int(parts[0])
        if seq == seen:
            time.sleep(_POLL)
            continue
        seen = seq
        packet = _echo(template, line)
        temporary = channel.obs_path.with_suffix(".bin.tmp")
        temporary.write_bytes(packet.encode())
        temporary.replace(channel.obs_path)


def test_golden_frames_drive_the_channel_and_the_shop(tmp_path: Path) -> None:
    """A Lua frame crosses the channel, and the shop mask reaches the act file."""
    settings = _settings(tmp_path, kind="noita")
    template = _frame("combat_basic")
    stop = threading.Event()
    env = NoitaEnvironment(settings, index=0)
    thread = threading.Thread(target=_serve, args=(env.channel, template, stop), daemon=True)
    thread.start()
    try:
        vector = VectorEnvironment([env])
        observation, infos = vector.reset(seed=1)
        assert "grid_fine" in observation
        assert "privileged_state" not in observation
        assert "action_mask" in infos[0]
        action = np.zeros((vector.n_envs, _PACKED), dtype=np.int64)
        action[0, 0] = _MOVE
        _observation, _reward, _terminated, _truncated, stepped = vector.step(action)
        assert stepped[0]["outcome"] != "desync"
        line = env.channel.act_path.read_text(encoding="ascii").split()
        assert line[1] == str(_MOVE)
        assert np.array_equal(observation["grid_fine"][0], template.grid_fine)
    finally:
        stop.set()
        thread.join(timeout=1)
        env.close()

    shop = _frame("workshop_hm")
    decoder = ActionDecoder(settings.environment)
    mask = decoder.mask(shop)
    assert mask.allows("workshop", _REROLL)
    assert mask.allows("workshop", _BUY)
    command = decoder.decode(
        Action(combat=np.zeros(len(NVEC), dtype=np.int64), workshop=_REROLL),
        shop,
    )
    _exchange(tmp_path, shop, command)


def test_train_save_load_evaluate_and_gates(tmp_path: Path) -> None:
    """Train, reload the checkpoint, evaluate, and score every stage gate."""
    settings = _settings(tmp_path)
    Worker(settings).run("train")
    envs = VectorEnvironment([Environment(settings)])
    with Tracker(settings) as tracker:
        model = ActorCritic(envs.observation_space, settings.agent)
        agent = PPOAgent(envs, model, tracker, settings.agent)
        agent.learn(settings.run.total_steps)
        checkpoint = tmp_path / "agent.pt"
        agent.save(checkpoint)
        agent.load(checkpoint)
        suite = EvalSuite("held_out", [(HeldScenario(name="mines", family="mines"), 0)])
        result = Evaluator(settings.evaluation, tracker).run(agent, envs.environments[0], suite)
    assert result.bal_min.interval.lower <= result.bal_min.mean
    assert result.bal_min.mean <= result.bal_min.interval.upper
    decisions = [Gate(stage).check(result) for stage in _STAGES]
    assert len(decisions) == len(_STAGES)
    assert all(decision.stage == stage for decision, stage in zip(decisions, _STAGES, strict=True))
    envs.close()


def test_cli_train_and_evaluate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command line trains and evaluates from environment variables."""
    monkeypatch.setenv("RUN__TOTAL_STEPS", "1")
    monkeypatch.setenv("ENVIRONMENT__KIND", "toy")
    monkeypatch.setenv("ENVIRONMENT__N_ENVS", "1")
    monkeypatch.setenv("ENVIRONMENT__MAX_STEPS", "2")
    monkeypatch.setenv("AGENT__ROLLOUT_STEPS", "1")
    monkeypatch.setenv("AGENT__SEQUENCE_LENGTH", "1")
    monkeypatch.setenv("AGENT__PPO_EPOCHS", "1")
    monkeypatch.setenv("AGENT__DEVICE", "cpu")
    monkeypatch.setenv("AGENT__AUXILIARY", "false")
    monkeypatch.setenv("EVALUATION__SUITE", "held_out")
    monkeypatch.setenv("EVALUATION__EPISODES", "1")
    monkeypatch.setenv("EVALUATION__VIDEO", "false")
    monkeypatch.setenv("TRACKER__TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("TRACKER__EXPERIMENT", "cli")
    main(["train"])
    main(["evaluate"])


def test_channel_root_follows_the_platform(tmp_path: Path) -> None:
    """An explicit directory wins, and the default is a real directory."""
    assert channel_root(EnvironmentSettings(channel_dir=tmp_path)) == tmp_path
    root = channel_root(EnvironmentSettings())
    assert root.is_dir()
    shared = Path("/dev") / "shm"
    if sys.platform == "linux" and shared.is_dir():
        assert root == shared
    else:
        assert root == Path(tempfile.gettempdir())


def _exchange(root: Path, template: Packet, command: Command) -> None:
    settings = EnvironmentSettings(
        channel_dir=root / "shop",
        step_timeout_s=2.0,
        poll_s=_POLL,
    )
    channel = FileChannel(settings, index=0)
    stop = threading.Event()
    thread = threading.Thread(target=_serve, args=(channel, template, stop), daemon=True)
    thread.start()
    try:
        packet = channel.exchange(command)
        assert packet.echo_cmd == command.cmd
        assert channel.act_path.read_text(encoding="ascii").split()[8] == str(command.cmd)
    finally:
        stop.set()
        thread.join(timeout=1)
