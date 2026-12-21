# Copyright 2026 the Noita RL contributors.
"""PPO learn, save, load, and predict."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlflow
import numpy as np
import pytest
import torch
from torch import Tensor

from noita_rl.agent.actor_critic import ActorCritic
from noita_rl.agent.ppo_agent import (
    PPOAgent,
    _approx_kl,
    _episode_flags,
    _Memory,
    _request,
    resolve_device,
)
from noita_rl.environment.action import NVEC
from noita_rl.environment.environment import Environment
from noita_rl.environment.vector_environment import VectorEnvironment
from noita_rl.settings import (
    AgentSettings,
    EnvironmentSettings,
    RunSettings,
    Settings,
    TrackerSettings,
)
from noita_rl.tracker import Tracker

from .support import check, same, tensor_equal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from noita_rl.agent.observation import Observation

_ENVS = 2
_STEPS = 4
_HIDDEN = 256


def _tensors(path: Path) -> dict[str, Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    check(isinstance(raw, dict), "checkpoint must be a mapping")
    blob = raw.get("model")
    check(isinstance(blob, dict), "model must be a mapping")
    tensors: dict[str, Tensor] = {}
    for key, value in blob.items():
        check(isinstance(key, str), "checkpoint key must be a string")
        check(isinstance(value, Tensor), "checkpoint value must be a tensor")
        tensors[key] = value
    return tensors


def _finite(path: Path) -> None:
    for tensor in _tensors(path).values():
        check(bool(torch.isfinite(tensor).all()), "checkpoint weight is not finite")


def _differ(left: Mapping[str, Tensor], right: Mapping[str, Tensor]) -> bool:
    return any(not torch.equal(left[key], right[key]) for key in left)


def _mask(info: Mapping[str, object]) -> dict[str, np.ndarray]:
    raw = info.get("action_mask")
    if not isinstance(raw, dict):
        message = "action mask missing"
        raise TypeError(message)
    parsed: dict[str, np.ndarray] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, np.ndarray):
            message = "action mask rows must be named arrays"
            raise TypeError(message)
        parsed[key] = np.asarray(value, dtype=np.bool_)
    return parsed


class _TimeoutProbe(PPOAgent):
    """Records the timeout bootstrap before the optimizer step."""

    def __init__(
        self,
        envs: VectorEnvironment,
        model: ActorCritic,
        tracker: Tracker,
        settings: AgentSettings,
    ) -> None:
        """Start from a normal agent and empty captures."""
        super().__init__(envs, model, tracker, settings)
        self.incoming_done = torch.zeros(1)
        self.pre = torch.zeros(1)
        self.post = torch.zeros(1)
        self.timeout_value = torch.zeros(1)
        self.advantage = torch.zeros(1)
        self.reward = torch.zeros(1)
        self.step_value = torch.zeros(1)
        self._saved_obs: Observation | None = None
        self._saved_infos: tuple[Mapping[str, object], ...] = ()
        self._saved_hidden = torch.zeros(1, 1)

    def _update(
        self,
        observation: Observation,
        infos: Sequence[Mapping[str, object]],
        hidden: Tensor,
        done: Tensor,
    ) -> None:
        """Capture the carried hidden, then run the real update."""
        self._saved_obs = observation
        self._saved_infos = tuple(infos)
        self._saved_hidden = hidden.detach().clone()
        self.incoming_done = done.detach().clone()
        real_finish = self._buffer.finish

        def finish(bootstrap: Tensor) -> None:
            real_finish(bootstrap)
            saved = self._saved_obs
            if saved is None:
                message = "timeout observation was not captured"
                raise RuntimeError(message)
            carried = _memory(self._saved_hidden, torch.zeros(1), self._settings)
            zeroed = _memory(self._saved_hidden, torch.ones(1), self._settings)
            self.pre = self._model.value(_request(saved, self._saved_infos, carried)).detach()
            self.post = self._model.value(_request(saved, self._saved_infos, zeroed)).detach()
            self.timeout_value = self._buffer.last_timeout_value.detach().clone()
            self.advantage = self._buffer.last_advantage.detach().clone()
            self.reward = self._buffer.last_reward.detach().clone()
            self.step_value = self._buffer.last_value.detach().clone()

        self._buffer.finish = finish
        super()._update(observation, infos, hidden, done)


def _memory(hidden: Tensor, done: Tensor, settings: AgentSettings) -> _Memory:
    return _Memory(
        hidden=hidden,
        done=done,
        deterministic=True,
        device=hidden.device,
        workshop_actions=settings.workshop_actions,
        privileged_dim=settings.privileged_dim,
    )


class TestPPOAgent:
    """The trainer runs against the concrete environment and tracker."""

    def test_episode_flags_bootstrap_truncation_only(self) -> None:
        """Truncation resets the GRU and keeps the GAE bootstrap."""
        valid = torch.tensor([True, True, False])
        reset, terminal, timeout = _episode_flags(
            np.array([True, False, False]),
            np.array([False, True, True]),
            valid,
        )
        tensor_equal(reset, torch.tensor([True, True, True]))
        tensor_equal(terminal, torch.tensor([True, False, True]))
        tensor_equal(timeout, torch.tensor([False, True, False]))

    def test_approx_kl_uses_the_ratio_form(self) -> None:
        """Approximate KL is ``(ratio - 1) - log_ratio``, not the raw log gap."""
        ratio = torch.tensor([1.5])
        log_ratio = ratio.log()
        kl = _approx_kl(ratio, log_ratio)
        tensor_equal(kl, (ratio - 1.0) - log_ratio)
        check(not torch.allclose(kl, -log_ratio), "kl collapsed to the naive log gap")

    def test_resolve_device_accepts_cpu(self) -> None:
        """The CPU name resolves, and an unknown name is rejected."""
        same(resolve_device("cpu"), torch.device("cpu"))
        with pytest.raises(ValueError, match="device must be"):
            resolve_device("tpu")

    def test_learn_save_load_predict_round_trip(self, tmp_path: Path) -> None:
        """Training writes a checkpoint that restores actions and memory."""
        uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
        settings = Settings(
            _env_file=None,
            run=RunSettings(name="agent-unit", total_steps=_STEPS, seed=0),
            environment=EnvironmentSettings(n_envs=_ENVS, max_steps=30),
            agent=AgentSettings(
                learning_rate=1e-3,
                rollout_steps=2,
                sequence_length=2,
                ppo_epochs=2,
                device="cpu",
            ),
            tracker=TrackerSettings(tracking_uri=uri, experiment="agent-unit"),
        )
        envs = VectorEnvironment(
            [Environment(settings, index=index) for index in range(_ENVS)],
        )
        model = ActorCritic(envs.observation_space, settings.agent)
        first = tmp_path / "first.pt"
        mutated = tmp_path / "mutated.pt"
        restored = tmp_path / "restored.pt"
        with Tracker(settings) as tracker:
            agent = PPOAgent(envs, model, tracker, settings.agent)
            with pytest.raises(ValueError, match="total_steps"):
                agent.learn(-1)
            agent.learn(_STEPS)
            agent.save(first)
            observation, info = envs.environments[0].reset(seed=0)
            mask = _mask(info)
            action, hidden = agent.predict(observation, deterministic=True, action_mask=mask)
            carried, carried_hidden = agent.predict(
                observation,
                deterministic=True,
                action_mask=mask,
            )
            same(tuple(action["combat"].shape), (len(NVEC),))
            same(tuple(action["workshop"].shape), ())
            same(tuple(carried["combat"].shape), (len(NVEC),))
            same(tuple(hidden.shape), (_HIDDEN,))
            check(not np.array_equal(hidden, carried_hidden), "hidden state did not advance")
            agent.learn(_STEPS * 2)
            agent.save(mutated)
            agent.load(first)
            agent.save(restored)
            again, again_hidden = agent.predict(observation, deterministic=True, action_mask=mask)
            check(np.array_equal(again["combat"], action["combat"]), "combat action changed")
            check(np.array_equal(again["workshop"], action["workshop"]), "workshop action changed")
            check(np.array_equal(again_hidden, hidden), "load did not reset memory")
            check(_differ(_tensors(first), _tensors(mutated)), "training did not change weights")
            check(not _differ(_tensors(first), _tensors(restored)), "load did not restore weights")
            _finite(first)
            _finite(mutated)
            _finite(restored)
            agent.learn(_STEPS * 3)
            continued = tmp_path / "continued.pt"
            agent.save(continued)
            _finite(continued)
            client = mlflow.MlflowClient(tracking_uri=uri)
            history = client.get_metric_history(tracker.run_id, "train/loss")
            check(len(history) >= 1, "loss was not logged")
            finite_loss = all(bool(torch.isfinite(torch.tensor(item.value))) for item in history)
            check(finite_loss, "loss is not finite")
            stored = client.list_artifacts(tracker.run_id, "checkpoints")
            names = [item.path for item in stored]
            check(any(path.endswith("first.pt") for path in names), "checkpoint was not stored")
        envs.close()

    def test_rollout_end_timeout_uses_the_pre_reset_hidden_state(self, tmp_path: Path) -> None:
        """A timeout on the last step bootstraps before the GRU is zeroed."""
        uri = f"sqlite:///{tmp_path / 'timeout.db'}"
        settings = Settings(
            _env_file=None,
            run=RunSettings(name="timeout-bootstrap", total_steps=1, seed=0),
            environment=EnvironmentSettings(n_envs=1, max_steps=1),
            agent=AgentSettings(
                learning_rate=1e-3,
                rollout_steps=1,
                sequence_length=1,
                ppo_epochs=1,
                gamma_combat=0.5,
                gamma_workshop=0.5,
                gae_lambda=1.0,
                device="cpu",
            ),
            tracker=TrackerSettings(tracking_uri=uri, experiment="timeout-bootstrap"),
        )
        envs = VectorEnvironment([Environment(settings)])
        model = ActorCritic(envs.observation_space, settings.agent)
        with Tracker(settings) as tracker:
            agent = _TimeoutProbe(envs, model, tracker, settings.agent)
            agent.learn(1)
        envs.close()
        check(float(agent.incoming_done.item()) > 0.0, "the timeout did not reset the next step")
        check(not torch.allclose(agent.pre, agent.post), "reset did not change the value")
        tensor_equal(agent.timeout_value, agent.pre)
        expected = agent.reward + 0.5 * agent.pre - agent.step_value
        tensor_equal(agent.advantage.view(-1), expected.view(-1))
        leaked = agent.reward + 0.5 * agent.post - agent.step_value
        check(
            not torch.allclose(agent.advantage.view(-1), leaked.view(-1)),
            "timeout used the reset hidden state",
        )
