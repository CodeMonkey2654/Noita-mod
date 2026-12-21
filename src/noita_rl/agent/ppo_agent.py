# Copyright 2026 the Noita RL contributors.
"""PPO with a recurrent actor-critic and two discount rates."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from noita_rl.agent.act_request import ActRequest
from noita_rl.agent.agent import Agent
from noita_rl.agent.auxiliary_readout import auxiliary_target
from noita_rl.agent.observation import Observation
from noita_rl.agent.rollout_buffer import RolloutBuffer, _normalize_advantage
from noita_rl.agent.step_info import StepInfo, read_step_info
from noita_rl.agent.transition import Transition

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from gymnasium import spaces

    from noita_rl.agent.action_mask import ActionMask
    from noita_rl.agent.actor_critic import ActorCritic
    from noita_rl.agent.eval_output import EvalOutput
    from noita_rl.agent.sequence_batch import SequenceBatch
    from noita_rl.agent.step_output import StepOutput
    from noita_rl.settings import AgentSettings

_MIN_STEPS = 0
_WORKSHOP = 1
_LOG_CLIP = 20.0
_FLAT_VARIANCE = 1.0e-8
_DESYNC = "desync"
_COMBAT = "combat"
_SINGLE = 1
_DEVICES = frozenset({"auto", "cpu", "mps", "cuda"})


class _Vector(Protocol):
    """The batch the trainer steps. A vector of concrete environments satisfies it."""

    n_envs: int
    observation_space: spaces.Dict

    def reset(
        self,
        *,
        seed: int | None = None,
    ) -> tuple[Mapping[str, np.ndarray], Sequence[Mapping[str, object]]]:
        """Restart every room."""
        ...

    def step(
        self,
        action: npt.NDArray[np.int64],
    ) -> tuple[
        Mapping[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Sequence[Mapping[str, object]],
    ]:
        """Advance every room by one decision."""
        ...


class _Tracker(Protocol):
    """Metrics and checkpoint calls implemented by ``Tracker``."""

    def on_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log numeric metrics at one step."""

    def on_checkpoint(self, path: Path, step: int) -> None:
        """Record one checkpoint file."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Memory:
    """Carried state for one vector step."""

    hidden: Tensor
    done: Tensor
    deterministic: bool
    device: torch.device
    workshop_actions: int
    privileged_dim: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Record:
    """Pieces of one stored vector step."""

    observation: Observation
    following: Observation
    request: ActRequest
    output: StepOutput
    memory: _Memory
    reward: np.ndarray
    valid: Tensor
    terminal: Tensor
    timeout: Tensor
    timeout_value: Tensor


class PPOAgent(Agent):
    """
    Collect masked recurrent rollouts and apply clipped PPO.

    The agent owns the rollout buffer and the Adam optimizer.
    ``predict`` carries the GRU state across calls.
    shortcut: predict() carries hidden state, reset by load(), upgrade when evaluation threads done.
    """

    def __init__(
        self,
        envs: _Vector,
        model: ActorCritic,
        tracker: _Tracker,
        settings: AgentSettings,
    ) -> None:
        """
        Move the model, build Adam, and allocate the buffer.

        Args:
            envs: Vector of environments.
            model: Actor-critic built for ``envs.observation_space``.
            tracker: Receives metrics and checkpoint notices.
            settings: PPO hyperparameters and the device name.

        """
        self._envs = envs
        self._model = model
        self._tracker = tracker
        self._settings = settings
        self._device = resolve_device(settings.device)
        self._model.to(self._device)
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=settings.learning_rate)
        self._buffer = RolloutBuffer(settings, envs.n_envs)
        self._collected = 0
        self._predict_hidden: Tensor | None = None
        self._returns: list[float] = []
        self._desyncs = 0

    def learn(self, total_steps: int) -> None:
        """
        Collect ``total_steps`` and run PPO on every full or final rollout.

        Args:
            total_steps: Environment steps across the vector.

        Raises:
            ValueError: ``total_steps`` is negative.

        """
        if total_steps < _MIN_STEPS:
            message = "total_steps must be non-negative"
            raise ValueError(message)
        self._model.train()
        observation, infos = self._reset()
        hidden = self._model.initial_state(self._envs.n_envs, self._device)
        done = torch.ones(self._envs.n_envs, device=self._device)
        while self._collected < total_steps:
            observation, hidden, done, infos = self._rollout_step(observation, infos, hidden, done)
            self._collected += self._envs.n_envs
            full = len(self._buffer) >= self._settings.rollout_steps
            if full or self._collected >= total_steps:
                self._update(observation, infos, hidden, done)

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        """
        Act in one environment. Both heads are returned.

        Args:
            observation: Single-environment observation.
            mask: Positional legality mask.
            deterministic: Take the mode. Evaluation passes true.
            action_mask: Keyword legality mask. Wins over ``mask``.

        Returns:
            Combat and workshop actions, plus the carried hidden state.

        """
        self._model.eval()
        chosen = action_mask if action_mask is not None else mask
        obs = Observation.from_arrays(dict(observation), self._envs.observation_space, self._device)
        hidden = self._predict_state()
        done = torch.zeros(_SINGLE, device=self._device)
        info: dict[str, object] = {
            "mode": _COMBAT,
            "outcome": "",
            "action_mask": chosen,
            "privileged_state": np.zeros(self._settings.privileged_dim, dtype=np.float32),
        }
        request = _request(obs, (info,), self._memory(hidden, done, deterministic=deterministic))
        with torch.no_grad():
            output = self._model.act(request)
        self._predict_hidden = output.hidden.detach()
        combat = output.combat.squeeze(0).detach().cpu().numpy().astype(np.int64)
        workshop = output.workshop.squeeze(0).detach().cpu().numpy().astype(np.int64)
        carried = output.hidden.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return {"combat": combat, "workshop": workshop}, carried

    def save(self, path: Path) -> None:
        """
        Write model weights, Adam state, and the step counter.

        Args:
            path: Destination file.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": _capture(self._model),
            "optimizer": _optimizer_bytes(self._optimizer),
            "step": self._collected,
        }
        torch.save(payload, path)
        self._tracker.on_checkpoint(path, self._collected)

    def load(self, path: Path) -> None:
        """
        Restore weights and Adam state.

        Args:
            path: File written by ``save``.

        Raises:
            TypeError: The file is not a checkpoint mapping.

        """
        raw = torch.load(path, map_location=self._device, weights_only=False)
        if not isinstance(raw, dict):
            message = "checkpoint must be a mapping"
            raise TypeError(message)
        _restore(self._model, _tensor_map(raw.get("model")), self._device)
        blob = raw.get("optimizer")
        if isinstance(blob, (bytes, bytearray)):
            _load_optimizer(self._optimizer, bytes(blob), self._device)
        step = raw.get("step")
        if isinstance(step, int) and not isinstance(step, bool):
            self._collected = step
        self._predict_hidden = None

    def _memory(self, hidden: Tensor, done: Tensor, *, deterministic: bool) -> _Memory:
        return _Memory(
            hidden=hidden,
            done=done,
            deterministic=deterministic,
            device=self._device,
            workshop_actions=self._settings.workshop_actions,
            privileged_dim=self._settings.privileged_dim,
        )

    def _reset(self) -> tuple[Observation, Sequence[Mapping[str, object]]]:
        arrays, infos = self._envs.reset()
        return self._observe(arrays), infos

    def _observe(self, arrays: Mapping[str, np.ndarray]) -> Observation:
        return Observation.from_arrays(arrays, self._envs.observation_space, self._device)

    def _predict_state(self) -> Tensor:
        if self._predict_hidden is None or int(self._predict_hidden.shape[0]) != _SINGLE:
            return self._model.initial_state(_SINGLE, self._device)
        return self._predict_hidden

    def _rollout_step(
        self,
        observation: Observation,
        infos: Sequence[Mapping[str, object]],
        hidden: Tensor,
        done: Tensor,
    ) -> tuple[Observation, Tensor, Tensor, Sequence[Mapping[str, object]]]:
        memory = self._memory(hidden, done, deterministic=False)
        request = _request(observation, infos, memory)
        with torch.no_grad():
            output = self._model.act(request)
        nxt_arrays, reward, terminated, truncated, nxt_infos = self._envs.step(_pack(output))
        following = self._observe(nxt_arrays)
        parsed = _parse(nxt_infos, memory)
        self._note(parsed)
        valid = torch.tensor(
            [item.outcome != _DESYNC for item in parsed],
            dtype=torch.bool,
            device=self._device,
        )
        reset, terminal, timeout = _episode_flags(terminated, truncated, valid)
        timeout_value = self._timeout_value(following, nxt_infos, output.hidden.detach(), timeout)
        record = _Record(
            observation=observation,
            following=following,
            request=request,
            output=output,
            memory=memory,
            reward=np.asarray(reward),
            valid=valid,
            terminal=terminal,
            timeout=timeout,
            timeout_value=timeout_value,
        )
        self._buffer.add(_transition(record))
        return following, output.hidden.detach(), reset.to(dtype=torch.float32), nxt_infos

    def _note(self, infos: Sequence[StepInfo]) -> None:
        for info in infos:
            if info.outcome == _DESYNC:
                self._desyncs += 1
            if info.episode is not None:
                self._returns.append(info.episode.episode_return)

    def _update(
        self,
        observation: Observation,
        infos: Sequence[Mapping[str, object]],
        hidden: Tensor,
        done: Tensor,
    ) -> None:
        # The state after the rollout is scored before any episode reset.
        carried = self._memory(hidden, torch.zeros_like(done), deterministic=True)
        request = _request(observation, infos, carried)
        with torch.no_grad():
            bootstrap = self._model.value(request)
        self._buffer.finish(bootstrap.detach())
        rows: list[dict[str, float]] = []
        for _epoch in range(self._settings.ppo_epochs):
            rows.extend(self._descend(batch) for batch in self._buffer.sequences())
        self._buffer.clear()
        self._tracker.on_metrics(
            _average(rows, self._returns, float(self._desyncs)),
            self._collected,
        )
        self._returns.clear()
        self._desyncs = 0

    def _timeout_value(
        self,
        observation: Observation,
        infos: Sequence[Mapping[str, object]],
        hidden: Tensor,
        timeout: Tensor,
    ) -> Tensor:
        """
        Score ``V(s_timeout)`` with the hidden state from before the reset.

        Args:
            observation: Observation returned by the timeout step.
            infos: Infos paired with that observation.
            hidden: GRU state produced by the timed-out step.
            timeout: True on rows that need this bootstrap.

        Returns:
            Bootstrap values ``[B]``. Rows that did not time out are zero.

        """
        zeros = torch.zeros(int(hidden.shape[0]), device=hidden.device, dtype=hidden.dtype)
        if int(timeout.sum().item()) == 0:
            return zeros
        carried = self._memory(hidden, zeros, deterministic=True)
        with torch.no_grad():
            scored = self._model.value(_request(observation, infos, carried))
        return torch.where(timeout, scored, zeros)

    def _descend(self, batch: SequenceBatch) -> dict[str, float]:
        evaluated = self._model.evaluate(batch)
        total, parts = _objective(evaluated, batch, self._settings)
        self._optimizer.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(self._model.parameters(), self._settings.max_grad_norm)
        self._optimizer.step()
        return parts


def resolve_device(name: str) -> torch.device:
    """
    Resolve ``auto``, ``cpu``, ``mps``, or ``cuda``.

    Args:
        name: Device string from settings.

    Returns:
        The torch device training will use.

    Raises:
        ValueError: The name is not one of the four accepted values.

    """
    if name not in _DEVICES:
        message = "device must be auto, cpu, mps, or cuda"
        raise ValueError(message)
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    if name == "mps" or (name == "auto" and bool(torch.backends.mps.is_available())):
        return torch.device("mps")
    return torch.device("cpu")


def _episode_flags(
    terminated: npt.NDArray[np.bool_],
    truncated: npt.NDArray[np.bool_],
    valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Split a vector step into a GRU reset, a true end, and a timeout.

    ``done`` is ``terminated or truncated``: it cuts the GAE trace and resets
    the GRU on the next step. A true termination bootstraps from zero. A
    timeout bootstraps from ``V(s_timeout)`` and does not read the next episode.

    Args:
        terminated: True where the episode ended for good.
        truncated: True where the episode hit a time limit or a desync.
        valid: False on desync rows.

    Returns:
        Reset, terminal, and timeout flags, each boolean ``[B]``.

    """
    ended = torch.as_tensor(np.asarray(terminated), device=valid.device).bool()
    cut = torch.as_tensor(np.asarray(truncated), device=valid.device).bool()
    reset = ended | cut | ~valid
    terminal = ended | ~valid
    timeout = cut & ~ended & valid
    return reset, terminal, timeout


def _request(
    observation: Observation,
    infos: Sequence[Mapping[str, object]],
    memory: _Memory,
) -> ActRequest:
    parsed = _parse(infos, memory)
    return ActRequest(
        observation=observation,
        hidden=memory.hidden,
        done=memory.done,
        privileged=_privileged(parsed, memory.device),
        mode=_mode(parsed, memory.device),
        deterministic=memory.deterministic,
        move_mask=_mask(parsed, memory.device, "move"),
        vertical_mask=_mask(parsed, memory.device, "vertical"),
        aim_angle_mask=_mask(parsed, memory.device, "aim_angle"),
        aim_radius_mask=_mask(parsed, memory.device, "aim_radius"),
        fire_mask=_mask(parsed, memory.device, "fire"),
        alt_mask=_mask(parsed, memory.device, "alt"),
        wand_mask=_mask(parsed, memory.device, "wand"),
        workshop_mask=_mask(parsed, memory.device, "workshop"),
    )


def _parse(infos: Sequence[Mapping[str, object]], memory: _Memory) -> tuple[StepInfo, ...]:
    return tuple(
        read_step_info(
            info,
            workshop_actions=memory.workshop_actions,
            privileged_dim=memory.privileged_dim,
        )
        for info in infos
    )


def _mask(infos: Sequence[StepInfo], device: torch.device, name: str) -> Tensor:
    rows = [_mask_array(info.action_mask, name) for info in infos]
    return torch.stack([torch.as_tensor(row, device=device) for row in rows])


def _mask_array(mask: ActionMask, name: str) -> npt.NDArray[np.bool_]:
    columns = {
        "move": mask.move,
        "vertical": mask.vertical,
        "aim_angle": mask.aim_angle,
        "aim_radius": mask.aim_radius,
        "fire": mask.fire,
        "alt": mask.alt,
        "wand": mask.wand,
        "workshop": mask.workshop,
    }
    return columns[name]


def _privileged(infos: Sequence[StepInfo], device: torch.device) -> Tensor:
    rows = [torch.as_tensor(info.privileged_state, device=device) for info in infos]
    return torch.stack(rows)


def _mode(infos: Sequence[StepInfo], device: torch.device) -> Tensor:
    values = [_WORKSHOP if info.mode == "workshop" else 0 for info in infos]
    return torch.tensor(values, dtype=torch.long, device=device)


def _pack(output: StepOutput) -> npt.NDArray[np.int64]:
    combat = output.combat.detach().cpu().numpy()
    workshop = output.workshop.detach().cpu().numpy().reshape(-1, 1)
    return np.concatenate((combat, workshop), axis=1).astype(np.int64)


def _transition(record: _Record) -> Transition:
    request = record.request
    output = record.output
    return Transition(
        observation=record.observation,
        combat=output.combat.detach(),
        workshop=output.workshop.detach(),
        log_prob=output.log_prob.detach(),
        value=output.value.detach(),
        hidden=record.memory.hidden.detach(),
        done=record.memory.done.detach(),
        reward=torch.as_tensor(record.reward, dtype=torch.float32, device=record.memory.device),
        mode=request.mode.detach(),
        privileged=request.privileged.detach(),
        valid=record.valid.detach(),
        terminal=record.terminal.detach(),
        timeout=record.timeout.detach(),
        timeout_value=record.timeout_value.detach(),
        aux_target=auxiliary_target(record.observation, record.following).detach(),
        move_mask=request.move_mask.detach(),
        vertical_mask=request.vertical_mask.detach(),
        aim_angle_mask=request.aim_angle_mask.detach(),
        aim_radius_mask=request.aim_radius_mask.detach(),
        fire_mask=request.fire_mask.detach(),
        alt_mask=request.alt_mask.detach(),
        wand_mask=request.wand_mask.detach(),
        workshop_mask=request.workshop_mask.detach(),
    )


def _objective(
    evaluated: EvalOutput,
    batch: SequenceBatch,
    settings: AgentSettings,
) -> tuple[Tensor, dict[str, float]]:
    log_ratio = (evaluated.log_prob - batch.old_log_prob).clamp(-_LOG_CLIP, _LOG_CLIP)
    ratio = log_ratio.exp()
    clip = settings.clip_range
    advantage = _normalize_advantage(batch.advantage, batch.valid)
    policy = -torch.min(
        ratio * advantage,
        ratio.clamp(1.0 - clip, 1.0 + clip) * advantage,
    )
    clipped_value = batch.old_value + (evaluated.value - batch.old_value).clamp(-clip, clip)
    value_loss = torch.max(
        (evaluated.value - batch.returns).square(),
        (clipped_value - batch.returns).square(),
    )
    aux_loss = (evaluated.aux - batch.aux_target).square().mean(dim=-1)
    weight = batch.valid.to(dtype=policy.dtype)
    scale = weight / weight.sum().clamp(min=1.0)
    policy_mean = (policy * scale).sum()
    value_mean = (value_loss * scale).sum()
    entropy_mean = (evaluated.entropy * scale).sum()
    aux_mean = (aux_loss * scale).sum()
    # Minimizing the loss subtracts entropy, so the bonus pushes the policy to explore.
    total = policy_mean + settings.value_coef * value_mean - settings.entropy_coef * entropy_mean
    total = total + settings.aux_coef * aux_mean
    parts = {
        "train/policy_loss": float(policy_mean.detach()),
        "train/value_loss": float(value_mean.detach()),
        "train/entropy": float(entropy_mean.detach()),
        "train/aux_loss": float(aux_mean.detach()),
        "train/loss": float(total.detach()),
    }
    parts.update(_health(ratio, log_ratio, evaluated.value, batch.returns, (weight, clip)))
    return total, parts


def _approx_kl(ratio: Tensor, log_ratio: Tensor) -> Tensor:
    """Schulman approximate KL. More accurate than ``old_log_prob - new_log_prob``."""
    return (ratio - 1.0) - log_ratio


def _health(
    ratio: Tensor,
    log_ratio: Tensor,
    values: Tensor,
    returns: Tensor,
    weight_and_clip: tuple[Tensor, float],
) -> dict[str, float]:
    """Approximate KL, clip fraction, and explained variance."""
    weight, clip = weight_and_clip
    scale = weight / weight.sum().clamp(min=1.0)
    kl = (_approx_kl(ratio, log_ratio) * scale).sum()
    outside = (ratio - 1.0).abs() > clip
    clipped = (outside.to(dtype=weight.dtype) * scale).sum()
    return {
        "train/approx_kl": float(kl.detach()),
        "train/clip_fraction": float(clipped.detach()),
        "train/explained_variance": _explained_variance(values.detach(), returns.detach(), weight),
    }


def _explained_variance(values: Tensor, returns: Tensor, weight: Tensor) -> float:
    scale = weight / weight.sum().clamp(min=1.0)
    mean = (returns * scale).sum()
    variance = ((returns - mean).square() * scale).sum()
    error = ((returns - values).square() * scale).sum()
    if float(variance.detach()) <= _FLAT_VARIANCE:
        return 0.0
    return float((1.0 - error / variance).detach())


def _average(
    rows: Sequence[Mapping[str, float]],
    returns: Sequence[float],
    desyncs: float,
) -> dict[str, float]:
    if not rows:
        averaged: dict[str, float] = {}
    else:
        keys = rows[0].keys()
        averaged = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    if returns:
        averaged["train/episode_return"] = sum(returns) / len(returns)
    averaged["train/desyncs"] = desyncs
    return averaged


def _capture(module: nn.Module) -> dict[str, Tensor]:
    state: dict[str, Tensor] = {}
    for name, param in module.named_parameters():
        state[name] = param.detach().cpu()
    for name, buf in module.named_buffers():
        state[f"buffer.{name}"] = buf.detach().cpu()
    return state


def _tensor_map(raw: object) -> Mapping[str, Tensor]:
    if not isinstance(raw, dict):
        message = "model checkpoint must be a mapping of tensors"
        raise TypeError(message)
    state: dict[str, Tensor] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, Tensor):
            message = "model checkpoint entries must be named tensors"
            raise TypeError(message)
        state[key] = value
    return state


def _restore(module: nn.Module, state: Mapping[str, Tensor], device: torch.device) -> None:
    del device
    for name, param in module.named_parameters():
        tensor = state.get(name)
        if not isinstance(tensor, Tensor):
            message = f"checkpoint is missing {name}"
            raise KeyError(message)
        param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
    for name, buf in module.named_buffers():
        tensor = state.get(f"buffer.{name}")
        if isinstance(tensor, Tensor):
            buf.copy_(tensor.to(device=buf.device, dtype=buf.dtype))


def _optimizer_bytes(optimizer: torch.optim.Adam) -> bytes:
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    return buffer.getvalue()


def _load_optimizer(optimizer: torch.optim.Adam, blob: bytes, device: torch.device) -> None:
    raw = torch.load(io.BytesIO(blob), map_location=device, weights_only=False)
    if not isinstance(raw, dict):
        message = "optimizer state must be a mapping"
        raise TypeError(message)
    optimizer.load_state_dict(raw)
