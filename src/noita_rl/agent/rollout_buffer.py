# Copyright 2026 the Noita RL contributors.
"""Two-timescale GAE and contiguous sequence minibatches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from noita_rl.agent.observation import Observation
from noita_rl.agent.sequence_batch import SequenceBatch

if TYPE_CHECKING:
    from noita_rl.agent.transition import Transition
    from noita_rl.settings import AgentSettings

_WORKSHOP = 1
_ONE = 1.0
_ZERO = 0.0
_MIN_COUNT = 2
_FLAT = 1.0e-12


class RolloutBuffer:
    """
    Store a rollout, apply GAE, and yield padded sequences of length T.

    Combat steps use ``gamma_combat``. Workshop steps use ``gamma_workshop``.
    A true ``terminal`` ends the episode: the bootstrap is zero and the
    advantage trace stops. A ``timeout`` also stops the trace, but bootstraps
    from ``timeout_value``, which is ``V(s_timeout)`` before the GRU reset.
    A step that is neither one continues into the next stored value. Desync
    rows are invalid: they are dropped from the loss and they cut the trace.
    """

    def __init__(self, settings: AgentSettings, n_envs: int) -> None:
        """
        Remember the discount and the sequence length.

        Args:
            settings: Discount, GAE lambda, and sequence length.
            n_envs: Vector width. Stored so empty buffers stay shaped.

        """
        self._gamma_combat = float(settings.gamma_combat)
        self._gamma_workshop = float(settings.gamma_workshop)
        self._lam = float(settings.gae_lambda)
        self._sequence = int(settings.sequence_length)
        self._n_envs = n_envs
        self._steps: list[Transition] = []
        self._advantage: Tensor | None = None
        self._returns: Tensor | None = None
        self.last_advantage = torch.zeros(1)
        self.last_reward = torch.zeros(n_envs)
        self.last_value = torch.zeros(n_envs)
        self.last_timeout_value = torch.zeros(n_envs)

    def __len__(self) -> int:
        """Return the number of stored vector steps."""
        return len(self._steps)

    def add(self, step: Transition) -> None:
        """
        Append one vector step.

        Args:
            step: Detached tensors for every environment.

        """
        self._steps.append(step)
        self._advantage = None
        self._returns = None

    def clear(self) -> None:
        """Drop the rollout."""
        self._steps.clear()
        self._advantage = None
        self._returns = None

    def finish(self, bootstrap: Tensor) -> None:
        """
        Compute advantages and returns.

        Args:
            bootstrap: Value of the state after the last stored step, ``[B]``.

        """
        reward = _stack_vector(self._steps, "reward")
        value = _stack_vector(self._steps, "value")
        mode = _stack_vector(self._steps, "mode")
        valid = _stack_vector(self._steps, "valid").to(dtype=torch.bool)
        terminal = _stack_vector(self._steps, "terminal").to(dtype=torch.bool)
        timeout = _stack_vector(self._steps, "timeout").to(dtype=torch.bool)
        timeout_value = _stack_vector(self._steps, "timeout_value")
        gamma = torch.where(
            mode == _WORKSHOP,
            torch.full_like(reward, self._gamma_workshop),
            torch.full_like(reward, self._gamma_combat),
        )
        self._advantage, self._returns = _gae(
            _Trace(
                reward=reward,
                value=value,
                gamma=gamma,
                valid=valid,
                terminal=terminal,
                timeout=timeout,
                timeout_value=timeout_value.to(dtype=reward.dtype, device=reward.device),
                bootstrap=bootstrap.to(dtype=reward.dtype, device=reward.device),
                lam=self._lam,
            ),
        )
        self.last_advantage = self._advantage.detach()
        self.last_reward = reward[-1].detach()
        self.last_value = value[-1].detach()
        self.last_timeout_value = timeout_value[-1].detach()

    def sequences(self) -> tuple[SequenceBatch, ...]:
        """
        Yield contiguous chunks. The final chunk is padded.

        Returns:
            One batch per chunk. ``valid`` marks real, non-desync steps.

        Raises:
            RuntimeError: ``finish`` has not been called.

        """
        if self._advantage is None or self._returns is None:
            message = "finish must run before sequences"
            raise RuntimeError(message)
        observation = _stack_observation(self._steps)
        time = len(self._steps)
        chunks: list[SequenceBatch] = []
        for start in range(0, time, self._sequence):
            stop = min(start + self._sequence, time)
            chunks.append(self._chunk(observation, start, stop))
        return tuple(chunks)

    def _chunk(self, observation: Observation, start: int, stop: int) -> SequenceBatch:
        advantage = self._require(self._advantage)
        returns = self._require(self._returns)
        width = stop - start
        pad = self._sequence - width
        return SequenceBatch(
            observation=_pad_observation(observation, start, stop, pad),
            combat=_pad_time(_slice(_stack_vector(self._steps, "combat"), start, stop), pad),
            workshop=_pad_time(_slice(_stack_vector(self._steps, "workshop"), start, stop), pad),
            hidden=_stack_vector(self._steps, "hidden")[start],
            done=_pad_time(_slice(_stack_vector(self._steps, "done"), start, stop), pad, ones=True),
            mode=_pad_time(_slice(_stack_vector(self._steps, "mode"), start, stop), pad),
            privileged=_pad_time(
                _slice(_stack_vector(self._steps, "privileged"), start, stop),
                pad,
            ),
            old_log_prob=_pad_time(
                _slice(_stack_vector(self._steps, "log_prob"), start, stop),
                pad,
            ),
            old_value=_pad_time(_slice(_stack_vector(self._steps, "value"), start, stop), pad),
            advantage=_pad_time(_slice(advantage, start, stop), pad),
            returns=_pad_time(_slice(returns, start, stop), pad),
            valid=_pad_time(_slice(_stack_vector(self._steps, "valid"), start, stop), pad),
            aux_target=_pad_time(
                _slice(_stack_vector(self._steps, "aux_target"), start, stop),
                pad,
            ),
            move_mask=_pad_time(_slice(_stack_vector(self._steps, "move_mask"), start, stop), pad),
            vertical_mask=_pad_time(
                _slice(_stack_vector(self._steps, "vertical_mask"), start, stop),
                pad,
            ),
            aim_angle_mask=_pad_time(
                _slice(_stack_vector(self._steps, "aim_angle_mask"), start, stop),
                pad,
            ),
            aim_radius_mask=_pad_time(
                _slice(_stack_vector(self._steps, "aim_radius_mask"), start, stop),
                pad,
            ),
            fire_mask=_pad_time(_slice(_stack_vector(self._steps, "fire_mask"), start, stop), pad),
            alt_mask=_pad_time(_slice(_stack_vector(self._steps, "alt_mask"), start, stop), pad),
            wand_mask=_pad_time(_slice(_stack_vector(self._steps, "wand_mask"), start, stop), pad),
            workshop_mask=_pad_time(
                _slice(_stack_vector(self._steps, "workshop_mask"), start, stop),
                pad,
            ),
        )

    def _require(self, tensor: Tensor | None) -> Tensor:
        if tensor is None:
            message = "finish must run before sequences"
            raise RuntimeError(message)
        return tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trace:
    """Tensors for one backward GAE pass."""

    reward: Tensor
    value: Tensor
    gamma: Tensor
    valid: Tensor
    terminal: Tensor
    timeout: Tensor
    timeout_value: Tensor
    bootstrap: Tensor
    lam: float


def _normalize_advantage(advantage: Tensor, valid: Tensor) -> Tensor:
    """
    Center and scale advantages. A constant or single step stays finite.

    Args:
        advantage: Raw GAE ``[T, B]``.
        valid: True on rows that enter the loss.

    Returns:
        Finite advantages. Invalid rows are zero.

    """
    weight = valid.to(dtype=advantage.dtype)
    count = weight.sum()
    if int(count.detach().item()) < _MIN_COUNT:
        return advantage * weight
    mean = (advantage * weight).sum() / count
    centered = (advantage - mean) * weight
    second = centered.square().sum() / count
    if not bool(torch.isfinite(second)) or float(second.detach().item()) <= _FLAT:
        return centered
    return centered / second.sqrt()


def _gae(trace: _Trace) -> tuple[Tensor, Tensor]:
    reward = trace.reward
    value = trace.value
    gamma = trace.gamma
    valid = trace.valid
    terminal = trace.terminal
    timeout = trace.timeout
    advantage = torch.zeros_like(reward)
    next_value = trace.bootstrap
    next_adv = torch.zeros_like(trace.bootstrap)
    last = int(reward.shape[0]) - 1
    for index in range(last, -1, -1):
        alive = valid[index]
        ended = terminal[index] | timeout[index]
        continues = alive & ~ended
        if index == last:
            follow = continues
            boot = torch.where(timeout[index], trace.timeout_value[index], trace.bootstrap)
        else:
            follow = continues & valid[index + 1]
            boot = torch.where(timeout[index], trace.timeout_value[index], next_value)
        use_boot = (timeout[index] | follow) & alive
        gate = use_boot.to(dtype=reward.dtype)
        trace_gate = follow.to(dtype=reward.dtype)
        delta = reward[index] + gamma[index] * boot * gate - value[index]
        adv = delta + gamma[index] * trace.lam * trace_gate * next_adv
        advantage[index] = torch.where(alive, adv, torch.zeros_like(adv))
        next_value = torch.where(alive, value[index], torch.zeros_like(value[index]))
        next_adv = torch.where(alive, advantage[index], torch.zeros_like(advantage[index]))
    returns = torch.where(valid, advantage + value, torch.zeros_like(value))
    return advantage, returns


def _stack_vector(steps: list[Transition], name: str) -> Tensor:
    rows = [_columns(step)[name] for step in steps]
    return torch.stack(rows, dim=0)


def _columns(step: Transition) -> dict[str, Tensor]:
    return {
        "reward": step.reward,
        "value": step.value,
        "mode": step.mode,
        "valid": step.valid,
        "terminal": step.terminal,
        "timeout": step.timeout,
        "timeout_value": step.timeout_value,
        "combat": step.combat,
        "workshop": step.workshop,
        "hidden": step.hidden,
        "done": step.done,
        "privileged": step.privileged,
        "log_prob": step.log_prob,
        "aux_target": step.aux_target,
        "move_mask": step.move_mask,
        "vertical_mask": step.vertical_mask,
        "aim_angle_mask": step.aim_angle_mask,
        "aim_radius_mask": step.aim_radius_mask,
        "fire_mask": step.fire_mask,
        "alt_mask": step.alt_mask,
        "wand_mask": step.wand_mask,
        "workshop_mask": step.workshop_mask,
    }


def _stack_observation(steps: list[Transition]) -> Observation:
    return Observation(
        grid_fine=torch.stack([step.observation.grid_fine for step in steps]),
        grid_macro=torch.stack([step.observation.grid_macro for step in steps]),
        entities=torch.stack([step.observation.entities for step in steps]),
        entity_type=torch.stack([step.observation.entity_type for step in steps]),
        entity_mask=torch.stack([step.observation.entity_mask for step in steps]),
        entity_grid_pos=torch.stack([step.observation.entity_grid_pos for step in steps]),
        wand_stats=torch.stack([step.observation.wand_stats for step in steps]),
        wand_spells=torch.stack([step.observation.wand_spells for step in steps]),
        wand_spell_charges=torch.stack([step.observation.wand_spell_charges for step in steps]),
        items=torch.stack([step.observation.items for step in steps]),
        item_material=torch.stack([step.observation.item_material for step in steps]),
        player=torch.stack([step.observation.player for step in steps]),
        biome_id=torch.stack([step.observation.biome_id for step in steps]),
        workshop_spells=torch.stack([step.observation.workshop_spells for step in steps]),
        workshop_spell_ids=torch.stack([step.observation.workshop_spell_ids for step in steps]),
        workshop_perks=torch.stack([step.observation.workshop_perks for step in steps]),
        workshop_perk_ids=torch.stack([step.observation.workshop_perk_ids for step in steps]),
        owned_perks=torch.stack([step.observation.owned_perks for step in steps]),
    )


def _slice(tensor: Tensor, start: int, stop: int) -> Tensor:
    return tensor[start:stop]


def _pad_time(tensor: Tensor, pad: int, *, ones: bool = False) -> Tensor:
    if pad == 0:
        return tensor
    filler_value = _ONE if ones else _ZERO
    filler = torch.full(
        (pad, *tensor.shape[1:]),
        filler_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat((tensor, filler), dim=0)


def _pad_observation(observation: Observation, start: int, stop: int, pad: int) -> Observation:
    return Observation(
        grid_fine=_pad_time(observation.grid_fine[start:stop], pad),
        grid_macro=_pad_time(observation.grid_macro[start:stop], pad),
        entities=_pad_time(observation.entities[start:stop], pad),
        entity_type=_pad_time(observation.entity_type[start:stop], pad),
        entity_mask=_pad_time(observation.entity_mask[start:stop], pad),
        entity_grid_pos=_pad_time(observation.entity_grid_pos[start:stop], pad),
        wand_stats=_pad_time(observation.wand_stats[start:stop], pad),
        wand_spells=_pad_time(observation.wand_spells[start:stop], pad),
        wand_spell_charges=_pad_time(observation.wand_spell_charges[start:stop], pad),
        items=_pad_time(observation.items[start:stop], pad),
        item_material=_pad_time(observation.item_material[start:stop], pad),
        player=_pad_time(observation.player[start:stop], pad),
        biome_id=_pad_time(observation.biome_id[start:stop], pad),
        workshop_spells=_pad_time(observation.workshop_spells[start:stop], pad),
        workshop_spell_ids=_pad_time(observation.workshop_spell_ids[start:stop], pad),
        workshop_perks=_pad_time(observation.workshop_perks[start:stop], pad),
        workshop_perk_ids=_pad_time(observation.workshop_perk_ids[start:stop], pad),
        owned_perks=_pad_time(observation.owned_perks[start:stop], pad),
    )
