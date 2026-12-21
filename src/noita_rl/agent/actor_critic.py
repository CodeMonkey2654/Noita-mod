# Copyright 2026 the Noita RL contributors.
"""Actor-critic. Privileged state reaches the value heads only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from noita_rl.agent.auxiliary_readout import AuxiliaryReadout
from noita_rl.agent.combat_policy_head import CombatPolicyHead
from noita_rl.agent.eval_output import EvalOutput
from noita_rl.agent.multimodal_encoder import MultimodalEncoder
from noita_rl.agent.recurrent_memory import RecurrentMemory
from noita_rl.agent.schema import require_dict
from noita_rl.agent.step_output import StepOutput
from noita_rl.agent.value_head import ValueHead
from noita_rl.agent.workshop_policy_head import WorkshopPolicyHead

if TYPE_CHECKING:
    from gymnasium.spaces import Dict as DictSpace

    from noita_rl.agent.act_request import ActRequest
    from noita_rl.agent.sequence_batch import SequenceBatch
    from noita_rl.settings import AgentSettings

_WORKSHOP = 1
_AUX = 3
_POLICY_GAIN = 0.01
_VALUE_GAIN = 1.0
_HIDDEN_GAIN = 2.0**0.5
_UPDATE_BIAS = 1.0


class ActorCritic(nn.Module):
    """
    PPO network.

    ``ActorCritic(observation_space, settings)`` builds the encoder, GRU,
    both policies, both value heads, and the optional auxiliary readout.
    """

    def __init__(self, observation_space: DictSpace, settings: AgentSettings) -> None:
        """
        Construct every submodule from the space and the settings slice.

        Args:
            observation_space: Dict observation space.
            settings: Privileged width, workshop width, aim conditioning, device.

        """
        super().__init__()
        space = require_dict(observation_space)
        self.encoder = MultimodalEncoder(space)
        width = self.encoder.out_dim
        self.memory = RecurrentMemory(width)
        self.combat = CombatPolicyHead(width, aim_conditioning=settings.aim_conditioning)
        self.workshop = WorkshopPolicyHead(width, settings.workshop_actions)
        self.value_head = ValueHead(width, settings.privileged_dim)
        self.workshop_value = ValueHead(width, settings.privileged_dim)
        self.aux = AuxiliaryReadout(width) if settings.auxiliary else None
        self.privileged_dim = settings.privileged_dim
        self.workshop_actions = settings.workshop_actions
        _initialize(self)

    def initial_state(self, batch: int, device: torch.device) -> Tensor:
        """
        Return a zero GRU state.

        Args:
            batch: Batch size.
            device: Destination device.

        Returns:
            Hidden state ``[B, 256]``.

        """
        return self.memory.initial_state(batch, device)

    def act(self, request: ActRequest) -> StepOutput:
        """
        Choose combat and workshop actions. The env applies the live mode.

        Args:
            request: Observation, memory, masks, and the critic-only vector.

        Returns:
            Both actions, the active-mode score, and the next hidden state.

        """
        hidden, nxt, aux = self._latent(request)
        combat, combat_log, combat_ent, combat_logits = self.combat(
            hidden,
            _combat_masks(request),
            deterministic=request.deterministic,
        )
        workshop, workshop_log, workshop_ent, workshop_logits = self.workshop(
            hidden,
            request.workshop_mask,
            deterministic=request.deterministic,
        )
        workshop_mode = request.mode == _WORKSHOP
        return StepOutput(
            combat=combat,
            workshop=workshop,
            log_prob=torch.where(workshop_mode, workshop_log, combat_log),
            entropy=torch.where(workshop_mode, workshop_ent, combat_ent),
            value=self._value(hidden, request.privileged, request.mode),
            hidden=nxt,
            aux=aux,
            combat_logits=combat_logits,
            workshop_logits=workshop_logits,
        )

    def value(self, request: ActRequest) -> Tensor:
        """
        Critic value of the request. Does not sample an action.

        Args:
            request: Same payload as ``act``.

        Returns:
            Values ``[B]`` for the request's mode.

        """
        hidden, _nxt, _aux = self._latent(request)
        return self._value(hidden, request.privileged, request.mode)

    def evaluate(self, batch: SequenceBatch) -> EvalOutput:
        """
        Score a stored sequence.

        Args:
            batch: Contiguous rollout slice with its initial hidden state.

        Returns:
            Log-prob, entropy, value, and auxiliary prediction, all time-major.

        """
        flat, time, batch_size = batch.observation.flatten_time()
        features = self.encoder(flat).view(time, batch_size, -1)
        hidden = self.memory.forward_sequence(features, batch.hidden, batch.done)
        flat_hidden = hidden.reshape(time * batch_size, -1)
        combat, combat_log, combat_ent, _logits = self.combat(
            flat_hidden,
            _flat_combat_masks(batch, time * batch_size),
            deterministic=True,
            taken=batch.combat.reshape(time * batch_size, -1),
        )
        del combat
        _workshop, workshop_log, workshop_ent, _workshop_logits = self.workshop(
            flat_hidden,
            batch.workshop_mask.reshape(time * batch_size, -1),
            deterministic=True,
            taken=batch.workshop.reshape(time * batch_size),
        )
        mode = batch.mode.reshape(time * batch_size)
        privileged = batch.privileged.reshape(time * batch_size, -1)
        workshop_mode = mode == _WORKSHOP
        log_prob = torch.where(workshop_mode, workshop_log, combat_log).view(time, batch_size)
        entropy = torch.where(workshop_mode, workshop_ent, combat_ent).view(time, batch_size)
        value = self._value(flat_hidden, privileged, mode).view(time, batch_size)
        aux = self._aux(flat_hidden).view(time, batch_size, _AUX)
        return EvalOutput(log_prob=log_prob, entropy=entropy, value=value, aux=aux)

    def _latent(self, request: ActRequest) -> tuple[Tensor, Tensor, Tensor]:
        features = self.encoder(request.observation)
        hidden, nxt = self.memory(features, request.hidden, request.done)
        return hidden, nxt, self._aux(hidden)

    def _aux(self, hidden: Tensor) -> Tensor:
        if self.aux is None:
            return torch.zeros(*hidden.shape[:-1], _AUX, device=hidden.device, dtype=hidden.dtype)
        return self.aux(hidden)

    def _value(self, hidden: Tensor, privileged: Tensor, mode: Tensor) -> Tensor:
        combat = self.value_head(hidden, privileged)
        workshop = self.workshop_value(hidden, privileged)
        return torch.where(mode == _WORKSHOP, workshop, combat)


def _initialize(root: nn.Module) -> None:
    """Orthogonal weights. Policy gain is small; the value head and GRU keep a unit scale."""
    for name, module in root.named_modules():
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=_gain(name))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.orthogonal_(module.weight, gain=_HIDDEN_GAIN)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=_POLICY_GAIN)
        elif isinstance(module, nn.GRU):
            _initialize_gru(module)


def _gain(name: str) -> float:
    if "value_head" in name or name.startswith("workshop_value"):
        return _VALUE_GAIN
    if name.startswith(("combat.", "workshop.")):
        return _POLICY_GAIN
    return _HIDDEN_GAIN


def _initialize_gru(module: nn.GRU) -> None:
    hidden = module.hidden_size
    for param_name, param in module.named_parameters():
        if "weight" not in param_name:
            nn.init.zeros_(param)
            # Middle chunk is the update gate. A positive bias keeps the delayed cue.
            param.data[hidden : hidden * 2].fill_(_UPDATE_BIAS)
            continue
        for gate in range(3):
            block = param.data[gate * hidden : (gate + 1) * hidden]
            nn.init.orthogonal_(block, gain=_VALUE_GAIN)


def _combat_masks(
    request: ActRequest,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        request.move_mask,
        request.vertical_mask,
        request.aim_angle_mask,
        request.aim_radius_mask,
        request.fire_mask,
        request.alt_mask,
        request.wand_mask,
    )


def _flat_combat_masks(
    batch: SequenceBatch,
    flat: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (
        batch.move_mask.reshape(flat, -1),
        batch.vertical_mask.reshape(flat, -1),
        batch.aim_angle_mask.reshape(flat, -1),
        batch.aim_radius_mask.reshape(flat, -1),
        batch.fire_mask.reshape(flat, -1),
        batch.alt_mask.reshape(flat, -1),
        batch.wand_mask.reshape(flat, -1),
    )
