# Copyright 2026 the Noita RL contributors.
"""Privilege isolation for the actor-critic."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from noita_rl.agent.actor_critic import ActorCritic
from noita_rl.environment.action import NVEC

from .support import (
    agent_settings,
    blank,
    check,
    request,
    same,
    tensor_equal,
    tiny_space,
)

if TYPE_CHECKING:
    from noita_rl.agent.observation import Observation
    from noita_rl.agent.step_output import StepOutput

_BATCH = 2
_HIDDEN = 256
_PRIVILEGED = 64
_LOUD = 3.0
_POLICY_GAIN = 0.01
_VALUE_GAIN = 1.0
_GAIN_TOLERANCE = 1.0e-4


def _grads(module: nn.Module) -> list[Tensor]:
    saved: list[Tensor] = []
    for param in module.parameters():
        grad = param.grad
        saved.append(torch.zeros_like(param) if grad is None else grad.detach().clone())
    return saved


def _embed_grad(model: ActorCritic) -> Tensor:
    embed = model.value_head.embed
    if not isinstance(embed, nn.Linear):
        message = "privileged embedding missing"
        raise TypeError(message)
    grad = embed.weight.grad
    if not isinstance(grad, Tensor):
        message = "privileged embedding has no gradient"
        raise TypeError(message)
    return grad.detach().clone()


def _act(
    model: ActorCritic,
    observation: Observation,
    hidden: Tensor,
    privileged: Tensor,
) -> StepOutput:
    return model.act(
        request(observation, hidden, privileged),
    )


class TestActorCritic:
    """Privileged state reaches the critic and stops there."""

    def test_privileged_state_changes_only_the_critic(self) -> None:
        """Logits, actions, and actor gradients stay bitwise identical."""
        torch.manual_seed(0)
        space = tiny_space()
        model = ActorCritic(space, agent_settings())
        model.train()
        same(model.memory.hidden_dim, _HIDDEN)
        same(model.combat.nvec, NVEC)
        same(len(model.combat.heads), len(NVEC))
        observation = blank(space, _BATCH)
        hidden = model.initial_state(_BATCH, torch.device("cpu"))
        quiet = torch.zeros(_BATCH, _PRIVILEGED)
        loud = torch.full((_BATCH, _PRIVILEGED), _LOUD)
        calm = _act(model, observation, hidden, quiet)
        shifted = _act(model, observation, hidden, loud)
        tensor_equal(calm.combat_logits, shifted.combat_logits)
        tensor_equal(calm.workshop_logits, shifted.workshop_logits)
        tensor_equal(calm.combat, shifted.combat)
        tensor_equal(calm.workshop, shifted.workshop)
        tensor_equal(calm.aux, shifted.aux)
        check(not torch.equal(calm.value, shifted.value), "critic ignored privileged state")
        sampled_quiet = _sample(model, observation, hidden, quiet)
        sampled_loud = _sample(model, observation, hidden, loud)
        tensor_equal(sampled_quiet.combat, sampled_loud.combat)
        tensor_equal(sampled_quiet.workshop, sampled_loud.workshop)
        tensor_equal(sampled_quiet.combat_logits, sampled_loud.combat_logits)
        tensor_equal(sampled_quiet.aux, sampled_loud.aux)
        calm_actor = _actor_grads(model, observation, hidden, quiet)
        shifted_actor = _actor_grads(model, observation, hidden, loud)
        for left, right in zip(calm_actor, shifted_actor, strict=True):
            tensor_equal(left, right)
        quiet_critic = _critic_grad(model, observation, hidden, quiet)
        loud_critic = _critic_grad(model, observation, hidden, loud)
        check(float(loud_critic.abs().sum()) > 0.0, "critic gradient is zero")
        check(
            not torch.equal(quiet_critic, loud_critic),
            "critic gradient ignored privileged state",
        )

    def test_orthogonal_gains_match_the_policy_and_value_heads(self) -> None:
        """Policy rows use gain 0.01. The value output and the GRU use gain 1."""
        model = ActorCritic(tiny_space(), agent_settings())
        policy = model.combat.heads[0]
        workshop = model.workshop.linear
        value = model.value_head.net[2]
        gru = model.memory.gru.weight_hh_l0
        if not isinstance(policy, torch.nn.Linear) or not isinstance(value, torch.nn.Linear):
            message = "heads are not linear"
            raise TypeError(message)
        if not isinstance(gru, torch.Tensor):
            message = "gru weight is missing"
            raise TypeError(message)
        _near(policy.weight.detach().norm(dim=1), _POLICY_GAIN)
        _near(workshop.weight.detach().norm(dim=1), _POLICY_GAIN)
        _near(value.weight.detach().norm(dim=1), _VALUE_GAIN)
        _near(gru.detach().norm(dim=1), _VALUE_GAIN)


def _near(rows: Tensor, gain: float) -> None:
    target = torch.full_like(rows, gain)
    check(bool(torch.allclose(rows, target, atol=_GAIN_TOLERANCE)), "orthogonal gain drifted")


def _sample(
    model: ActorCritic,
    observation: Observation,
    hidden: Tensor,
    privileged: Tensor,
) -> StepOutput:
    torch.manual_seed(5)
    built = request(observation, hidden, privileged)
    return model.act(replace(built, deterministic=False))


def _actor_grads(
    model: ActorCritic,
    observation: Observation,
    hidden: Tensor,
    privileged: Tensor,
) -> list[Tensor]:
    model.zero_grad()
    output = _act(model, observation, hidden, privileged)
    (output.log_prob.sum() + output.value.sum()).backward()
    return [*_grads(model.combat), *_grads(model.workshop)]


def _critic_grad(
    model: ActorCritic,
    observation: Observation,
    hidden: Tensor,
    privileged: Tensor,
) -> Tensor:
    model.zero_grad()
    output = _act(model, observation, hidden, privileged)
    output.value.sum().backward()
    return _embed_grad(model)
