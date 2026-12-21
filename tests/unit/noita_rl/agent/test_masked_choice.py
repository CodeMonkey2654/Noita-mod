# Copyright 2026 the Noita RL contributors.
"""Masked categorical samples."""

from __future__ import annotations

import torch

from noita_rl.agent.masked_choice import masked_choice

from .support import check, same, tensor_equal

_BATCH = 2
_WIDTH = 4


class TestMaskedChoice:
    """A single legal index is neutral, certain, and gradient-free."""

    def test_disabled_head_is_neutral_with_zero_entropy_and_gradient(self) -> None:
        """Only index 0 is legal, so the sample is 0 and its score is detached."""
        logits = torch.randn(_BATCH, _WIDTH, requires_grad=True)
        mask = torch.zeros(_BATCH, _WIDTH, dtype=torch.bool)
        choice = masked_choice(logits, mask, deterministic=True)
        tensor_equal(choice.action, torch.zeros(_BATCH, dtype=torch.long))
        tensor_equal(choice.log_prob, torch.zeros(_BATCH))
        tensor_equal(choice.entropy, torch.zeros(_BATCH))
        check(bool(torch.isfinite(choice.logits).all()), "logits are not finite")
        check(bool(torch.isfinite(choice.probs).all()), "probabilities are not finite")
        choice.log_prob.sum().backward()
        grad = logits.grad
        if not isinstance(grad, torch.Tensor):
            message = "logits did not track"
            raise TypeError(message)
        tensor_equal(grad, torch.zeros_like(logits))

    def test_illegal_actions_have_zero_probability(self) -> None:
        """A false mask entry cannot be sampled and has probability 0."""
        logits = torch.zeros(_BATCH, _WIDTH)
        mask = torch.tensor([[True, False, True, False], [False, True, False, False]])
        choice = masked_choice(logits, mask, deterministic=False)
        tensor_equal(choice.probs[0, 1], torch.tensor(0.0))
        tensor_equal(choice.probs[0, 3], torch.tensor(0.0))
        tensor_equal(choice.probs[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))
        same(int(choice.action[1]), 1)

    def test_extreme_logits_stay_finite_when_every_index_is_masked(self) -> None:
        """A fully closed mask falls back to 0 without producing NaN."""
        logits = torch.tensor([[1.0e8, -1.0e8, 1.0e8, -1.0e8], [float("nan"), 4.0, -3.0, 2.0]])
        mask = torch.zeros(_BATCH, _WIDTH, dtype=torch.bool)
        choice = masked_choice(logits, mask, deterministic=True)
        tensor_equal(choice.action, torch.zeros(_BATCH, dtype=torch.long))
        tensor_equal(choice.log_prob, torch.zeros(_BATCH))
        tensor_equal(choice.entropy, torch.zeros(_BATCH))
        check(bool(torch.isfinite(choice.logits).all()), "fallback logits are not finite")
        check(bool(torch.isfinite(choice.probs).all()), "fallback probabilities are not finite")

    def test_huge_illegal_logit_does_not_erase_the_legal_action(self) -> None:
        """A legal 0 stays probability 1 when an illegal slot is 1e8, inf, or NaN."""
        logits = torch.tensor(
            [[0.0, 1.0e8, float("inf"), float("nan")]],
            requires_grad=True,
        )
        mask = torch.tensor([[True, False, False, False]])
        choice = masked_choice(logits, mask, deterministic=True)
        tensor_equal(choice.action, torch.zeros(1, dtype=torch.long))
        tensor_equal(choice.probs, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        tensor_equal(choice.log_prob, torch.zeros(1))
        tensor_equal(choice.entropy, torch.zeros(1))
        check(bool(torch.isfinite(choice.logits).all()), "logits are not finite")
        choice.log_prob.sum().backward()
        grad = logits.grad
        if not isinstance(grad, torch.Tensor):
            message = "logits did not track"
            raise TypeError(message)
        tensor_equal(grad, torch.zeros_like(logits))

    def test_illegal_slots_receive_no_gradient(self) -> None:
        """Softmax uses only legal logits, so illegal slots get a zero gradient."""
        logits = torch.tensor([[0.0, 1.0e8, 0.0, float("nan")]], requires_grad=True)
        mask = torch.tensor([[True, False, True, False]])
        choice = masked_choice(logits, mask, deterministic=True)
        tensor_equal(choice.probs, torch.tensor([[0.5, 0.0, 0.5, 0.0]]))
        check(bool(torch.isfinite(choice.log_prob).all()), "log-prob is not finite")
        check(bool(torch.isfinite(choice.entropy).all()), "entropy is not finite")
        choice.log_prob.sum().backward()
        grad = logits.grad
        if not isinstance(grad, torch.Tensor):
            message = "logits did not track"
            raise TypeError(message)
        tensor_equal(grad[0, 1], torch.tensor(0.0))
        tensor_equal(grad[0, 3], torch.tensor(0.0))
        check(float(grad[0, 0].abs()) > 0.0, "the chosen legal logit has no gradient")
