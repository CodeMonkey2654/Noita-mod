# Copyright 2026 the Noita RL contributors.
"""UECD sampling and the entity set encoder."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor

import noita_rl.agent.entity_set_encoder as entity_module
from noita_rl.agent.entity_set_encoder import EntitySetEncoder

from .support import (
    actor_space,
    blank,
    check,
    same,
    tensor_equal,
    tiny_space,
)

if TYPE_CHECKING:
    import pytest

    from noita_rl.agent.observation import Observation

_BATCH = 1
_CHANNELS = 4
_MAP = 4
_LAYERS = 2
_CONTENT = 12
_VOCAB = 256
_OUT = 128
_TOKEN = 64
_TOLERANCE = 1e-5
_ROW = 0.5
_COLUMN = -0.25


def _encoder() -> EntitySetEncoder:
    return EntitySetEncoder(tiny_space(), _CHANNELS)


def _spatial() -> Tensor:
    torch.manual_seed(1)
    return torch.randn(_BATCH, _CHANNELS, _MAP, _MAP)


def _active(observation: Observation) -> Observation:
    entities = torch.randn_like(observation.entities)
    types = torch.tensor([[3, 9, 12, 0]])
    mask = torch.tensor([[True, True, True, False]])
    position = torch.tensor([[[_ROW, _COLUMN], [-0.5, 0.25], [0.0, 0.0], [1.0, 1.0]]])
    return replace(
        observation,
        entities=entities,
        entity_type=types,
        entity_mask=mask,
        entity_grid_pos=position,
    )


class TestEntitySetEncoder:
    """Terrain is sampled at each entity and padding drops out of the set."""

    def test_architecture_matches_the_entity_contract(self) -> None:
        """The real space uses a 2-layer set encoder over 64-d tokens."""
        encoder = EntitySetEncoder(actor_space(), _CHANNELS)
        content = encoder.content
        if not isinstance(content, Tensor):
            message = "content table missing"
            raise TypeError(message)
        same(encoder.transformer.num_layers, _LAYERS)
        same((int(content.shape[0]), int(content.shape[1])), (_VOCAB, _CONTENT))
        same(encoder.out_dim, _OUT)
        same(encoder.token_dim, _TOKEN)

    def test_grid_sample_is_bilinear_and_swaps_row_col(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``entity_grid_pos`` is ``(row, col)`` and sampling is bilinear."""
        captured: dict[str, object] = {}

        def fake(
            spatial: Tensor,
            grid: Tensor,
            mode: str = "bilinear",
            padding_mode: str = "zeros",
            *,
            align_corners: bool | None = None,
        ) -> Tensor:
            del padding_mode
            captured["mode"] = mode
            captured["align"] = align_corners
            captured["grid"] = grid.detach().clone()
            return torch.zeros(spatial.shape[0], spatial.shape[1], grid.shape[1], grid.shape[2])

        monkeypatch.setattr(entity_module.functional, "grid_sample", fake)
        observation = _active(blank(tiny_space()))
        _encoder()(observation, _spatial())
        grid = captured.get("grid")
        if not isinstance(grid, Tensor):
            message = "grid sample was not called"
            raise TypeError(message)
        same(captured.get("mode"), "bilinear")
        check(captured.get("align") is True, "align_corners was off")
        tensor_equal(grid[0, 0, 0, 0], torch.tensor(_COLUMN))
        tensor_equal(grid[0, 0, 0, 1], torch.tensor(_ROW))

    def test_masked_entities_and_variable_counts(self) -> None:
        """Padding and a change in the active count do not leak into the pool."""
        torch.manual_seed(2)
        encoder = _encoder()
        spatial = _spatial()
        base = _active(blank(tiny_space()))
        context, _tokens = encoder(base, spatial)
        garbage = base.entities.clone()
        garbage[:, 3] = 50
        masked = replace(base, entities=garbage)
        same_context, _same_tokens = encoder(masked, spatial)
        check(torch.allclose(context, same_context, atol=_TOLERANCE), "padding changed the pool")
        fewer = replace(base, entity_mask=torch.tensor([[True, False, False, False]]))
        fewer_context, _fewer_tokens = encoder(fewer, spatial)
        check(
            not torch.allclose(context, fewer_context, atol=_TOLERANCE),
            "entity count was ignored",
        )
        empty = replace(base, entity_mask=torch.zeros_like(base.entity_mask))
        empty_context, empty_tokens = encoder(empty, spatial)
        tensor_equal(empty_context, torch.zeros_like(empty_context))
        tensor_equal(empty_tokens, torch.zeros_like(empty_tokens))

    def test_empty_room_attention_backward_is_finite(self) -> None:
        """Zero active entities must not NaN the attention softmax or its gradient."""
        encoder = _encoder()
        spatial = _spatial().requires_grad_()
        base = _active(blank(tiny_space()))
        empty = replace(base, entity_mask=torch.zeros_like(base.entity_mask))
        context, tokens = encoder(empty, spatial)
        check(bool(torch.isfinite(context).all()), "empty context is not finite")
        check(bool(torch.isfinite(tokens).all()), "empty tokens are not finite")
        context.sum().backward()
        grad = spatial.grad
        if not isinstance(grad, Tensor):
            message = "spatial map received no gradient"
            raise TypeError(message)
        check(bool(torch.isfinite(grad).all()), "empty-room gradient is not finite")

    def test_grid_sample_corners_stay_finite(self) -> None:
        """Positions at the closed interval [-1, 1] sample distinct finite corners."""
        encoder = _encoder()
        spatial = torch.zeros(1, _CHANNELS, _MAP, _MAP)
        spatial[0, 0, 0, 0] = 1.0
        spatial[0, 0, -1, -1] = -1.0
        base = _active(blank(tiny_space()))
        position = base.entity_grid_pos.clone()
        position[0, 0] = torch.tensor([-1.0, -1.0])
        position[0, 1] = torch.tensor([1.0, 1.0])
        mask = torch.zeros_like(base.entity_mask)
        mask[0, 0] = True
        mask[0, 1] = True
        context, _tokens = encoder(
            replace(base, entity_grid_pos=position, entity_mask=mask),
            spatial,
        )
        check(bool(torch.isfinite(context).all()), "corner sample is not finite")
        check(float(context.detach().abs().sum()) > 0.0, "corner sample was dropped")

    def test_valid_entities_are_permutation_invariant(self) -> None:
        """Reordering the valid rows leaves the pooled context unchanged."""
        torch.manual_seed(3)
        encoder = _encoder()
        spatial = _spatial()
        base = _active(blank(tiny_space()))
        context, _tokens = encoder(base, spatial)
        order = torch.tensor([2, 0, 3, 1])
        permuted = replace(
            base,
            entities=base.entities[:, order],
            entity_type=base.entity_type[:, order],
            entity_mask=base.entity_mask[:, order],
            entity_grid_pos=base.entity_grid_pos[:, order],
        )
        other, _other_tokens = encoder(permuted, spatial)
        check(torch.allclose(context, other, atol=_TOLERANCE), "set encoder depends on order")
