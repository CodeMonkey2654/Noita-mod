# Copyright 2026 the Noita RL contributors.
"""Concrete toy environment with the observation and action spaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium
import numpy as np
import numpy.typing as npt

from noita_rl.environment.action import NVEC, Action
from noita_rl.environment.action_decoder import ActionDecoder
from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.environment.observation_encoder import ObservationEncoder, build_player
from noita_rl.environment.packet import Outcome, Packet
from noita_rl.environment.player_state import PlayerState
from noita_rl.environment.reward_calculator import RewardCalculator
from noita_rl.environment.step_info import StepInfo

if TYPE_CHECKING:
    from collections.abc import Mapping

    from noita_rl.settings import Settings

_GOAL = 160
_STEP_PX = 16
_RIGHT = 2
_StepResult = tuple[dict[str, npt.NDArray[np.generic]], float, bool, bool, dict[str, object]]


class Environment:
    """A deterministic stand-in that speaks the observation contract."""

    def __init__(self, settings: Settings, *, index: int = 0) -> None:
        """Build codecs from settings. `index` only labels the scenario."""
        self.settings = settings
        self.index = index
        self.encoder = ObservationEncoder()
        self.decoder = ActionDecoder(settings.environment)
        self.reward = RewardCalculator(settings.curriculum)
        self.observation_space = self.encoder.observation_space
        self.action_space = _action_space()
        self._scenario = f"toy-{index}"
        self._packet = Packet.zeros()
        self._depth = 16
        self._return = 0.0
        self._length = 0
        self._fault = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, object]]:
        """Restart. The same seed and scenario name produce the same depth."""
        name = self._scenario
        if options is not None and "scenario" in options:
            scenario = options["scenario"]
            label = _named(scenario)
            if label is not None:
                name = label
        self._scenario = name
        seed_value = 0 if seed is None else seed
        self._depth = 16 + (seed_value + sum(ord(char) for char in name)) % 4
        self._return = 0.0
        self._length = 0
        self._fault = False
        self._packet = self._capture("")
        encoded = self.encoder.encode(self._packet)
        return encoded.tensors(), self._info(None).mapping()

    def step(
        self,
        action: Mapping[str, npt.NDArray[np.int64]],
    ) -> _StepResult:
        """Advance four frames, or truncate immediately after `inject_fault`."""
        if self._fault:
            self._fault = False
            return self._desync()
        parsed = Action.from_mapping(action)
        command = self.decoder.decode(parsed, self._packet)
        previous = self._packet
        if command.move == _RIGHT:
            self._depth += _STEP_PX
        self._length += 1
        outcome = self._outcome()
        self._packet = self._capture(outcome)
        shaped = self.reward.compute(previous, self._packet)
        self._return += shaped
        summary = None
        if outcome:
            summary = EpisodeSummary.from_packet(
                self._packet,
                episode_return=self._return,
                length=self._length,
                desyncs=0,
            )
        terminated = outcome in {"death", "clear"}
        truncated = outcome in {"timeout", "desync"}
        info = self._info(summary).mapping()
        encoded = self.encoder.encode(self._packet).tensors()
        return encoded, shaped, terminated, truncated, info

    def inject_fault(self) -> None:
        """Make the next step a desync."""
        self._fault = True

    def render(self) -> npt.NDArray[np.uint8] | None:
        """Return nothing. Video is owned by evaluation."""
        return None

    def close(self) -> None:
        """Release nothing. This simulator owns no process."""

    def neutral_action(self) -> dict[str, npt.NDArray[np.int64]]:
        """Return a hold-still action."""
        return {
            "combat": np.zeros(len(NVEC), dtype=np.int64),
            "workshop": np.zeros((), dtype=np.int64),
        }

    def _outcome(self) -> str:
        if self._depth >= _GOAL:
            return "clear"
        if self._length >= self.settings.environment.max_steps:
            return "timeout"
        return ""

    def _capture(self, outcome: str) -> Packet:
        player = build_player(
            PlayerState(
                depth_px=float(self._depth),
                has_goal=True,
                goal_ux=1.0,
                goal_dist=float(max(_GOAL - self._depth, 0)),
                in_goal=self._depth >= _GOAL,
            ),
        )
        base = Packet.zeros()
        return Packet(
            seq=base.seq,
            frame=self._length * self.settings.environment.frame_skip,
            frame_delta=0 if self._length == 0 else self.settings.environment.frame_skip,
            outcome=_as_outcome(outcome),
            mode="combat",
            max_depth_px=self._depth,
            cleared=outcome == "clear",
            died=outcome == "death",
            grid_fine=base.grid_fine,
            grid_macro=base.grid_macro,
            entities=base.entities,
            entity_type=base.entity_type,
            entity_mask=base.entity_mask,
            entity_grid_pos=base.entity_grid_pos,
            wand_stats=base.wand_stats,
            wand_spells=base.wand_spells,
            wand_spell_charges=base.wand_spell_charges,
            items=base.items,
            item_material=base.item_material,
            player=player,
            workshop_spells=base.workshop_spells,
            workshop_spell_ids=base.workshop_spell_ids,
            workshop_perks=base.workshop_perks,
            workshop_perk_ids=base.workshop_perk_ids,
            owned_perks=base.owned_perks,
            privileged_state=base.privileged_state,
        )

    def _info(self, summary: EpisodeSummary | None) -> StepInfo:
        return StepInfo(
            mode=self._packet.mode,
            action_mask=self.decoder.mask(self._packet),
            privileged_state=self.encoder.privileged(self._packet),
            outcome=self._packet.outcome,
            episode=summary,
            frame=self._packet.frame,
            frame_delta=self._packet.frame_delta,
            scenario_name=self._scenario,
        )

    def _desync(self) -> _StepResult:
        summary = EpisodeSummary.from_packet(
            self._packet,
            episode_return=self._return,
            length=max(self._length, 1),
            desyncs=1,
        )
        info = StepInfo(
            mode="combat",
            action_mask=self.decoder.mask(self._packet),
            privileged_state=self.encoder.privileged(self._packet),
            outcome="desync",
            episode=summary,
            frame=self._packet.frame,
            frame_delta=self._packet.frame_delta,
            scenario_name=self._scenario,
        )
        encoded = self.encoder.encode(self._packet).tensors()
        return encoded, 0.0, False, True, info.mapping()


def _action_space() -> gymnasium.spaces.Dict:
    return gymnasium.spaces.Dict(
        {
            "combat": gymnasium.spaces.MultiDiscrete(list(NVEC)),
            "workshop": gymnasium.spaces.Discrete(299),
        },
    )


def _named(value: object) -> str | None:
    field = "name"
    label = getattr(value, field, None)
    if isinstance(label, str):
        return label
    return None


def _as_outcome(outcome: str) -> Outcome:
    if outcome == "death":
        return "death"
    if outcome == "clear":
        return "clear"
    if outcome == "timeout":
        return "timeout"
    if outcome == "desync":
        return "desync"
    return ""
