# Copyright 2026 the Noita RL contributors.
"""Step metadata. Privileged state stays here, never in the actor observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from noita_rl.environment.action_mask import ActionMask
    from noita_rl.environment.episode_summary import EpisodeSummary
    from noita_rl.environment.packet import Mode, Outcome


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StepInfo:
    """Typed record published to evaluation as a dict."""

    mode: Mode
    action_mask: ActionMask
    privileged_state: npt.NDArray[np.float32]
    outcome: Outcome
    episode: EpisodeSummary | None
    frame: int
    frame_delta: int
    scenario_name: str

    def mapping(self) -> dict[str, object]:
        """Return the dict Track D's evaluator indexes."""
        episode = None if self.episode is None else self.episode.mapping()
        return {
            "mode": self.mode,
            "action_mask": self.action_mask.mapping(),
            "privileged_state": self.privileged_state,
            "outcome": self.outcome,
            "episode": episode,
            "frame": self.frame,
            "frame_delta": self.frame_delta,
            "scenario_name": self.scenario_name,
        }
