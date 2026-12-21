# Copyright 2026 the Noita RL contributors.
"""Combat reward. Workshop steps pay only the time cost."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.environment.observation_encoder import P_HP

if TYPE_CHECKING:
    from noita_rl.environment.packet import Packet
    from noita_rl.settings import CurriculumSettings

# Wire damage_taken is centi of displayed HP. 100 displayed HP is one bar.
_CENTI = 100.0
_BAR = 100.0


class RewardCalculator:
    """Score the change between two packets."""

    def __init__(self, settings: CurriculumSettings) -> None:
        """Store the reward weights."""
        self.settings = settings

    def compute(self, previous: Packet, current: Packet) -> float:
        """Return the reward for one transition."""
        reward = -self.settings.step_cost
        if current.mode == "workshop":
            return reward
        reward += self._depth(previous, current)
        if current.cleared and not previous.cleared:
            reward += self.settings.clear_bonus
        kills = current.kills - previous.kills
        if kills > 0:
            reward += kills * self.settings.kill_bonus
        dealt = max(0.0, current.damage_dealt - previous.damage_dealt)
        reward += min(self.settings.damage_cap, self.settings.damage_dealt_coef * dealt)
        lost, healed = _hp_change(previous, current)
        reward -= self.settings.damage_taken_coef * lost
        reward += self.settings.heal_coef * healed
        if current.died and not previous.died:
            reward -= self.settings.death_penalty
        return reward

    def _depth(self, previous: Packet, current: Packet) -> float:
        """Award new depth bands. A new room starts a fresh watermark."""
        if _restarted(previous, current):
            return 0.0
        band = self.settings.depth_band_px
        if band <= 0:
            return 0.0
        gained = current.max_depth_px // band - previous.max_depth_px // band
        if gained <= 0:
            return 0.0
        return float(gained)


def _restarted(previous: Packet, current: Packet) -> bool:
    """Treat a lower frame counter as a new room."""
    return current.frame < previous.frame


def _hp_change(previous: Packet, current: Packet) -> tuple[float, float]:
    """Loss and healing as fractions of one displayed 100 HP bar."""
    centi = max(0.0, current.damage_taken - previous.damage_taken)
    from_wire = (centi / _CENTI) / _BAR
    before = float(previous.player[P_HP])
    after = float(current.player[P_HP])
    from_player = max(0.0, before - after)
    lost = max(from_wire, from_player)
    healed = 0.0 if lost > 0.0 else max(0.0, after - before)
    return lost, healed
