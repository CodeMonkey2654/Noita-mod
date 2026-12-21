# Copyright 2026 the Noita RL contributors.
"""Episode summaries are measured from the packet."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from noita_rl.environment.environment import Environment
from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.environment.observation_encoder import P_GOAL, P_HP, P_STAIN
from noita_rl.environment.packet import Packet
from noita_rl.evaluation.evaluator import _read_episode
from noita_rl.settings import EnvironmentSettings, Settings

_LAVA = 12
_PORTAL = 20
_PLAYER_ROW = 20
_PLAYER_COL = 32
_HM1_DEPTH = 4096


def test_terminal_info_feeds_evaluation() -> None:
    """A finished toy episode is a summary evaluation can read."""
    settings = Settings(_env_file=None, environment=EnvironmentSettings(max_steps=1))
    env = Environment(settings)
    env.reset(seed=0)
    _observation, _reward, _terminated, truncated, info = env.step(env.neutral_action())
    assert truncated
    episode = info["episode"]
    assert isinstance(episode, dict)
    read = _read_episode(episode)
    assert read.depth == episode["depth"]
    assert read.hp_frac == episode["hp_frac"]
    assert read.gold == episode["gold"]
    assert read.kills == episode["kills"]
    assert read.wand_tier == episode["wand_tier"]
    assert read.lava_fire_death is episode["lava_fire_death"]
    assert read.hm1_reached is episode["hm1_reached"]


def test_wand_tier_lava_death_and_hm1_come_from_the_packet() -> None:
    """Present wands, a lava death, and a deep portal are measured, not assumed."""
    base = Packet.zeros()
    wands = np.array(base.wand_stats, copy=True)
    wands[0, 0] = np.float32(1)
    wands[2, 0] = np.float32(1)
    player = np.array(base.player, copy=True)
    hp_frac = 0.25
    kills = 2
    gold = 40
    player[P_HP] = np.float32(hp_frac)
    player[P_STAIN] = np.float32(1)
    player[P_GOAL + 4] = np.float32(1)
    grid = np.array(base.grid_fine, copy=True)
    grid[_PLAYER_ROW, _PLAYER_COL] = np.uint8(_LAVA)
    died = replace(
        base,
        outcome="death",
        died=True,
        kills=kills,
        gold=gold,
        max_depth_px=80,
        wand_stats=wands,
        player=player,
        grid_fine=grid,
    )
    summary = EpisodeSummary.from_packet(died, episode_return=1.5, length=3, desyncs=0)
    assert summary.wand_tier == int(np.count_nonzero(wands[:, 0] > 0))
    assert summary.lava_fire_death is True
    assert summary.hm1_reached is False
    assert summary.hp_frac == hp_frac
    assert summary.kills == kills
    assert summary.gold == gold

    portal = np.array(base.grid_fine, copy=True)
    portal[_PLAYER_ROW, _PLAYER_COL] = np.uint8(_PORTAL)
    reached = replace(
        base,
        outcome="clear",
        cleared=True,
        max_depth_px=_HM1_DEPTH,
        player=player,
        grid_fine=portal,
        wand_stats=wands,
    )
    holy = EpisodeSummary.from_packet(reached, episode_return=5.0, length=4, desyncs=0)
    assert holy.hm1_reached is True
    assert holy.lava_fire_death is False
