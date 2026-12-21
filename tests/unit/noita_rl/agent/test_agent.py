# Copyright 2026 the Noita RL contributors.
"""Shared policy interface."""

from __future__ import annotations

from noita_rl.agent.agent import Agent
from noita_rl.agent.random_agent import RandomAgent

from .support import agent_settings, check, same


class TestAgent:
    """The interface is implemented by the baselines and cannot be constructed."""

    def test_random_agent_is_an_agent(self) -> None:
        """The uniform baseline satisfies the policy interface."""
        check(isinstance(RandomAgent(agent_settings()), Agent), "baseline is not an agent")

    def test_interface_cannot_be_constructed(self) -> None:
        """The abstract policy cannot be instantiated."""
        same(
            Agent.__abstractmethods__,
            frozenset({"learn", "predict", "save", "load"}),
        )
