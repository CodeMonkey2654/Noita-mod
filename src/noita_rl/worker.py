# Copyright 2026 the Noita RL contributors.
"""Composition root. Constructors are wired here and nowhere else."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.agent.actor_critic import ActorCritic
from noita_rl.agent.ppo_agent import PPOAgent
from noita_rl.environment.environment import Environment
from noita_rl.environment.noita_environment import NoitaEnvironment
from noita_rl.environment.vector_environment import VectorEnvironment
from noita_rl.evaluation.evaluator import Evaluator
from noita_rl.tracker import Tracker

if TYPE_CHECKING:
    from noita_rl.settings import Settings


class Worker:
    """Build the vector environment, then train, evaluate, or record."""

    def __init__(self, settings: Settings) -> None:
        """Store the settings passed to every concrete constructor."""
        self.settings = settings

    def run(self, command: str) -> None:
        """Run `train`, `evaluate`, or `record`."""
        if command not in {"train", "evaluate", "record"}:
            message = "command must be train, evaluate, or record"
            raise ValueError(message)
        envs = self._environments()
        try:
            with Tracker(self.settings) as tracker:
                if command == "record":
                    self._record(envs, tracker)
                    return
                self._with_agent(envs, tracker, command)
        finally:
            envs.close()

    def _environments(self) -> VectorEnvironment:
        kind = self.settings.environment.kind
        count = self.settings.environment.n_envs
        if kind == "toy":
            built = [Environment(self.settings, index=index) for index in range(count)]
        elif kind == "noita":
            built = [NoitaEnvironment(self.settings, index=index) for index in range(count)]
        else:
            message = f"unknown environment kind {kind}"
            raise ValueError(message)
        return VectorEnvironment(built)

    def _with_agent(self, envs: VectorEnvironment, tracker: Tracker, command: str) -> None:
        settings = self.settings.agent
        model = ActorCritic(envs.observation_space, settings)
        agent = PPOAgent(envs, model, tracker, settings)
        if command == "train":
            agent.learn(self.settings.run.total_steps)
            return
        Evaluator(self.settings.evaluation, tracker).run(agent, envs.environments[0])

    def _record(self, envs: VectorEnvironment, tracker: Tracker) -> None:
        env = envs.environments[0]
        _observation, info = env.reset(seed=self.settings.run.seed)
        steps = 0
        done = False
        while not done and steps < self.settings.environment.max_steps:
            _observation, _reward, terminated, truncated, info = env.step(env.neutral_action())
            done = terminated or truncated
            steps += 1
        frame = info.get("frame")
        frame_number = frame if isinstance(frame, int) else 0
        tracker.on_metrics(
            {"record/steps": float(steps), "record/frame": float(frame_number)},
            steps,
        )
