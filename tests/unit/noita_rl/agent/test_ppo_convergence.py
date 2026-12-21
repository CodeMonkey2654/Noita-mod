# Copyright 2026 the Noita RL contributors.
"""A short delayed-cue task that only a recurrent policy can solve."""

from __future__ import annotations

import gc
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from gymnasium import spaces

from noita_rl.agent.actor_critic import ActorCritic
from noita_rl.agent.ppo_agent import PPOAgent
from noita_rl.agent.random_agent import RandomAgent
from noita_rl.environment.action import NVEC
from noita_rl.settings import AgentSettings

from .support import check

if TYPE_CHECKING:
    from collections.abc import Mapping

_ENVS = 16
_HORIZON = 4
_UPDATES = 18
_SHOW = 0
_WAIT = 1
_MOVE = 2
_SHOP = 3
_IDLE = 0
_LOW = 1
_HIGH = 2
_WORKSHOP = 4
_PRIVILEGED = 4
_PLAYER = 64
_EVAL_EPISODES = 32
_POSITIVE = 1.0
_NEGATIVE = -1.0
_GAIN = 0.8
_KL_FLOOR = -0.05
_KL_CEILING = 0.5
_CLIP_CEILING = 0.95
_TENSOR_BUDGET = 400


def _space() -> spaces.Dict:
    return spaces.Dict(
        {
            "grid_fine": spaces.Box(0, 1, (8, 8), dtype=np.uint8),
            "grid_macro": spaces.Box(0, 1, (2, 4, 4), dtype=np.uint8),
            "entities": spaces.Box(-1, 1, (2, 4), dtype=np.float32),
            "entity_type": spaces.Box(0, 3, (2,), dtype=np.int64),
            "entity_mask": spaces.Box(0, 1, (2,), dtype=np.uint8),
            "entity_grid_pos": spaces.Box(-1, 1, (2, 2), dtype=np.float32),
            "wand_stats": spaces.Box(-1, 1, (1, 4), dtype=np.float32),
            "wand_spells": spaces.Box(0, 3, (1, 4), dtype=np.int64),
            "wand_spell_charges": spaces.Box(-1, 1, (1, 4), dtype=np.float32),
            "items": spaces.Box(-1, 1, (1, 4), dtype=np.float32),
            "item_material": spaces.Box(0, 3, (1,), dtype=np.int64),
            "player": spaces.Box(-1, 1, (_PLAYER,), dtype=np.float32),
            "biome_id": spaces.Box(0, 3, (), dtype=np.int64),
            "workshop_spells": spaces.Box(-1, 1, (1, 4), dtype=np.float32),
            "workshop_spell_ids": spaces.Box(0, 3, (1,), dtype=np.int64),
            "workshop_perks": spaces.Box(-1, 1, (1, 4), dtype=np.float32),
            "workshop_perk_ids": spaces.Box(0, 3, (1,), dtype=np.int64),
            "owned_perks": spaces.Box(0, 1, (4,), dtype=np.uint8),
        },
    )


def _settings() -> AgentSettings:
    return AgentSettings(
        learning_rate=1.0e-3,
        clip_range=0.2,
        entropy_coef=0.01,
        rollout_steps=_HORIZON,
        sequence_length=_HORIZON,
        ppo_epochs=3,
        gamma_combat=0.99,
        gamma_workshop=0.99,
        gae_lambda=0.95,
        device="cpu",
        aim_conditioning=True,
        auxiliary=False,
        privileged_dim=_PRIVILEGED,
        workshop_actions=_WORKSHOP,
    )


def _blank(space: spaces.Dict, count: int) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for key, leaf in space.spaces.items():
        if not isinstance(leaf, spaces.Box):
            message = f"{key} must be a Box"
            raise TypeError(message)
        arrays[key] = np.zeros((count, *leaf.shape), dtype=leaf.dtype)
    return arrays


def _neutral(width: int) -> np.ndarray:
    row = np.zeros(width, dtype=np.bool_)
    row[0] = True
    return row


class CueEnvironment:
    """Show a sign, hide it, then pay the agent for repeating it."""

    def __init__(self, count: int, space: spaces.Dict) -> None:
        """Start every room at the reveal step."""
        self.n_envs = count
        self.observation_space = space
        self.history: list[float] = []
        self._t = 0
        self._cue = np.ones(count, dtype=np.float32)
        self._returns = np.zeros(count, dtype=np.float64)
        self._spawn(0)

    def reset(
        self,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, np.ndarray], tuple[dict[str, object], ...]]:
        """Reveal a fresh balanced set of cues."""
        del seed
        self._t = 0
        self._returns[:] = 0
        self._spawn(0)
        return self._observe(), self._infos(None)

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[dict[str, object], ...],
    ]:
        """Advance one phase. The shop step ends the episode and reveals the next cue."""
        phase = self._t
        reward = self._score(phase, action)
        self._returns += reward
        finished: np.ndarray | None = None
        terminated = np.zeros(self.n_envs, dtype=np.bool_)
        if phase == _SHOP:
            terminated[:] = True
            finished = self._returns.copy()
            self.history.extend(float(value) for value in finished)
            self._returns[:] = 0
            self._spawn(1)
        else:
            self._t += 1
        truncated = np.zeros(self.n_envs, dtype=np.bool_)
        observed = self._observe()
        infos = self._infos(finished)
        return observed, reward.astype(np.float32), terminated, truncated, infos

    def _spawn(self, generation: int) -> None:
        self._t = 0
        signs = np.where(np.arange(self.n_envs) % 2 == 0, _POSITIVE, _NEGATIVE)
        if generation % 2 == 1:
            signs = -signs
        self._cue = signs.astype(np.float32)
        del generation

    def _score(self, phase: int, action: np.ndarray) -> np.ndarray:
        reward = np.zeros(self.n_envs, dtype=np.float64)
        correct = np.where(self._cue > 0, _HIGH, _LOW)
        if phase == _MOVE:
            reward = np.where(action[:, 0] == correct, _POSITIVE, _NEGATIVE)
        if phase == _SHOP:
            reward = np.where(action[:, -1] == correct, _POSITIVE, _NEGATIVE)
        return reward

    def _observe(self) -> dict[str, np.ndarray]:
        arrays = _blank(self.observation_space, self.n_envs)
        if self._t == _SHOW:
            arrays["player"][:] = self._cue[:, None]
        return arrays

    def _infos(self, finished: np.ndarray | None) -> tuple[dict[str, object], ...]:
        return tuple(self._info(index, finished) for index in range(self.n_envs))

    def _info(self, index: int, finished: np.ndarray | None) -> dict[str, object]:
        info: dict[str, object] = {
            "mode": "workshop" if self._t == _SHOP else "combat",
            "outcome": "",
            "action_mask": self._mask(),
            "privileged_state": self._privileged(index),
        }
        if finished is not None:
            info["episode"] = {
                "episode_return": float(finished[index]),
                "length": _HORIZON,
                "depth": 0.0,
                "kills": 0,
                "desyncs": 0,
                "hp_frac": 1.0,
                "gold": 0,
                "wand_tier": 0,
                "lava_fire_death": False,
                "hm1_reached": False,
            }
        return info

    def _privileged(self, index: int) -> np.ndarray:
        cue = float(self._cue[index])
        vector = np.zeros(_PRIVILEGED, dtype=np.float32)
        vector[0] = cue
        vector[1] = 1.0 if cue > 0 else 0.0
        vector[2] = vector[1]
        vector[3] = 1.0
        return vector

    def _mask(self) -> dict[str, np.ndarray]:
        move = _neutral(NVEC[0])
        workshop = _neutral(_WORKSHOP)
        if self._t == _MOVE:
            move[:] = False
            move[_LOW] = True
            move[_HIGH] = True
        if self._t == _SHOP:
            workshop[:] = False
            workshop[_LOW] = True
            workshop[_HIGH] = True
        masks = {
            name: _neutral(width)
            for name, width in zip(
                ("move", "vertical", "aim_angle", "aim_radius", "fire", "alt", "wand"),
                NVEC,
                strict=True,
            )
        }
        masks["move"] = move
        masks["workshop"] = workshop
        return masks


class _Ledger:
    """Records metrics and how many tensors are still alive after each update."""

    def __init__(self) -> None:
        """Start with empty books."""
        self.metrics: list[dict[str, float]] = []
        self.counts: list[int] = []

    def on_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Remember one update."""
        del step
        self.metrics.append(metrics)
        gc.collect()
        self.counts.append(_tensor_count())

    def on_checkpoint(self, path: object, step: int) -> None:
        """Ignore checkpoints. This run does not save."""
        del path, step


def _tensor_count() -> int:
    total = 0
    for obj in gc.get_objects():
        if type(obj) is torch.Tensor:
            total += 1
    return total


def _one_update(device: str) -> None:
    settings = AgentSettings(
        learning_rate=1.0e-3,
        rollout_steps=_HORIZON,
        sequence_length=_HORIZON,
        ppo_epochs=1,
        device=device,
        auxiliary=False,
        privileged_dim=_PRIVILEGED,
        workshop_actions=_WORKSHOP,
    )
    space = _space()
    env = CueEnvironment(2, space)
    ledger = _Ledger()
    agent = PPOAgent(env, ActorCritic(space, settings), ledger, settings)
    agent.learn(2 * _HORIZON)
    check(len(ledger.metrics) == 1, "the smoke update did not run")
    check(bool(np.isfinite(ledger.metrics[0]["train/loss"])), "smoke loss is not finite")


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _random_return(space: spaces.Dict, settings: AgentSettings) -> float:
    env = CueEnvironment(1, space)
    agent = RandomAgent(settings, seed=1)
    observation, infos = env.reset()
    while len(env.history) < _EVAL_EPISODES:
        single = {key: value[0] for key, value in observation.items()}
        action, _hidden = agent.predict(single, deterministic=False, action_mask=_rows(infos[0]))
        packed = np.concatenate(
            [np.asarray(action["combat"], dtype=np.int64), np.atleast_1d(action["workshop"])],
        )
        observation, _reward, _done, _cut, infos = env.step(packed.reshape(1, -1))
    return _mean(env.history[:_EVAL_EPISODES])


def _greedy_return(space: spaces.Dict, agent: PPOAgent) -> float:
    env = CueEnvironment(1, space)
    observation, infos = env.reset()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "policy.pt"
        agent.save(path)
        while len(env.history) < _EVAL_EPISODES:
            single = {key: value[0] for key, value in observation.items()}
            action, hidden = agent.predict(single, deterministic=True, action_mask=_rows(infos[0]))
            check(isinstance(hidden, np.ndarray), "predict returned a live tensor")
            packed = np.concatenate(
                [np.asarray(action["combat"], dtype=np.int64), np.atleast_1d(action["workshop"])],
            )
            observation, _reward, done, _cut, infos = env.step(packed.reshape(1, -1))
            if bool(np.asarray(done)[0]):
                agent.load(path)
    return _mean(env.history[:_EVAL_EPISODES])


def _rows(info: Mapping[str, object]) -> dict[str, np.ndarray]:
    raw = info.get("action_mask")
    if not isinstance(raw, dict):
        message = "action mask missing"
        raise TypeError(message)
    rows: dict[str, np.ndarray] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, np.ndarray):
            message = "action mask rows must be named arrays"
            raise TypeError(message)
        rows[key] = value
    return rows


class TestPpoConvergence:
    """The GRU policy has to remember a cue that the current frame no longer shows."""

    def test_decision_frame_hides_the_cue(self) -> None:
        """A memoryless function of the decision frame cannot tell the two cues apart."""
        env = CueEnvironment(2, _space())
        revealed, _infos = env.reset()
        check(float(revealed["player"][0, 0]) == _POSITIVE, "positive cue missing")
        check(float(revealed["player"][1, 0]) == _NEGATIVE, "negative cue missing")
        action = np.zeros((2, len(NVEC) + 1), dtype=np.int64)
        _waiting, _reward, _done, _cut, _waiting_infos = env.step(action)
        shown, _reward, _done, _cut, _shown_infos = env.step(action)
        check(bool(np.all(shown["player"] == 0)), "the decision frame still shows the cue")
        check(
            bool(np.array_equal(shown["player"][0], shown["player"][1])),
            "the two cues still look different",
        )

    def test_policy_learns_the_delayed_cue(self) -> None:
        """Multi-update PPO beats chance and keeps KL, clip fraction, and value fit finite."""
        torch.manual_seed(0)
        space = _space()
        settings = _settings()
        env = CueEnvironment(_ENVS, space)
        model = ActorCritic(space, settings)
        ledger = _Ledger()
        agent = PPOAgent(env, model, ledger, settings)
        agent.learn(_ENVS * _HORIZON * _UPDATES)
        trained = _mean(env.history[-_EVAL_EPISODES:])
        opening = _mean(env.history[:_EVAL_EPISODES])
        chance = _random_return(space, settings)
        greedy = _greedy_return(space, agent)
        check(trained > opening + _GAIN, f"training return {trained} did not beat {opening}")
        check(greedy > chance + _GAIN, f"greedy return {greedy} did not beat random {chance}")
        check(greedy > 1.0, f"greedy return {greedy} is too close to chance")
        self._health(ledger)
        self._memory_stays_flat(ledger)

    def _health(self, ledger: _Ledger) -> None:
        check(len(ledger.metrics) >= _UPDATES, "missing updates")
        keys = ("train/approx_kl", "train/clip_fraction", "train/explained_variance", "train/loss")
        for row in ledger.metrics:
            for key in keys:
                check(np.isfinite(row[key]), f"{key} is not finite")
        late = ledger.metrics[-5:]
        early = ledger.metrics[:5]
        kl = _mean([row["train/approx_kl"] for row in late])
        clip = _mean([row["train/clip_fraction"] for row in late])
        early_fit = _mean([row["train/explained_variance"] for row in early])
        late_fit = _mean([row["train/explained_variance"] for row in late])
        check(_KL_FLOOR < kl < _KL_CEILING, f"approx KL {kl} is degenerate")
        check(0.0 <= clip < _CLIP_CEILING, f"clip fraction {clip} collapsed")
        check(late_fit > early_fit, f"explained variance {early_fit} -> {late_fit} did not improve")

    def _memory_stays_flat(self, ledger: _Ledger) -> None:
        check(len(ledger.counts) >= _UPDATES, "missing tensor counts")
        growth = ledger.counts[-1] - ledger.counts[2]
        check(growth < _TENSOR_BUDGET, f"tensor count grew by {growth}")

    def test_one_update_stays_finite_on_mps_or_cpu(self) -> None:
        """One real update runs on MPS when the Mac has it, otherwise on CPU."""
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        _one_update(device)
