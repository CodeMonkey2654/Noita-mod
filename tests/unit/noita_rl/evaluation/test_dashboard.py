# Copyright 2026 the Noita RL contributors.
"""Run comparison table."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import numpy as np
import numpy.typing as npt
import pytest
from mlflow.tracking import MlflowClient
from PIL import Image
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.agent.agent import Agent
from noita_rl.environment.environment import Environment
from noita_rl.evaluation.dashboard import Dashboard
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.evaluator import Evaluator
from noita_rl.evaluation.gate import REPLAY_RMS_PX, SENSE_MS_P99, Gate
from noita_rl.evaluation.held_scenario import HeldScenario
from noita_rl.evaluation.run_summary import RunSummary
from noita_rl.settings import EvaluationSettings, RunSettings, Settings, TrackerSettings
from noita_rl.tracker import Tracker

if TYPE_CHECKING:
    from collections.abc import Mapping

    from noita_rl.evaluation.eval_result import EvalResult

_METRIC = "eval/bal_min"
_EXPERIMENT = "roundtrip"
_DEEP = 4096.0
_SHALLOW = 0.0
_COLOR = 180
_SEED = 3
_MASK: dict[str, npt.NDArray[np.bool_]] = {"move": np.ones(1, dtype=np.bool_)}


class _Reader:
    def __init__(self, runs: tuple[RunSummary, ...]) -> None:
        self._runs = runs

    def search(self, experiment: str) -> tuple[RunSummary, ...]:
        check("expected", condition=(experiment == "noita-rl"))
        return self._runs


class _Store:
    """Read runs back from the sqlite store Tracker just wrote."""

    def __init__(self, uri: str) -> None:
        self._uri = uri

    def search(self, experiment: str) -> tuple[RunSummary, ...]:
        client = MlflowClient(tracking_uri=self._uri)
        found = client.get_experiment_by_name(experiment)
        if found is None:
            message = "experiment was not stored"
            raise AssertionError(message)
        rows: list[RunSummary] = []
        for run in client.search_runs([found.experiment_id]):
            label = run.info.run_name or run.info.run_id
            rows.append(
                RunSummary(
                    run_id=run.info.run_id,
                    name=label,
                    metrics=dict(run.data.metrics),
                ),
            )
        return tuple(rows)


class _Roll(Environment):
    """One clear step at a chosen depth, with one colored frame."""

    def __init__(self, depth: float) -> None:
        self.depth = depth

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, object]]:
        del seed, options
        return {}, self._record("")

    def step(
        self,
        action: Mapping[str, npt.NDArray[np.int64]],
    ) -> tuple[dict[str, npt.NDArray[np.generic]], float, bool, bool, dict[str, object]]:
        del action
        return {}, 0.0, True, False, self._record("clear")

    def render(self) -> npt.NDArray[np.uint8] | None:
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frame[..., 0] = _COLOR
        return frame

    def _record(self, outcome: str) -> dict[str, object]:
        episode: dict[str, object] | None = None
        if outcome:
            episode = {
                "episode_return": 1.0,
                "length": 1,
                "depth": self.depth,
                "kills": 0,
                "desyncs": 0,
                "hp_frac": 1.0,
                "gold": 0,
                "wand_tier": 0,
                "lava_fire_death": False,
                "hm1_reached": False,
            }
        return {
            "outcome": outcome,
            "episode": episode,
            "action_mask": _MASK,
            "scenario_name": "locomotion",
        }


class _Agent(Agent):
    def learn(self, total_steps: int) -> None:
        del total_steps

    def save(self, path: Path) -> None:
        del path

    def load(self, path: Path) -> None:
        del path

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        del observation, mask, deterministic, action_mask
        action = {"combat": np.zeros(1, dtype=np.int64), "workshop": np.zeros((), dtype=np.int64)}
        return action, np.zeros(1, dtype=np.float32)


def _settings(uri: str, name: str) -> Settings:
    return Settings(
        run=RunSettings(name=name),
        evaluation=EvaluationSettings(suite="held_out", episodes=1, video=True, seed=1),
        tracker=TrackerSettings(tracking_uri=uri, experiment=_EXPERIMENT),
    )


def _suite() -> EvalSuite:
    scenario = HeldScenario(name="locomotion", family="locomotion")
    return EvalSuite("held_out", [(scenario, _SEED)])


def _quiet() -> None:
    if mlflow.active_run() is not None:
        mlflow.end_run()


def _evaluate(uri: str, name: str, depth: float) -> tuple[EvalResult, str]:
    settings = _settings(uri, name)
    with Tracker(settings) as tracker:
        result = Evaluator(settings.evaluation, tracker).run(_Agent(), _Roll(depth), _suite())
        decision = Gate(0).check(result.with_stage0(SENSE_MS_P99, REPLAY_RMS_PX))
        check("expected", condition=(decision.passed))
        tracker.on_metrics(
            {"eval/gate_passed": float(decision.passed), "eval/gate_stage": float(decision.stage)},
            0,
        )
        return result, tracker.run_id


class TestDashboard:
    """Sort by metric, then run id, and keep missing runs visible."""

    def test_orders_values_and_lists_missing(self) -> None:
        """Higher values come first and a missing metric is not treated as zero."""
        runs = (
            RunSummary(run_id="b", name="second", metrics={_METRIC: 0.2}),
            RunSummary(run_id="a", name="first", metrics={_METRIC: 0.2}),
            RunSummary(run_id="c", name="none", metrics={}),
        )
        table = Dashboard(_Reader(runs)).compare("noita-rl", _METRIC)
        lines = table.strip().splitlines()
        check("expected", condition=(lines[3] == "a\tfirst\t0.200000"))
        check("expected", condition=(lines[4] == "b\tsecond\t0.200000"))
        check("expected", condition=(lines[5] == "c\tnone\tmissing"))

    def test_empty_experiment_is_only_a_header(self) -> None:
        """No runs still produce the column header."""
        table = Dashboard(_Reader(())).compare("noita-rl", _METRIC)
        check("expected", condition=(table.strip().splitlines()[-1] == "run_id\tname\tvalue"))

    def test_blank_metric_is_rejected(self) -> None:
        """A comparison needs an experiment and a metric."""
        with pytest.raises(ValueError, match="non-empty"):
            Dashboard(_Reader(())).compare("", _METRIC)


class TestMlflowRoundTrip:
    """Tracker writes a real store. Dashboard ranks what that store returns."""

    def test_logged_runs_rank_and_keep_their_artifacts(self, tmp_path: Path) -> None:
        """Params, BAL_min, the Stage 0 gate, and the PNG survive a closed run."""
        _quiet()
        store = tmp_path / "mlflow.db"
        uri = f"sqlite:///{store}"
        try:
            deep, deep_id = _evaluate(uri, "deep", _DEEP)
            shallow, _shallow_id = _evaluate(uri, "shallow", _SHALLOW)
            with Tracker(_settings(uri, "scratch")) as tracker:
                tracker.on_metrics({"eval/episodes": 1.0}, 0)
        finally:
            _quiet()
        check("expected", condition=(deep.bal_min.mean > shallow.bal_min.mean))
        table = Dashboard(_Store(uri)).compare(_EXPERIMENT, _METRIC)
        lines = table.strip().splitlines()
        check("expected", condition=(lines[0] == f"experiment={_EXPERIMENT}"))
        check("expected", condition=(lines[1] == f"metric={_METRIC}"))
        deep_row = _line(lines, "deep")
        shallow_row = _line(lines, "shallow")
        scratch_row = _line(lines, "scratch")
        check("expected", condition=(lines.index(deep_row) < lines.index(shallow_row)))
        check("expected", condition=(lines.index(shallow_row) < lines.index(scratch_row)))
        check("expected", condition=(deep_row.endswith(f"\tdeep\t{deep.bal_min.mean:.6f}")))
        shallow_text = f"\tshallow\t{shallow.bal_min.mean:.6f}"
        check("expected", condition=(shallow_row.endswith(shallow_text)))
        check("expected", condition=(scratch_row.endswith("\tscratch\tmissing")))
        client = MlflowClient(tracking_uri=uri)
        stored = client.get_run(deep_id)
        check("expected", condition=(stored.info.status == "FINISHED"))
        check("expected", condition=("git_commit" in stored.data.params))
        check("expected", condition=(stored.data.params["evaluation__video"] == "True"))
        check("expected", condition=(math.isclose(stored.data.metrics[_METRIC], deep.bal_min.mean)))
        check("expected", condition=(stored.data.metrics["eval/gate_passed"] == 1.0))
        check("expected", condition=(stored.data.metrics["eval/desync_per_1k"] == 0.0))
        video = client.download_artifacts(deep_id, "eval/video", dst_path=str(tmp_path / "out"))
        frame = next(Path(video).rglob("frame_00000.png"))
        image = np.asarray(Image.open(frame))
        check("expected", condition=(int(image[0, 0, 0]) == _COLOR))
        check("expected", condition=(next(Path(video).rglob("manifest.json")).is_file()))
        payload = client.download_artifacts(
            deep_id,
            "eval/eval_result.json",
            dst_path=str(tmp_path),
        )
        check("expected", condition=(Path(payload).is_file()))


def _line(lines: list[str], name: str) -> str:
    matches = [line for line in lines if f"\t{name}\t" in line]
    check("expected", condition=(len(matches) == 1))
    return matches[0]
