# 05 — Evaluation and MLflow tracking

Every training machine writes one MLflow run. Held-out promotion between curriculum stages reads that run, plus a frozen list of `(scenario, seed)` pairs, and decides with the same statistics on a laptop and on Rosie.

The command is always one word:

```bash
uv run noita-rl train
uv run noita-rl evaluate
uv run noita-rl record
```

`cli.py` accepts only `train`, `evaluate`, or `record`. Numbers, paths, and device names come from `Settings`, not from flags.

## Why MLflow sits behind Tracker

`Tracker` (`src/noita_rl/tracker.py`) is the only module that imports `mlflow` and opens a run. Evaluation, the agent, and the environment call `on_metrics`, `on_checkpoint`, and `log_artifact`. They never choose a tracking URI, an experiment name, or a run status.

That split keeps a paper table honest. A metric in the store was logged by one object, under the settings snapshot taken when the run opened. There is no second logger writing a private `runs/` folder with a different schema.

`Tracker(settings)` remembers `Settings`. Used as a context manager it:

1. Sets the tracking URI to `settings.tracker.tracking_uri` (default `sqlite:///mlflow.db`).
2. Sets the experiment to `settings.tracker.experiment` (default `noita-rl`).
3. Starts a run named `settings.run.name` (default `noita-rl`).
4. Logs flattened parameters, including `git_commit` from `git rev-parse HEAD` (`unknown` when git is unavailable). Each parameter value is truncated to 500 characters.
5. Writes `settings.json` (the full `model_dump_json`, indented) and uploads it as an artifact.

On the way out, the run is `FINISHED` when the body returns and `FAILED` when the body raises. `on_metrics(metrics, step)` calls `mlflow.log_metrics`. `on_checkpoint(path, step)` uploads the file under the artifact path `checkpoints`. `log_artifact(path, artifact_path)` uploads one file.

A reproducible record is therefore: run name and notes, the git commit, every settings field as a parameter, the `settings.json` artifact, numeric metrics at a step, checkpoints, evaluation JSON, and optional PNG frames.

## What an episode carries

`EpisodeSummary` (`src/noita_rl/environment/episode_summary.py`) is the terminal record both the environment and evaluation read. `mapping()` returns the dict that travels in `info["episode"]`.

| Field | Meaning |
|---|---|
| `episode_return` | Scalar return of the episode |
| `length` | Decision steps, at least 1 |
| `depth` | Max depth in pixels, finite and ≥ 0 |
| `kills` | Kill count, ≥ 0 |
| `desyncs` | Desync count, ≥ 0 |
| `hp_frac` | Remaining health fraction in `[0, 1]` |
| `gold` | Gold, ≥ 0 |
| `wand_tier` | Integer 0 through 4 |
| `lava_fire_death` | `outcome == "death"` and the player has a fire stain or stands on a lava or fire cell |
| `hm1_reached` | `cleared`, and the cell under the player is a portal, or the in-goal flag is set and `max_depth_px` ≥ 4096 |

`EpisodeSummary.from_packet` fills the last three fields from the observation packet. `wand_tier` is the count of present wands. `lava_fire_death` is true when `outcome == "death"` and either the fire stain is positive or the cell under the player is lava or fire. `hm1_reached` is true when `cleared` is true and either that cell is a portal or the in-goal flag is set with `max_depth_px` ≥ 4096.

## A held-out suite

`EvalSuite(name, pairs)` freezes a non-empty list of `(HeldScenario, seed)` pairs. `HeldScenario` carries `name`, `family`, `blueprint`, and `workshop`. Seeds are non-negative integers. A repeated `(name, seed)` is rejected.

`suite.version` is the first 16 hex characters of the SHA-256 of a newline-joined text. The first line is the suite name. Each later line is `name|family|blueprint|seed|flag`, where `flag` is `1` when `workshop` is true and `0` otherwise. The same pairs always hash the same way. Changing a seed, a blueprint, or the workshop flag changes the fingerprint. That fingerprint is what a paper should cite next to a table, because it names the exact held-out list.

`Evaluator(settings, tracker)` takes an `EvaluationSettings`. It checks that `settings.suite` is a non-empty string, `settings.episodes` is an int ≥ 1, `settings.video` is a bool, and `settings.seed` is a non-negative int.

`run(agent, env, suite)` walks the pairs in order. For each pair it calls `env.reset(seed=seed, options={"scenario": scenario})`, then `agent.predict(observation, deterministic=True, action_mask=mask)` until the episode ends. The action mask is `info["action_mask"]`. The outcome is `info["outcome"]` (`death`, `clear`, `timeout`, or `desync`). The episode dict is `info["episode"]`. When `info["scenario_name"]` is present it must equal the suite scenario name.

When `suite` is omitted, the evaluator rolls `settings.episodes` episodes with seeds `settings.seed`, `settings.seed + 1`, … and labels each episode with `info["scenario_name"]` as both name and family. The configured suite name must still match when a suite is passed. A single episode stops after 5000 steps.

The same suite and the same deterministic policy produce the same `EvalResult`. `Evaluator` logs these metrics at step 0:

| Metric | Value |
|---|---|
| `eval/bal_min` | Mean `BAL_min` |
| `eval/normalized_depth` | Mean normalized depth |
| `eval/normalized_power` | Mean normalized power |
| `eval/episode_return` | Mean return |
| `eval/depth` | Mean depth in pixels |
| `eval/desync_per_1k` | `1000 * total desyncs / total steps` |
| `eval/episodes` | Episode count |

It also uploads `eval_result.json` under the artifact path `eval`. The file records the suite name, the suite fingerprint, `desync_per_1k`, the mean `BAL_min`, and one row per episode (`scenario`, `family`, `seed`, `outcome`, `return`, `depth`, `bal_min`, `desyncs`).

## Statistics: the 95% interval

`Statistics(values)` summarizes a continuous sample. `Statistics.proportion(successes, trials)` summarizes a rate. Both store `n`, `mean`, `std` (sample standard deviation with divisor `n - 1`), `interval` (`ConfidenceInterval` with `lower` and `upper`), and `kind` (`"continuous"` or `"proportion"`).

Continuous intervals are Student-t, two-sided 95%. The critical value is the `0.975` quantile of a t distribution with `n - 1` degrees of freedom, obtained from the regularized incomplete beta function. The interval is

```text
mean ± t * std / sqrt(n)
```

A sample of size 1, or a sample whose standard deviation is 0, has `lower == upper == mean`. There is no resample count and no seed: the interval is a function of the numbers.

Rate intervals are Wilson score intervals with normal quantile `1.959963984540054`. Bounds are clipped to `[0, 1]`. A bound within `1e-12` of 0 or 1 is snapped to that endpoint, so a sample with zero events has lower bound 0 and a perfect sample has upper bound 1. The lower bound of a finite perfect sample stays strictly below 1. That is why two gates below do not use the Wilson bound.

`desync_per_1k` is not a `Statistics` object. It is `1000 * sum(desyncs) / sum(length)` over the suite.

## BAL_min

`BalancedReadiness` scores one `EpisodeSummary`.

```text
normalized_depth = clip(depth / 4096, 0, 1)
normalized_power = (
    clip(hp_frac, 0, 1)
    + clip(gold / 500, 0, 1)
    + clip(kills / 4, 0, 1)
    + clip(wand_tier / 4, 0, 1)
) / 4
BAL_min = min(normalized_depth, normalized_power)
```

`4096` px is the Holy Mountain 1 depth used when `hm1_reached` is inferred from depth. `500` gold, `4` kills, and wand tier `4` are the saturating references. Anything larger stays at 1. `hp_frac` is already required to lie in `[0, 1]`.

The minimum is the anti-speed-dive. An agent that reaches full depth with empty health, no gold, no kills, and no wands has `normalized_power` near 0, so `BAL_min` is near 0. An agent that is strong in a shallow room is limited by depth, so a short custom room cannot look like a finished Mines descent. Report both normalized terms next to `BAL_min` in a paper table: the binding term is the one equal to the minimum.

## Graduation gates

`Gate(stage)` accepts an int in `0..4`. `check(result)` returns a `GateDecision` with `stage`, `passed`, and `failures`. `passed` is true only when `failures` is empty. A rate that the suite did not measure (`None`) fails the gate that needs it.

| Stage | Pass condition |
|---|---|
| 0 Plumbing | `desync_per_1k == 0`, `replay_rms_px ≤ 8`, `sense_ms_p99 ≤ 2.5`. Missing probe values fail. Equality with 8 px and 2.5 ms passes. |
| 1 Locomotion and hazards | Wilson lower bound of the clear rate on families `locomotion` and `hazards` ≥ `0.90`. Wilson upper bound of `lava_fire_death` on family `hazards` < `0.05`. |
| 2 Digging and combat | Wilson lower bound of clears on family `digging` ≥ `0.80`. Wilson lower bound of clears on family `combat` ≥ `0.75`. |
| 3 Mini-mines and workshop | Wilson lower bound of `hm1_reached` on family `mines_chunks` ≥ `0.70`. Mean of `outcome == "clear"` on episodes with `workshop` true equals `1.0`. |
| 4 Real Mines | Wilson lower bound of `hm1_reached` on family `mines` ≥ `0.40`, and that lower bound is strictly greater than `scripted_hm1_rate` attached with `EvalResult.with_baseline`. A missing baseline fails. |

Stage 0 and the workshop rule use the point value, not the Wilson bound. A finite perfect sample never has a Wilson lower bound of exactly 1, and a finite zero-event sample never has a Wilson upper bound of exactly 0. Requiring those bounds would make a clean plumbing run and a legal workshop run impossible to promote.

`EvalResult.with_stage0(sense_ms_p99, replay_rms_px)` attaches the two Stage 0 measurements. They are published aggregates, not inferred from the episode list. A negative or non-finite probe is rejected there, so the gate only sees a missing value or a finite non-negative one.

Per-scenario and per-stage breakdowns (`by_scenario`, `by_stage`) each hold a clear rate and a `BAL_min` summary. Stage keys are `1` for `locomotion` and `hazards`, `2` for `digging` and `combat`, `3` for `mines_chunks`, `4` for `mines`, and `unknown` otherwise.

## Alerts

`AlertMonitor(tracker).check(metrics)` reads a `dict[str, float]` and returns `Alert` values. Each alert has `metric`, `value`, `threshold`, `fatal`, and `message`. Crossings are also logged as `alert/<metric>` = `1.0` at `train/step` when that key is present, otherwise at step 0.

| Key | Rule |
|---|---|
| `env/desync_per_1k` | `> 0` is fatal. `== 0` is quiet. Negative values are rejected. |
| `mod/sense_ms_p99` | `> 3.0`. `== 3.0` is quiet. |
| `act/echo_mismatch_rate` | `> 0.01`, and the value must lie in `[0, 1]`. `== 0.01` is quiet. |
| `policy/entropy` | `< 0.05` while `train/step` is present and `< 500000`. `== 0.05` and step `== 500000` are quiet. Missing `train/step` skips this rule. |
| `eval/bal_min` with `eval/normalized_depth` | Speed-dive when depth `≥ 0.75` and `BAL_min` `< 0.5`. Both keys are required. Values outside `[0, 1]` are rejected. |

The Stage 0 gate fails when `sense_ms_p99` is above 2.5 ms. The alert fires when `mod/sense_ms_p99` is above 3.0 ms. A measurement of 2.6 ms fails graduation and does not appear in the alert log.

## Video, replay, and the comparison table

`VideoRecorder(directory, tracker)` is used only when `evaluation.video` is true. `add` accepts a non-empty `uint8` array of shape `H×W×3`. Every frame in one recording has the same shape. Before Pillow writes the file, the recorder copies the frame with `numpy.ascontiguousarray`, so a sliced render buffer is encoded as the RGB image it shows. Frames are `frame_00000.png` onward, mode RGB, format PNG. `finish` writes `manifest.json` (`frames`, `height`, `width`) and uploads each file under `eval/video`. Finishing with no frames raises. If video was requested and `env.render()` returns nothing, evaluation raises. The recorder stores the three channels in the order `render()` returned them.

`ReplayChecker()` compares a human trace with a lockstep replay. `rms` and `accept` take any sequence of points. A point is a tuple, a list, or a one-dimensional NumPy array of length 2. Each coordinate may be a Python `int` or `float`, or a NumPy integer or floating scalar. `bool` and a NumPy boolean are rejected: `bool` is an integer subclass, and it is not a pixel. Non-finite coordinates are rejected. The window is 30 seconds at 60 Hz, so `samples` is 1800. `rms` is the root mean square of the Euclidean pixel error over that prefix. The traces must have equal length and must cover the window. Samples past the window are not scored, so a later divergence in a longer trace does not change `accept`. `accept` is true when the RMS is `≤ 8` px. An error of exactly 8 px passes.

`Dashboard(reader)` does not open a tracking server. `RunReader.search(experiment)` returns `RunSummary` rows (`run_id`, `name`, an immutable metric map). `compare(experiment, metric)` returns a table sorted by the metric descending, then by `run_id`. Values use six decimal places. Runs that lack the metric are listed after the ranked rows with the token `missing`, so a gap is not plotted as zero.

## A local store round trip

One check opens a real `Tracker` on `sqlite:///` pointed at a temporary database file. `Evaluator` logs parameters, `eval/bal_min`, `eval/desync_per_1k`, and, when video is on, the PNG frames and `manifest.json`. On that same open run the check calls `EvalResult.with_stage0` and logs the Stage 0 `Gate` decision. `Evaluator` itself does not log gates: the sense time and the replay error are not fields of an episode. The context manager then closes the run as `FINISHED`.

`MlflowClient` reads that run back. `Dashboard` still does not import MLflow. A reader whose `search` calls `MlflowClient.search_runs` builds the `RunSummary` rows, and `compare` ranks them. A deeper episode ranks above a shallower one, the six-decimal text matches the logged means, and a run that never wrote `eval/bal_min` is `missing`. The stored PNG pixel, `manifest.json`, `eval/eval_result.json`, the `git_commit` parameter, and `evaluation__video` equal to `True` match the run that was opened. Metric names that contain a slash come back with that slash.

## Commands for a paper table

Point the client at the same URI the run used.

```bash
export TRACKER__TRACKING_URI=sqlite:///mlflow.db
export TRACKER__EXPERIMENT=noita-rl
uv run noita-rl evaluate
```

Export runs with the same `mlflow` package `Tracker` imports:

```bash
uv run python - << 'PY'
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
frame = mlflow.search_runs(experiment_names=["noita-rl"])
keep = [
    "run_id",
    "tags.mlflow.runName",
    "params.git_commit",
    "metrics.eval/bal_min",
    "metrics.eval/normalized_depth",
    "metrics.eval/normalized_power",
    "metrics.eval/desync_per_1k",
    "metrics.eval/episodes",
]
frame.loc[:, [column for column in keep if column in frame.columns]].to_csv(
    "paper_runs.csv",
    index=False,
)
PY
```

Download the evaluation JSON and the settings snapshot for the appendix:

```bash
uv run python - << 'PY'
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.artifacts.download_artifacts(run_id="<run_id>", artifact_path="eval", dst_path="paper_artifacts")
mlflow.artifacts.download_artifacts(run_id="<run_id>", artifact_path="settings.json", dst_path="paper_artifacts")
PY
```

`eval/eval_result.json` is the per-episode table. `settings.json` is the exact configuration. The suite fingerprint inside the JSON is the held-out list those rows belong to.

Check the evaluation package before quoting a number:

```bash
uv run pytest tests/unit/noita_rl/evaluation
uv run ruff check --select ALL src/noita_rl/evaluation tests/unit/noita_rl/evaluation
uv run ruff format --check src/noita_rl/evaluation tests/unit/noita_rl/evaluation
uv run ty check src/noita_rl/evaluation tests/unit/noita_rl/evaluation
```

## What this chapter can prove

A laptop can prove the evaluation tests, the SQLite round trip above (`Tracker`, `Evaluator`, `VideoRecorder`, and `Gate`, then `MlflowClient`, then `Dashboard`), and a real execution of [`linux/rosie/train.sbatch`](../../linux/rosie/train.sbatch). That script check rejects `NUM_ENVS` values `0`, `08`, `65`, and `abc`, creates both `env_<i>` and `noita_rl_env_<i>` for every count from 1 through 64, deletes those trees from the `EXIT` trap on a dry-run exit and on an early rejection, and loads the exported container environment into `Settings()`.

`noita.exe` or a Rosie node is still required to prove that Xvfb, Wine, and the game actually start; that a missing `noita_rl_obs.bin` times out on a live channel; whether a live screenshot is RGB or BGR; the RMS of a human Mines trace; a measured Stage 0 sense p99; Singularity mounts and a Wine prefix on `/dev/shm`; and several jobs writing one shared MLflow store at once. The execution boundary for that node is [07 — Local to HPC](07-local-to-hpc-execution-boundary.md).
