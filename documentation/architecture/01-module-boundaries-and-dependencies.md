# Modules and how they depend on each other

The process has one front door. `noita_rl.cli:main` accepts `train`, `evaluate`, or `record`, builds `Settings()` from the environment, and hands that object to `Worker`. Nothing else reads `sys.argv`. `Worker` is the only place that chooses concrete classes: a toy `Environment` or a `NoitaEnvironment`, a `VectorEnvironment` around them, an `ActorCritic`, a `PPOAgent`, an `Evaluator`, and a `Tracker`.

## What each package owns

`noita_rl.settings` is a pydantic settings tree. `noita_rl.worker` and `noita_rl.cli` are the composition root. `noita_rl.tracker` is the only module that imports MLflow. The evaluation package calls `on_metrics`, `on_checkpoint`, and `log_artifact`. It does not choose a tracking URI.

`noita_rl.environment` owns the frame codec, the Gymnasium spaces, the action mask, the file channel, the reward, and both simulators. `Environment` is the deterministic stand-in. `NoitaEnvironment` subclasses it, opens a `FileChannel`, and exchanges one command per step with a live game. `VectorEnvironment` stacks several of those environments and does not invent a second observation schema. The unbatched space stays the space of one environment.

`noita_rl.agent` owns the network and the update. `ActorCritic` is the module. `PPOAgent` owns the rollout buffer, Adam, and the hidden state carried by `predict`. `Observation` is the batched actor tensor bundle. It has no privileged field. `StepInfo`, parsed from the environment info dict, is where `privileged_state` and the action mask enter the agent.

`noita_rl.evaluation` scores finished episodes. `BalancedReadiness` computes `BAL_min`. `Statistics` builds means and 95% intervals. `Gate` applies one stage's cutoffs. `Evaluator` rolls a deterministic policy through a held-out suite. The operational detail of that suite, the MLflow keys, and the Rosie job are in the [evaluation chapter](05-evaluation-and-mlflow-tracking.md) and the [execution chapter](07-local-to-hpc-execution-boundary.md).

## Which way the imports point

The agent may read environment constants: action widths, material properties, spell and entity content tables, and the player-vector indexes. It may not import MLflow, and it may not import Stable-Baselines3. Those rules are executed by `tests/unit/noita_rl/agent/test_invariants.py`, which also requires each agent module to expose at most one public class whose name matches the file.

The environment does not import the agent. The tracker does not import the agent or the environment. Evaluation imports episode summaries and the agent only through the `Agent` protocol's `predict` and `load`.

A second cluster of modules still lives under `src/noita_rl/` for the in-game editor and the screen-level tools: `env.py`, `train.py`, `evaluate.py`, `agents/`, `platform/`, `telemetry/`. `pyproject.toml` excludes that cluster from `ruff` and `ty`. The training path this architecture describes is `noita-rl`, `Worker`, and the packages above. New learning code belongs there.

## A step, as the objects see it

`PPOAgent.learn` resets the vector environment once, then loops. Each iteration builds an `ActRequest` from the observation, the GRU state, the masks, and the privileged vector. `ActorCritic.act` returns both actions. The vector environment unpacks a row of seven combat integers and one workshop integer into each simulator. The simulator's `ActionDecoder` turns that row into a `Command`. The toy environment applies it locally. `NoitaEnvironment` writes it through `FileChannel` and decodes the frame that comes back. The info dict carries the mask and the privileged vector for the next decision. The transition stores the observation the policy saw, not the privileged vector inside that observation.

When the buffer is full, or the step budget is exhausted, the agent bootstraps a value on the following observation, runs generalized advantage estimation, and updates on contiguous sequences. `Tracker` receives the averaged losses. Checkpoints are whatever `PPOAgent.save` writes and `Tracker.on_checkpoint` uploads. The evaluation chapter describes that record.
