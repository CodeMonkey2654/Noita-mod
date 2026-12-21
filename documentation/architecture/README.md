# Architecture

These chapters describe the package in `src/noita_rl/` as it runs today. The research argument is in [../research/README.md](../research/README.md). The methods narrative is in [../paper/methods-and-system-overview.md](../paper/methods-and-system-overview.md).

| Chapter | What it covers |
|---|---|
| [01 — Modules](01-module-boundaries-and-dependencies.md) | How `cli`, `worker`, `environment`, `agent`, `evaluation`, and `tracker` depend on one another. |
| [02 — Settings and the composition root](02-composition-root-and-typed-settings.md) | `Settings`, environment variables, and `Worker`. |
| [03 — Environment and the lockstep frame](03-environment-port-and-noita-ipc-adapter.md) | The 19,454-byte `NRCH` frame, `noita_rl_act.txt`, masks, rewards, and rooms. |
| [04 — The PPO agent](04-pytorch-ppo-agent-architecture.md) | Encoders, GRU, policies, privileged value heads, and the update. |
| [05 — Evaluation and MLflow](05-evaluation-and-mlflow-tracking.md) | `Tracker`, held-out scoring, `BAL_min`, and gates. |
| [06 — Tests](06-testing-pyramid-and-invariants.md) | What the unit tests lock, and how `ruff` and `ty` are run. |
| [07 — From a laptop to Rosie](07-local-to-hpc-execution-boundary.md) | Mac, Windows, and the cluster job. |
| [08 — Seams](08-hierarchical-and-researcher-extension-seams.md) | Where a later idea plugs in without a second training stack. |

Chapters 05 and 07, and the Rosie runbook at [../../linux/rosie/README.md](../../linux/rosie/README.md), are the operational half of the writeup. The other chapters assume you will read those for metrics names, artifact layout, and the batch script.
