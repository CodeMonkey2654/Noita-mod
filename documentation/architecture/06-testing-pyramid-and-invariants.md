# Tests, linters, and the contracts they lock

The checks that guard this package are ordinary and local. From the repository root:

```bash
uv run ruff check --select ALL
uv run ty check
uv run pytest
```

`pyproject.toml` selects every ruff rule and then ignores a short list of formatter conflicts. `ty` typechecks the training packages at Python 3.11. Both tools skip the screen-level modules (`env.py`, `train.py`, `agents/`, `platform/`, `telemetry/`, and the matching `tests/test_*.py` files), which predate this package and are excluded on purpose. `pytest` is configured with `-m 'not game'`, so a run does not launch Noita. A test marked `game` is the one that needs a local install.

## How the tests are laid out

`tests/unit/noita_rl/` mirrors the package. Every module in `src/noita_rl/agent/` has a `test_` sibling, and `test_invariants.py` fails if that sibling is missing, if a module imports MLflow or Stable-Baselines3, if it uses `Any`, or if it grows a second public class. The environment and evaluation packages follow the same mirror.

The frame tests live in `tests/unit/noita_rl/environment/test_packet.py`, with Lua fixtures under `tests/data/packet/`. They round-trip the 19,454-byte buffer, the CRC, and the field ranges. A Lua packer and the Python codec have to agree before a live game is involved.

The agent tests are where the learning math is pinned down.

Privilege isolation builds two forwards that differ only in the privileged vector. Logits, actions, and the auxiliary output must be identical. The value must move. The combat and workshop parameter gradients, taken through log-probability plus value, must be identical, and the privileged embedding's gradient must not be.

Mask tests require a fully closed head to emit action 0, log-probability 0, entropy 0, and a zero logit gradient. A false mask entry must have probability 0. Extreme logits on a fully closed head must stay finite.

Recurrent tests require `done` to match a zero incoming state, `forward_sequence` to match a Python loop of `forward`, and a `done` at step `t + 1` to drop the hidden state written at `t`.

GAE tests hand-compute a two-step return with combat discount `0.5` and workshop discount `0.25` in the fixture, check that a terminal last step drops the bootstrap, check that a non-terminal last step keeps it, and check that an invalid middle row contributes nothing and blocks the previous bootstrap. A constant advantage normalizes to zero without becoming NaN.

Evaluation tests cover `BAL_min` against the clipped formula, Wilson intervals and Student-t intervals, and each stage gate's pass and fail. The [evaluation chapter](05-evaluation-and-mlflow-tracking.md) lists the cutoffs those tests encode.

## What a failure usually means

A frame-size or CRC failure means Lua and Python have drifted. The fix is the layout table in the [environment chapter](03-environment-port-and-noita-ipc-adapter.md), not a tolerance. A privilege failure means some module started reading `privileged_state` on the actor path. A mask failure means a closed action acquired probability or gradient. A GAE failure means a terminal and a timeout were treated as the same kind of ending.

`tests/unit/noita_rl/agent/test_ppo_convergence.py` is a 4-step delayed-cue task. It requires the return to rise by at least 0.8, the greedy return to exceed 1, explained variance to improve, approximate KL to stay inside (−0.05, 0.5), and the clip fraction to stay under 0.95. It does not pin a single recorded return path. SQLite MLflow round-trips are `tests/unit/noita_rl/test_tracker.py`, `tests/unit/noita_rl/evaluation/test_dashboard.py`, and `tests/unit/noita_rl/agent/test_ppo_agent.py`. `tests/unit/noita_rl/evaluation/test_train_sbatch.py` dry-runs the Rosie script with `NOITA_RL_DRY_RUN=1`.

Integration coverage in `tests/integration/` runs a tiny learn, save, load, and evaluate on the toy environment. It does not replace the unit locks above. A live `Noita.exe` and a Rosie node that boots the game are outside `pytest -m 'not game'`. The Stage 0 sensing ceiling is 2.5 ms. A 1.275 ms LuaJIT sample is not recorded in the tree.
