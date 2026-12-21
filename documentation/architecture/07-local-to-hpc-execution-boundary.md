# 07 — Local to HPC execution boundary

One Python package runs on a Mac, on a Windows machine with an RTX 4090, and on MSOE Rosie. The process is always `Worker(Settings()).run(command)` from `cli.py`. The command is `train`, `evaluate`, or `record`. Everything else is an environment variable that `Settings` accepts.

```bash
uv run noita-rl train
uv run noita-rl evaluate
uv run noita-rl record
```

There is no YAML file and no TOML file. A typo in a variable name fails at startup because every settings model uses `extra="forbid"`. Empty variables are ignored (`env_ignore_empty=True`). Nested fields use a double underscore (`env_nested_delimiter="__"`). A local `.env` is read after the code defaults and before the process environment, so an exported variable wins.

## The same contract on three machines

`ENVIRONMENT__KIND` selects the simulator: `toy` or `noita`. `AGENT__DEVICE` is `auto`, `cpu`, `mps`, or `cuda`. `ENVIRONMENT__N_ENVS` is an integer from 1 to 64. `ENVIRONMENT__CHANNEL_DIR`, when set, is the directory `FileChannel` uses as the parent of `noita_rl_env_<index>`. `channel_root` returns that directory. When it is unset, Linux uses `/dev/shm` if that path is a directory, and every other case uses the system temp directory.

| Machine | What you export | Why |
|---|---|---|
| Mac, development | `ENVIRONMENT__KIND=toy`, `AGENT__DEVICE=mps` or `cpu`, `ENVIRONMENT__N_ENVS=1` or `2` | `Worker` builds `Environment`, the toy simulator. No game install and no channel directory. |
| Windows, RTX 4090 | `ENVIRONMENT__KIND=noita`, `AGENT__DEVICE=cuda`, a small `ENVIRONMENT__N_ENVS`, `NOITA_EXE` when the install is not the default Steam path | `Worker` builds the same `NoitaEnvironment` and `FileChannel` used on Rosie. `cuda` selects the GPU. An unset channel directory is the system temp directory. |
| Rosie, SLURM | Set by `linux/rosie/train.sbatch`: `ENVIRONMENT__KIND=noita`, `ENVIRONMENT__N_ENVS` from `NUM_ENVS` (default 16, allowed `1`–`64`), `ENVIRONMENT__CHANNEL_DIR` from `CHANNEL_ROOT` (default `/dev/shm/noita_rl_<job>`), `AGENT__DEVICE` default `cpu` | Each `FileChannel` lives on that per-job directory. Unset, the script launches Singularity. The container image supplies Wine and Xvfb for the game process that writes those files. |

The Python that consumes those variables does not branch on the hostname. Rosie is a shell script that fills `Settings` and starts Singularity. Mac and Windows are a shell that exports the same names and runs `uv run noita-rl …`.

## Settings fields and their variables

Nested models become `PARENT__FIELD` in uppercase. Flat fields on `Settings` are a single uppercase name.

### `run`

| Variable | Default | Constraint |
|---|---|---|
| `RUN__NAME` | `noita-rl` | Run name in MLflow |
| `RUN__NOTES` | empty | Free text |
| `RUN__TOTAL_STEPS` | `256` | Integer ≥ 1 |
| `RUN__SEED` | `0` | Integer |

### `environment`

| Variable | Default | Constraint |
|---|---|---|
| `ENVIRONMENT__KIND` | `toy` | `toy` or `noita` |
| `ENVIRONMENT__N_ENVS` | `1` | Integer `1`–`64` |
| `ENVIRONMENT__FRAME_SKIP` | `4` | Integer ≥ 1 |
| `ENVIRONMENT__CHANNEL_DIR` | unset | Directory, or empty to let Linux use `/dev/shm` |
| `ENVIRONMENT__STEP_TIMEOUT_S` | `30` | `> 0` |
| `ENVIRONMENT__POLL_S` | `0.0005` | `> 0` |
| `ENVIRONMENT__MAX_WORKSHOP_STEPS` | `16` | Integer ≥ 1 |
| `ENVIRONMENT__MAX_STEPS` | `300` | Integer ≥ 1 |

### `agent`

| Variable | Default |
|---|---|
| `AGENT__KIND` | `ppo` (`ppo`, `random`, or `scripted`) |
| `AGENT__DEVICE` | `cpu` (`auto`, `cpu`, `mps`, `cuda`) |
| `AGENT__LEARNING_RATE` | `3e-4` |
| `AGENT__CLIP_RANGE` | `0.2` |
| `AGENT__VALUE_COEF` | `0.5` |
| `AGENT__ENTROPY_COEF` | `0.01` |
| `AGENT__AUX_COEF` | `0.1` |
| `AGENT__MAX_GRAD_NORM` | `0.5` |
| `AGENT__ROLLOUT_STEPS` | `128` |
| `AGENT__SEQUENCE_LENGTH` | `32` |
| `AGENT__PPO_EPOCHS` | `4` |
| `AGENT__GAMMA_COMBAT` | `0.995` |
| `AGENT__GAMMA_WORKSHOP` | `0.99` |
| `AGENT__GAE_LAMBDA` | `0.95` |
| `AGENT__AIM_CONDITIONING` | `true` |
| `AGENT__AUXILIARY` | `false` |
| `AGENT__PRIVILEGED_DIM` | `64` |
| `AGENT__WORKSHOP_ACTIONS` | `299` |
| `AGENT__CHECKPOINT_EVERY` | `0` |

### `curriculum`

| Variable | Default |
|---|---|
| `CURRICULUM__STAGE` | `0` (integer `0`–`4`) |
| `CURRICULUM__DEPTH_BAND_PX` | `64` |
| `CURRICULUM__CLEAR_BONUS` | `5.0` |
| `CURRICULUM__KILL_BONUS` | `1.0` |
| `CURRICULUM__DAMAGE_DEALT_COEF` | `0.1` |
| `CURRICULUM__DAMAGE_CAP` | `1.0` |
| `CURRICULUM__DAMAGE_TAKEN_COEF` | `25.0` |
| `CURRICULUM__HEAL_COEF` | `1.0` |
| `CURRICULUM__DEATH_PENALTY` | `2.0` |
| `CURRICULUM__STEP_COST` | `0.001` |

### `evaluation` and `tracker`

| Variable | Default |
|---|---|
| `EVALUATION__SUITE` | `held_out` |
| `EVALUATION__EPISODES` | `2` (≥ 1) |
| `EVALUATION__VIDEO` | `false` |
| `EVALUATION__SEED` | `0` |
| `TRACKER__TRACKING_URI` | `sqlite:///mlflow.db` |
| `TRACKER__EXPERIMENT` | `noita-rl` |

### Flat fields

| Variable | Default |
|---|---|
| `NOITA_EXE` | `C:/Program Files (x86)/Steam/steamapps/common/Noita/noita.exe` |
| `MOD_SOURCE` | `<repo>/mod` |
| `MOD_INSTALL` | `<Noita>/mods/noita_rl` |
| `WINDOW_TITLE` | `Noita` |
| `ACTION_REPEAT` | `4` |
| `LAUNCH_TIMEOUT_S` | `90` |
| `STEP_TIMEOUT_S` | `5` |
| `FRAME_WAIT_S` | `0.05` |

`STEP_TIMEOUT_S` is the flat live-game timeout. `ENVIRONMENT__STEP_TIMEOUT_S` is the lockstep channel timeout. They are different fields.

`linux/rosie/train.sbatch` forwards only the names in the tables above. A variable such as `ENVIRONMENT__NOITA__PLATFORM` is not a field. The script does not pass it into the container. If it were passed, `Settings()` would refuse it.

## Channels on Rosie

`CHANNEL_ROOT` defaults to `/dev/shm/noita_rl_<SLURM_JOB_ID>` (`local` when the script is not under SLURM). `train.sbatch` exports that path as `ENVIRONMENT__CHANNEL_DIR`. For each index `i` in `0 .. NUM_ENVS-1` it creates both `env_<i>` and `noita_rl_env_<i>` under `CHANNEL_ROOT`. `FileChannel` writes `noita_rl_obs.bin` and `noita_rl_act.txt` in `noita_rl_env_<i>`.

The `EXIT` trap is installed as soon as `SCRATCH` and `CHANNEL_ROOT` are known, before `mkdir` and before the `NUM_ENVS` check. A rejected `NUM_ENVS`, a failed `mkdir`, a dry run, or a failed `singularity exec` still deletes `$SCRATCH` and `$CHANNEL_ROOT`. `NUM_ENVS` must match `^[1-9][0-9]?$` and lie in `1..64`. A leading zero such as `08` fails the pattern. `65` matches the pattern and fails the numeric bound.

When `NOITA_RL_DRY_RUN` is unset, the script launches Singularity. `NOITA_RL_DRY_RUN=1` writes the directory names and the container environment to `NOITA_RL_DRY_RUN_LOG` when that path is set, then exits before `singularity exec`. The trap still deletes both trees. A laptop uses that path to check directory creation, the exported environment, and cleanup. It does not start the container, Wine, or the game.

Singularity, when it runs, is invoked with `--cleanenv`, so the container does not inherit the login environment. The script passes `HOME=/scratch/home` and the settings assignments explicitly. Binds are `game` read-only at `/game`, the repo at `/repo`, scratch at `/scratch`, and `/dev/shm` onto `/dev/shm`. The workdir is `/repo`. The process is `uv run noita-rl train`.

## Commands

Development loop on any machine that has the repo:

```bash
uv run pytest tests/unit/noita_rl/evaluation
uv run ruff check --select ALL src/noita_rl/evaluation tests/unit/noita_rl/evaluation
uv run ruff format --check src/noita_rl/evaluation tests/unit/noita_rl/evaluation
uv run ty check src/noita_rl/evaluation tests/unit/noita_rl/evaluation
```

Mac, toy simulator:

```bash
export ENVIRONMENT__KIND=toy
export AGENT__DEVICE=cpu
export ENVIRONMENT__N_ENVS=1
export TRACKER__TRACKING_URI=sqlite:///mlflow.db
uv run noita-rl train
```

Windows, one GPU, a handful of games:

```bash
export ENVIRONMENT__KIND=noita
export AGENT__DEVICE=cuda
export ENVIRONMENT__N_ENVS=4
export NOITA_EXE="C:/Program Files (x86)/Steam/steamapps/common/Noita/noita.exe"
uv run noita-rl train
```

Rosie, from `~/noita/Noita-mod` after `linux/rosie/setup.sh` has produced `~/noita/noita-headless.sif` and `~/noita/game`:

```bash
sbatch linux/rosie/train.sbatch
NUM_ENVS=2 RUN__TOTAL_STEPS=2000 sbatch --cpus-per-task=8 --mem=16G --time=00:30:00 linux/rosie/train.sbatch
NUM_ENVS=64 AGENT__DEVICE=cuda sbatch --cpus-per-task=128 --mem=160G linux/rosie/train.sbatch
```

`STEPS`, when set, is copied to `RUN__TOTAL_STEPS`. The script's own `#SBATCH` defaults are one node, partition `batch`, 32 CPUs, 48 GB, and 12 hours. Override them on the `sbatch` command line when `NUM_ENVS` grows. The runbook for the node, the image, and the tmpfs layout is [linux/rosie/README.md](../../linux/rosie/README.md).

A laptop dry run, with the log outside the two trees the trap deletes:

```bash
CHANNEL_ROOT="$PWD/shm-check" \
SCRATCH="$PWD/scratch-check" \
NUM_ENVS=2 \
NOITA_RL_DRY_RUN=1 \
NOITA_RL_DRY_RUN_LOG="$PWD/dry-run.txt" \
bash linux/rosie/train.sbatch
```

## What this chapter can prove

A laptop can prove the evaluation tests, a real `Settings()` load of the environment `train.sbatch` exports, and that script's bash logic: rejected counts, both slot directories for every count from 1 through 64, and `EXIT` cleanup on success and on early failure. The SQLite MLflow round trip is described in [05 — Evaluation and MLflow tracking](05-evaluation-and-mlflow-tracking.md).

A Rosie node, or a machine with `noita.exe`, is still required to prove Xvfb, Wine, and the game process; a live `noita_rl_obs.bin` timeout; RGB versus BGR in a live screenshot; replay RMS on a human Mines trace; a measured Stage 0 sense p99; the Singularity binds and the Wine prefix on `/dev/shm`; and concurrent writes to one MLflow store from several jobs.
