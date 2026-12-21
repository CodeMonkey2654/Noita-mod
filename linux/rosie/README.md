# Training on Rosie

Rosie runs the same `uv run noita-rl train` command as a laptop. `linux/rosie/train.sbatch` fills `Settings` from environment variables, gives each environment a directory on `/dev/shm`, and starts one Singularity container. With `ENVIRONMENT__KIND=noita`, `Worker` builds one `NoitaEnvironment` per index. Each environment opens a `FileChannel` and exchanges `noita_rl_act.txt` for `noita_rl_obs.bin`. The container image (`linux/Dockerfile`) contains Wine and Xvfb. `NoitaInstance` in `src/noita_rl/platform/linux/instance.py` is the launcher that starts an Xvfb display, a Wine prefix, and `noita.exe` for the process on the other side of that channel.

Login node used by the packaging script: `dh-mgmt1.hpc.msoe.edu`.

## One-time image

On a machine with Docker, from the repo:

```bash
bash linux/rosie/package.sh
```

That writes `dist/noita-headless.tar.gz` and `dist/noita-game.tar.gz`. Copy them to `~/noita` on Rosie, then:

```bash
bash ~/noita/Noita-mod/linux/rosie/setup.sh
```

`setup.sh` unpacks the game into `~/noita/game` and builds `~/noita/noita-headless.sif`. `CLEAN=1` deletes the uploaded archives after the image builds. The build uses node-local `/tmp` (`SINGULARITY_TMPDIR` and `SINGULARITY_CACHEDIR`). The image check runs `wine --version` and `python -c "import stable_baselines3"`.

Layout after setup:

```text
~/noita/noita-headless.sif
~/noita/game
~/noita/Noita-mod          # this repo, mounted at /repo
```

Code changes are a `git pull` in `~/noita/Noita-mod`. Rebuild the image when `linux/Dockerfile` or the game install changes.

## Submit

From `~/noita/Noita-mod`:

```bash
sbatch linux/rosie/train.sbatch
NUM_ENVS=2 RUN__TOTAL_STEPS=2000 sbatch --cpus-per-task=8 --mem=16G --time=00:30:00 linux/rosie/train.sbatch
NUM_ENVS=64 sbatch --cpus-per-task=128 --mem=160G --time=2-00:00:00 linux/rosie/train.sbatch
```

The script's `#SBATCH` defaults are partition `batch`, one node, one task, 32 CPUs, 48 GB, and 12 hours. The output file is `noita-rl-<jobid>.out`.

Inside the container the command is exactly:

```bash
uv run noita-rl train
```

`cli.py` takes that single word. Hyperparameters are variables, not flags.

Follow the job with `squeue -u "$USER"` and `tail -f noita-rl-<jobid>.out`. Stop it with `scancel <jobid>`. The `EXIT` trap still deletes scratch and the tmpfs tree.

## NUM_ENVS and /dev/shm

`NUM_ENVS` defaults to 16 and must be a decimal integer from 1 to 64 with no leading zero. `08` is rejected. The value is exported as `ENVIRONMENT__N_ENVS`, which `Settings` accepts only in `1..64`.

For job id `$SLURM_JOB_ID` the script creates, under `CHANNEL_ROOT`:

```text
$CHANNEL_ROOT/env_0 … env_<N-1>
$CHANNEL_ROOT/noita_rl_env_0 … noita_rl_env_<N-1>
```

`CHANNEL_ROOT` defaults to `/dev/shm/noita_rl_<job>` (`local` when the script is not under SLURM). That path is exported as `ENVIRONMENT__CHANNEL_DIR`. Leave `CHANNEL_ROOT` unset on a Rosie node so the files stay on tmpfs. Set it only when the tree must live somewhere else. The `EXIT` trap deletes it either way. `FileChannel` writes `noita_rl_obs.bin` and `noita_rl_act.txt` in `noita_rl_env_<i>`. Those files are the lockstep observation and the command.

Size the node with the environment count. The script does not compute CPU or memory for you. A short smoke test is `NUM_ENVS=2` with a small `RUN__TOTAL_STEPS`. A full node is `NUM_ENVS=64` with `#SBATCH` resources raised on the `sbatch` command line.

`/dev/shm` is node-local and shared with other jobs. The per-job directory name includes the SLURM job id so two jobs do not share channel files.

## What the container sees

`singularity exec --cleanenv` drops the submitting shell. The script then passes an explicit environment:

| Variable | Value |
|---|---|
| `HOME` | `/scratch/home` |
| `ENVIRONMENT__KIND` | `noita` |
| `ENVIRONMENT__N_ENVS` | `$NUM_ENVS` |
| `ENVIRONMENT__CHANNEL_DIR` | `$CHANNEL_ROOT` (default `/dev/shm/noita_rl_<job>`) |
| `AGENT__DEVICE` | `$AGENT__DEVICE`, default `cpu` |
| `TRACKER__TRACKING_URI` | `$TRACKER__TRACKING_URI`, default `sqlite:///mlflow.db` |
| `TRACKER__EXPERIMENT` | `$TRACKER__EXPERIMENT`, default `noita-rl` |
| `RUN__TOTAL_STEPS` | `$RUN__TOTAL_STEPS`, or `$STEPS` when that is set |

Other variables are forwarded only when they are real `Settings` fields: `RUN__*`, `ENVIRONMENT__*` (kind, `n_envs`, frame skip, channel dir, step timeout, poll, max workshop steps, max steps), `AGENT__*`, `CURRICULUM__*`, `EVALUATION__*`, `TRACKER__*`, and the flat names `NOITA_EXE`, `MOD_SOURCE`, `MOD_INSTALL`, `WINDOW_TITLE`, `ACTION_REPEAT`, `LAUNCH_TIMEOUT_S`, `STEP_TIMEOUT_S`, `FRAME_WAIT_S`. Empty values are skipped. Names the model does not define stay outside the container, because `Settings` uses `extra="forbid"`.

Binds:

| Host | Container | Mode |
|---|---|---|
| `$NOITA_HOME/game` (default `~/noita/game`) | `/game` | read-only |
| `$NOITA_HOME/Noita-mod` | `/repo` | read-write, workdir |
| `$SCRATCH` | `/scratch` | read-write, node-local |
| `/dev/shm` | `/dev/shm` | the channel tree |

`$SCRATCH` defaults to `${TMPDIR:-/tmp}/noita-$USER-<job>`. Wine prefixes and caches belong there, not on the shared home directory.

## EXIT cleanup

The trap is installed as soon as `SCRATCH` and `CHANNEL_ROOT` are known, before `NUM_ENVS` is checked and before `mkdir`. On any exit, including a bad `NUM_ENVS`, a failed image name, a dry run, or a finished training run, it deletes both trees:

```bash
rm -rf "$SCRATCH" "$CHANNEL_ROOT"
```

To keep logs, point `SCRATCH` at a directory you own before `sbatch`. The channel tree is still removed. Do not point `CHANNEL_ROOT` at a directory you care about. The script always deletes it.

## Check the script without Singularity

Unset, `NOITA_RL_DRY_RUN` is empty and the script launches Singularity after the directories exist. `NOITA_RL_DRY_RUN=1` still creates `env_<i>` and `noita_rl_env_<i>`, writes their names and the container environment, and returns before `singularity exec`. The `EXIT` trap still deletes `$SCRATCH` and `$CHANNEL_ROOT`. Put the log outside those two directories or the trap deletes it with them.

```bash
CHANNEL_ROOT="$PWD/shm-check" \
SCRATCH="$PWD/scratch-check" \
NUM_ENVS=2 \
NOITA_RL_DRY_RUN=1 \
NOITA_RL_DRY_RUN_LOG="$PWD/dry-run.txt" \
bash linux/rosie/train.sbatch
```

`dry-run.txt` begins with `#dirs` and the slot names, then `#env` and `KEY=value` lines. Those lines are the environment the container would see, including `HOME=/scratch/home`. Names `Settings` does not define are absent. Loading that block in `Settings()` is the contract check. It does not start Wine, Xvfb, or `noita.exe`. The same boundary is described in [07 — Local to HPC](../../documentation/architecture/07-local-to-hpc-execution-boundary.md).

## MLflow

`Tracker` writes the run to `TRACKER__TRACKING_URI`. The default `sqlite:///mlflow.db` is relative to the container workdir `/repo`, so the database file lands in `~/noita/Noita-mod/mlflow.db` on the shared filesystem and survives the node-local cleanup.

Use a shared store when several jobs should appear in one experiment:

```bash
TRACKER__TRACKING_URI=sqlite:////path/to/shared/mlflow.db \
TRACKER__EXPERIMENT=noita-rl \
sbatch linux/rosie/train.sbatch
```

The URI has to be a path the container can write. A SQLite file on the repo bind is visible. A file only on `$SCRATCH` disappears with the trap.

After the job, from a machine that can read that file:

```bash
uv run python - << 'PY'
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
frame = mlflow.search_runs(experiment_names=["noita-rl"])
print(frame[["run_id", "status", "metrics.eval/bal_min", "metrics.eval/desync_per_1k"]].head())
PY
```

`settings.json` on the run is the exact variable set. `eval/eval_result.json` is the held-out episode table when evaluation logged one.

## When a game does not answer

The job log should show the host, the CPU count, `NUM_ENVS`, and the channel root before Singularity starts. Silence after that usually means Wine or the channel.

- **`NUM_ENVS` rejected.** The message is `NUM_ENVS must be an integer from 1 to 64`. Use `2` or `16`, not `08` and not `0`.
- **Settings refused at startup.** An unknown variable was forwarded, or a value failed a constraint (`AGENT__DEVICE` must be `auto`, `cpu`, `mps`, or `cuda`; `ENVIRONMENT__N_ENVS` must be `1`–`64`). The traceback names the field.
- **No observation on the channel.** `FileChannel` reads and writes `/dev/shm/noita_rl_<job>/noita_rl_env_<i>/noita_rl_obs.bin` and `noita_rl_act.txt`. An empty `env_<i>` directory is the neighboring slot the script also creates. After `ENVIRONMENT__STEP_TIMEOUT_S` seconds with no matching observation, `FileChannel` raises `TimeoutError` (`no observation arrived for sequence ...`). `NoitaEnvironment.step` records that timeout as a desync. `reset` lets the same timeout propagate.
- **`/dev/shm` full or not mounted in the container.** The bind is `/dev/shm:/dev/shm`. If the host tmpfs is already full, `mkdir` fails and the trap removes the partial tree. Ask SLURM for a node with free tmpfs, or lower `NUM_ENVS`.
- **Wine or Xvfb never starts.** `NoitaInstance.start` launches `Xvfb -displayfd` and then `wine explorer /desktop=noita,<width>x<height> noita.exe`. Xvfb stderr is `xvfb.log` in the instance workdir. Wine stdout and stderr are `noita.log` in that same directory. The failure `Xvfb did not start; see <workdir>/xvfb.log` means the display number never arrived. `setup.sh` is the check that the image can run Wine. Rebuild with `bash linux/rosie/setup.sh` when the `.sif` and the game archive disagree. To keep the workdir after the job, set `SCRATCH` to a directory you own. The tmpfs tree is still removed.
- **Display and screenshot.** `NoitaInstance` logs `Started Noita on display :<n>`. From the repo, `python3 linux/shot.py :<n> shot.png` saves that X display. `train.sbatch` itself does not open an interactive shell.
- **Time limit.** `scancel` and the SLURM time limit deliver `SIGTERM`. The trap still deletes scratch and `/dev/shm/noita_rl_<job>`. Copy `mlflow.db` from the repo if you need the metrics. They are not in the tmpfs tree.

`bash -n linux/rosie/train.sbatch` checks the script syntax without submitting a job.
