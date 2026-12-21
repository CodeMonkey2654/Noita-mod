# Noita RL

Noita is a falling-sand roguelike in which every pixel is a material, one mistake ends the run, and the skills that matter arrive on two different clocks. Survival is a 15 Hz problem of dodging, digging, and aiming. Holy Mountain choices are a paused problem of perks and spells. This repository is the system built for that game: a Lua mod that reads the engine directly, a lockstep channel on local memory, a PyTorch PPO agent with a recurrent multimodal policy, a procedural room curriculum, and an evaluation suite that refuses to call a reckless dive a success.

The pages under `documentation/` are the long form. This file is the map and the way in.

## The system, end to end

A decision starts inside Noita. The mod samples two egocentric material grids from `noitapatcher.nsew.world_ffi` when that module is present, and from the room's own tile buffer when it is not. It fills 64 entity slots, the ordered spells on four wands, flasks and stains, and a 64-float player vector that never contains an absolute world coordinate. A second 64-float vector, the privileged state, carries seed, room, off-screen threats, and true position. That vector is for the critic alone.

All of this is one little-endian frame of **19,454** bytes. The first four bytes are `NRCH`. A CRC32 at bytes 12–16 covers every other byte, the same polynomial as `zlib.crc32`. The mod writes `noita_rl_obs.bin.tmp` and renames it into place, so Python never reads a torn file. Python answers with one ASCII line in `noita_rl_act.txt`:

```text
seq move vert aim_bin aim_r fire alt wand cmd repeat
```

Combat holds that command for `repeat` frames. Training uses 4, which is 15 decisions a second if the game runs at 60. The first frame is the rising edge; the later frames hold the buttons. A workshop command sends `repeat = 0`, and the frame that answers has `frame_delta = 0`. While the visit is open the mod releases the controls and zeros the body's velocity. If Python is silent for 500 ms, the mod releases every control, marks the frame as a desync, and rewrites it.

On Linux the files live under `/dev/shm`, one directory per environment. On macOS they live in the temporary directory, unless `ENVIRONMENT__CHANNEL_DIR` points somewhere else. `FileChannel` bumps a sequence number, writes the command, and accepts a frame only when the sequence, the checksum, and the echoed command all agree.

The Python environment turns that frame into a Gymnasium dictionary. `ActorCritic` encodes the grids, the entity set, and the loadout into a 256-dimensional vector, steps a GRU, and reads two policies from the hidden state: seven masked combat heads, and one workshop head. Two value heads see the same hidden state plus the privileged vector. The actor never does. `PPOAgent` collects a vector of environments, computes generalized advantage estimates with one discount for combat (`0.995`) and another for the workshop (`0.99`), and applies clipped PPO on contiguous recurrent sequences.

Rooms come from `mod/files/rooms/catalog.lua`: locomotion, hazards, digging, combat, and multi-screen Mines chunks, each rebuilt from a scenario name and a seed. Held-out episodes are scored with `BAL_min`, a minimum of normalized depth and normalized power, and with Stage 0–4 graduation gates. `Tracker` is the only module that talks to MLflow. The same `noita-rl` command runs on a Mac, a Windows machine, or a Rosie node; `linux/rosie/train.sbatch` only exports settings and gives each environment a tmpfs directory.

## Run it

The project uses Astral's toolchain: `uv` installs and runs, `ruff` lints, and `ty` typechecks.

```bash
cd /Users/calebgray/git/Noita-mod
uv sync
uv run ruff check --select ALL
uv run ty check
uv run pytest
uv run noita-rl train
```

`noita-rl` takes one argument: `train`, `evaluate`, or `record`. Everything else is configuration. Nested fields use a double underscore, so `ENVIRONMENT__N_ENVS=4 AGENT__DEVICE=auto uv run noita-rl train` builds four environments and picks CUDA, then MPS, then CPU. The defaults are a single toy environment and a short run, which is enough to exercise the loop without launching Noita.

A live game is `ENVIRONMENT__KIND=noita`. The Rosie job is `sbatch linux/rosie/train.sbatch`. How that job is packed, how MLflow is laid out, and how a checkpoint is judged are written up beside this guide, not here.

The mod is also an in-game room editor. `mod/files/editor/` draws rooms, and `mod/files/rooms/catalog.lua` turns those families into the blueprints training loads. Play-testing a room and training a policy share the same observation frame.

## What the tests actually cover

`uv run pytest` does not launch Noita. The marker filter is `-m 'not game'`.

The recurrence check is a 4-step delayed-cue task in `tests/unit/noita_rl/agent/test_ppo_convergence.py`: 16 environments, 18 updates, a return that must rise by at least 0.8, a greedy return above 1, and explained variance that must improve. Approximate KL has to stay inside (−0.05, 0.5) and the clip fraction under 0.95. A specific path from −0.25 to 2.0, or an explained variance of 0.955, is not stored in the repository.

SQLite MLflow round-trips live in `tests/unit/noita_rl/test_tracker.py`, `tests/unit/noita_rl/evaluation/test_dashboard.py`, and `tests/unit/noita_rl/agent/test_ppo_agent.py`. `tests/unit/noita_rl/evaluation/test_train_sbatch.py` dry-runs `linux/rosie/train.sbatch` with `NOITA_RL_DRY_RUN=1` and checks that `Settings` accepts the exported environment. The Stage 0 sensing ceiling in code is 2.5 ms. A 1.275 ms LuaJIT sample is not in this tree.

A live `Noita.exe` and a Rosie node that actually boots the game are still outside that run. FFI materials, a real Holy Mountain, and a full Mines seed are the pieces those machines have to confirm.

## Where to read next

| Read this | When you want |
|---|---|
| [documentation/paper/methods-and-system-overview.md](documentation/paper/methods-and-system-overview.md) | The system as a methods section: sensing, the network, actions, lockstep, curriculum, and gates. |
| [documentation/research/](documentation/research/README.md) | Why the observation, the action split, and the rooms are shaped this way, with the citations. |
| [documentation/architecture/](documentation/architecture/README.md) | The modules, constructors, settings, packet layout, and tests, matched to the code. |
| [Evaluation and MLflow](documentation/architecture/05-evaluation-and-mlflow-tracking.md) | How a run is scored, logged, and gated. |
| [From a laptop to Rosie](documentation/architecture/07-local-to-hpc-execution-boundary.md) | What changes between a Mac, a Windows GPU box, and the cluster. |
| [linux/rosie/README.md](linux/rosie/README.md) | The cluster runbook. |

Start with the paper companion if you want to understand the whole mechanism. Start with the architecture index if you are about to change a module.
