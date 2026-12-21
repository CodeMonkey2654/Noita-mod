# Settings and the composition root

Configuration is one object, `Settings`, built by pydantic-settings. A field path becomes an environment variable by joining names with `__`. `AGENT__GAMMA_COMBAT` sets `settings.agent.gamma_combat`. Empty values are ignored. Unknown names are rejected, which is why the Rosie script forwards only the names `Settings` accepts.

`Worker(settings)` stores that object and is the only constructor site. `Worker.run` opens a `Tracker` as a context manager, builds the vector environment, and either trains, evaluates, or records. `record` resets one environment and steps the neutral action until the episode ends or `max_steps` is hit, then logs `record/steps` and `record/frame`.

## The groups

`RunSettings` names the run and sets `total_steps` and `seed`. The default run is 256 steps, which is a smoke length, not a research budget.

`EnvironmentSettings` chooses `kind` (`toy` or `noita`), `n_envs` from 1 to 64, `frame_skip` (default 4), `channel_dir`, `step_timeout_s` (default 30), `poll_s` (default 0.0005), `max_workshop_steps` (default 16), and `max_steps` (default 300). `FileChannel` uses `channel_dir` when it is set. Otherwise Linux uses `/dev/shm` and every other platform uses the temporary directory. Each environment gets `noita_rl_env_{index}` under that root.

`AgentSettings` is what `ActorCritic` and `PPOAgent` read. The defaults are Adam at `3e-4`, a clip range of `0.2`, value coefficient `0.5`, entropy coefficient `0.01`, auxiliary coefficient `0.1`, gradient clip `0.5`, 128 rollout steps, sequences of 32, 4 PPO epochs, combat discount `0.995`, workshop discount `0.99`, GAE λ `0.95`, device `cpu`, aim conditioning on, the auxiliary readout off, privileged width 64, and a workshop head of width 299. `kind` may be `ppo`, `random`, or `scripted`. `Worker._with_agent` constructs the PPO agent; the random and scripted classes are the same `Agent` protocol for checks that should not learn.

`CurriculumSettings` holds the reward weights and an integer `stage` from 0 to 4. The stage is also a privileged feature written by the mod. The weights are `depth_band_px` 64, clear bonus 5, kill bonus 1, damage-dealt coefficient 0.1 with cap 1, `damage_taken_coef` 25, `heal_coef` 1, death penalty 2, and a step cost of 0.001. There is no gold reward weight. Gold is an observation and a `BAL_min` term, not a term in `RewardCalculator`. The same weights apply at every stage.

`EvaluationSettings` selects the suite name, the episode count, whether to record video, and a seed. `TrackerSettings` selects the MLflow URI, defaulting to `sqlite:///mlflow.db`, and the experiment name `noita-rl`.

A few flat fields remain for launching a local game: `noita_exe`, `mod_source`, `mod_install`, `window_title`, `action_repeat`, and the launch and step timeouts. The live `NoitaEnvironment` path used by `Worker` reads the nested `environment` group. The flat fields serve the screen-level tools.

## Devices and checkpoints

`resolve_device` accepts `auto`, `cpu`, `mps`, and `cuda`. `auto` prefers CUDA, then MPS, then CPU. `PPOAgent.save` writes model weights, Adam state, and the step counter with `torch.save`, then tells the tracker. `load` restores them and clears the hidden state used by `predict`.

`checkpoint_every` is on `AgentSettings` and defaults to 0. The learn loop logs metrics at the end of each update. When a checkpoint file is produced, `Tracker.on_checkpoint` uploads it under `checkpoints`. The evaluation chapter is the place to read how those files are named and compared.
