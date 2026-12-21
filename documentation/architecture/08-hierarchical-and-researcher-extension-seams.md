# Seams

The training stack is one PPO update. A few switches are already real, and a few ideas from the research chapters are deliberately not classes yet. This page is the difference.

## Switches that exist

`AGENT__AIM_CONDITIONING` drops aim credit while fire is off. The aim heads still sample, so the stored action stays coherent, and the update does not reinforce aim noise on frames that never shot. Turn it off and both aim heads are ordinary masked categoricals.

`AGENT__AUXILIARY` adds the three-target readout. The coefficient is `AGENT__AUX_COEF`. Leaving it off builds no parameters and returns zeros, so the loss term vanishes.

`AGENT__WORKSHOP_ACTIONS` sets the categorical width. The environment mask is built at width 299 (`N_WORKSHOP`). Those two numbers are separate constants that agree at the default. Indices `0..10` are the live operations; the rest of the width is held closed by the mask so a later op can be opened without a new head.

`AGENT__PRIVILEGED_DIM` sets the critic vector. Zero removes the embedding and the value heads read the GRU state alone. The mod still sends 64 floats; the agent setting has to match what `StepInfo` parses.

`CURRICULUM__STAGE` and the reward weights change the score and the privileged stage feature. They do not swap the network.

`kind` on the agent settings names `ppo`, `random`, and `scripted`. `Worker` constructs the PPO agent for `train` and `evaluate`. The other two classes implement the same `predict` shape for rooms that should be solved by a fixed policy before anyone trains.

## What is not a second stack

The combat policy already conditions on the goal block inside the player vector: whether a goal exists, where it sits in the unit window, how far it is, and whether the body is in it. A slower planner that only writes those fields, and reads whether the episode cleared, does not need a new action space. No such planner is instantiated. The research chapters describe that option in the language of a skill tree and a slow loop. The code path is the player vector and the workshop head.

There is no factored value decomposition loss. Aim and fire are coordinated by the mask and by aim conditioning. If that turns out to be too weak, the place to add a per-head value term is `PPOAgent._objective`, next to the existing policy and value terms, not a parallel trainer.

`MultimodalEncoder` is a concrete module. A frozen pretrained encoder would be a different `forward` that still returns 256 dimensions and still does not read the privileged vector. There is no unused abstract base waiting for that.

Entry-state checkpoints, in the research sense, are a mixture of full Mines starts and restarts from saved bottlenecks. `CurriculumSettings` does not sample that mixture. `PPOAgent.learn` resets the vector environment once. Inside a live game the mod holds a finished episode for 30 frames and then calls its own room start. A checkpoint buffer would be new code beside `catalog.lua` and `NoitaEnvironment.reset`, not a flag that already exists.

## Where a change should land

A new observation field belongs in the frame layout, the Lua writer, `Packet`, and `ObservationEncoder` together. The tests that round-trip the 19,454 bytes will fail until all four agree.

A new workshop operation belongs at the next closed index, in `ActionDecoder._workshop`, in `actions.lua`, and in the mask tests. The command line does not grow a new column. `cmd` already carries the index.

A new metric belongs in `evaluation`, and the tracker only logs the dictionary the evaluator hands it. Metric names, artifacts, and the cluster script are documented in the [evaluation chapter](05-evaluation-and-mlflow-tracking.md), the [execution chapter](07-local-to-hpc-execution-boundary.md), and the [Rosie runbook](../../linux/rosie/README.md).
