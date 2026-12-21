# 05. Privileged Critic, Memory, and Pretraining

## What Remains Hidden

Even with exact two-scale `world_ffi` material grids and 64 entity tokens, Noita is partially observable over time. Enemies can wait behind walls, a wand's recharge cadence unfolds across several decisions, Holy Mountain portals can lie off-screen, and rooms and seeds differ in difficulty in ways a single frame does not reveal. The policy needs memory to integrate information across time, and the critic can benefit during training from information the deployed policy will never have.

The design follows the principle of building only what PPO needs, with concrete modules and no speculative stubs for later extensions.

## Recurrent Memory

A stateful **256-d GRU** (`RecurrentMemory`) carries its hidden state across the steps of an episode. The hidden state is reset strictly when `done = True`, so that information never leaks from one episode into the next, and it is preserved across the boundaries of rollout segments within an episode. Training uses backpropagation through time on contiguous chunks whose default length is 32 (`AGENT__SEQUENCE_LENGTH`), long enough for the GRU to learn dependencies such as recharge timing and enemy behavior while keeping minibatches manageable.

## Auxiliary Readout

A lightweight `AuxiliaryReadout` head predicts next-step `(delta_hp, next_mana_frac, in_hazard)` from the GRU hidden state, trained with a small auxiliary loss of coefficient `0.1` (PokéWorld, 2026). These targets are directly tied to survival and resource management. Predicting them forces the recurrent state to keep track of health trends, mana, and nearby hazards, which keeps the learned memory sharp even when the main reward signal is sparse.

## Asymmetric Privileged Critic

PPO learns from advantages, and advantages depend on the critic's estimate of how good a state is. The more accurately the critic can estimate value, the lower the variance of the policy gradient. During training the simulator knows things the agent cannot observe, and giving them to the critic improves its estimates without changing what the policy needs at deployment.

The critic therefore receives `info.privileged_state: float32[64]`, which is strictly excluded from the actor and verified by unit test. It is concatenated with the 256-d GRU hidden state only inside the combat value head and the workshop value head. It contains room, seed, and biome difficulty identifiers; the true total remaining enemy HP; the nearest off-screen threat vector `(dx, dy, dist)`; the exact offset to the biome exit or portal; and the curriculum stage.

This separation is called privilege isolation, and it prevents **deployment leakage**. If privileged information reached the actor, the policy could learn to rely on it, and it would fail as soon as that information was unavailable, which is always the case outside training. Because the actor never sees the privileged vector, the trained policy depends only on observations it will always have. The isolation test below confirms this: changing the privileged state must leave the actor's logits bitwise identical while changing the critic's value.

## Pretraining Seam

The `MultimodalEncoder` is kept concrete, with no placeholder code for future pretraining methods. If offline pretraining of a frozen JEPA encoder on collected rollouts is wanted later (Multimodal JEPA Pokémon Red, 2026), the pretrained encoder weights can be swapped in cleanly without carrying unused abstract interfaces in the meantime.

## Verification and References

**Actor isolation test:** randomizing `StepInfo.privileged_state` produces **bitwise-identical** actor logits while changing the critic's `V(s)`.

References: **PokéWorld (2026, arXiv:2612.07628)**; **AlphaDefect (2026, arXiv:2611.31076)**; **Multimodal JEPA Pokémon Red (2026, arXiv:2612.24160)**; **Shared Actors & Critics (2026, arXiv:2611.17958)**.
