# Noita RL: State Space, Action Space, and Skill-Room Curriculum

This document is the entry point to the research design of the Noita reinforcement learning system in `trompeterm/Noita-mod`. It explains what the agent observes, how it acts, how the game and the learner stay in step, and how training is staged so that a recurrent PPO policy can learn to survive the Mines, clear combat, navigate pixel-physics hazards, and edit wands in Holy Mountains. The design is written as one system: the observation space, the action space, the lockstep transport, and the training curriculum are described as they exist in the codebase, and each part is justified by the learning problem it solves.

The detailed chapters are grouped by subsystem:

| Chapter | Subsystem | What it explains |
|---|---|---|
| [01. Multimodal Observation Architecture](state-space/01-multimodal-observation-architecture.md) | `state-space/` | The structured `Dict` observation, the 64-float player vector, and how five encoders fuse into one 256-d representation. |
| [02. Material Grid and Asymmetric Viewport](state-space/02-material-grid-and-asymmetric-viewport.md) | `state-space/` | Two exact, downward-shifted material grids read from Noita's `ChunkMap`, the 24 semantic material classes, and max-hazard pooling. |
| [03. Entity Set and Relative Frames](state-space/03-entity-set-and-relative-frames.md) | `state-space/` | 64 player-relative entity tokens with priority quotas, derived threat features, and UECD spatial-to-entity fusion. |
| [04. Wand, Inventory, and Workshop State](state-space/04-wand-inventory-and-workshop-state.md) | `state-space/` | Ordered spell sequences, exact flask contents, and the paused Holy Mountain workshop records. |
| [05. Privileged Critic, Memory, and Pretraining](state-space/05-privileged-critic-memory-and-pretraining.md) | `state-space/` | The 256-d GRU, the auxiliary readout, and the asymmetric critic that sees training-only information. |
| [06. Combat Action Factorization and Aiming](action-space/06-combat-action-factorization-and-aiming.md) | `action-space/` | The seven-head `MultiDiscrete([3, 3, 24, 3, 2, 5, 5])` combat action, polar aiming, masking, and echoed actuation. |
| [07. Control Frequency, Chunking, and Lockstep](action-space/07-control-frequency-chunking-and-lockstep.md) | `action-space/` | `K = 4` action repeat at 15 Hz, the `FileChannel` sequence contract, and desync handling. |
| [08. Hierarchical and Workshop Action Split](action-space/08-hierarchical-and-workshop-action-split.md) | `action-space/` | The two-timescale split between 15 Hz combat and paused workshop decisions, and the goal-conditioned option interface. |
| [09. Custom Mod Rooms and Skill Curriculum](training-and-mod/09-custom-mod-rooms-and-skill-curriculum.md) | `training-and-mod/` | Five procedural room families, entry-state checkpoints, `BAL_min`, and the Stage 0–4 graduation gates. |

## Why Noita Is a Hard Reinforcement Learning Problem

Noita combines four difficulties that rarely appear together.

First, it is a falling-sand simulation. Every pixel is a material (air, rock, sand, water, oil, toxic sludge, acid, lava, fire, gas), and materials flow, burn, dissolve, and react. An encoder that sees only rendered pixels tends to blur single-pixel hazards that are lethal, while an encoder that sees only object bounding boxes misses liquids and destructible terrain entirely. The observation therefore needs an exact material representation and an explicit object representation, fused together.

Second, the game has permadeath and procedurally generated seeds. One bad fall into lava or one missed projectile ends the run and sends the agent back to the start. Late-game skills such as digging through blocked shafts or fighting deep in the Mines are therefore starved of experience unless training deliberately revisits them.

Third, the game operates on two very different timescales. Moment-to-moment survival runs at 60 frames per second and involves dodging, levitation, and mouse-aimed shooting. Wand crafting and perk choices in Holy Mountains are discrete, combinatorial deck-building decisions made while the player is safe. A single flat control interface serves neither well.

Fourth, the world is large and vertical. The agent descends through biomes, so what lies below it matters far more than what lies above, and any representation tied to absolute room coordinates breaks as soon as the room size or seed changes.

The project starts from a strong foundation. `trompeterm/Noita-mod` already provides headless lockstep execution on Linux and the Rosie cluster (`FileChannel`, `noita_rl_obs.bin`, `noita_rl_act.txt`), native `ControlsComponent` actuation, and an in-game visual room editor (`mod/files/editor/`). The open questions were about representation and control, and the chapters that follow answer them.

## Design Goals

The design is shaped by four goals, each with a measurable criterion.

**A state space that does not depend on seed or room size.** Every observation is egocentric: an asymmetric local material grid, a set of player-relative entity tokens, and a compact player and loadout description, with no absolute world `(x, y)` anywhere in the actor's input. The criterion is zero coordinate clipping on Mines chunks of 1024×1024 pixels or larger, and transfer from custom rooms to unseen Mines layouts without retraining from scratch.

**A complete real-time combat and survival action space.** The agent controls horizontal movement, vertical movement and levitation, a 24-bin polar aim direction with a choice of aim distance, firing, an alternate action (kick, interact, water spray, flask throw), and wand selection, through a factorized, maskable multi-head space. A separate workshop head handles paused Holy Mountain visits. The criteria are a human replay fidelity of at most 8 px RMS over 30 seconds, and a scripted oracle that clears every Stage 1–3 room with more than 95% success using exactly the agent's action interface.

**Zero-desync lockstep throughput.** Mod-side sensing stays within 2.5 ms per decision so that 16–64 parallel headless Wine instances on Rosie sustain 300–1,000 environment steps per second at `K = 4` frame skip (15 Hz). The criteria are `desync_per_1k == 0.0` and a Lua `A.sense()` p99 of at most 3.0 ms.

**Progress from skill rooms to real Mines.** A recurrent PPO agent should beat every custom skill room and reach the first Holy Mountain on real Mines seeds: at least 90% on locomotion and hazard rooms, at least 75% on combat and digging rooms, and at least 40% Holy Mountain 1 reach rate on held-out real Mines seeds.

Some things are deliberately out of scope for the baseline. There is no end-to-end pixel-only DreamerV3 or video world model, although Chapter 05 keeps a clean seam for a frozen multimodal JEPA encoder. There are no full-run god runs or parallel-world wand exploits; the target is Mines to Holy Mountain 1 to Coal Pits, with a clean hierarchical interface beyond that. There are no unsafe physics writes such as mid-step teleportation or direct `mVelocity` overrides; every action flows through the native `ControlsComponent`. And there is no language model in the 15 Hz loop; planners of that kind belong only at the slow skill or workshop layer of a later hierarchical stage.

## System Overview

```
                         ┌──────────────────────────────────────────────┐
                         │            Noita Lua Mod (agent.lua)         │
                         │  Lockstep K=4 (15 Hz) | Paused in Workshop   │
                         └──────┬────────────────────────────────┬──────┘
                                │ NRCH binary observation packet  ▲ noita_rl_act.txt
                                │ (19,454 bytes)                  │ (structured command)
                                ▼                                 │
┌──────────────────────────────────────────────────────────────────────────────────┐
│                      Multimodal Hybrid Observation (Dict)                        │
│  1. grids:    uint8 [64, 64] + [2, 32, 32]  Two-scale downward-shifted 24-class   │
│                                             material grids (+ visited mask)      │
│  2. entities: float [64, 24]               Player-relative tokens (proj/enemy/   │
│                                             explosive/pickup) + type/mask/pos    │
│  3. player:   float [64] + biome_id        Kinematics, vitals, stains, perks,    │
│                                             goal (strictly player-relative)      │
│  4. loadout:  wands [4, 16] / [4, 26]      Ordered spell sequences, flasks        │
│  5. workshop: spells / perks / owned       Paused Holy Mountain only             │
│  6. privileged_state: float [64]           Training-only, critic only            │
└───────┬──────────────────┬──────────────────┬──────────────────┬─────────────────┘
        │                  │                  │                  │
   Two CNNs          ORBiT Set          Player + Loadout      (Critic Only)
  (fine + macro)   Transformer + UECD       Encoders            Concat embedding
        └──────────────────┴──────────────────┴──────────────────┘
                                    │
                          [ 256-d stateful GRU ]  (+ Auxiliary Readout)
                                    │
                 ┌──────────────────┴──────────────────┐
                 ▼ (in_workshop == false: 15 Hz)       ▼ (in_workshop == true: paused)
      ┌─────────────────────────┐          ┌───────────────────────────┐
      │   Combat Action Heads   │          │   Workshop Action Head    │
      │ move(3) × vertical(3)   │          │ 0 done, 1..3 pick perk    │
      │ aim_angle(24) × r(3)    │          │ 4 reroll, 5..10 buy shop  │
      │ fire(2) × alt(5) × w(5) │          │ (indices past 10 closed)  │
      │ + action masking        │          │ (masked to legal ops)     │
      └─────────────────────────┘          └───────────────────────────┘
```

Reading the diagram from the top, the Lua mod runs inside Noita and exchanges data with Python through two files in a per-environment channel directory. On each decision, the mod samples the world and writes the NRCH binary observation packet; Python decodes it into the structured observation, runs the policy, and writes a structured command to `noita_rl_act.txt`, which the mod applies through native controls. The packet is 19,454 bytes, comprising the `64×64` fine grid, the `2×32×32` macro grid, 64 entity slots, ordered wand spells, and the player, flask, workshop, and privileged fields. Over local tmpfs or `/dev/shm`, that write and read is negligible beside Noita's roughly 4–10 ms simulation step. `FileChannel` is the primary training transport on both Linux (Rosie and Docker) and Windows when unrestricted Lua is enabled; the RGB telemetry strip survives only as a lightweight sandboxed demo and debug fallback.

The observation has six parts, each described in its own chapter. Two material grids describe the terrain at two scales. A set of entity tokens describes projectiles, enemies, explosive props, and pickups relative to the player. The player vector describes the agent's own body, status, and objective. The loadout describes every wand's stats and ordered spells and every flask's contents. Workshop records describe the spells and perks on offer, and are populated only while the game is paused in a Holy Mountain. Finally, a privileged state vector is carried alongside the observation but is given only to the critic.

Each part is encoded by a small, purpose-built network, and the encodings are concatenated and compressed into a 256-d vector that feeds a stateful GRU. The GRU output drives one of two action heads depending on the `in_workshop` flag: the seven-head combat policy at 15 Hz, or the workshop policy while physics is paused.

## Compute and Repository Context

The system is designed for the hardware actually available: a Windows PC with an RTX 4090, and a school HPC cluster (Rosie) that runs headless Wine with Xvfb inside Singularity containers, together with full control over the Noita Lua mod. The multimodal policy (CNNs, set transformer, and GRU) runs on the GPU, an RTX 4090 locally and A100 or V100 on Rosie, which keeps learner updates under 20 ms per minibatch while the Wine and Xvfb instances saturate the CPU cores. The learner is a custom PyTorch PPO implementation rather than a third-party library, because the design needs an asymmetric critic, per-head action masks, recurrent minibatches, and two discount timescales in one training loop.

## Milestones

| Milestone | Target Date | Definition of Done |
|---|---|---|
| **M0 — Specification and binary protocol** | Dec 27, 2026 | NRCH binary observation packet and structured `noita_rl_act.txt` command supporting two-scale 24-class grids, 64 entities, ordered wand spells, exact flasks and stains, and factorized actions. Unit tests pass; 0 desyncs over 100k steps. |
| **M1 — Custom skill rooms (Tier 1–2)** | Jan 10, 2027 | 5 room families built in editor/JSON (Locomotion, Hazard/Liquid, Digging, Combat, Workshop). Scripted oracle passes all rooms; replay fidelity ≤ 8 px RMS. |
| **M2 — Multimodal recurrent PPO baseline** | Jan 24, 2027 | Custom PyTorch `Dict` policy (CNN grids + ORBiT set encoder + player/loadout encoders + GRU + asymmetric critic) running on GPU (4090 and Rosie). Solves Locomotion and Hazard rooms (>90%). |
| **M3 — Combat, digging, and checkpoints** | Feb 7, 2027 | Conditioned aim-fire (and VDN-PPO if needed) plus entry-state checkpoint buffers solving Combat (>75%) and Digging (>80%) rooms. |
| **M4 — Real Mines to Holy Mountain 1, with workshop split** | Feb 20, 2027 | Held-out real Mines seeds reaching HM1 ≥ 40%; paused Holy Mountain workshop head wired and verified; clean hierarchical option boundary ready. |

## Testing, Monitoring, and Alerts

Correctness is checked at several levels, from bytes on the wire to learned behavior.

- **Packet parity tests** (`tests/unit/noita_rl/environment/`) verify that the Lua packet writer and the Python packet reader agree byte for byte on every 19,454-byte NRCH observation packet, including the IEEE CRC32 at bytes 12–16, which covers every other byte.
- **Replay fidelity** is checked by recording 30 seconds of human play in the mod, replaying the commands in lockstep from the same reset state, and asserting that the player trajectory stays within 8 px RMS.
- **Scripted oracle sanity checks** run before PPO is trained on any new room family. A roughly 50-line scripted oracle that uses the agent's exact observation and action interface must reach more than 95% success, which proves that the room is both observable and controllable through the interface.
- **Privilege isolation** is checked by changing the critic's privileged state and confirming that the actor's output is unchanged.

Training runs are watched for a few specific failure signatures:

- `env/desync_per_1k > 0` fails the run outright.
- `mod/sense_ms_p99 > 3.0` means grid and entity sampling should be profiled before scaling the number of actors.
- `act/echo_mismatch_rate > 0.01` points to a problem with `ControlsComponent` takeover or key masking.
- `policy/entropy` collapsing below 0.05 within the first 500k steps suggests reward hacking or an action mask bug.

## Open Questions

1. **Material sampling speed in the pinned Noita build.** Reading exact cell materials relies on `noitapatcher.nsew.world_ffi`. Chapter 02 describes a blueprint-grid fallback for sandboxed manual-play testing when FFI is disabled, and the Stage 0 gate benchmarks sampling speed and FFI stability under headless Wine.
2. **Hard-reset speed on real Mines seeds.** Soft resets in custom rooms take under 50 ms, while hard resets for real Mines take roughly 10–25 seconds. The open question is how heavily entry-state checkpoint rooms, including extracted Mines chunks, can be used before full hard resets become necessary.
3. **VDN-PPO versus plain multi-head PPO.** Chapter 06 starts with masked `MultiDiscrete` PPO and adds the lightweight per-head VDN critic loss only if aim-fire coordination stalls.

## Project Timeline

- **Weeks 1–2 (Dec 20 – Jan 3):** Implement the observation and action protocol, benchmark `world_ffi` two-scale material-grid sampling speed in Lua, and verify zero desyncs, CRC32 parity, and replay fidelity.
- **Weeks 3–4 (Jan 4 – Jan 17):** Build the five custom room families in `rooms/`, run the scripted oracle checks, and train recurrent multimodal PPO on locomotion and hazard rooms.
- **Weeks 5–6 (Jan 18 – Jan 31):** Enable the full combat aiming, firing, and digging heads, add the asymmetric critic and entry-state checkpoint sampling, and solve the combat and digging rooms.
- **Weeks 7–8 (Feb 1 – Feb 20):** Wire the paused Holy Mountain workshop state and action head, move to real Mines seeds on Rosie (16–64 parallel environments), and reach M4 (at least 40% Holy Mountain 1 reach rate on held-out seeds).
