# 09. Custom Mod Rooms and Skill Curriculum

## Why Training Starts in Custom Rooms

Training PPO from scratch directly on real Noita Mines seeds runs into a wall for two reasons.

The first is that **permadeath starves later skills of experience**. An untrained agent dies within about 8 seconds to the first pit, fire puddle, or shotgun Hiisi. It never reaches a Holy Mountain, never practices digging through blocked shafts, and never sees the Coal Pits. Skills that appear only later in a run receive almost no training data.

The second is that **a few static rooms do not generalize**. Stack More Levels (Arimura et al., 2026) showed that PPO trained on 100 Mario levels won only 9–22% of unseen levels, while increasing level diversity multiplied the odds of winning by **2.8–4.3× for every 10× increase** in the number of levels. Reservoir Computing Plays Super Mario World (Köster, 2026) likewise collapsed to 10% on held-out levels after training on only 7.

`trompeterm/Noita-mod` provides the tools to avoid both problems: an in-game visual room editor, a JSON room and course loader, and soft resets that take under 50 ms. Combining **procedurally varied custom skill rooms** with **entry-state checkpoint buffers**, following CoGrow, NetHack+, STS2 Zero-Search RL, and AlphaDefect, allows every core Noita skill to be trained quickly and then transferred to real Mines seeds.

## Five Skill-Room Families

The curriculum uses five modular custom room families, built in the repository's room JSON format. Rooms have **variable sizes** up to `64 × 64` tiles, or 512×512 px, with randomized spawns, hazards, and enemy placements, so that the agent cannot memorize coordinates.

1. **Locomotion and levitation (`rooms/locomotion/`).** Gaps, vertical shafts, overhangs, narrow ledges, and levitation fuel management.
2. **Pixel-physics hazard survival (`rooms/hazards/`).** Lava pits, toxic sludge pools, oil and fire traps, water pools with water-flask fire extinguishing, and falling sand and rock.
3. **Digging and destruction (`rooms/digging/`).** Blocked vertical and horizontal shafts that require switching to a digging or bomb wand, blasting rock and wood without self-damage, and descending through the breach.
4. **Combat and projectile dodging (`rooms/combat/`).** One to four Mines enemies (Slime Shooter, Zombie/Hämis, Shotgun Hiisi, Fire Mage) with varied cover, elevation, and starter wands. These rooms train polar aiming, leading targets, dodging guided by `hit_threat`, and wand cooldown timing.
5. **Mini-Mines descent and Holy Mountain (`rooms/mines_chunks/`).** Multi-screen vertical shafts that combine terrain, liquids, enemies, and gold, with a Holy Mountain portal at the bottom.

## Procedural Randomization

Every room family is randomized on each soft reset: spawn jitter, left-right mirror flips, enemy types and positions, hazard pool widths, and wand loadouts all vary. This produces thousands of effective variants from roughly 15–20 hand-designed room templates, which is the diversity that generalization requires.

## Entry-State Checkpoints for Real Mines

When training moves to real Mines, snapshot states are saved at **failure bottlenecks**, such as mid-Mines combat, the approach to the Holy Mountain 1 portal, and the Holy Mountain 1 workshop. A snapshot records the player's loadout and HP together with the world seed and position, or an extracted Mines chunk.

**Half of training episodes start from full Mines starts and half from uncertain or failure-prone entry-state checkpoints.** This 50/50 split follows the combat practice of AlphaDefect, the failure-driven restarts of STS2 Zero-Search RL, and the per-skill entry buffers of CoGrow. The reasoning is simple: restarting at the point where the agent tends to fail gives it many more attempts at exactly the situations it has not yet mastered, instead of replaying the easy beginning of the run each time.

## Balanced Progress and the Speed-Dive Problem

A reward that pays only for depth invites a degenerate strategy. NetHack+ (Liu et al., 2026) showed that naive depth rewards teach agents to dive straight down the stairs while still weak, only to die immediately in the next biome. In Noita the same temptation exists: falling quickly downward earns depth but leaves the agent with little health, gold, or equipment.

To detect this, progress is measured with **`BAL_min`**. Each ingredient is clipped to `[0, 1]`, and

`BAL_min = min(depth / 4096, mean(hp_frac, gold / 500, kills / 4, wand_tier / 4))`.

Depth is pixels of descent. `hp_frac` is remaining health over maximum health. Gold, kills, and wand tier are divided by 500, 4, and 4 before the mean; that mean is the normalized power. Because the metric takes the minimum of depth and readiness, an agent that is deep but weak scores low, and an agent that is strong but has not descended also scores low. Only progress that is matched by readiness scores well, so reckless suicide-diving shows up immediately.

In the reward itself, depth is `+1` per new 64-pixel band of the room's own maximum. Readiness is not multiplied into that term. Gold, mana, and wand tier are not reward terms. `BAL_min` is the evaluation score that refuses to treat a deep, empty dive as success.

## Reward Structure

- **Progress:** `+1.0` per new 64-px band of maximum depth. The record only increases inside a room, so moving up and down cannot farm it. A step whose frame counter goes backwards, which is how a new room starts, pays no depth. `start_room` sets that watermark to the spawn `y`.
- **Objectives:** `+5.0` when the cleared flag rises; `+1.0` per new kill; `+0.1` times newly dealt damage, capped at `1.0` on that step. Gold is not a reward.
- **Survival:** loss and healing are fractions of one displayed 100 HP bar. The wire stores centi-HP of displayed hit points (`internal change × 25 × 100`). The loss is the larger of that wire fraction and the drop in health fraction, times `damage_taken_coef = 25`, so a full bar is `−25`. A heal on a step that did not also lose health is times `heal_coef = 1`. A rising died flag is `−2.0`. Every step, including a workshop step, costs `0.001`, and a workshop step pays nothing else.
- **Balanced readiness (`BAL_min`, evaluation metric):** the clipped minimum above. It is not added to the reward.

## Curriculum Stages and Graduation Gates

Training proceeds through five stages. A stage advances only when its promotion gate is met on held-out variants, measured by the lower bound of the 95% confidence interval, so that promotion reflects reliable performance rather than a lucky evaluation.

| Stage | Target Dates | Rooms / Environment | Enabled Action Heads (Masked) | Promotion Gate (Held-Out Variants, 95% CI Lower Bound) |
|---|---|---|---|---|
| **Stage 0: Plumbing** | Dec 20 – Jan 3 | Flat + step + hazard smoke room | All action heads (via Scripted Oracle) | `desync_per_1k == 0`, replay RMS ≤ 8 px, `A.sense()` p99 ≤ 2.5 ms |
| **Stage 1: Locomotion & Hazards** | Jan 4 – Jan 17 | Families 1 & 2 (randomized) | `move`, `vertical`, `alt(water)` | Reach goal ≥ **90%**; lava/fire death rate < **5%** |
| **Stage 2: Digging & Combat** | Jan 18 – Jan 31 | Families 3 & 4 (randomized) + 20% Stage 1 replay | + `aim_angle`, `aim_radius`, `fire`, `alt(kick)`, `wand` | Digging clear ≥ **80%**; Combat win rate ≥ **75%** |
| **Stage 3: Mini-Mines & Workshop** | Feb 1 – Feb 10 | Family 5 (multi-screen + HM1) | All combat heads + paused workshop head | Reach HM1 ≥ **70%**; legal workshop completion = **100%** |
| **Stage 4: Real Mines Seeds** | Feb 11 – Feb 20 | Real Mines (Rosie 16–64 envs, 50% full / 50% checkpoints) | Full action space | Held-out real Mines seeds: HM1 reach rate ≥ **40%**; beats scripted baseline |

The action heads are introduced gradually through masking (Chapter 06), so that early stages explore only the controls they need. Later stages mix in 15–20% of rooms from earlier stages, which prevents catastrophic forgetting, such as forgetting to avoid lava while learning to shoot.

## Optional Accelerator: Programmatic Expert and Behavior-Cloning Warm Start

A roughly 50-line **scripted oracle** is already written to verify every room family. Running it for about 10 minutes produces verified demonstrations that can be used for a **behavior-cloning warm start** or for **Apprentice-style step-level reward shaping** (Zhou et al., 2026) if PPO exploration stalls on digging or combat rooms.

## Alternatives Considered

| Alternative | Advantages | Why It Was Not Chosen |
|---|---|---|
| **Train directly on real Mines seeds from the first step** | No room-building effort. | Hard resets take 10–25 s; the agent dies within 5 s before seeing combat or digging; more than 80% of the compute budget would be wasted on deaths at the Mines entrance. |
| **Keep only the 3 small static `256×160` editor slots** | Already available in the repository. | The agent memorizes fixed coordinates and fails immediately on unseen rooms or real Mines (Stack More Levels, 2026). |
| **Curriculum without replaying earlier stages** | Simpler scheduler. | Catastrophic forgetting: the agent forgets how to avoid lava while learning to shoot. Always mix 15–20% of earlier-stage rooms into every later stage. |

## Questions and Answers

**Will custom rooms create a sim-to-real gap when moving to real Mines?** Both run inside the **exact same Noita engine and physics and use the same egocentric observation space**, so there is no physics sim-to-real gap. The only gap is the diversity of terrain geometry, which is closed by procedural randomization and left-right flips in custom rooms, by the multi-screen chunks of Family 5, and by moving to real Mines seeds in Stage 4 (Feb 11).

**How can checkpoint resets work in real Mines if Noita has no native save-state API?** There are two practical paths. On Rosie Linux, snapshot the `save00/` directory on `/dev/shm` at biome or chunk milestones, which takes about 20 ms on tmpfs, and relaunch or reload from the snapshot. Alternatively, extract real Mines biome chunks as custom pixel-scene rooms for instant soft-reset practice on hard enemy encounters.

## Verification

- **Oracle gate:** every new room family must be solvable by a simple scripted oracle at 95% or better before PPO training starts.
- **Generalization gate:** 20% of room seeds and variants, and 50 real Mines seeds, are held out strictly for evaluation and never used for training.
- **Checkpoint lift check:** compare the Stage 4 Holy Mountain 1 reach rate with 50% checkpoint sampling against 0% checkpoints on the same Rosie compute budget.

## References

- **Stack More Levels (Arimura et al., 2026, arXiv:2611.16175):** Scaling procedural training levels multiplied held-out win odds by 2.8–4.3× per 10× more levels; static small pools overfit.
- **NetHack+ (Liu et al., 2026, arXiv:2612.06161):** Checkpoint restarts beat single-life baselines by 8.6× on `BAL_min` (balanced depth and strength) and beat best-of-k full restarts by 1.6–2.8× for the same budget.
- **CoGrow (He et al., 2026, arXiv:2612.18192):** Per-skill entry-state checkpoint buffers focus online PPO directly on bottleneck stages instead of replaying already-solved early rooms.
- **STS2 Zero-Search RL (Chen & Xie, 2026, arXiv:2611.12088)** and **AlphaDefect (Chen et al., 2026, arXiv:2611.31076):** Starting 50% of training episodes from saved uncertain or failure-prone checkpoints solved late-game permadeath starvation.
- **Apprentice (Zhou et al., 2026, arXiv:2611.37849):** Programmatic experts that read internal game state provide cheap cold-start demonstrations and step-level criticality weighting.
