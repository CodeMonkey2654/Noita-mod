# 08. Hierarchical and Workshop Action Split

## Two Timescales of Play

Noita is not one uniform control problem. It is a **two-timescale semi-Markov decision process**.

The first timescale is **fast motor control**, running at 15 Hz in real-time physics: moving, levitating, dodging projectiles, digging, and aiming and firing wands in the Mines and combat rooms.

The second is **slow strategic and deck-building decisions**, made while physics is paused and play is effectively turn-based. In a **Holy Mountain** between biomes, the player picks one of three perks, buys spells and wands from the shop, and edits the spells on wands. Trying to perform wand editing through 15 Hz keyboard and mouse clicks is hopeless for reinforcement learning: it would require hundreds of brittle GUI steps, would provide almost no gradient signal, and would delay reward enormously.

AlphaDefect (Chen et al., 2026) solved this same split in Slay the Spire 2 with plain PPO by using **separate combat and non-combat policy and value heads on a shared encoder**. JoyTwin (Zhou et al., 2026) and CoGrow (He et al., 2026) showed how a fast reactive PPO executor can be paired with a slow strategic planner or skill tree.

## Two Mutually Exclusive Action Modes

The policy has two mutually exclusive action modes, selected by a mod flag `in_workshop`.

**Real-time combat (`in_workshop == false`, 15 Hz).** The agent uses the seven-head combat action space of Chapter 06, and physics advances `K = 4` frames per step.

**Paused Holy Mountain workshop (`in_workshop == true`, turn-based).** When the player enters a Holy Mountain workshop trigger, the mod **pauses world physics** (`editing = true`) and emits the full workshop state described in Chapter 04. The agent then executes **atomic, legal workshop operations** through a dedicated **Workshop Action Head** until it selects `DONE`, which clears `editing` and resumes 15 Hz play.

Because each workshop operation is atomic, the agent chooses *what* to do, such as picking a perk or moving a spell, and the mod carries out the mechanics. The policy never has to learn the GUI interaction itself.

## Separate Value Heads and Semi-MDP Credit Assignment

The two modes use different discounts, because a step means something different in each.

Combat steps discount at `γ_combat = 0.995` per 15 Hz step.

Workshop decisions discount across the **entire next biome**: `γ_workshop = 0.99` per workshop step, with the return bootstrapping from the value at biome entry after the workshop. A good spell or perk purchase then receives clean credit for surviving the next biome. Under a single flat discount, that credit would vanish: a biome of roughly 2,000 combat steps would shrink it by `0.995^2000 ≈ 0.00004`.

In the training loop, each transition records its mode, and losses are computed per mode and summed, with entropy and masks applied per head.

## The Combat Policy as a Goal-Conditioned Option

The 15 Hz combat policy is designed so that it can later serve as a goal-conditioned option in a hierarchical system. The `player` vector already carries goal context: `has_goal`, `goal_ux`, `goal_uy`, `log1p(goal_dist)/7`, and `in_goal` (Chapter 01). The combat policy can therefore be conditioned on an objective and a goal, which makes it a reusable low-level skill executor.

In a later hierarchical stage, a slow high-level planner, such as a CoGrow skill tree or a JoyTwin planner at 0.2 Hz, simply sets the objective and goal direction and receives a `WORKING / DONE / HELP` status, without changing any weight of the low-level motor interface.

## Workshop Action Head

The workshop head is one categorical distribution. Its live indices are `0..10`. Index `0` is `DONE`. Indices `1..3` pick altar perks `0..2`. Index `4` rerolls the altar. Indices `5..10` buy shop offers `0..5`. The categorical width is 299 so later ops have room, and every index outside `0..10` is masked closed. An index inside `0..10` is open only when the offer exists and the player can pay. Outside the workshop, and on a visit that has already taken 16 steps, only `DONE` is open.

| Index | Operation | When it is legal |
|---|---|---|
| `0` | `DONE` | Always. Closes the workshop and combat resumes at `K = 4`. |
| `1..3` | `PICK_PERK` | The corresponding perk id is present and not yet picked. |
| `4` | `REROLL_PERKS` | Gold covers the reroll cost stored on the altar perks. |
| `5..10` | `BUY_SHOP_ITEM` | That shop slot is offered and gold covers its price. |

The mod applies the chosen index itself. The policy never drags a spell through the wand GUI. A visit ends when the agent selects `DONE`, or when the step cap of 16 forces the visit closed.

### Hierarchical Option Interface

```python
# Low-level policy signature (identical in flat PPO and later hierarchical stages):
#   obs["player"] carries (has_goal, goal_ux, goal_uy, goal distance)
#   status returned to high-level planner: "WORKING" | "DONE" | "HELP"
#   commands from high-level planner (JoyTwin / CoGrow style): DELEGATE(skill, goal) | CHECK | PAUSE
```

## Alternatives Considered

| Alternative | Advantages | Why It Was Not Chosen |
|---|---|---|
| **Operate Noita's drag-and-drop wand UI with raw mouse and keys** | No custom workshop Lua code. | Requires pixel-accurate drag-and-drop across inventory slots while also learning combat; unlearnable in the project timeframe. |
| **Hardcode scripted rules for Holy Mountains permanently** | Easy to ship. | Misses wand-building synergies and perk adaptation, such as choosing Fire Immunity over Explosion Immunity depending on the current wand. Atomic workshop actions let PPO learn real strategy. |
| **Single flat discount `γ = 0.995` across combat and workshop** | One PPO loop. | `0.995^1500 = 0.0005`: a perk picked in Holy Mountain 1 gets essentially no gradient from surviving Coal Pits 100 seconds later. Separate semi-MDP credit assignment fixes this. |

## Questions and Answers

**Is pausing physics in the Holy Mountain cheating?** In vanilla Noita, Holy Mountains are safe rooms with no enemies unless the player angers the gods, and human players routinely spend 2–5 minutes calmly reading spells and editing wands. Pausing physics while `in_workshop == true` models the same safe-room pause without wasting about 18,000 idle simulation frames.

**What if an agent never chooses `DONE`?** Workshop visits are capped at `max_workshop_steps = 16`. Once that many steps have been taken, the mask leaves only index `0`, and the mod closes the visit.

## Verification

- **Unit test:** entering a Holy Mountain room sets `in_workshop == true`, freezes `GameGetFrameNum()` (or physics updates) across workshop steps, applies `PICK_PERK(0)` accurately, and resumes `K = 4` lockstep immediately on `DONE`.
- **Goal-conditioning sanity check:** setting `has_goal=1` with a reach-goal objective versus a kill-all objective switches the low-level policy's behavior cleanly in the same room.

## References

- **AlphaDefect (Chen et al., 2026, arXiv:2611.31076):** Separate combat and non-combat policy and value heads on a shared encoder enabled one PPO network to master both turn-by-turn combat and between-fight deck, shop, and route choices (62–77% win rate at Ascension 10 versus 11–20% for humans).
- **HiSTEVE 1.0 (Tang et al., 2026, arXiv:2610.31162):** Separating GUI and inventory handling from in-world motor control prevents interface noise from corrupting physical policies.
- **CoGrow (He et al., 2026, arXiv:2612.18192):** Co-evolving a skill tree over PPO-trained low-level controllers raised Craftax roguelike success from 22.68% (PPO-RNN) to 40.13% (+76.9% relative).
- **JoyTwin (Zhou et al., 2026, arXiv:2612.07498):** A two-loop interface of slow planner and fast executor (`delegate / check / pause` commands, `WORKING / DONE / HELP` status, and version checks) prevents stale high-level commands from fighting reactive low-level control.
