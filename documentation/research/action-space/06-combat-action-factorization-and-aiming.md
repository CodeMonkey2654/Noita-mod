# 06. Combat Action Factorization and Aiming

## What Combat Requires

In real Noita combat, the player does several things at once. They strafe left or right while levitating or dropping, aim a wand at an angle accurate to about 15 degrees, choose how far away the cursor sits for spells such as bombs, teleport bolts, and digging, and fire, kick, interact, drink or spray a water flask, or switch wands. An action space for combat has to express all of these choices in a single decision.

A single flat discrete action is not practical. Listing every combination gives `3 × 3 × 24 × 3 × 2 × 5 × 5 = 32,400` actions, which PPO cannot explore. Splitting the action into independent heads keeps the number of outputs small, but it introduces a credit-assignment problem: if the agent aims well but does not fire, a shared advantage can still penalize the aim choice, because the outcome did not depend on it.

## A Seven-Head Factorized Action

The combat action is a seven-head factorized space, `MultiDiscrete([3, 3, 24, 3, 2, 5, 5])`, with **45** logits in total:

- `move` (3): `left / idle / right`
- `vertical` (3): `idle / up_jump_fly / down`
- `aim_angle` (24): 24 polar bins of **15°** (`0°, 15°, ..., 345°`)
- `aim_radius` (3): `near (32 px) / mid (96 px) / far (192 px)`
- `fire` (2): `0 / 1`, with native press semantics on the rising edge
- `alt` (5): `none / kick / interact / spray_water_flask / throw_flask` (mutually exclusive)
- `wand` (5): `keep / slot_0 / slot_1 / slot_2 / slot_3`

Because the heads are separate categorical distributions, the joint log-probability of an action is the sum of the per-head log-probabilities, and the joint entropy is the sum of the per-head entropies. This additive structure is what makes per-head masking and per-head credit assignment straightforward.

### Polar Aiming

Aim is expressed in polar form: one head chooses a direction and another chooses a distance from the player. Polar aiming handles several different tasks with one interface. It can target enemies, aim at terrain to dig through it, lead a moving enemy, or point a water flask at the agent's own feet when it is on fire. A target-pointer scheme that simply selects an enemy index could aim at enemies but could not do any of the others.

Discrete angle bins are preferred over a continuous aim. A unimodal Gaussian over `(aim_x, aim_y)` averages opposite directions, which can make the agent aim at the wall between two enemies, and it is notoriously noisy under PPO's entropy bonus. Twenty-four discrete 15° bins can represent several candidate targets cleanly.

## Action Heads and Native Controls

| Head | Cardinality | Values | Lua `ControlsComponent` Mapping |
|---|---|---|---|
| `move` | 3 | `0=idle, 1=left, 2=right` | `mButtonDownLeft`, `mButtonDownRight` |
| `vertical` | 3 | `0=idle, 1=up(jump+fly), 2=down` | `mButtonDownJump` + `mButtonDownFly` + `mButtonDownUp` / `mButtonDownDown` |
| `aim_angle` | 24 | `k ∈ 0..23`, `θ = k * 15°` | `ax = cos(θ), ay = sin(θ)` → `mAimingVector(ax*r, ay*r)`, `mMousePosition(cx+ax*r, cy+ay*r)` |
| `aim_radius` | 3 | `0=32px, 1=96px, 2=192px` | `r` above (matters for bombs, digging, teleport bolt) |
| `fire` | 2 | `0=off, 1=fire` | `mButtonDownFire` and `mButtonDownLeftClick`, press frame `GameGetFrameNum() + 1` every held frame |
| `alt` | 5 | `0=none, 1=kick, 2=interact, 3=water, 4=throw` | `mButtonDownKick` / `mButtonDownInteract` / quick-switch water flask + right-click spray / throw |
| `wand` | 5 | `0=keep, 1..4=slot 0..3` | `Inventory2Component` active item switch (no-op if slot empty, masked!) |

Every action is applied through the native `ControlsComponent`, so the physics remains exactly that of the game. Aiming is written as an exact polar vector `(cos θ, sin θ) * radius` into `mAimingVector` and `mMousePosition`.

## Action Masking

Every room and curriculum stage specifies which heads are enabled. For example, Stage 1 locomotion enables only `move` and `vertical`. Disabled heads are forced to the neutral value `0` in the policy and in mod decoding.

Masking must be applied consistently in the learning objective, not only at sampling time. A disabled head has only one legal value, so its output carries no information and should contribute nothing to the gradient. If a disabled head were still counted in the log-probability, its probability would be 1 and its log-probability 0, which is harmless for the ratio, but if it were counted in the entropy bonus, the optimizer would be rewarded for shaping a distribution that can never affect behavior. Disabled heads are therefore excluded from both the log-probability terms and the entropy terms. Illegal individual choices, such as switching to an empty wand slot, are masked in the same way: masked choices receive probability zero and are never sampled. Strict legal-action masking of this kind eliminated wasted exploration on illegal actions in plain PPO in AlphaDefect (Chen et al., 2026).

## Credit Assignment Between Aim and Fire

Masked `MultiDiscrete` PPO is the starting point. Two refinements address the coupling between aiming and firing.

When `fire == 0`, the aim had no effect on the outcome, so the `aim_angle` and `aim_radius` entropy and policy-gradient terms are zeroed for that step. Alternatively, `fire` can be conditioned on the sampled `aim_angle` autoregressively, which costs only two logits and negligible latency.

If combat aim-fire coordination still stalls, **VDN-PPO** can be enabled. It decomposes the advantage per head (Flavin & Sen, 2026), and in that work it raised multi-head PPO reward from 6.7 to 82–89 on hybrid shooting tasks.

## The Action Command File

Actions travel from Python to the mod in `noita_rl_act.txt`, an explicit structured command written as a single ASCII line and installed atomically with `os.replace`:

```
# seq move vert aim_bin aim_r fire alt wand cmd repeat
42 2 1 6 1 1 0 0 -1 4
```

The line holds 10 space-separated integers. It is fast to parse in Lua with no JSON overhead, it works with the `FileChannel` atomic file swap, and the `cmd` field extends cleanly to a workshop command code when `in_workshop == true`. The `seq` field ties the command to the observation it answers, and `repeat` carries the number of frames the command is held, as described in Chapter 07.

## Echoed Actuation

The mod echoes the exact command it applied in the next observation packet. Python compares the echo with the command it sent and drops any transition with a protocol or actuation mismatch rather than training on corrupted actions. This guarantees that every stored transition pairs an observation with the action that was actually executed.

## Alternatives Considered

| Alternative | Advantages | Why It Was Not Chosen |
|---|---|---|
| **Continuous Gaussian `(aim_x, aim_y)` head** | Unlimited angle precision. | A unimodal Gaussian averages opposite directions (aiming at the wall between two enemies) and is notoriously noisy with PPO entropy bonuses; 24 discrete 15° bins represent multimodal targets cleanly. |
| **4-key cardinal aiming** | Simple to wire to the keyboard. | 45° quantization misses enemies 100 px away by up to 40 px, a guaranteed miss on small Noita enemies. |
| **Joint `Discrete(32400)` action space** | Captures all dependencies natively. | Completely intractable for on-policy PPO exploration. |
| **Pure target-pointer aiming (pick enemy index)** | Perfect automatic aim at enemies. | Cannot aim at **terrain to dig**, **lead moving enemies**, or **spray water at the agent's own feet** when on fire. Polar 24-bin aiming handles enemies, digging, and self-extinguishing uniformly. |

## Questions and Answers

**Is 15° (24 bins) accurate enough for distant enemies?** At 120 px, a typical Mines engagement range, ±7.5° corresponds to ±15 px, roughly the hitbox of a Hiisi or Slime Shooter, and most starter wands already have 3–10° of innate spread. If more precision is needed later, 36 bins (10°) is a one-line configuration change.

**Isn't `spray_water_flask` a macro rather than a raw button?** It maps cleanly to Noita's real inventory action: select the water flask slot, hold alt-fire to spray for the 4-frame step, then return to the previous wand. Giving fire-extinguishing a single `alt` value prevents the agent from dying to fire for millions of steps while trying to discover a three-step inventory sequence.

## Verification

- **Replay fidelity:** 30 seconds of human play, recorded and replayed through the structured commands, achieves at most 8 px RMS trajectory error.
- **Actuation echo test:** `act/echo_mismatch_rate == 0.0` across 100k random legal steps.
- **Aiming oracle:** a scripted oracle using the 24-bin polar space hits moving targets in Combat Room 1 with at least 90% accuracy.

## References

- **Revisiting Action Factorization for Complex Action Spaces (Flavin & Sen, 2026, arXiv:2606.26574):** Benchmarked 6 factorization strategies across 220+ configurations including Hybrid-Shoot; recommends a shared encoder with branching heads and a VDN-PPO factored critic (raising final reward from 6.7 to 82–89), and autoregressive conditioning when sub-actions are tightly coupled, such as aim and fire.
- **AlphaDefect (Chen et al., 2026, arXiv:2611.31076):** Strict legal action masking eliminated wasted exploration on illegal actions in plain PPO.
