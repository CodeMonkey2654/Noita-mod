# Noita RL

Language for training a policy on Noita through the lockstep Lua mod. Implementation lives in `documentation/architecture/`. Why a choice was made lives in `documentation/research/`.

## Time and control

**Frame**:
One engine tick, about 1/60 s.
_Avoid_: tick (as a synonym for this), game step

**Step**:
One policy decision. In **Combat**, a **Step** holds a command for `K = 4` **Frames** (15 Hz). In **Workshop**, a **Step** is one atomic wand or perk operation and advances 0 **Frames**.
_Avoid_: decision, action (when you mean this unit of time)

**Mode**:
Either **Combat** or **Workshop**. The environment reports it as `info["mode"]` and selects which action head is live.

**Combat**:
The **Mode** where physics runs. The policy uses seven factorized action heads at 15 Hz.

**Workshop**:
The **Mode** where physics is paused in a Holy Mountain. The policy issues atomic wand, perk, and shop operations.

**Lockstep**:
The game waits for the next command before simulating the next **Step**. Training uses **Lockstep**. Real-time play does not.

## Episodes

**Scenario**:
A room blueprint, its **Room family**, the enabled action heads, and the loadout used for one episode.

**Room family**:
One of: locomotion, hazards, digging, combat, mines_chunks.

**Stage**:
A list of **Scenarios**, reward weights, and a promotion **Gate**.

**Checkpoint**:
A saved mid-run **Entry state** used to start later episodes, so late skills are not starved by permadeath.
_Avoid_: model checkpoint (that is a saved policy)

**Entry state**:
The snapshot stored in a **Checkpoint**: position, inventory, and world slice at a chosen moment.

**Desync**:
A sequence, frame-delta, or echo mismatch. The transition is truncated with `outcome="desync"` and is never used for a gradient.

**Option**:
A low-level goal-conditioned policy plus a termination rule. It reports `WORKING`, `DONE`, or `HELP`. Hierarchical RL only.

## Evaluation

**Eval suite**:
A frozen, versioned list of `(Scenario, seed)` pairs. Promotion and comparison use this list, not training rooms.

**Gate**:
A held-out promotion check between **Stages**. Thresholds live in [architecture 05](documentation/architecture/05-evaluation-and-mlflow-tracking.md).

**BAL_min**:
`min(normalized depth, normalized power)` for one episode. High depth with low **BAL_min** flags speed-diving.

**Privileged state**:
Training-only critic input (`info["privileged_state"]`). The deployed policy never sees it.
_Avoid_: critic_extra (the tensor key, not the concept)

**Scripted Oracle**:
A scripted policy that uses the same observation and action interface as the learned agent. A **Room family** is controllable only if this oracle clears it at high success.
