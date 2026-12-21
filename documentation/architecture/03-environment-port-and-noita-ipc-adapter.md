# The environment and the lockstep frame

The environment's job is narrow. It turns one binary frame into an actor observation, a reward, a termination flag, and an info dict, and it turns one action row back into a command the mod can apply. `ObservationEncoder` and `ActionDecoder` are the two translators. `FileChannel` is the transport. `RewardCalculator` is the score.

## The frame

`noita_rl_obs.bin` is a little-endian buffer of exactly 19,454 bytes with no padding. The codec is `Packet` in `src/noita_rl/environment/packet.py`. The Lua writer is `mod/files/agent/packet.lua`, and `Packet.SIZE` is the same integer. A frame that is any other length, or whose magic is not `NRCH`, or whose 16-bit header field is not 5, or whose CRC32 does not match, is rejected.

The CRC32 lives at bytes 12–16. Both sides hash every byte outside that field. Python uses `zlib.crc32`. Lua uses the same reflected polynomial, `0xEDB88320`, with the usual initial and final xor. The sequence number lives at bytes 8–12. `FileChannel` reads those four bytes before it decodes, and it accepts the frame only when the on-wire sequence, the decoded sequence, and the command it just sent are the same number.

The 16-byte prefix is magic, the 16-bit field, a zero 16-bit pad, the sequence, and the CRC. Then 54 scalar bytes, format `<IHBBqHHiHHffi8BhHH`, starting at offset 16. Then the arrays, row-major, starting at offset 70.

| Offset | Bytes | Field |
|---:|---:|---|
| 0 | 4 | `NRCH` |
| 4 | 2 | header field `5` |
| 6 | 2 | zero |
| 8 | 4 | sequence |
| 12 | 4 | CRC32 |
| 16 | 54 | scalars |
| 70 | 4096 | `grid_fine` uint8 `[64, 64]`, classes `0..23` |
| 4166 | 2048 | `grid_macro` uint8 `[2, 32, 32]`, class then visited `0/1` |
| 6214 | 6144 | `entities` float32 `[64, 24]` |
| 12358 | 512 | `entity_type` int64 `[64]`, values `0..255` |
| 12870 | 64 | `entity_mask` uint8 `[64]` |
| 12934 | 512 | `entity_grid_pos` float32 `[64, 2]` |
| 13446 | 256 | `wand_stats` float32 `[4, 16]` |
| 13702 | 832 | `wand_spells` int64 `[4, 26]`, values `0..511` |
| 14534 | 416 | `wand_spell_charges` float32 `[4, 26]` |
| 14950 | 192 | `items` float32 `[4, 12]` |
| 15142 | 32 | `item_material` int64 `[4]`, classes `0..23` |
| 15174 | 256 | `player` float32 `[64]` |
| 15430 | 3072 | `workshop_spells` float32 `[64, 12]` |
| 18502 | 512 | `workshop_spell_ids` int64 `[64]` |
| 19014 | 96 | `workshop_perks` float32 `[3, 8]` |
| 19110 | 24 | `workshop_perk_ids` int64 `[3]` |
| 19134 | 64 | `owned_perks` uint8 `[64]` |
| 19198 | 256 | `privileged_state` float32 `[64]` |

The scalar block carries the frame index, `frame_delta`, an outcome byte (`0` none, `1` death, `2` clear, `3` timeout, `4` desync), a mode byte (`0` combat, `1` workshop), biome id `0..31`, the combat-head bitfield `enabled_heads` (default `0x7F`), `alt_legal` (default `0x1F`), maximum depth, episode kills, a flags word (bit 0 died, bit 1 cleared), cumulative damage dealt, cumulative damage taken in centi-HP, gold, the eight-byte echo of the command that was applied, the echoed command as an int16, workshop step count, and `shop_mask`.

`frame_delta` is the applied `repeat`. Combat training sends 4. A workshop command sends 0, and the answering frame's `frame_delta` is 0. `NoitaEnvironment` treats any mismatch between `frame_delta` and `repeat`, or any mismatch in the echoed heads, as a desync: the step is truncated, the transition is marked invalid, and the episode summary counts it.

Workshop tensors and `owned_perks` are written as zeros while mode is combat. `ObservationEncoder.encode` zeros them again on the actor side, so a stale shop cannot leak into a combat step. `privileged` is copied out through `ObservationEncoder.privileged` and placed on `StepInfo`. It is not a key of the actor observation.

Integer identifiers are int64 on the wire. Lua's writer stores a negative 64-bit value as zero. The ranges the frame is allowed to carry are non-negative, and the Python decoder rejects a class, spell id, entity type, or biome outside those ranges. After decoding, `ObservationEncoder` runs `nan_to_num` and clips continuous actor features and the privileged vector to `[-10, 10]`, except `entity_grid_pos`, which is clipped to `[-1, 1]`. Spell charges keep their lower bound of −1 inside that clip.

## What the grids and entities mean

`grid_fine` is 4 pixels per cell over x `[-128, +128]` and y `[-80, +176]` around the body center `(wx, wy - 4)`. `grid_macro` is 16 pixels per cell over x `[-256, +256]` and y `[-160, +352]`. Both windows hang below the player. A pooled macro cell keeps the class with the higher priority. Names are mapped once through `CellFactory_GetName`. Hazard gases (`gas`, `_gas`, `fumes`) are classified before any liquid or solid substring, and `steam` and `smoke` are air. Vanilla `magic_liquid_polymorph`, `magic_liquid_teleportation`, `magic_liquid_protection_all`, `magic_liquid_berserk`, and the other `magic_liquid_*` rows are matched by their full names. `oil` and `soil` use a word boundary, so soil stays a soft solid. The macro's second channel is a visited bit.

Entities are collected inside 384 pixels. Each bucket is sorted by distance and then truncated, so the nearest bodies win: 20 projectiles, 16 enemies, 12 explosive props, and 16 pickups, in slots 0–19, 20–35, 36–47, and 48–63. Each row is 24 floats. Closing speed is clamped to `[-2, 2]`. Time to closest approach is in frames; the threat is nonzero only for `0 < t_cpa < 90`, which is 1.5 seconds at 60 fps, and the stored feature is `t_cpa / 90` clipped to `[0, 1]`. Windup is the fraction of that same 90-frame window remaining until `mNextFrameUsable`; a past frame is idle. `entity_grid_pos` is `(row, col)` in `[-1, 1]` on the centers of the fine cells. With `align_corners=True`, −1 and +1 are the centers of the corner 4 px cells, so the window of centers runs from `(-126, -78)` to `(126, 174)`. The encoder swaps to `(x, y)` for `grid_sample`. Own harmless shots are dropped. Own bombs and friendly-fire projectiles stay.

The player vector is 64 floats: kinematics, health and gold and depth, an 8-slot one-hot, sixteen stain timers, sixteen perk and immunity flags, and an 8-float goal block. `A.body_flags` reads polymorph from the `polymorphed` tags, stain intensities from `StatusEffectDataComponent.stain_effects`, combat perks from run flags, shield cooldown from `EnergyShieldComponent`, and `hm_collapsed` and `steve_spawned` from globals. Depth is `clamp(world_y / 2000, -1, 5)`. There is no absolute `x` or `y` in this vector. Those coordinates exist only in `privileged_state`.

While a wand's entity ids are unchanged, `refresh_live` still rewrites mana fraction and the cast and reload countdowns every decision. Always-cast spells are the children whose `ItemComponent.permanently_attached` flag is set, counted up to four. `A.observe` calls `Loadout.bind` with `Grid.classify`, so a flask's `item_material` is the same 24-class id as the grid. The Python tables beside the learned embeddings are `ENTITY_CONTENT` at `[256, 12]` and `SPELL_CONTENT` at `[512, 16]`. Entity rows 1–31, 32–51, 52–79, and 96–111 are family prototypes (enemy, projectile, explosive, pickup), with overrides for explosive projectiles, gold, wands, and portals. Spell rows cycle six hand-set families, and shop ids 1, 5, 6, 8, 11, and 38 have their own mana and damage. They are not a dump of every vanilla spell.

## The command line

`noita_rl_act.txt` is one ASCII line, written to a temporary file and renamed into place:

```text
seq move vert aim_bin aim_r fire alt wand cmd repeat
```

Combat heads are move `0..2`, vertical `0..2`, aim bin `0..23`, aim radius `0..2`, fire `0..1`, alt `0..4`, and wand `0..4`. `Command` rejects an index outside those ranges. `cmd` is `-1` during combat (no menu action), `-2` to restart the room, `0` to restart outside the workshop and `DONE` inside it, `1..99` to select a course room outside the workshop, `1..3` to pick a perk, `4` to reroll, and `5..10` to buy shop slots `0..5`.

`ActionDecoder.mask` is what makes an index legal. A combat head whose bit in `enabled_heads` is clear is all false, then index 0 is forced true if nothing remains. The alt head is further limited by `alt_legal`. The wand head allows slot 0 and whichever of the four wands has a nonzero presence stat. In workshop mode every combat head is forced to index 0, because combat buttons are not the decision.

The workshop mask is 299 booleans, matching `N_WORKSHOP` and the default `AGENT__WORKSHOP_ACTIONS`. Index 0, `DONE`, is always legal. Indices `1..3` open when that perk id is positive and not yet picked. Index `4` opens when gold covers the reroll cost. Indices `5..10` open when the corresponding `shop_mask` bit is set and gold covers the price. Indices `11..298` stay closed. If the mode is combat, or `workshop_steps` is already at `max_workshop_steps`, only `DONE` remains. `decode` snaps any illegal combat index to 0 and any illegal workshop index to `DONE`, then writes `repeat = 0` in the workshop and `repeat = frame_skip` in combat.

The mod's interpreter uses the same indices. A visit increments its step counter, and the command that brings the counter to 16 is closed before a perk, reroll, or purchase is applied. The Python mask still allows those ops when the packet reports 15 steps already taken. The shared contract is the index list 0 through 10 and a cap of 16.

While a workshop visit is open, `noita_editor_pre_update` releases controls and writes the body's velocity to zero. The frame counter is not frozen. Because `repeat` is 0, the next game frame is already due for a new command, and `frame_delta` on the answer is 0 so the echo check passes.

If the next command does not arrive within 500 ms, `A.exchange` sets the desync flag, releases controls, and `Packet.mark_desync` rewrites outcome byte 4 (offset 22) and restamps the CRC.

## Reward, episode flags, and rooms

`RewardCalculator` always charges `step_cost` (0.001). A workshop step returns that charge and nothing else. A combat step adds 1 for each new 64-pixel band of `max_depth_px`, the clear bonus 5 when the cleared flag rises, 1 per new kill, and `0.1` times new damage dealt, capped at 1. Gold is not rewarded. Damage and healing are fractions of one displayed 100 HP bar. The wire stores centi-HP of displayed hit points (`internal_delta * 25 * 100`). The loss on a step is the larger of that wire delta, divided by 100 and then by 100, and the drop in `player` health fraction. It is multiplied by `damage_taken_coef` 25, so a full bar is −25. Healing on a step that did not also lose health is multiplied by `heal_coef` 1. A rising died flag subtracts 2. If the frame counter goes backwards, the depth term for that step is 0: `start_room` sets `run.max_depth` to the spawn `y`, and the calculator treats the lower frame as a new room.

`Environment.step` and `NoitaEnvironment.step` set `terminated` on death or clear, and `truncated` on timeout or desync. The info dict is a `StepInfo`: mode, mask, privileged vector, outcome, optional `EpisodeSummary`, frame, `frame_delta`, and scenario name. The summary's depth, health fraction, gold, kills, and wand tier are what `BAL_min` later reads. How those episodes are aggregated is the [evaluation chapter](05-evaluation-and-mlflow-tracking.md).

`mod/files/rooms/catalog.lua` builds the training rooms. Families are `locomotion`, `hazards`, `digging`, `combat`, and `mines_chunks`. A blueprint string is `NRE3:width:height:spawn:tiles:objects:goal:objective:time:name`, at most 64 tiles on a side. The same scenario and seed rebuild the same tiles, spawns, mirror, hazard shift, and starter wand. The mod holds a finished episode for 30 frames (`HOLD_FRAMES`) so the outcome is visible, then starts the next room after a clear and the same room after a failure.

The toy `Environment` does not run that catalog. It walks a depth counter, emits a legal combat frame, and exists so the agent, the reward, and the tests can run without a game. `NoitaEnvironment.reset` sends `cmd = -2` and waits for the first real frame.
