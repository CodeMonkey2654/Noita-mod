# Observation frame

Little-endian frame in `noita_rl_obs.bin`. Total size **19454** bytes. No padding.
`NRCH`, `VERSION` `5` as a `u16`. The CRC32 sits at bytes 12..16 and covers every
other byte (the same value as `zlib.crc32`). The file is written to
`noita_rl_obs.bin.tmp` and renamed into place.

Python reads the sequence from bytes 8..12 and accepts the frame only when that
sequence, the decoded sequence, and the command sequence are the same.

## Prefix (16 bytes)

| Offset | Type | Field |
|---:|---|---|
| 0 | 4s | `NRCH` |
| 4 | u16 | `VERSION` (`5`) |
| 6 | u16 | zero |
| 8 | u32 | `seq` |
| 12 | u32 | CRC32 |

## Scalars (54 bytes, offset 16)

Format `<IHBBqHHiHHffi8BhHH`.

| Offset | Type | Field |
|---:|---|---|
| 16 | u32 | `frame` |
| 20 | u16 | `frame_delta` (equals the applied `repeat`; `0` in the workshop) |
| 22 | u8 | `outcome` (`0` none, `1` death, `2` clear, `3` timeout, `4` desync) |
| 23 | u8 | `mode` (`0` combat, `1` workshop) |
| 24 | i64 | `biome_id` (`0..31`) |
| 32 | u16 | `enabled_heads` (bit per combat head, default `0x7F`) |
| 34 | u16 | `alt_legal` (bit per alt value, default `0x1F`) |
| 36 | i32 | `max_depth_px` |
| 40 | u16 | `kills` (episode total) |
| 42 | u16 | flags: bit 0 died, bit 1 cleared |
| 44 | f32 | `damage_dealt` (cumulative displayed HP) |
| 48 | f32 | `damage_taken` (cumulative centi-HP) |
| 52 | i32 | `gold` |
| 56 | 8×u8 | echo `move, vert, aim_bin, aim_r, fire, alt, wand, repeat` |
| 64 | i16 | `echo_cmd` |
| 66 | u16 | `workshop_steps` |
| 68 | u16 | `shop_mask` |

The echoed fields are the command that this sequence applied. A bad echo or a
`frame_delta` that is not the command's `repeat` is a desync.
`DamageModelComponent` `hp` is displayed hit points divided by 25 (`4.0` is a
100 HP bar). Fractions use the component values. `damage_dealt` sums displayed
hit points, and `damage_taken` stores those hit points times 100.

## Payload (offset 70)

Row-major. `grid_macro` is channel-major: `channel * 1024 + row * 32 + col`.
Integer ids are little-endian `i64` on the wire and `int64` after decoding.
Workshop tensors and `owned_perks` are zero while `mode` is combat.

| Offset | Bytes | Wire | Shape |
|---:|---:|---|---|
| 70 | 4096 | u8 | `grid_fine[64, 64]` classes `0..23` |
| 4166 | 2048 | u8 | `grid_macro[2, 32, 32]` (class, then visited `0/1`) |
| 6214 | 6144 | f32 | `entities[64, 24]` |
| 12358 | 512 | i64 | `entity_type[64]` values `0..255` |
| 12870 | 64 | u8 | `entity_mask[64]` |
| 12934 | 512 | f32 | `entity_grid_pos[64, 2]` |
| 13446 | 256 | f32 | `wand_stats[4, 16]` |
| 13702 | 832 | i64 | `wand_spells[4, 26]` values `0..511` |
| 14534 | 416 | f32 | `wand_spell_charges[4, 26]` |
| 14950 | 192 | f32 | `items[4, 12]` |
| 15142 | 32 | i64 | `item_material[4]` classes `0..23` |
| 15174 | 256 | f32 | `player[64]` |
| 15430 | 3072 | f32 | `workshop_spells[64, 12]` |
| 18502 | 512 | i64 | `workshop_spell_ids[64]` |
| 19014 | 96 | f32 | `workshop_perks[3, 8]` |
| 19110 | 24 | i64 | `workshop_perk_ids[3]` |
| 19134 | 64 | u8 | `owned_perks[64]` |
| 19198 | 256 | f32 | `privileged_state[64]` |

## Materials

`grid_fine` is 4 px/cell over x `[-128, +128]` and y `[-80, +176]` around the
body center `(wx, wy - 4)`. `grid_macro` is 16 px/cell over x `[-256, +256]`
and y `[-160, +352]`. A pooled cell keeps the class with the higher priority.

| ID | Class | Priority |
|---:|---|---:|
| 0 | AIR | 0 |
| 1 | SOFT_SOLID | 1 |
| 2 | MED_SOLID | 2 |
| 3 | HARD_SOLID | 4 |
| 4 | INDESTRUCTIBLE | 5 |
| 5 | WATER | 8 |
| 6 | BLOOD | 9 |
| 7 | OIL_ALCOHOL | 12 |
| 8 | SLIME_HONEY | 11 |
| 9 | TOXIC_SLUDGE | 17 |
| 10 | POISON_FREEZE | 18 |
| 11 | ACID | 21 |
| 12 | LAVA | 22 |
| 13 | FIRE_PLASMA | 20 |
| 14 | POLYMORPHINE | 23 |
| 15 | AMBROSIA | 10 |
| 16 | TELEPORTATIUM | 13 |
| 17 | BUFF_LIQUID | 7 |
| 18 | HAZARD_GAS | 15 |
| 19 | GOLD_POWDER | 6 |
| 20 | PORTAL_OR_GOAL | 14 |
| 21 | HAZARD_OTHER | 19 |
| 22 | SOLID_OTHER | 3 |
| 23 | LIQUID_OTHER | 16 |

Names are mapped once through `CellFactory_GetName`. Live cells come from
`noitapatcher.nsew.world_ffi`. If that module is missing, the room tile buffer
is used and the visited channel still updates. Editor tiles: 1 air, 2 rock,
3 wood, 4 steel wall, 5 water, 6 lava, 7 snow, 8 gold.

## Entities

Range 384 px. Slots 0–19 projectiles, 20–35 enemies, 36–47 explosive props,
48–63 pickups. `entity_grid_pos` is `(row, col)` in `[-1, 1]`. The encoder swaps that pair to
`(x, y)` for `F.grid_sample(..., align_corners=True)`, so `-1` and `+1` are the
centers of the corner 4 px cells (`dx` `-126` and `126`, `dy` `-78` and `174`):
`col = clamp((dx + 126) / 126 - 1, -1, 1)`,
`row = clamp((dy + 78) / 126 - 1, -1, 1)`.
An entity outside the window clamps to the nearest edge.

| Index | Feature |
|---:|---|
| 0, 1 | `dx / 384`, `dy / 384` |
| 2, 3 | unit direction |
| 4 | `log1p(dist) / log1p(384)` |
| 5, 6 | `dvx / 200`, `dvy / 200` |
| 7 | `clamp(hitbox_px / 32, 0, 2)` |
| 8 | `hp / max_hp` |
| 9 | `log1p(max_hp * 25) / 5` (displayed hit points) |
| 10 | line of sight for the nearest 16 threats |
| 11 | `clamp(-(dx*dvx + dy*dvy) / (dist*200), -2, 2)` |
| 12 | hit threat when `0 < t_cpa < 90` frames (1.5 s at 60 fps) |
| 13 | `clamp(t_cpa / 90, 0, 1)` |
| 14 | `log1p(damage * 25) / 5` |
| 15 | `clamp(blast_radius / 64, 0, 2)` |
| 16 | `clamp(gravity / 400, -1, 2)` |
| 17 | `clamp(bounces_left / 5, 0, 1)` |
| 18 | attack windup |
| 19 | `0.5 * aggro + 0.5 * flying` |
| 20–23 | family enemy, projectile, explosive, pickup |

Own harmless shots are dropped. Own bombs and friendly-fire projectiles stay.

## Player

No absolute world x or y. `depth_norm` is `clamp(world_y / 2000, -1, 5)`.

| Indices | Fields |
|---|---|
| 0–7 | `vx/200`, `vy/200`, on ground, in liquid, aim x, aim y, `aim_radius/256`, polymorphed |
| 8–15 | `hp/max_hp`, `log1p(display_hp)/5`, fly fraction, air fraction, `log1p(gold)/10`, hurt fraction, depth, active slot is a wand |
| 16–23 | one-hot of slots 0–7 |
| 24–39 | fire, wet, toxic, poison, acid, oil, blood, slime, berserk, ambrosia, teleport, polymorph timer, invisibility, stainless, freezing, electrified |
| 40–55 | fire, toxic, explosion, melee, and electric immunity; breathless; tinker; all-seeing; edit-here; vampirism; glass cannon; shield; shield cooldown; repulsion; homing; saving grace |
| 56–63 | has goal, goal x, goal y, `log1p(dist)/7`, in goal, time remaining, Holy Mountain collapsed, Steve spawned |

Aim radii are 32, 96, and 192 px.

## Wands, items, workshop, critic

`wand_stats`: present, active, shuffle, spells per cast `/8`, cast delay seconds,
recharge seconds, `log1p(mana_max)/8`, mana fraction, `log1p(charge)/7`,
`capacity/26`, `spread/45`, `speed/2`, always-cast count `/4`, cast cooldown,
recharge cooldown, self-damage spell.

`wand_spell_charges` is `-1` when the spell is infinite, otherwise remaining
uses over the maximum. Spell rows stay cached until the wand ids change.

`items` (quick slots 5–8): present, active, flask, pouch, tablet, stone or egg,
fill, extinguisher, lethal liquid, buff liquid, throwable, sprayable.

`workshop_spells`: `container/5`, `slot/25`, always-cast, `mana/200`,
`delay/60`, `recharge/60`, uses (`-1` or `/10`), `price/1000`, projectile,
modifier, digging, hazard. Container `5` is the shop and `4` is the bag.

`privileged_state`: seed bucket, scenario, biome, difficulty, stage, room width,
room height, absolute x, absolute y, remaining enemy HP, living count, nearest
off-screen offset and distance, off-screen count, portal offset and distance,
biome-exit offset and distance, max depth, progress, gold, kills, true HP,
hazard fraction, workshop, preset, mirror, objective. The rest is zero.
Absolute coordinates live only in this vector.

## Commands

`noita_rl_act.txt` is one ASCII line, replaced atomically:

```text
seq move vert aim_bin aim_r fire alt wand cmd repeat
```

Combat heads are move `0..2`, vertical `0..2`, aim bin `0..23`, aim radius
`0..2`, fire `0..1`, alt `0..4`, wand `0..4`. Training sends `repeat = 4`.
The first frame of a new command is the rising edge. Later frames hold the
buttons. A workshop command sends `repeat = 0`, and the answering frame has
`frame_delta = 0`.

| `cmd` | When | Effect |
|---:|---|---|
| -1 | combat | no menu action |
| -2 | any | restart the current room |
| 0 | outside the workshop | restart the current room |
| 1–99 | outside the workshop | course room index |
| 0 | workshop | `DONE` |
| 1–3 | workshop | `PICK_PERK` 0..2 |
| 4 | workshop | `REROLL_PERKS` |
| 5–10 | workshop | `BUY_SHOP_ITEM` 0..5 |

The 16th workshop step forces `DONE`. If the next command does not arrive
within 500 ms, every control is released, `outcome` becomes desync, and the
frame is rewritten.

## Rooms

`rooms/<family>/*.json` is produced by `mod/files/rooms/catalog.lua`.
Each blueprint is `NRE3:width:height:spawn:tiles:objects:goal:objective:time:name`
with at most 64 tiles on a side. The same scenario and seed rebuild the same
tiles, spawns, mirror, hazard shift, and starter wand. Families are
`locomotion`, `hazards`, `digging`, `combat`, and `mines_chunks`.
