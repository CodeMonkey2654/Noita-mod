# 01. Multimodal Observation Architecture

## Why the Observation Is Structured

Noita is at once a one-pixel falling-sand cellular automaton, a fast projectile action game, a wand and spell deck-builder, and a long-horizon exploration roguelike. Each of those faces of the game asks for a different kind of information. Terrain and liquids are best described as a spatial grid, enemies and projectiles as a set of objects, wands as ordered sequences of spells, and the player's own body as a small vector of numbers. Forcing all of this into one representation would either lose information or force the network to rediscover structure that the game engine already knows.

Because the project owns the Lua mod and runs unrestricted LuaJIT in headless training, the mod can read the engine's state directly. The observation is therefore a clean, fixed-shape, structured `Dict` emitted from Noita on every decision frame through LuaJIT FFI and component queries. The policy never sees raw RGB pixels, and it does not use raycasts, because a two-scale exact material grid supplies the same information with exact material semantics. Every field is strictly typed, so the contract between Lua and Python can be tested byte for byte.

## The Six Parts of the Observation

**Spatial grids (`grid_fine`, `grid_macro`).** Two egocentric material grids, shifted downward so that more of the world below the player is visible than above. They use 24 semantic material classes, and the macro grid adds a visited-tile exploration channel. Both are read directly from Noita's `GridWorld` `ChunkMap` through `noitapatcher.nsew.world_ffi`. Chapter 02 explains the geometry and the material classes.

**Entity set (`entities`, `entity_type`, `entity_mask`, `entity_grid_pos`).** Up to 64 typed tokens, each expressed relative to the player, covering projectiles, enemies, explosive and physics props, and pickups and portals. Each token is fused with the local grid features at its position through UECD spatial-to-entity sampling. Chapter 03 gives the token layout.

**Loadout (`wand_stats`, `wand_spells`, `wand_spell_charges`, `items`, `item_material`).** The exact ordered spell sequence of each wand, cached in Lua until it changes, together with the exact contents and fill level of each flask or item. Chapter 04 explains why spell order matters.

**Ego (`player`, `biome_id`).** The player's kinematics, vitals, levitation fuel, 16 stain and status values, 16 active combat perks and immunities, and objective context, all expressed relative to the player with no absolute `(x, y)`.

**Workshop (`workshop_spells`, `workshop_perks`, `owned_perks`).** The spells and perks available in a Holy Mountain, populated only during paused workshop visits and zeroed during combat. Chapters 04 and 08 describe how the workshop is used.

**Privileged critic state (`info.privileged_state`).** A training-only `float32[64]` tensor that is removed from the actor's input and given exclusively to the asymmetric critic. Chapter 05 explains why this separation matters.

## Observation Schema

The actor's observation space is strictly player-relative and contains no absolute world coordinates:

```python
# Actor observation_space (strictly player-relative; zero absolute world x/y)
OBSERVATION_SCHEMA = {
    "grid_fine": ("uint8", (64, 64)),  # 4 px/cell (256x256 px), classes 0..23 (Ch. 02)
    "grid_macro": (
        "uint8",
        (2, 32, 32),
    ),  # 16 px/cell (512x512 px): ch0=class 0..23, ch1=visited 0..1 (Ch. 02)
    "entities": ("float32", (64, 24)),  # 64 player-relative entity tokens (Ch. 03)
    "entity_type": ("int64", (64,)),  # vocab 0..255 + static content table (Ch. 03)
    "entity_mask": ("uint8", (64,)),  # 1 = valid, 0 = pad (Ch. 03)
    "entity_grid_pos": (
        "float32",
        (64, 2),
    ),  # normalized (row, col) in [-1, 1] for UECD grid_sample (Ch. 03)
    "wand_stats": ("float32", (4, 16)),  # 4 wand slots exact stats (Ch. 04)
    "wand_spells": ("int64", (4, 26)),  # ordered spell vocab IDs 0..511 (Ch. 04)
    "wand_spell_charges": ("float32", (4, 26)),  # -1.0 = infinite, else remaining/max (Ch. 04)
    "items": ("float32", (4, 12)),  # slots 5..8 flasks/items (Ch. 04)
    "item_material": ("int64", (4,)),  # flask primary liquid class 0..23 (Ch. 04)
    "player": ("float32", (64,)),  # ego, stains, immunities, goal (below)
    "biome_id": ("int64", ()),  # discrete biome vocab 0..31
    # Paused Holy Mountain only (zeroed during combat):
    "workshop_spells": ("float32", (64, 12)),  # spell_id in col 0 or separate int64[64]
    "workshop_spell_ids": ("int64", (64,)),
    "workshop_perks": ("float32", (3, 8)),
    "workshop_perk_ids": ("int64", (3,)),
    "owned_perks": ("uint8", (64,)),
}
# Critic-only (in StepInfo.privileged_state, NEVER passed to actor):
# privileged_state: float32[64] (Ch. 05)
```

Keeping absolute coordinates out of the actor's input is what makes the policy independent of room size and seed. If the network saw absolute positions, it could memorize where hazards sit in particular rooms and would fail on a new seed or a larger Mines chunk. Because every spatial quantity is measured from the player, the same situation looks the same wherever it occurs in the world.

## The Player Vector

The 64-float `player` vector is the agent's description of itself. It is laid out in six contiguous groups so that each index has exactly one meaning.

| Indices | Count | Group | Exact Fields |
|---|---:|---|---|
| `0..7` | 8 | Kinematics | `vx/200`, `vy/200`, `on_ground`, `in_liquid`, `aim_ux`, `aim_uy`, `aim_radius/256`, `is_polymorphed` |
| `8..15` | 8 | Vitals & Active Slot | `hp/max_hp`, `log1p(max_hp)/5`, `fly_fuel/max`, `air/max`, `log1p(gold)/10`, `min(frames_since_dmg,300)/300`, `depth_norm=clamp(y/2000,-1,5)`, `active_slot_is_wand` |
| `16..23` | 8 | Active Slot One-Hot | `slot_onehot[0..7]` (4 wands + 4 items) |
| `24..39` | 16 | Stains & Statuses | `fire`, `wet`, `toxic`, `poison`, `acid`, `oil`, `blood`, `slime`, `berserk`, `ambrosia`, `teleport`, `polymorph_timer`, `invisibility`, `stainless_active`, `freezing`, `electrified` (`0..1` intensity/remaining) |
| `40..55` | 16 | Active Combat Perks / Immunities | `fire_imm`, `toxic_imm`, `explosion_imm`, `melee_imm`, `elec_imm`, `breathable`, `tinker_everywhere`, `all_seeing_eye`, `edit_wands_here`, `vampirism`, `glass_cannon`, `shield_active`, `shield_cd_frac`, `repulsion`, `homing`, `saving_grace` |
| `56..63` | 8 | Objective & World Flags | `has_goal`, `goal_ux`, `goal_uy`, `log1p(goal_dist)/7`, `in_goal`, `time_remaining_frac`, `hm_collapsed`, `steve_spawned` |

A few fields deserve comment. The kinematics group includes the current aim direction and radius, so the policy knows where its wand is pointing when it decides the next aim. Levitation fuel (`fly_fuel/max`) and breath (`air/max`) matter because vertical movement and swimming are limited resources. The time since the last damage, `min(frames_since_dmg,300)/300`, lets the policy recognize recent danger even after the cause has left view. Depth, `depth_norm=clamp(y/2000,-1,5)`, is the one field derived from a vertical world coordinate; it is a progress signal rather than a position, and it does not reveal horizontal location. The stain and status groups tell the policy what is happening to its body, such as being on fire or wet, and which immunities change how dangerous particular materials are. The final group carries the goal direction and distance, which allows the same policy to act as a goal-conditioned skill, as described in Chapter 08.

## Encoder Fusion

The five observation streams are encoded separately and then fused. The whole encoder has roughly 1.2 million parameters and is implemented in plain PyTorch.

- `grid_fine`, together with the static material content table `[24, 6]` and a learned `Embedding(24, 8)`, passes through a 3-layer Conv2d that reduces the feature map `64→32→16→8` and produces a `128-d` pooled vector.
- `grid_macro` (material class plus visited mask) passes through a 3-layer Conv2d that reduces `32→16→8→4` and produces a `64-d` vector.
- `entities` and `entity_type` (with the static entity content table), together with the **UECD bilinear-sampled `grid_fine` features at `entity_grid_pos`**, pass through a 2-layer ORBiT Set Transformer followed by masked mean and max pooling, producing `128-d`.
- `wand_stats`, the ordered `wand_spells` (encoded by a residual 1-D convolution over the 26 spell slots with the static spell content table), and `items` produce `96-d`.
- `player` and the `biome_id` embedding pass through a 2-layer LayerNorm MLP, producing `96-d`.
- The five vectors are concatenated into `512-d`, passed through Linear + LayerNorm + SiLU to `256-d`, and then fed to the `256-d` stateful GRU described in Chapter 05.

The content tables give each discrete identifier a small vector of hand-specified properties, such as whether a material is solid or how much damage it deals. Combined with a learned embedding, this lets the encoder generalize to materials, entities, or spells that were rare or absent during training, because their properties are known even if their identity is new. This is the content-table approach used by AlphaDefect.

## Verification and References

The schema is checked by an exact byte-level Lua and Python round-trip test of the NRCH observation packet, and by confirming that the actor's output is invariant when `StepInfo.privileged_state` changes.

References: **Claws (Xia et al., 2026, arXiv:2612.13841)**, **Cellular Automata World Models (Guo & Liu, 2026, arXiv:2609.39604)**, **UECD (IEEE CoG 2026)**, **ORBiT (2026, arXiv:2610.28197)**, **AlphaDefect (2026, arXiv:2611.31076)**, **Multimodal JEPA Pokémon Red (2026, arXiv:2612.24160)**.
