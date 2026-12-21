# 02. Material Grid and Asymmetric Viewport

## Why Terrain Needs Exact Materials

In Noita the terrain is not a static backdrop; it is a simulation. Water puts out fire, oil catches fire, acid dissolves rock and flesh, lava kills, and polymorphine turns the player into a sheep. A spatial sensor that only detects whether something blocks a line, such as `RaytraceSurfacesAndLiquiform`, cannot tell water from lava, acid, or polymorphine, and cannot tell diggable rock from indestructible brickwork or steel. That distinction is exactly what decides whether a pool is a refuge, a hazard, or a wall.

Resolution matters too. A grid of 8 pixels per cell smears thin ledges one to four pixels wide and lethal drips of liquid into their surroundings. And a view limited to a 256×256 pixel box misses enemies shooting from more than 300 pixels away and carries no memory of where the agent has already been. The material representation therefore has to be exact in its semantics, fine enough to keep small hazards, and wide enough to give context.

## Reading the World Directly

The mod reads exact cell materials directly from Noita's live `GridWorld` `ChunkMap` through `noitapatcher.nsew.world_ffi`. The lookup follows three dereferences, `ChunkMap → Chunk → Cell → material_id`, the same production technique used by *Noita Entangled Worlds*. Each raw Noita `material_id` is mapped to a semantic class `0..23` through a precomputed static Lua lookup table, built once at `OnWorldInitialized` from the `CellFactory_GetAll*` tags and properties. Because the table is built once, per-step sampling is a direct memory read followed by a table lookup.

## Two Downward-Shifted Grids

The mod emits two egocentric grids at different scales. Both are shifted downward relative to the player. In a game whose objective is to descend, the floor, the pit below the next ledge, and the lava pool at the bottom of a shaft are more important than the ceiling. A symmetric window would spend half its cells on space the agent has usually already crossed.

- **`grid_fine`: `uint8[64, 64]`** at **4 px/cell**, covering **`256 × 256 px`**: `[-128, +128]` horizontally and `[-80 above, +176 below]`, a 2.2:1 downward bias. This grid gives precise local geometry for footing, ledges, and nearby hazards.
- **`grid_macro`: `uint8[2, 32, 32]`** at **16 px/cell**, covering **`512 × 512 px`**: `[-256, +256]` horizontally and `[-160 above, +352 below]`.
  - Channel `0` holds the semantic material class `0..23`.
  - Channel `1` holds a binary **visited-tile mask** (`0`/`1`). The mod tracks visited `16×16` world tiles per episode in a lightweight Lua hash set, so the agent can tell explored tunnels from unexplored ones and stop looping in Mines dead ends.

The macro grid covers 256 px in every horizontal direction and 352 px downward with exact material semantics, which is why the observation needs no long-range rays.

## Max-Hazard Pooling

Each grid cell summarizes a block of pixels: `4×4` pixels for the fine grid and `16×16` for the macro grid. How those pixels are combined matters. Averaging would dilute a one-pixel drip of lava or polymorphine into the surrounding air, and majority voting would erase it entirely. Instead, each block is reduced by **max-hazard pooling**: within the block, the class with the highest hazard priority wins. A single dangerous pixel therefore survives downsampling, and the agent never sees a safe-looking cell that actually contains a lethal drip.

## The 24 Semantic Material Classes

The table below lists the 24 classes (`uint8 0..23`), ordered by **max-hazard pooling precedence**: a higher hazard overrides safer classes inside a pooled cell. Lua and Python share the exact same priority table. The last column is the static material content table `[24, 6]` used by the grid encoder, whose six columns are `[is_solid, hardness, is_liquid, flammable, dps_norm, special]`.

| ID | Class | Examples | Content Table `[is_solid, hardness, is_liquid, flammable, dps_norm, special]` |
|---:|---|---|---|
| 0 | `AIR` | empty / air | `[0, 0.0, 0, 0, 0.0, 0]` |
| 1 | `SOFT_SOLID` | dirt, sand, snow, wood, coal | `[1, 0.25, 0, 0.3, 0.0, 0]` |
| 2 | `MED_SOLID` | rock, concrete, ice | `[1, 0.50, 0, 0, 0.0, 0]` |
| 3 | `HARD_SOLID` | dense rock, metal, steel | `[1, 0.85, 0, 0, 0.0, 0]` |
| 4 | `INDESTRUCTIBLE` | brickwork, EDR, cursed rock | `[1, 1.00, 0, 0, 0.1, 0]` |
| 5 | `WATER` | water, swamp, rain | `[0, 0.0, 1, 0, 0.0, 0]` |
| 6 | `BLOOD` | blood, slime-free organic | `[0, 0.0, 1, 0, 0.0, 0]` |
| 7 | `OIL_ALCOHOL` | oil, whiskey, fuel | `[0, 0.0, 1, 1.0, 0.0, 0]` |
| 8 | `SLIME_HONEY` | slime, honey, mud | `[0, 0.0, 1, 0, 0.0, 0.1]` |
| 9 | `TOXIC_SLUDGE` | toxic sludge, radioactive | `[0, 0.0, 1, 0, 0.4, 0]` |
| 10 | `POISON_FREEZE` | poison, freezing liquid | `[0, 0.0, 1, 0, 0.6, 0]` |
| 11 | `ACID` | acid | `[0, 0.0, 1, 0, 1.0, 0]` |
| 12 | `LAVA` | lava, molten metal | `[0, 0.0, 1, 1.0, 1.0, 0]` |
| 13 | `FIRE_PLASMA` | fire, plasma, burning gas | `[0, 0.0, 0, 1.0, 0.8, 0]` |
| 14 | `POLYMORPHINE` | polymorphine, chaotic/unstable poly | `[0, 0.0, 1, 0, 0.0, 1.0]` |
| 15 | `AMBROSIA` | ambrosia | `[0, 0.0, 1, 0, 0.0, -1.0]` |
| 16 | `TELEPORTATIUM` | teleportatium, unstable tele | `[0, 0.0, 1, 0, 0.0, 0.5]` |
| 17 | `BUFF_LIQUID` | berserkium, acceleratium, mana, pheromone | `[0, 0.0, 1, 0, 0.0, -0.5]` |
| 18 | `HAZARD_GAS` | toxic gas, acid gas, flammable gas | `[0, 0.0, 0, 0.5, 0.5, 0]` |
| 19 | `GOLD_POWDER` | gold powder, valuable dust | `[1, 0.1, 0, 0, 0.0, -0.2]` |
| 20 | `PORTAL_OR_GOAL` | goal zone / HM portal volume | `[0, 0.0, 0, 0, 0.0, -0.8]` |
| 21 | `HAZARD_OTHER` | cursed liquid, ominous liquid, void | `[0, 0.0, 1, 0, 0.7, 0.3]` |
| 22 | `SOLID_OTHER` | unclassified solid | `[1, 0.5, 0, 0, 0.0, 0]` |
| 23 | `LIQUID_OTHER` | unclassified liquid | `[0, 0.0, 1, 0, 0.1, 0]` |

The content table turns a bare class index into physical meaning. Solids are separated by hardness, liquids by flammability and damage per second, and the `special` column marks materials with unusual effects: polymorphine is positive, ambrosia and buff liquids are negative, and the portal or goal volume is strongly negative. Because these properties are fixed and known, the encoder can reason about a class it rarely sees from what the class does.

## Performance

When FFI is disabled, as in sandboxed manual-play testing, a fallback blueprint grid is used instead. The Stage 0 gate is `sense_ms_p99 <= 2.5 ms`. A measured LuaJIT sample is not stored in this repository. The total grid payload is `4,096 + 2,048 = 6,144 bytes`. Those grids travel inside the 19,454-byte observation frame, which is trivial on `/dev/shm` tmpfs.

## Verification and References

The Stage 0 Rosie gate verifies `world_ffi` stability and `sense_ms_p99 <= 2.5 ms` in headless Wine across 16 parallel environments. A visual overlay check confirms that lava, polymorphine, water, and brickwork appear in exactly the cells where they exist in the world.

References: **Reservoir Computing Plays Super Mario World (Köster, 2026, arXiv:2612.21265)**; **Noita Entangled Worlds `world_ffi` / `ChunkMap` architecture**; **AlphaDefect content-table projections (2026, arXiv:2611.31076)**.
