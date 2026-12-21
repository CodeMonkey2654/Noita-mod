# 04. Wand, Inventory, and Workshop State

## Why Spell Order Matters

A wand in Noita is a small program. Its behavior is determined by the **exact sequence** of the spells loaded into it: `Spark Bolt with Trigger → Damage Plus → Chainsaw` behaves completely differently from `Chainsaw → Spark Bolt`, even though both wands contain the same spells. Triggers cast the spells that follow them on impact, modifiers change the spells that come after them, and multicast spells draw several spells at once. Compressing a wand into a handful of aggregate numbers would destroy spell order, trigger relationships, and modifier chains, and the agent could not tell a strong wand from a dangerous one.

Flasks matter for a similar reason. Whether the item in a slot holds **water**, which extinguishes fire, **ambrosia**, which grants invincibility, or **acid**, which melts steel and can harm the player, can decide whether the agent survives. The observation therefore records each flask's exact contents.

## Ordered Spell Sequences and Wand Stats

The observation exposes the full ordered spell sequence of each of the four wand slots, as `wand_spells: int64[4, 26]` and `wand_spell_charges: float32[4, 26]`, alongside the exact wand stats in `wand_stats: float32[4, 16]`. A charge value of `-1.0` means unlimited uses; otherwise the value is the fraction of charges remaining.

Wand contents change only occasionally, so the Lua mod caches them behind a `dirty` flag that is invalidated only when a wand is picked up, dropped, or edited in a Holy Mountain. The per-frame Lua overhead of exposing the sequences is therefore close to zero.

## Encoding Sequences, Not Bags

Spell identifiers range over a vocabulary of `0..511` and are paired with a static Python spell content table of shape `[512, 16]`. The sixteen columns are projectile, modifier, multicast, static, utility, material, mana, cast delay, recharge, damage, explosive, friendly fire, digging, healing, speed, and spread. Rows cycle those six families, and the shop ids 1, 5, 6, 8, 11, and 38 carry their own mana and damage. The entity table is `[256, 12]`, with family prototypes for enemies, projectiles, explosives, and pickups.

Each wand's 26-slot sequence is encoded with a small **1D convolution or GRU**, producing `64-d` per wand. Both of these encoders are sensitive to position and order: a convolution sees neighboring spells together, and a GRU reads the sequence from left to right while carrying state. A bag-of-spells encoding, such as summing or averaging spell embeddings, would produce the same vector for every permutation of a wand's spells and so could not distinguish the two wands in the example above. The sequence encoder preserves trigger, modifier, and payload chains cleanly, and the sequence sensitivity test below checks that it does.

## Flasks and Items

All four item and flask slots are exposed as `items: float32[4, 12]` and `item_material: int64[4]`, read from `MaterialInventoryComponent`. The agent therefore knows each flask's exact primary liquid class (`0..23`, using the same material classes as the grids in Chapter 02) and its fill fraction.

## Holy Mountain Workshop Records

The paused Holy Mountain workshop records (`workshop_spells`, `workshop_spell_ids`, `workshop_perks`, `workshop_perk_ids`, `owned_perks`) are populated only when `mode == workshop` and are zeroed during combat. Keeping workshop information in separate fields means the combat policy never has to interpret shop and altar contents, and the workshop policy receives exactly the records it needs. Chapter 08 describes the workshop action head that acts on them.

## Field Layouts

### `wand_stats: float32[4, 16]` (per wand slot `0..3`)

`[present, is_active, shuffle, spells_per_cast/8, cast_delay_s, recharge_s, log1p(mana_max)/8, mana_curr/max, log1p(mana_charge)/7, capacity/26, spread_deg/45, speed_mult/2, always_cast_count/4, cur_cast_cd_s, cur_recharge_cd_s, has_self_damage_spell]`

These stats describe how a wand casts. The `shuffle` flag says whether spells are drawn in a random order, which changes how predictable a sequence is. Cast delay and recharge determine the rhythm of firing, and the two cooldown fields report how much of each remains right now, which tells the policy whether firing is currently possible. The `has_self_damage_spell` flag warns of wands that can hurt their owner.

### `items: float32[4, 12]` + `item_material: int64[4]` (slots `4..7`)

`[present, is_active, is_flask, is_pouch, is_tablet, is_stone_or_egg, fill_frac, is_extinguisher, is_lethal_liquid, is_buff_liquid, throwable, sprayable]` + `item_material` (`0..23` matching the Chapter 02 material class).

## Verification and References

**Sequence sensitivity test:** swapping the order of `[Trigger, Modifier, Projectile]` changes the `LoadoutEncoder` output measurably.

References: **AlphaDefect (2026, arXiv:2611.31076)** and **SpireNet (2026, arXiv:2612.14299)** (content-table embeddings over discrete spell and card vocabularies); **HiSTEVE (2026, arXiv:2610.31162)** (separate GUI and workshop branches versus in-world branches).
