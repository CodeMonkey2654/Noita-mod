# 03. Entity Set and Relative Frames

## Why Objects Need Their Own Representation

The material grids describe what the world is made of, but many of the things that kill the player are moving objects rather than terrain. In real Noita, a large share of sudden deaths come from **explosive physics props** such as propane tanks, TNT crates, oil barrels, and hanging lamps; from **bouncing, explosive, or gravity-curved projectiles**; and from **enemies in the middle of an attack wind-up**. These objects have velocities, hitboxes, damage, and intentions that a grid of material classes cannot express. They are therefore represented as a set of entity tokens.

Representing entities separately creates a second problem. An entity token that knows only its own position and type leaves the policy to guess whether an enemy is standing in water, hidden behind steel, or next to a propane tank. The design solves this by sampling the terrain features at each entity's location and attaching them to the token, so that every object carries its local surroundings with it.

## A Player-Relative Set with Priority Quotas

Up to `N = 64` nearby entities within `R = 384 px` are represented as strictly player-relative tokens. Positions, directions, and velocities are all measured from the player, so the same encounter looks identical wherever it happens in the world.

Crowded scenes can contain more than 64 objects, so each family of entities has a quota. The quotas guarantee that a flood of one kind of object, such as gold nuggets, cannot push out the threats that matter:

- Up to **20 hostile or self-damaging projectiles**, including the player's own bombs, sawblades, and lightning when they can cause `friendly_fire`.
- Up to **16 enemies**, with attack wind-up and aggro state from `AnimalAIComponent` and `AIAttackComponent`.
- Up to **12 physics and explosive hazards** (`propane_tank`, `tnt`, `oil_barrel`, `acid_flask`, `thunderstone`, `lamp`), identified through `ExplodeOnDamageComponent` and `PhysicsBodyComponent`.
- Up to **16 pickups, wands, chests, hearts, portals, and shops**.

## Types, Embeddings, and Content

Each token carries a learned `entity_type` embedding over a vocabulary of `0..255`, paired with a static Python content table of shape `[256, 12]` in the style of AlphaDefect and SpireNet. The embedding lets the network learn type-specific behavior from data, while the content table supplies fixed properties that are known in advance. Together they let the policy generalize zero-shot to Mines enemies and projectiles it has rarely or never encountered, because their properties are available even when their learned embedding is not well trained.

## Spatial-to-Entity Fusion (UECD)

To connect objects with terrain, the encoder fuses spatial CNN features directly into each entity token, following UECD (IEEE CoG 2026). Each entity has a position `entity_grid_pos: float32[64, 2]`, given as normalized `[-1, 1]` coordinates within `grid_fine`. These coordinates are passed to `F.grid_sample`, which bilinearly samples the `grid_fine` CNN feature map at each entity's location. The sampled local terrain and hazard context is concatenated onto the entity token **before** the tokens enter the 2-layer ORBiT Set Transformer.

Intuitively, this lets attention operate on objects that already know what they are standing in or behind. An enemy token next to a lava pool carries features describing lava, and a projectile token approaching a steel wall carries features describing steel. Without this step, the set transformer would have to infer such relationships indirectly from two separate encodings, which is much harder to learn.

Because entities form an unordered set, the encoder must be invariant to the order in which tokens appear. The Set Transformer and the masked mean and max pooling satisfy this requirement, and it is verified directly by test.

## Entity Token Layout: `entities: float32[64, 24]`

| Index | Feature | Normalization / Source |
|---:|---|---|
| `0, 1` | `dx, dy` | `/ 384.0` (player-relative center `wx, wy - 4`) |
| `2, 3` | `ux, uy` | Unit direction vector `[-1, 1]` |
| `4` | `dist_norm` | `log1p(dist) / log1p(384)` |
| `5, 6` | `dvx, dvy` | Relative velocity `/ 200.0` |
| `7` | `hitbox_r` | `clamp(radius / 32.0, 0, 2)` from `HitboxComponent` |
| `8` | `hp_frac` | `hp / max_hp` (`0` for non-mortal) |
| `9` | `hp_log` | `log1p(max_hp) / 5.0` |
| `10` | `line_of_sight` | `0/1` (`RaytraceSurfaces` on top 16 threats; `1` if unoccluded) |
| `11` | `closing_speed` | `clamp(-(dx*dvx + dy*dvy)/(dist*200), -2, 2)` (computed in Python) |
| `12` | `hit_threat` | `exp(-miss_dist / (hitbox_r_px + 8.0))` if `0 < t_cpa < 90` frames (1.5 s at 60 fps), else `0` |
| `13` | `t_cpa_norm` | `clamp(t_cpa / 90, 0, 1)` |
| `14` | `proj_damage` | `log1p(damage * 25) / 5.0` (`ProjectileComponent`) |
| `15` | `blast_radius` | `clamp(explosion_radius / 64.0, 0, 2)` (`ProjectileComponent` / `ExplodeOnDamageComponent.config_explosion`) |
| `16` | `proj_gravity` | `clamp(gravity / 400.0, -1, 2)` |
| `17` | `proj_bounces` | `clamp(bounces_left / 5.0, 0, 1)` |
| `18` | `attack_windup` | `0..1` enemy attack readiness / `AIAttackComponent` cooldown (`1` = about to fire) |
| `19` | `ai_flags` | `0.5 * is_aggro + 0.5 * is_flying` (or burning/stunned indicator) |
| `20` | `family_enemy` | `0/1` |
| `21` | `family_proj` | `0/1` (hostile or self-damaging) |
| `22` | `family_explosive` | `0/1` (barrel, propane tank, TNT, lamp) |
| `23` | `family_pickup` | `0/1` (gold, heart, wand, flask, chest, portal) |

The first group of features places the entity relative to the player and describes its motion. The logarithmic distance keeps nearby objects finely resolved while still covering the full 384 px radius.

Indices `11` to `13` are **computed-consequence features**, derived in Python from the raw relative position and velocity. The closing speed measures how quickly the gap is shrinking. The time of closest approach, `t_cpa`, is in frames. `hit_threat` is zero when that time is outside `(0, 90)`, which is 1.5 seconds at 60 fps, or when the approach is already past. These features give the policy the outcome of a short physics prediction directly, rather than requiring it to learn projectile kinematics from reward alone.

The projectile features (damage, blast radius, gravity, bounces) describe how a shot behaves, including shots that curve under gravity or ricochet. The attack wind-up tells the policy when an enemy is about to fire, which is the moment dodging matters most. The four family flags at the end identify which quota the token belongs to.

Three auxiliary tensors accompany the token array: `entity_type: int64[64]`, `entity_mask: uint8[64]` (1 for valid tokens, 0 for padding), and `entity_grid_pos: float32[64, 2]` for the UECD sampling described above.

## Verification and References

**Permutation invariance test:** randomly permuting the valid entity rows changes the Set Transformer output by less than `1e-5`.

References: **UECD (IEEE CoG 2026)**; **ORBiT (2026, arXiv:2610.28197)**; **RoPlay (2026, arXiv:2612.29176)**; **AlphaDefect (2026, arXiv:2611.31076)**; **SpireNet (2026, arXiv:2612.14299)**.
