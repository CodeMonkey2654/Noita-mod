-- 64 player-relative entity tokens. Buckets stay in fixed slot ranges.
local Entities = {}

local SLOTS = 64
local FEATURES = 24
local PROJ, ENEMY, PROP, PICK = 20, 16, 12, 16
local RANGE = 384
-- Velocities are pixels per frame. 90 frames is 1.5 seconds at 60 fps.
local HORIZON = 90
local flat, types, mask, pos = {}, {}, {}, {}
for i = 1, SLOTS * FEATURES do flat[i] = 0 end
for i = 1, SLOTS do
    types[i], mask[i] = 0, 0
    pos[i * 2 - 1], pos[i * 2] = 0, 0
end

local function clamp(v, lo, hi)
    if type(v) ~= "number" or v ~= v then return 0 end
    if v < lo then return lo end
    if v > hi then return hi end
    return v
end

-- raw pixel vectors in, the 24 wire floats plus normalized (row, col) out.
function Entities.featurize(raw)
    local dx, dy = raw.dx or 0, raw.dy or 0
    local dvx, dvy = raw.dvx or 0, raw.dvy or 0
    local dist = math.sqrt(dx * dx + dy * dy)
    local ux, uy = 0, 0
    if dist > 1e-6 then ux, uy = dx / dist, dy / dist end
    local hit_px = raw.hitbox or 0
    local dot = dx * dvx + dy * dvy
    local closing = 0
    if dist > 1e-6 then closing = clamp(-dot / (dist * 200), -2, 2) end
    local speed2 = dvx * dvx + dvy * dvy
    local t_cpa = 0
    if speed2 > 1e-6 then t_cpa = -dot / speed2 end
    local threat = 0
    if t_cpa > 0 and t_cpa < HORIZON then
        local miss = math.sqrt((dx + dvx * t_cpa) ^ 2 + (dy + dvy * t_cpa) ^ 2)
        threat = math.exp(-miss / (hit_px + 8))
    end
    local max_hp = raw.max_hp or 0
    local hp_frac = (max_hp > 0) and ((raw.hp or 0) / max_hp) or 0
    local features = {
        dx / RANGE, dy / RANGE, ux, uy,
        math.log(1 + math.max(dist, 0)) / math.log(1 + RANGE),
        dvx / 200, dvy / 200,
        clamp(hit_px / 32, 0, 2),
        hp_frac,
        -- max_hp is the component value (display HP / 25). The log uses display HP.
        math.log(1 + math.max(max_hp, 0) * 25) / 5,
        raw.los == 1 and 1 or 0,
        closing, threat, clamp(t_cpa / HORIZON, 0, 1),
        math.log(1 + math.max((raw.damage or 0) * 25, 0)) / 5,
        clamp((raw.blast or 0) / 64, 0, 2),
        clamp((raw.gravity or 0) / 400, -1, 2),
        clamp((raw.bounces or 0) / 5, 0, 1),
        clamp(raw.windup or 0, 0, 1),
        0.5 * ((raw.aggro and 1) or 0) + 0.5 * ((raw.flying and 1) or 0),
        (raw.enemy and 1) or 0,
        (raw.proj and 1) or 0,
        (raw.explosive and 1) or 0,
        (raw.pickup and 1) or 0,
    }
    local row, col = Entities.grid_pos(dx, dy)
    return features, row, col
end

-- align_corners=True: -1 and +1 are the centers of the corner 4px cells,
-- not the outer edges of the 256px window. Order is (row, col); the encoder
-- swaps to (x, y) for grid_sample.
local FINE_CELLS, FINE_PX = 64, 4
local COL_CENTER0 = -128 + FINE_PX / 2
local ROW_CENTER0 = -80 + FINE_PX / 2
local CENTER_SPAN = (FINE_CELLS - 1) * FINE_PX

local function norm_axis(offset, first_center)
    return clamp((offset - first_center) / (CENTER_SPAN / 2) - 1, -1, 1)
end

function Entities.grid_pos(dx, dy)
    return norm_axis(dy or 0, ROW_CENTER0), norm_axis(dx or 0, COL_CENTER0)
end

-- mNextFrameUsable is the frame the attack fires. A future frame is the windup;
-- a past frame is idle or a finished cooldown, not a charge.
function Entities.attack_windup(next_frame, now)
    if type(next_frame) ~= "number" or type(now) ~= "number" then return 0 end
    local remain = next_frame - now
    if remain <= 0 or remain >= HORIZON then return 0 end
    return 1 - remain / HORIZON
end

local KINDS = {
    [1] = {bucket = "enemy", type_id = 1, hitbox = 8},
    [2] = {bucket = "enemy", type_id = 2, hitbox = 8},
    [3] = {bucket = "pickup", type_id = 96, hitbox = 4},
}

local buckets = {proj = {}, enemy = {}, prop = {}, pickup = {}}
local counts = {proj = 0, enemy = 0, prop = 0, pickup = 0}
local QUOTA = {proj = PROJ, enemy = ENEMY, prop = PROP, pickup = PICK}
local ORIGIN = {proj = 0, enemy = PROJ, prop = PROJ + ENEMY, pickup = PROJ + ENEMY + PROP}

local function clear_buckets()
    for name in pairs(counts) do counts[name] = 0 end
end

local function push(name, raw)
    local list = buckets[name]
    local index = counts[name] + 1
    local slot = list[index]
    if not slot then
        slot = {}
        list[index] = slot
    else
        for key in pairs(slot) do slot[key] = nil end
    end
    for key, value in pairs(raw) do slot[key] = value end
    counts[name] = index
end

local function by_dist(a, b)
    return (a.dist or 0) < (b.dist or 0)
end

local function component(entity, kind)
    if not entity or type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return nil end
    local ok, comp = pcall(EntityGetFirstComponentIncludingDisabled, entity, kind)
    if ok then return comp end
    return nil
end

local function still_alive(entity)
    if type(EntityGetIsAlive) ~= "function" then return true end
    local ok, value = pcall(EntityGetIsAlive, entity)
    return ok and value == true
end

local function number_field(comp, field)
    if not comp or type(ComponentGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentGetValue2, comp, field)
    if ok and type(value) == "number" then return value end
    return nil
end

-- explosion_radius is not a field of ExplodeOnDamageComponent. It lives on
-- config_explosion. Asking for a missing component or field makes Noita log every tick.
local function object_number(comp, group, name)
    if not comp or type(ComponentObjectGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentObjectGetValue2, comp, group, name)
    if ok and type(value) == "number" then return value end
    return nil
end

local function consider(state, entity, raw)
    if not entity or entity == state.player or state.seen[entity] then return end
    if not still_alive(entity) then return end
    state.seen[entity] = true
    local ex, ey = 0, 0
    if type(EntityGetTransform) == "function" then
        local ok, a, b = pcall(EntityGetTransform, entity)
        if ok and type(a) == "number" then ex, ey = a, b or 0 end
    end
    local dx, dy = (ex or 0) - state.cx, (ey or 0) - state.cy
    local dist = math.sqrt(dx * dx + dy * dy)
    if dist > RANGE then return end
    raw.dx, raw.dy, raw.dist = dx, dy, dist
    local body = component(entity, "VelocityComponent") or component(entity, "CharacterDataComponent")
    local vx = number_field(body, "mVelocity")
    local _, vy = nil, nil
    if body and type(ComponentGetValue2) == "function" then
        local ok, a, b = pcall(ComponentGetValue2, body, "mVelocity")
        if ok and type(a) == "number" then vx, vy = a, b end
    end
    raw.dvx = (vx or 0) - (state.pvx or 0)
    raw.dvy = (vy or 0) - (state.pvy or 0)
    local damage = component(entity, "DamageModelComponent")
    raw.hp = number_field(damage, "hp") or raw.hp or 0
    raw.max_hp = number_field(damage, "max_hp") or raw.max_hp or 0
    local hitbox = component(entity, "HitboxComponent")
    local radius = number_field(hitbox, "aabb_max_x")
    if radius then raw.hitbox = math.abs(radius) end
    local projectile = component(entity, "ProjectileComponent")
    if projectile then
        raw.proj = true
        raw.bucket = "proj"
        raw.damage = number_field(projectile, "damage") or raw.damage or 0
        raw.blast = number_field(projectile, "explosion_radius") or raw.blast or 0
        raw.gravity = number_field(projectile, "gravity") or 0
        raw.bounces = number_field(projectile, "bounces_left") or 0
        raw.type_id = raw.type_id or ((raw.blast or 0) > 0 and 33 or 32)
        local friendly = number_field(projectile, "friendly_fire")
        local owner = number_field(projectile, "mWhoShot")
        local own_harmless = owner == state.player and friendly ~= 1 and (raw.blast or 0) <= 0
        if own_harmless then raw.proj = false end
    end
    local explosive = component(entity, "ExplodeOnDamageComponent")
    if explosive then
        raw.explosive = true
        raw.bucket = raw.bucket or "prop"
        local radius = object_number(explosive, "config_explosion", "explosion_radius")
        if radius ~= nil then raw.blast = radius end
        raw.blast = raw.blast or 16
        raw.type_id = raw.type_id or 52
    end
    local attack = component(entity, "AIAttackComponent")
    if attack then
        raw.enemy = true
        raw.bucket = "enemy"
        local next_frame = number_field(attack, "mNextFrameUsable")
        local now = 0
        if type(GameGetFrameNum) == "function" then
            local ok_now, frame = pcall(GameGetFrameNum)
            if ok_now and type(frame) == "number" then now = frame end
        end
        raw.windup = Entities.attack_windup(next_frame, now)
    end
    if raw.enemy and component(entity, "CharacterPlatformingComponent") == nil
        and component(entity, "AIAttackComponent") then
        raw.flying = true
    end
    raw.aggro = raw.enemy and dist < 240
    if not raw.bucket then return end
    if raw.bucket == "proj" and not raw.proj then return end
    push(raw.bucket, raw)
end

local function write_slot(slot, raw, threats)
    local features, row, col = Entities.featurize(raw)
    local base = slot * FEATURES
    for i = 1, FEATURES do flat[base + i] = features[i] end
    types[slot + 1] = raw.type_id or 0
    mask[slot + 1] = 1
    pos[slot * 2 + 1] = row
    pos[slot * 2 + 2] = col
    if (raw.proj or raw.enemy) and #threats < 16 then threats[#threats + 1] = {slot = slot, raw = raw} end
end

local function zero_outputs()
    for i = 1, SLOTS * FEATURES do flat[i] = 0 end
    for i = 1, SLOTS do
        types[i], mask[i] = 0, 0
        pos[i * 2 - 1], pos[i * 2] = 0, 0
    end
end

function Entities.fill(state)
    zero_outputs()
    clear_buckets()
    state.seen = {}
    for _, spawned in ipairs(state.spawned or {}) do
        local kind = KINDS[spawned.kind]
        if kind then
            consider(state, spawned.entity, {
                bucket = kind.bucket, type_id = kind.type_id, hitbox = kind.hitbox,
                enemy = kind.bucket == "enemy", pickup = kind.bucket == "pickup",
            })
        end
    end
    if type(EntityGetInRadiusWithTag) == "function" then
        local queries = {
            {"projectile", {bucket = "proj", proj = true, type_id = 32, hitbox = 3}},
            {"enemy", {bucket = "enemy", enemy = true, type_id = 5, hitbox = 8}},
            {"prop", {bucket = "prop", explosive = true, type_id = 52, hitbox = 10}},
            {"gold_nugget", {bucket = "pickup", pickup = true, type_id = 96, hitbox = 4}},
            {"wand", {bucket = "pickup", pickup = true, type_id = 98, hitbox = 6}},
            {"item_pickup", {bucket = "pickup", pickup = true, type_id = 99, hitbox = 5}},
            {"portal", {bucket = "pickup", pickup = true, type_id = 101, hitbox = 8}},
        }
        for _, query in ipairs(queries) do
            local ok, found = pcall(EntityGetInRadiusWithTag, state.cx, state.cy, RANGE, query[1])
            found = (ok and found) or {}
            for _, entity in ipairs(found) do
                local raw = {}
                for key, value in pairs(query[2]) do raw[key] = value end
                consider(state, entity, raw)
            end
        end
    end
    local threats = {}
    for _, name in ipairs({"proj", "enemy", "prop", "pickup"}) do
        local list, count = buckets[name], counts[name]
        local chosen = {}
        for i = 1, count do chosen[i] = list[i] end
        if count > 1 then table.sort(chosen, by_dist) end
        local keep = math.min(count, QUOTA[name])
        for i = 1, keep do
            write_slot(ORIGIN[name] + i - 1, chosen[i], threats)
        end
    end
    if type(RaytraceSurfaces) == "function" then
        for i = 1, #threats do
            local raw = threats[i].raw
            local ok, hit = pcall(RaytraceSurfaces, state.cx, state.cy, state.cx + raw.dx, state.cy + raw.dy)
            hit = ok and hit
            local los = hit and 0 or 1
            flat[threats[i].slot * FEATURES + 11] = los
        end
    end
    state.entities = flat
    state.entity_type = types
    state.entity_mask = mask
    state.entity_grid_pos = pos
    state.seen = nil
end

return Entities
