-- RL agent mode: sensors, the telemetry strip the Python env reads from the screen,
-- a human-readable overlay, and the numpad command channel Python uses to reset rooms.
--
-- The mod is sandboxed (no files or sockets), so the only live channel to Python is the
-- screen. Every frame the packet below is drawn as a strip of solid-colour cells in the
-- top-left corner, 3 bytes per cell (R, G, B). Keep the layout in sync with
-- src/noita_rl/telemetry/agent_packet.py (test_agent.py checks both sides agree).
NoitaAgent = {}
local A = NoitaAgent
local bit = bit

A.VERSION = 4
A.CELL = 2
A.COLS = 128
A.ORIGIN_X, A.ORIGIN_Y = 1, 1
A.GRID = 32
A.RAYS = 16
A.RAY_RANGE = 256
A.ENTITY_SLOTS = 32
A.ENEMY_SLOTS = 8
A.GOLD_SLOTS = 4
A.PLAYER_DIM = 36
A.AIM_RADII = {32, 96, 192}
-- Editor material index -> semantic class 0..7 (D-02).
local SEMANTIC = {[1] = 0, [2] = 1, [3] = 1, [4] = 2, [5] = 3, [6] = 6, [7] = 1, [8] = 1}
A.FLY_LEAD = 20     -- world pixels above the player that levitation aims for
A.HOLD_FRAMES = 30  -- a finished episode stays on screen this long before it continues
A.PIXEL = "mods/noita_rl/files/agent/pixel.png"

-- Terminal reasons (also in agent_packet.py).
A.REASON = {none = 0, success = 1, died = 2, left_room = 3, timeout = 4}

-- DamageModelComponent stores displayed hit points / 25. 4.0 is a 100 HP bar.
A.HP_SCALE = 25

function A.display_hp(component_hp)
    return (component_hp or 0) * A.HP_SCALE
end

function A.damage_taken_centi(internal_delta)
    return internal_delta * A.HP_SCALE * 100
end

function A.player_hp_features(hp, max_hp)
    local cap = math.max(max_hp or 0, 0)
    local fraction = cap > 0 and (hp or 0) / cap or 0
    return fraction, math.log(1 + cap * A.HP_SCALE) / 5
end

-- SDL key codes from data/scripts/debug/keycodes.lua.
local KEY_DIGITS = {[98] = 0, [89] = 1, [90] = 2, [91] = 3, [92] = 4, [93] = 5, [94] = 6, [95] = 7, [96] = 8, [97] = 9}
local KEY_ENTER, KEY_PERIOD, KEY_MULTIPLY = 88, 99, 85

-- Action keys. Python posts these straight to Noita's window (so they work while Noita is in
-- the background and never type into other apps); the mod reads them and drives the player
-- through its ControlsComponent. Bit order = the "buttons" field in the packet.
A.BUTTONS = {
    {name = "left", key = 4},   -- A
    {name = "right", key = 7},  -- D
    {name = "up", key = 26},    -- W (also jumps / levitates, like Space)
    {name = "down", key = 22},  -- S
    {name = "jump", key = 44},  -- Space (held: levitate)
    {name = "fire", key = 13},  -- J
    {name = "kick", key = 14},  -- K
    {name = "interact", key = 8}, -- E
    {name = "aim_left", key = 80}, {name = "aim_right", key = 79}, -- arrow keys aim;
    {name = "aim_up", key = 82}, {name = "aim_down", key = 81},    -- none = face forward
}

---------------------------------------------------------------------------
-- Packing

local function clamp(v, lo, hi)
    if v ~= v then return 0 end -- NaN
    if v < lo then return lo elseif v > hi then return hi end
    return v
end

local function round(v) return math.floor(v + 0.5) end

local Writer = {}
Writer.__index = Writer

local function writer() return setmetatable({bytes = {}}, Writer) end

function Writer:u8(v)
    table.insert(self.bytes, clamp(round(v), 0, 255))
end

function Writer:u16(v)
    v = clamp(round(v), 0, 65535)
    self:u8(v % 256); self:u8(math.floor(v / 256))
end

function Writer:i8(v)
    v = clamp(round(v), -128, 127)
    if v < 0 then v = v + 256 end
    self:u8(v)
end

function Writer:i16(v)
    v = clamp(round(v), -32768, 32767)
    if v < 0 then v = v + 65536 end
    self:u16(v)
end

function Writer:u32(v)
    v = clamp(round(v), 0, 4294967295)
    for _ = 1, 4 do self:u8(v % 256); v = math.floor(v / 256) end
end

function Writer:i32(v)
    v = clamp(round(v), -2147483648, 2147483647)
    if v < 0 then v = v + 4294967296 end
    self:u32(v)
end

-- XOR of little-endian 4-byte words, zero padded (same as protocol.checksum in Python).
function A.checksum(bytes, count)
    local value = 0
    for i = 1, count, 4 do
        local word = (bytes[i] or 0) + (bytes[i + 1] or 0) * 256 + (bytes[i + 2] or 0) * 65536
            + (bytes[i + 3] or 0) * 16777216
        value = bit.bxor(value, word)
    end
    if value < 0 then value = value + 4294967296 end
    return value
end

local function milli(v) return clamp(round((v or 0) * 1000), -32768, 32767) end

local function write_player_q(w, s)
    local p = s.player_q or {}
    for i = 1, A.PLAYER_DIM do w:i16(p[i] or 0) end
end

local function write_loadout_q(w, s)
    -- 0 maps to byte 128 so a missing wand decodes as 0. Features are about [-1, 1].
    local p = s.loadout_q or {}
    for i = 1, 64 do
        w:u8(clamp(round((p[i] or 0) * 127 + 128), 0, 255))
    end
end

function A.pack(s)
    local w = writer()
    w:u8(78); w:u8(82); w:u8(A.VERSION)
    w:u16(0)
    w:u32(s.frame); w:u32(s.episode); w:u8(s.cmd_seq % 256)
    w:u8(s.room_index); w:u8(s.room_count); w:u16(s.attempt); w:u8(s.objective)
    w:u8(s.terminal and 1 or 0); w:u8(s.reason)
    w:u32(s.steps); w:u32(s.max_steps)
    w:i32(s.reward * 1000); w:i32(s.episode_return * 1000)
    w:u8(s.frame_delta or 4)
    local echo = s.echo or {0, 0, 0, 0, 0, 0, 0}
    for i = 1, 7 do w:u8(echo[i] or 0) end
    w:u8(0)
    local flags = (s.on_ground and 1 or 0) + (s.has_goal and 2 or 0) + (s.in_goal and 4 or 0)
        + (s.overlay and 8 or 0)
    w:u8(flags)
    w:u16(s.buttons or 0)
    w:u32(s.gold or 0)
    w:i16(s.x * 10); w:i16(s.y * 10); w:i16(s.vx * 10); w:i16(s.vy * 10)
    local grid = s.grid or {}
    for i = 1, A.GRID * A.GRID do w:u8(grid[i] or 0) end
    local rays = s.rays_q or {}
    for i = 1, A.RAYS * 2 do w:u8(rays[i] or 255) end
    local slots, mask = s.entity_slots or {}, 0
    for i = 1, A.ENTITY_SLOTS do if slots[i] then mask = mask + 2 ^ (i - 1) end end
    w:u32(mask)
    for i = 1, A.ENTITY_SLOTS do
        local e = slots[i]
        if e then
            local flags = e.flags or 0
            local family = 0
            if flags % 2 == 1 then family = 1
            elseif math.floor(flags / 2) % 2 == 1 then family = 2
            elseif math.floor(flags / 4) % 2 == 1 then family = 3 end
            w:i16((e.dx or 0) * 10); w:i16((e.dy or 0) * 10)
            w:i8((e.dvx or 0) / 2); w:i8((e.dvy or 0) / 2)
            w:u8((e.hp_frac or 0) * 255)
            w:u8((e.type or 0) % 64 + family * 64)
        else
            w:i16(0); w:i16(0); w:u8(0); w:u8(0); w:u8(0); w:u8(0)
        end
    end
    write_player_q(w, s)
    write_loadout_q(w, s)
    local length = #w.bytes
    w.bytes[4], w.bytes[5] = length % 256, math.floor(length / 256)
    w:u32(A.checksum(w.bytes, length))
    while #w.bytes % 3 ~= 0 do w:u8(0) end
    return w.bytes
end

---------------------------------------------------------------------------
-- Sensors

local function first(entity, kind)
    if not entity or type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return nil end
    local ok, comp = pcall(EntityGetFirstComponentIncludingDisabled, entity, kind)
    if ok then return comp end
    return nil
end

local function component_number(comp, field)
    if not comp or type(ComponentGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentGetValue2, comp, field)
    if ok and type(value) == "number" then return value end
    return nil
end

local function entity_hp(entity)
    local damage = first(entity, "DamageModelComponent")
    return component_number(damage, "hp") or 0, component_number(damage, "max_hp") or 0
end

local function transform_of(entity)
    if not entity or type(EntityGetTransform) ~= "function" then return 0, 0 end
    local ok, x, y = pcall(EntityGetTransform, entity)
    if ok and type(x) == "number" then return x, y or 0 end
    return 0, 0
end

local function living(entity)
    if not entity or type(EntityGetIsAlive) ~= "function" then return false end
    local ok, value = pcall(EntityGetIsAlive, entity)
    return ok and value == true
end

-- Ray i points at angle (i-1)/RAYS of a full turn, starting to the right (+x) and going
-- clockwise on screen (y grows downwards). Distance = RAY_RANGE when nothing is hit.
function A.ray_direction(i)
    local angle = (i - 1) * 2 * math.pi / A.RAYS
    return math.cos(angle), math.sin(angle)
end

local function cast(fn, x, y, dx, dy)
    local ex, ey = x + dx * A.RAY_RANGE, y + dy * A.RAY_RANGE
    local hit, hx, hy = fn(x, y, ex, ey)
    if not hit then return A.RAY_RANGE end
    return math.min(A.RAY_RANGE, math.sqrt((hx - x) ^ 2 + (hy - y) ^ 2))
end

local function active_wand_mana(player)
    local inventory = first(player, "Inventory2Component")
    local wand = component_number(inventory, "mActiveItem")
    if not wand or wand == 0 then return 0, 0 end
    local ability = first(wand, "AbilityComponent")
    return component_number(ability, "mana") or 0, component_number(ability, "mana_max") or 0
end

local function nearest(list, count)
    table.sort(list, function(a, b) return a.dist < b.dist end)
    local out = {}
    for i = 1, math.min(count, #list) do out[i] = list[i] end
    return out
end

-- ctx: {player, room, ox, oy, spawned, model}. Positions are relative to the room origin,
-- offsets (dx, dy) are target minus player, in world pixels.
function A.sense(ctx)
    local M, player, room = ctx.model, ctx.player, ctx.room
    local wx, wy = transform_of(player)
    -- Sensors are measured from the body, not the feet (the transform is at the feet).
    local cx, cy = wx, wy - 4
    local s = {x = wx - ctx.ox, y = wy - ctx.oy, vx = 0, vy = 0, on_ground = false}
    local character = first(player, "CharacterDataComponent")
    if character then
        s.vx, s.vy, s.on_ground = 0, 0, false
        if type(ComponentGetValue2) == "function" then
            local ok, a, b = pcall(ComponentGetValue2, character, "mVelocity")
            if ok and type(a) == "number" then s.vx, s.vy = a, b or 0 end
            local ok_g, grounded = pcall(ComponentGetValue2, character, "is_on_ground")
            s.on_ground = ok_g and grounded and true or false
        end
    end
    s.hp, s.max_hp = entity_hp(player)
    local wallet = first(player, "WalletComponent")
    s.gold = component_number(wallet, "money") or 0
    s.mana, s.mana_max = active_wand_mana(player)

    s.has_goal = room.goal ~= nil
    s.in_goal = s.has_goal and M.in_goal_world(room, ctx.ox, ctx.oy, wx, wy) or false
    s.goal_dx, s.goal_dy, s.goal_dist = 0, 0, 0
    if s.has_goal then
        local r = M.goal_rect(room)
        local gx = ctx.ox + (r[1] + r[3]) / 2
        local gy = ctx.oy + (r[2] + r[4]) / 2
        s.goal_dx, s.goal_dy = gx - wx, gy - wy
        s.goal_dist = math.sqrt(s.goal_dx ^ 2 + s.goal_dy ^ 2)
    end

    local enemies, golds = {}, {}
    for _, spawned in ipairs(ctx.spawned) do
        if living(spawned.entity) then
            local ex, ey = transform_of(spawned.entity)
            local entry = {dx = ex - wx, dy = ey - wy}
            entry.dist = math.sqrt(entry.dx ^ 2 + entry.dy ^ 2)
            local info = M.entities[spawned.kind]
            if info and info.enemy then
                entry.hp = entity_hp(spawned.entity)
                table.insert(enemies, entry)
            elseif info and info.gold then
                table.insert(golds, entry)
            end
        end
    end
    s.enemies_alive, s.gold_left = #enemies, #golds
    s.enemies, s.golds = nearest(enemies, A.ENEMY_SLOTS), nearest(golds, A.GOLD_SLOTS)

    s.rays, s.liquid_rays, s.rays_q = {}, {}, {}
    for i = 1, A.RAYS do
        local dx, dy = A.ray_direction(i)
        s.rays[i] = cast(RaytraceSurfaces, cx, cy, dx, dy)
        s.liquid_rays[i] = cast(RaytraceSurfacesAndLiquiform, cx, cy, dx, dy)
        s.rays_q[i] = clamp(round(s.rays[i] / A.RAY_RANGE * 255), 0, 255)
        s.rays_q[A.RAYS + i] = clamp(round(s.liquid_rays[i] / A.RAY_RANGE * 255), 0, 255)
    end
    s.grid = A.sample_grid(ctx, cx, cy)
    s.entity_slots = A.entity_slots(enemies, golds)
    s.player_q = A.build_player_q(s, ctx.max_steps or s.max_steps or 1800, room.objective)
    s.loadout_q = A.sense_loadout(s)
    return s
end

-- Combat summary for the 4 wand slots (D-04 table 3A). Static role bits stay 0 until a
-- wand's spell list is cached; mana of the active wand is filled from the sensors above.
function A.sense_loadout(s)
    local q = {}
    for i = 1, 64 do q[i] = 0 end
    local slot = s.wand_slot or 0
    if slot >= 0 and slot <= 3 and (s.mana_max or 0) > 0 then
        local base = slot * 16
        q[base + 1] = 1
        q[base + 2] = 1
        q[base + 3] = s.mana / s.mana_max
        q[base + 4] = math.log(1 + s.mana_max) / 8
        q[base + 8] = 1
    end
    return q
end

function A.semantic_tile(room, model, wx, wy, ox, oy)
    local col = math.floor((wx - ox) / 8)
    local row = math.floor((wy - oy) / 8)
    if col < 0 or row < 0 or col >= model.width or row >= model.height then return 0 end
    local mat = room.tiles[row * model.width + col + 1] or 1
    if room.goal and model.in_goal_world(room, ox, oy, wx, wy) then return 7 end
    return SEMANTIC[mat] or 0
end

function A.sample_grid(ctx, cx, cy)
    local grid = {}
    for gy = 0, A.GRID - 1 do
        for gx = 0, A.GRID - 1 do
            local wx = cx - 128 + gx * 8 + 4
            local wy = cy - 80 + gy * 8 + 4
            grid[gy * A.GRID + gx + 1] = A.semantic_tile(ctx.room, ctx.model, wx, wy, ctx.ox, ctx.oy)
        end
    end
    return grid
end

local function push_slot(slots, e, type_id, flags)
    if #slots >= A.ENTITY_SLOTS then return false end
    local hp, max_hp = e.hp or 0, e.max_hp or 0
    local frac = e.hp_frac
    if not frac then frac = max_hp > 0 and hp / max_hp or (hp > 0 and 1 or 0) end
    slots[#slots + 1] = {
        dx = e.dx, dy = e.dy, dvx = e.dvx or 0, dvy = e.dvy or 0,
        hp_frac = frac, type = e.type or type_id, flags = e.flags or flags,
    }
    return true
end

-- Quota 12 hostile projectiles, 12 enemies, 8 pickups; leftover slots spill over (D-03).
function A.entity_slots(enemies, golds, projectiles)
    local slots = {}
    local function take(list, limit, type_id, flags, start_at)
        local n, i = 0, start_at or 1
        list = list or {}
        while i <= #list and n < limit and #slots < A.ENTITY_SLOTS do
            if push_slot(slots, list[i], type_id, flags) then n = n + 1 end
            i = i + 1
        end
        return i
    end
    local proj_i = take(projectiles, 12, 1, 2, 1)
    local enemy_i = take(enemies, 12, 10, 1, 1)
    local gold_i = take(golds, 8, 20, 4, 1)
    take(projectiles, A.ENTITY_SLOTS, 1, 2, proj_i)
    take(enemies, A.ENTITY_SLOTS, 10, 1, enemy_i)
    take(golds, A.ENTITY_SLOTS, 20, 4, gold_i)
    local indexed = {}
    for i, e in ipairs(slots) do indexed[i] = e end
    return indexed
end

function A.build_player_q(s, max_steps, objective)
    local pq = {}
    local function put(i, v) pq[i] = milli(v) end
    put(1, s.vx / 200); put(2, s.vy / 200); put(3, s.on_ground and 1 or 0)
    put(4, s.aim_x or 1); put(5, s.aim_y or 0); put(6, clamp(s.y / 2000, -1, 5))
    local mhp = math.max(s.max_hp, 0.01)
    put(7, s.hp / mhp); put(8, math.log(1 + mhp) / 5)
    put(9, s.fly_fuel or 1); put(10, s.air or 1); put(11, s.damage_frac or 0)
    local status = s.status or {}
    for i = 1, 8 do put(11 + i, status[i] or 0) end
    local slot = s.wand_slot or 0
    for i = 0, 3 do put(20 + i, slot == i and 1 or 0) end
    put(24, (s.mana_max or 0) > 0 and s.mana / s.mana_max or 0)
    put(25, s.cast_delay or 0); put(26, s.recharge or 0)
    put(27, s.has_goal and 1 or 0)
    if s.has_goal and s.goal_dist > 1e-3 then
        put(28, s.goal_dx / s.goal_dist); put(29, s.goal_dy / s.goal_dist)
    else put(28, 0); put(29, 0) end
    put(30, math.log(1 + math.max(s.goal_dist, 0)) / 6)
    put(31, s.in_goal and 1 or 0)
    for o = 1, 4 do put(31 + o, objective == o and 1 or 0) end
    put(36, 1 - (s.steps or 0) / math.max(max_steps, 1))
    return pq
end

---------------------------------------------------------------------------
-- Player control from action keys

-- Which action keys are held: a table name -> true, and the packed bit mask. With a mask
-- (from the file channel) the buttons come from it instead of the keyboard.
function A.read_buttons(from_mask)
    local held, mask = {}, 0
    for i, button in ipairs(A.BUTTONS) do
        local down
        if from_mask then down = math.floor(from_mask / 2 ^ (i - 1)) % 2 == 1
        else down = InputIsKeyDown(button.key) end
        if down then
            held[button.name] = true
            mask = mask + 2 ^ (i - 1)
        end
    end
    return held, mask
end

-- Aim: arrow keys give 8 directions; without them, aim the way the player last moved.
function A.aim(held, state)
    local x = (held.aim_right and 1 or 0) - (held.aim_left and 1 or 0)
    local y = (held.aim_down and 1 or 0) - (held.aim_up and 1 or 0)
    if x == 0 and y == 0 then
        if held.right then state.facing = 1 elseif held.left then state.facing = -1 end
        x = state.facing or 1
    end
    local length = math.sqrt(x * x + y * y)
    return x / length, y / length
end

local PRESS_FRAME = {fire = "mButtonFrameFire", jump = "mButtonFrameJump", kick = "mButtonFrameKick"}

-- A disabled ControlsComponent never turns mButtonDownFire into a shot. The gun reads the
-- mouse click, and it treats that click as already consumed once mButtonLastFrameFire
-- catches mButtonFrameFire. Keep the press one frame ahead on every held frame.
function A.hold_fire(controls, frame, down)
    local held = down == true
    ComponentSetValue2(controls, "mButtonDownFire", held)
    ComponentSetValue2(controls, "mButtonDownLeftClick", held)
    if not held then return end
    ComponentSetValue2(controls, "mButtonFrameFire", frame + 1)
    ComponentSetValue2(controls, "mButtonFrameLeftClick", frame + 1)
    ComponentSetValue2(controls, "mButtonLastFrameFire", frame)
end

local function quick_items(player)
    if type(EntityGetAllChildren) ~= "function" or type(EntityGetName) ~= "function" then return nil end
    local ok, children = pcall(EntityGetAllChildren, player)
    if not ok or not children then return nil end
    for _, child in ipairs(children) do
        local ok_name, name = pcall(EntityGetName, child)
        if ok_name and name == "inventory_quick" then
            local ok_items, items = pcall(EntityGetAllChildren, child)
            if ok_items then return items or {} end
            return {}
        end
    end
    return nil
end

local function slot_x_of(item)
    if not item or item == 0 then return nil end
    if type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return nil end
    if type(ComponentGetValue2) ~= "function" then return nil end
    local ok_comp, comp = pcall(EntityGetFirstComponentIncludingDisabled, item, "ItemComponent")
    if not ok_comp or not comp then return nil end
    local ok, x, y = pcall(ComponentGetValue2, comp, "inventory_slot")
    if ok and type(x) == "number" and (y == nil or y == 0) then return x end
    return nil
end

-- wand is 1..4. Quick-inventory children are not in slot order; ItemComponent.inventory_slot.x is.
function A.quick_item(player, slot_x)
    local items = quick_items(player)
    if not items then return nil end
    for _, item in ipairs(items) do
        if slot_x_of(item) == slot_x then return item end
    end
    return items[slot_x + 1]
end

-- mActiveItem alone is copied back from mActualActiveItem. Both have to move, and
-- mForceRefresh makes the inventory system keep the new hand.
function A.hold_wand(player, wand, frame)
    if type(wand) ~= "number" or wand < 1 or wand > 4 then return end
    if type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return end
    local item = A.quick_item(player, wand - 1)
    if not item then return end
    local ok_inv, inventory = pcall(EntityGetFirstComponentIncludingDisabled, player, "Inventory2Component")
    if not ok_inv or not inventory then return end
    local current
    if type(ComponentGetValue2) == "function" then
        local ok_cur, value = pcall(ComponentGetValue2, inventory, "mActualActiveItem")
        if not ok_cur or value == nil or value == 0 then
            ok_cur, value = pcall(ComponentGetValue2, inventory, "mActiveItem")
        end
        if ok_cur then current = value end
    end
    if current == item then return end
    ComponentSetValue2(inventory, "mActiveItem", item)
    ComponentSetValue2(inventory, "mActualActiveItem", item)
    ComponentSetValue2(inventory, "mForceRefresh", true)
    ComponentSetValue2(inventory, "mLastItemSwitchFrame", frame)
end

-- Drive the player for this frame. The ControlsComponent must be disabled ("enabled" =
-- false) so Noita doesn't overwrite these fields from the real keyboard and mouse.
-- state remembers presses between frames. Returns the button mask and the aim.
function A.apply_combat(player, controls, state, combat)
    if type(combat) ~= "table" then
        return A.apply_controls(player, controls, state, combat)
    end
    local frame = GameGetFrameNum()
    state.down = state.down or {}
    local move, vert = combat.move or 0, combat.vert or 0
    local aim_bin, aim_r = combat.aim_bin or 0, combat.aim_r or 1
    if combat.edge then
        state.down.fire, state.down.kick, state.down.interact, state.down.jump = nil, nil, nil, nil
        combat.edge = nil
    end
    local fire, alt, wand = combat.fire or 0, combat.alt or 0, combat.wand or 0
    local angle = aim_bin * (2 * math.pi / 24)
    local radius = A.AIM_RADII[(aim_r or 0) + 1] or 96
    local ax, ay = math.cos(angle), math.sin(angle)
    local left, right = move == 1, move == 2
    local rise = vert == 1
    local down = vert == 2
    local function set(field, name, down_key)
        if name == "fire" then
            A.hold_fire(controls, frame, down_key)
            state.down.fire = down_key == true
            return
        end
        ComponentSetValue2(controls, field, down_key)
        local frame_field = PRESS_FRAME[name]
        if frame_field and down_key and not state.down[name] then
            ComponentSetValue2(controls, frame_field, frame)
        end
        state.down[name] = down_key
    end
    set("mButtonDownLeft", "left", left)
    set("mButtonDownRight", "right", right)
    set("mButtonDownUp", "up", rise)
    set("mButtonDownDown", "down", down)
    set("mButtonDownJump", "jump", rise)
    set("mButtonDownFly", "fly", rise)
    set("mButtonDownFire", "fire", fire == 1)
    set("mButtonDownKick", "kick", alt == 1)
    set("mButtonDownInteract", "interact", alt == 2)
    local x, y = EntityGetTransform(player)
    ComponentSetValue2(controls, "mFlyingTargetY", rise and y - A.FLY_LEAD or y)
    ComponentSetValue2(controls, "mAimingVector", ax * radius, ay * radius)
    ComponentSetValue2(controls, "mAimingVectorNormalized", ax, ay)
    ComponentSetValue2(controls, "mAimingVectorNonZeroLatest", ax * 100, ay * 100)
    ComponentSetValue2(controls, "mMousePosition", x + ax * radius, y - 4 + ay * radius)
    pcall(A.hold_wand, player, wand, frame)
    local mask = (left and 1 or 0) + (right and 2 or 0) + (rise and (16 + 4) or 0) + (fire == 1 and 32 or 0)
    return mask, ax, ay
end

function A.apply_controls(player, controls, state, from_mask)
    local held, mask = A.read_buttons(from_mask)
    local frame = GameGetFrameNum()
    state.down = state.down or {}
    local function set(field, name, down)
        if name == "fire" then
            A.hold_fire(controls, frame, down)
            state.down.fire = down == true
            return
        end
        ComponentSetValue2(controls, field, down)
        local frame_field = PRESS_FRAME[name]
        if frame_field and down and not state.down[name] then ComponentSetValue2(controls, frame_field, frame) end
        state.down[name] = down
    end
    set("mButtonDownLeft", "left", held.left == true)
    set("mButtonDownRight", "right", held.right == true)
    set("mButtonDownUp", "up", held.up == true)
    set("mButtonDownDown", "down", held.down == true)
    -- As in vanilla, W (up) also jumps and levitates, not only Space.
    local rise = held.jump == true or held.up == true
    set("mButtonDownJump", "jump", rise)
    set("mButtonDownFly", "fly", rise)
    set("mButtonDownFire", "fire", held.fire == true)
    set("mButtonDownKick", "kick", held.kick == true)
    set("mButtonDownInteract", "interact", held.interact == true)
    local ax, ay = A.aim(held, state)
    local x, y = EntityGetTransform(player)
    -- Levitation climbs toward mFlyingTargetY. Noita's own input moves that target up while
    -- the key is held; nothing does that once the mod drives the controls, so the player
    -- would stall at a stale height. Keep it just above the player while rising.
    ComponentSetValue2(controls, "mFlyingTargetY", rise and y - A.FLY_LEAD or y)
    ComponentSetValue2(controls, "mAimingVector", ax * 100, ay * 100)
    ComponentSetValue2(controls, "mAimingVectorNormalized", ax, ay)
    ComponentSetValue2(controls, "mAimingVectorNonZeroLatest", ax * 100, ay * 100)
    ComponentSetValue2(controls, "mMousePosition", x + ax * 100, y - 4 + ay * 100)
    return mask, ax, ay
end

-- Release every button (episode over, or between rooms).
function A.account_damage(book, samples)
    local prev, now, dealt = book.prev or {}, {}, 0
    for i = 1, #samples do
        local id, hp = samples[i][1], samples[i][2]
        local before = prev[id]
        if before and before > hp then dealt = dealt + (before - hp) end
        if hp > 0 then now[id] = hp end
    end
    for id, before in pairs(prev) do
        if now[id] == nil then dealt = dealt + before end
    end
    book.prev, book.total = now, (book.total or 0) + dealt
    return book.total
end

function A.release_controls(controls, state)
    for _, field in ipairs({"mButtonDownLeft", "mButtonDownRight", "mButtonDownUp", "mButtonDownDown",
        "mButtonDownJump", "mButtonDownFly", "mButtonDownFire", "mButtonDownLeftClick",
        "mButtonDownKick", "mButtonDownInteract"}) do
        ComponentSetValue2(controls, field, false)
    end
    state.down = {}
end

---------------------------------------------------------------------------
-- Commands from Python (numpad keys, sent as real key presses to the Noita window)
--   digits then Enter : start an episode in that course room (1-based), e.g. "3" Enter
--   Enter alone / "."  : restart the current room
--   "*"                : toggle the overlay
-- Returns {room = n or nil} when an episode should (re)start, or nil.

function A.new_input() return {digits = ""} end

function A.read_commands(input)
    if InputIsKeyJustDown(KEY_MULTIPLY) then input.toggle_overlay = true end
    for key, digit in pairs(KEY_DIGITS) do
        if InputIsKeyJustDown(key) and #input.digits < 3 then input.digits = input.digits .. digit end
    end
    if InputIsKeyJustDown(KEY_PERIOD) then input.digits = ""; return {} end
    if InputIsKeyJustDown(KEY_ENTER) then
        local room = tonumber(input.digits)
        input.digits = ""
        return {room = room}
    end
    return nil
end

---------------------------------------------------------------------------
-- Lockstep file channel (headless training on Linux; see src/noita_rl/channel.py)
--
-- The sandboxed mod can only talk through the screen and the keyboard, and the game never
-- waits for Python. On machines Python controls, it can grant the unrestricted Lua API
-- (io, ffi) and set the noita_rl.channel setting to a directory. Then the game waits for
-- Python at every decision frame instead:
--   mod -> Python  <dir>noita_rl_obs.bin  NRCH frame (see PACKET_SPEC.md)
--   Python -> mod  <dir>noita_rl_act.txt  "seq move vert aim_bin aim_r fire alt wand cmd repeat"
-- The mod writes the observation for the command it already applied, then blocks until a
-- higher seq arrives. Combat holds that command for `repeat` frames (training sends 4),
-- with rising-edge presses on the first frame. command -1 is none, 0 restarts the room,
-- 1..99 selects a course room. If Python is quiet for timeout_ms (500) during an episode,
-- the mod releases every control, sets the desync flag, and keeps publishing that state.

A.OBS_FILE, A.ACT_FILE = "noita_rl_obs.bin", "noita_rl_act.txt"

local function ms_sleeper()
    local ok, ffi = pcall(require, "ffi")
    if not ok then return nil end
    pcall(ffi.cdef, "void Sleep(unsigned long ms);")
    pcall(ffi.cdef, "int usleep(unsigned int usec);")
    local loaded, kernel32 = pcall(ffi.load, "kernel32")
    if loaded and kernel32.Sleep then return function(ms) kernel32.Sleep(ms) end end
    local function usleep_of(lib)
        if lib and lib.usleep then return function(ms) lib.usleep(ms * 1000) end end
        return nil
    end
    local c_ok, c_lib = pcall(ffi.load, "c")
    if c_ok then
        local sleeper = usleep_of(c_lib)
        if sleeper then return sleeper end
    end
    if ffi.C and ffi.C.usleep then return function(ms) ffi.C.usleep(ms * 1000) end end
    return nil
end

-- dir: the noita_rl.channel setting. Returns nil (screen + keys) unless it is set and the
-- unrestricted API is available.
function A.open_channel(dir, sleep)
    if type(dir) ~= "string" or dir == "" or type(io) ~= "table" or not io.open then return nil end
    if string.sub(dir, -1) ~= "/" and string.sub(dir, -1) ~= "\\" then dir = dir .. "/" end
    sleep = sleep or ms_sleeper()
    if not sleep then return nil end
    return {obs = dir .. A.OBS_FILE, act = dir .. A.ACT_FILE, sleep = sleep, seq = 0, combat = nil,
            next_frame = nil, timeout_ms = 500, lost = false, desync = false,
            last_echo = {0, 0, 0, 0, 0, 0, 0}, last_cmd = -1}
end

local function read_action(ch)
    local file = io.open(ch.act, "rb")
    if not file then return nil end
    -- Binary mode keeps the CR that Windows text mode writes before LF. *l drops only LF.
    local line = file:read("*l")
    file:close()
    line = string.gsub(line or "", "\r+$", "")
    local seq, move, vert, aim_bin, aim_r, fire, alt, wand, command, rep =
        string.match(line, "^(%d+) (%d+) (%d+) (%d+) (%d+) (%d+) (%d+) (%d+) (%-?%d+) (%d+)$")
    seq = tonumber(seq)
    if not seq or seq <= ch.seq then return nil end
    return {
        seq = seq,
        move = tonumber(move), vert = tonumber(vert), aim_bin = tonumber(aim_bin),
        aim_r = tonumber(aim_r), fire = tonumber(fire), alt = tonumber(alt), wand = tonumber(wand),
        command = tonumber(command), rep = math.max(0, tonumber(rep) or 0),
    }
end

-- os.rename replaces on POSIX and fails on Windows/Wine when the destination exists.
-- Write the temp file fully, then rename; if that fails, remove the destination and retry.
-- A missing destination is a retry for FileChannel, never a half-written frame.
function A.atomic_write(path, data)
    local tmp = path .. ".tmp"
    local file = io.open(tmp, "wb")
    if not file then return false end
    file:write(data)
    file:flush()
    file:close()
    if os.rename(tmp, path) then return true end
    os.remove(path)
    for _ = 1, 8 do
        if os.rename(tmp, path) then return true end
    end
    return false
end

local atomic_write = A.atomic_write

local function bytes_to_string(bytes)
    local u = unpack or table.unpack
    local parts = {}
    for i = 1, #bytes, 128 do
        parts[#parts + 1] = string.char(u(bytes, i, math.min(i + 127, #bytes)))
    end
    return table.concat(parts)
end

local function write_observation(ch, bytes)
    if type(bytes) == "string" then
        atomic_write(ch.obs, bytes)
        return
    end
    local seq, header = ch.seq, {78, 82, 67, 72}
    for _ = 1, 4 do table.insert(header, seq % 256); seq = math.floor(seq / 256) end
    atomic_write(ch.obs, bytes_to_string(header) .. bytes_to_string(bytes))
end

-- Call once per frame after the packet is built. Returns the action that arrived (or nil).
-- Its command must be handled next frame; its mask drives the buttons from now on.
function A.exchange(ch, bytes, frame, ended_now)
    local due = ch.lost or ch.next_frame == nil or frame >= ch.next_frame or ended_now
    if not due then return nil end
    write_observation(ch, bytes)
    ch.wrote_frame = frame
    local action, waited = read_action(ch), 0
    while not action and not ch.lost do
        if waited >= ch.timeout_ms then ch.lost = true; break end
        ch.sleep(1)
        waited = waited + 1
        action = read_action(ch)
    end
    if not action then
        ch.desync = true
        ch.force_release = true
        if type(bytes) == "string" and A.packet then
            write_observation(ch, A.packet.mark_desync(bytes))
        end
        return nil
    end
    ch.lost = false
    ch.desync = false
    ch.seq = action.seq
    ch.combat = {
        move = action.move, vert = action.vert, aim_bin = action.aim_bin, aim_r = action.aim_r,
        fire = action.fire, alt = action.alt, wand = action.wand, edge = true,
    }
    ch.last_echo = {
        action.move, action.vert, action.aim_bin, action.aim_r, action.fire, action.alt, action.wand,
    }
    ch.last_cmd = action.command
    ch.applied_repeat = action.rep
    ch.next_frame = frame + action.rep
    return action
end

---------------------------------------------------------------------------
-- Drawing

function A.draw_strip(gui, bytes)
    local id = 3000
    for cell = 0, #bytes / 3 - 1 do
        local col, row = cell % A.COLS, math.floor(cell / A.COLS)
        local r, g, b = bytes[cell * 3 + 1], bytes[cell * 3 + 2], bytes[cell * 3 + 3]
        GuiZSetForNextWidget(gui, -1000)
        GuiColorSetForNextWidget(gui, r / 255, g / 255, b / 255, 1)
        GuiImage(gui, id + cell, A.ORIGIN_X + col * A.CELL, A.ORIGIN_Y + row * A.CELL, A.PIXEL, 1, A.CELL, A.CELL)
    end
    return A.ORIGIN_Y + math.ceil(#bytes / 3 / A.COLS) * A.CELL
end

-- World position to GUI coordinates (the camera is centred on the screen).
local function to_gui(gui, wx, wy)
    local sw, sh = GuiGetScreenDimensions(gui)
    local cx, cy = GameGetCameraPos()
    local vw = tonumber(MagicNumbersGetValue("VIRTUAL_RESOLUTION_X")) or 427
    local vh = tonumber(MagicNumbersGetValue("VIRTUAL_RESOLUTION_Y")) or 242
    return (wx - cx) * sw / vw + sw / 2, (wy - cy) * sh / vh + sh / 2
end

local function dot(gui, id, wx, wy, r, g, b, size)
    local x, y = to_gui(gui, wx, wy)
    GuiColorSetForNextWidget(gui, r, g, b, 0.9)
    GuiImage(gui, id, x - size / 2, y - size / 2, A.PIXEL, 1, size, size)
end

-- Overlay for people watching: ray hits, goal, enemies, and a sensor readout.
-- It is drawn below the strip, so it never covers the cells Python reads.
function A.draw_overlay(gui, s, wx, wy, top, labels)
    local id = 5000
    local cx, cy = wx, wy - 4
    for i = 1, A.RAYS do
        local dx, dy = A.ray_direction(i)
        local d = s.rays[i]
        if d < A.RAY_RANGE then dot(gui, id + i, cx + dx * d, cy + dy * d, 1, 1, 0.2, 2) end
        local l = s.liquid_rays[i]
        if l < d - 1 then dot(gui, id + 20 + i, cx + dx * l, cy + dy * l, 0.2, 0.6, 1, 2) end
    end
    if s.has_goal then dot(gui, id + 40, wx + s.goal_dx, wy + s.goal_dy, 0.3, 1, 0.3, 4) end
    for i, e in ipairs(s.enemies) do dot(gui, id + 50 + i, wx + e.dx, wy + e.dy, 1, 0.25, 0.25, 4) end
    for i, g in ipairs(s.golds) do dot(gui, id + 60 + i, wx + g.dx, wy + g.dy, 1, 0.85, 0.2, 3) end

    local lines = {
        string.format("RL AGENT  room %d/%d %s  attempt %d  episode %d  %s",
            s.room_index, s.room_count, labels.room, s.attempt, s.episode, labels.objective),
        string.format("time %.1f / %.1f s   reward %+.3f   return %+.3f%s",
            s.steps / 60, s.max_steps / 60, s.reward, s.episode_return,
            s.terminal and ("   DONE: " .. labels.reason) or ""),
        string.format("pos %.0f,%.0f  vel %.0f,%.0f  %s  hp %.2f/%.2f  gold %d  mana %.0f/%.0f",
            s.x, s.y, s.vx, s.vy, s.on_ground and "ground" or "air", s.hp, s.max_hp, s.gold, s.mana, s.mana_max),
        string.format("goal %s  enemies %d  gold left %d   keys %s   [numpad: N Enter = room, . = restart, * = overlay]",
            s.has_goal and string.format("%.0f px (%+.0f,%+.0f)%s", s.goal_dist, s.goal_dx, s.goal_dy,
                s.in_goal and " IN" or "") or "none", s.enemies_alive, s.gold_left, labels.buttons or ""),
    }
    for i, line in ipairs(lines) do GuiText(gui, 4, top + 2 + (i - 1) * 10, line) end
end

---------------------------------------------------------------------------
-- The colour strip above stays on A.pack. Training reads this observation frame.

local function load_module(name)
    if type(dofile) ~= "function" then return nil end
    local ok, mod = pcall(dofile, "mods/noita_rl/files/agent/" .. name .. ".lua")
    if ok and type(mod) == "table" then return mod end
    return nil
end

A.packet = load_module("packet")
A.grid = load_module("grid")
A.entities = load_module("entities")
A.loadout = load_module("loadout")
A.actions = load_module("actions")
if A.loadout and A.grid then A.loadout.bind(A.grid.classify) end

local ego, privileged = {}, {}
local workshop_spells, workshop_ids = {}, {}
local workshop_perks, perk_ids, owned = {}, {}, {}
for i = 1, 64 do ego[i], privileged[i], owned[i] = 0, 0, 0 end
for i = 1, 64 * 12 do workshop_spells[i] = 0 end
for i = 1, 64 do workshop_ids[i] = 0 end
for i = 1, 24 do workshop_perks[i] = 0 end
for i = 1, 3 do perk_ids[i] = 0 end

local function with_bit(flags, bit)
    local place = 2 ^ bit
    if math.floor((flags or 0) / place) % 2 == 0 then return (flags or 0) + place end
    return flags or 0
end

local function read_number(entity, kind, field_name)
    if not entity or type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return nil end
    local ok_c, comp = pcall(EntityGetFirstComponentIncludingDisabled, entity, kind)
    if not ok_c or not comp or type(ComponentGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentGetValue2, comp, field_name)
    if ok and type(value) == "number" then return value end
    return nil
end

local STAIN_AT = {
    fire = 1, wet = 2, toxic = 3, poison = 4, acid = 5, oil = 6, blood = 7, slime = 8,
    berserk = 9, ambrosia = 10, teleport = 11, polymorph = 12, invisibility = 13,
    stainless = 14, freezing = 15, electrified = 16,
}
local STAIN_ALIAS = {
    on_fire = "fire", burning = "fire", water = "wet", radioactive = "toxic", poisoned = "poison",
    alcohol = "oil", slimy = "slime", teleportation = "teleport", polymorphine = "polymorph",
    invisible = "invisibility", frozen = "freezing", electricity = "electrified",
}
local COMBAT_PERKS = {
    "PROTECTION_FIRE", "PROTECTION_RADIOACTIVITY", "PROTECTION_EXPLOSION", "PROTECTION_MELEE",
    "PROTECTION_ELECTRICITY", "BREATH_UNDERWATER", "EDIT_WANDS_EVERYWHERE", "REMOVE_FOG_OF_WAR",
    "", "VAMPIRISM", "GLASS_CANNON", "SHIELD", "", "REPELLING_CAPE", "PROJECTILE_HOMING",
    "SAVING_GRACE",
}

local function flag_run(name)
    if name == "" or type(GameHasFlagRun) ~= "function" then return false end
    local ok, value = pcall(GameHasFlagRun, "PERK_PICKED_" .. name)
    return ok and (value == true or value == 1)
end

local function global_flag(name)
    if type(GlobalsGetValue) ~= "function" then return false end
    local ok, value = pcall(GlobalsGetValue, name)
    return ok and (value == "1" or value == "true")
end

local function has_tag(entity, tag)
    if not entity or type(EntityHasTag) ~= "function" then return false end
    local ok, value = pcall(EntityHasTag, entity, tag)
    return ok and value == true
end

local function stain_amount(value)
    if type(value) ~= "number" then return 0 end
    if value > 1 then value = value / 100 end
    if value < 0 then return 0 end
    if value > 1 then return 1 end
    return value
end

function A.body_flags(player)
    local stains, perks = {}, {}
    for i = 1, 16 do stains[i], perks[i] = 0, 0 end
    local out = {
        polymorphed = 0, stains = stains, perks = perks, hm_collapsed = 0, steve_spawned = 0,
    }
    if has_tag(player, "polymorphed") or has_tag(player, "polymorphed_player") then
        out.polymorphed = 1
    end
    if player and type(EntityGetFirstComponentIncludingDisabled) == "function"
        and type(ComponentGetValue2) == "function" then
        local ok_c, comp = pcall(EntityGetFirstComponentIncludingDisabled, player, "StatusEffectDataComponent")
        if ok_c and comp then
            local ok_s, effects = pcall(ComponentGetValue2, comp, "stain_effects")
            if ok_s and type(effects) == "table" then
                for _, entry in pairs(effects) do
                    local effect, amount = entry, nil
                    if type(entry) == "table" then
                        effect, amount = entry.effect or entry[1], entry.amount or entry[2]
                    end
                    if type(effect) == "string" then
                        local key = STAIN_ALIAS[string.lower(effect)] or string.lower(effect)
                        local index = STAIN_AT[key]
                        if index then stains[index] = math.max(stains[index], stain_amount(amount)) end
                    end
                end
            end
        end
    end
    for i = 1, 16 do
        if flag_run(COMBAT_PERKS[i]) then perks[i] = 1 end
    end
    if flag_run("EDIT_WANDS_EVERYWHERE") or global_flag("edit_wands_here") then perks[9] = 1 end
    local shield = read_number(player, "EnergyShieldComponent", "recharge_cooldown")
    local shield_max = read_number(player, "EnergyShieldComponent", "recharge_cooldown_max") or 0
    if shield and shield_max > 0 then perks[13] = math.min(1, math.max(0, shield / shield_max)) end
    if global_flag("hm_collapsed") then out.hm_collapsed = 1 end
    if global_flag("steve_spawned") then out.steve_spawned = 1 end
    return out
end

local function fill_ego(ctx)
    for i = 1, 64 do ego[i] = 0 end
    local sense = ctx.sense or {}
    local radii = {32, 96, 192}
    local radius = radii[(ctx.aim_r or 1) + 1] or 96
    ego[1] = (sense.vx or 0) / 200
    ego[2] = (sense.vy or 0) / 200
    ego[3] = sense.on_ground and 1 or 0
    local liquid = read_number(ctx.player, "CharacterDataComponent", "mLiquidCount")
    ego[4] = (liquid and liquid > 0) and 1 or 0
    ego[5] = ctx.aim_x or sense.aim_x or 1
    ego[6] = ctx.aim_y or sense.aim_y or 0
    ego[7] = radius / 256
    local body = A.body_flags(ctx.player)
    ego[8] = body.polymorphed
    ego[9], ego[10] = A.player_hp_features(sense.hp, sense.max_hp)
    local fly = read_number(ctx.player, "CharacterDataComponent", "fly_time")
    local fly_max = read_number(ctx.player, "CharacterDataComponent", "fly_time_max")
    ego[11] = (fly and fly_max and fly_max > 0) and fly / fly_max or 1
    local air = read_number(ctx.player, "DamageModelComponent", "air_in_lungs")
    local air_max = read_number(ctx.player, "DamageModelComponent", "air_in_lungs_max")
    ego[12] = (air and air_max and air_max > 0) and air / air_max or 1
    ego[13] = math.log(1 + math.max(sense.gold or 0, 0)) / 10
    local hurt = read_number(ctx.player, "DamageModelComponent", "mLastDamageFrame")
    local now = type(GameGetFrameNum) == "function" and GameGetFrameNum() or 0
    local since = hurt and math.min(300, math.max(0, now - hurt)) or 300
    ego[14] = since / 300
    for i = 1, 16 do
        ego[24 + i] = body.stains[i]
        ego[40 + i] = body.perks[i]
    end
    local depth = ctx.world_y or 0
    if depth < -2000 then depth = -2000 elseif depth > 10000 then depth = 10000 end
    ego[15] = depth / 2000
    ego[16] = (ctx.active_slot or 0) < 4 and 1 or 0
    local slot = math.max(0, math.min(7, ctx.active_slot or 0))
    ego[17 + slot] = 1
    ego[57] = sense.has_goal and 1 or 0
    local dist = sense.goal_dist or 0
    if sense.has_goal and dist > 1e-3 then
        ego[58] = sense.goal_dx / dist
        ego[59] = sense.goal_dy / dist
    end
    ego[60] = math.log(1 + math.max(dist, 0)) / 7
    ego[61] = sense.in_goal and 1 or 0
    local max_steps = math.max(ctx.max_steps or 1, 1)
    ego[62] = 1 - math.min(1, (ctx.steps or 0) / max_steps)
    ego[63] = body.hm_collapsed
    ego[64] = body.steve_spawned
    return ego
end

local function fill_workshop(run)
    for i = 1, #workshop_spells do workshop_spells[i] = 0 end
    for i = 1, #workshop_ids do workshop_ids[i] = 0 end
    for i = 1, #workshop_perks do workshop_perks[i] = 0 end
    for i = 1, #perk_ids do perk_ids[i] = 0 end
    for i = 1, #owned do owned[i] = 0 end
    local book = run and run.workshop_state
    if not book then return end
    for i, spell in ipairs(book.spells or {}) do
        if i > 64 then break end
        local at = (i - 1) * 12
        workshop_spells[at + 1] = (spell.container or 0) / 5
        workshop_spells[at + 2] = (spell.slot or 0) / 25
        workshop_spells[at + 3] = spell.always or 0
        workshop_spells[at + 4] = (spell.mana or 0) / 200
        workshop_spells[at + 5] = (spell.delay or 0) / 60
        workshop_spells[at + 6] = (spell.recharge or 0) / 60
        workshop_spells[at + 7] = (spell.uses or 0) < 0 and -1 or (spell.uses or 0) / 10
        workshop_spells[at + 8] = (spell.price or 0) / 1000
        workshop_spells[at + 9] = spell.projectile or 0
        workshop_spells[at + 10] = spell.modifier or 0
        workshop_spells[at + 11] = spell.digging or 0
        workshop_spells[at + 12] = spell.hazard or 0
        workshop_ids[i] = spell.id or 0
    end
    for i, perk in ipairs(book.perks or {}) do
        if i > 3 then break end
        local at = (i - 1) * 8
        workshop_perks[at + 1] = 1
        workshop_perks[at + 2] = perk.picked or 0
        workshop_perks[at + 3] = (perk.cost or 0) / 1000
        workshop_perks[at + 4] = 1
        perk_ids[i] = perk.id or 0
    end
    for id, on in pairs(book.owned or {}) do
        if on and type(id) == "number" and id >= 1 and id <= 64 then owned[id] = 1 end
    end
end

local function fill_privileged(state, ctx)
    for i = 1, 64 do privileged[i] = 0 end
    local room, run = ctx.room or {}, ctx.run or {}
    local sense = ctx.sense or {}
    privileged[1] = ((room.seed or 0) % 256) / 255
    privileged[2] = (room.scenario_index or 0) / 64
    privileged[3] = (ctx.header.biome_id or 0) / 32
    privileged[4] = (room.difficulty or room.stage or 0) / 8
    privileged[5] = (room.stage or 0) / 4
    privileged[6] = (room.width or 32) / 64
    privileged[7] = (room.height or 20) / 64
    privileged[8] = (ctx.world_x or 0) / 4096
    privileged[9] = (ctx.world_y or 0) / 4096
    local hp_sum, alive, far_dx, far_dy, far_dist, far_n = 0, 0, 0, 0, 0, 0
    for _, spawned in ipairs(ctx.spawned or {}) do
        if type(EntityGetIsAlive) ~= "function" or living(spawned.entity) then
            alive = alive + 1
            local hp = read_number(spawned.entity, "DamageModelComponent", "hp") or 0
            hp_sum = hp_sum + A.display_hp(hp)
            if type(EntityGetTransform) == "function" then
                local ex, ey = transform_of(spawned.entity)
                local dx, dy = (ex or 0) - (ctx.world_x or 0), (ey or 0) - ((ctx.world_y or 0) - 4)
                local dist = math.sqrt(dx * dx + dy * dy)
                if dist > 384 and (far_n == 0 or dist < far_dist) then
                    far_dx, far_dy, far_dist, far_n = dx, dy, dist, far_n + 1
                elseif dist > 384 then
                    far_n = far_n + 1
                end
            end
        end
    end
    privileged[10] = hp_sum / 50
    privileged[11] = alive / 16
    privileged[12] = far_dx / 384
    privileged[13] = far_dy / 384
    privileged[14] = math.log(1 + far_dist) / math.log(1 + 2048)
    privileged[15] = far_n / 16
    privileged[16] = (sense.goal_dx or 0) / 2048
    privileged[17] = (sense.goal_dy or 0) / 2048
    privileged[18] = math.log(1 + math.max(sense.goal_dist or 0, 0)) / math.log(1 + 4096)
    privileged[19], privileged[20], privileged[21] = privileged[16], privileged[17], privileged[18]
    privileged[22] = (ctx.header.max_depth_px or 0) / 2000
    local max_steps = math.max(ctx.max_steps or 1, 1)
    privileged[23] = math.min(1, (ctx.steps or 0) / max_steps)
    privileged[24] = (sense.gold or 0) / 1000
    privileged[25] = (run.kills or 0) / 32
    privileged[26] = ego[9]
    privileged[27] = ego[10]
    local hot, total = 0, 0
    local grid = state.grid_fine or {}
    local priority = A.grid and A.grid.PRIORITY or {}
    for i = 1, #grid do
        total = total + 1
        if (priority[grid[i]] or 0) >= 17 then hot = hot + 1 end
    end
    privileged[28] = total > 0 and hot / total or 0
    privileged[29] = run.workshop and 1 or 0
    privileged[30] = (room.preset_id or 0) / 8
    privileged[31] = room.mirrored and 1 or 0
    privileged[32] = (room.objective or 0) / 4
    return privileged
end

function A.observe(ctx)
    if not (A.packet and A.grid and A.entities and A.loadout) then return nil end
    if type(A.grid.classify) == "function" then A.loadout.bind(A.grid.classify) end
    local sense = ctx.sense or {}
    if ctx.run and ctx.world_y then
        ctx.run.max_depth = math.max(ctx.run.max_depth or ctx.world_y, ctx.world_y)
        local depth = math.floor(ctx.run.max_depth)
        if depth < 0 then depth = 0 end
        ctx.header.max_depth_px = depth
    end
    local state = {
        player = ctx.player, room = ctx.room, run = ctx.run,
        ox = ctx.ox, oy = ctx.oy, cx = ctx.world_x or 0, cy = (ctx.world_y or 0) - 4,
        spawned = ctx.spawned, visited = ctx.visited,
        pvx = sense.vx, pvy = sense.vy, header = ctx.header,
        inventory_stamp = ctx.run and ctx.run.inventory_stamp, _t0 = os.clock(),
    }
    A.grid.fill(state)
    A.entities.fill(state)
    A.loadout.fill(state)
    local active = 0
    if state.wand_stats then
        for slot = 0, 3 do
            if state.wand_stats[slot * 16 + 2] == 1 then active = slot end
        end
    end
    if state.items then
        for slot = 0, 3 do
            if state.items[slot * 12 + 2] == 1 then active = slot + 4 end
        end
    end
    ctx.active_slot = active
    state.player = fill_ego(ctx)
    if ctx.header.mode == 1 then fill_workshop(ctx.run) end
    state.workshop_spells = workshop_spells
    state.workshop_spell_ids = workshop_ids
    state.workshop_perks = workshop_perks
    state.workshop_perk_ids = perk_ids
    state.owned_perks = owned
    state.privileged = fill_privileged(state, ctx)
    local flags = ctx.header.flags or 0
    if state.ffi_grid then flags = with_bit(flags, 5) end
    if state.loadout_dirty then flags = with_bit(flags, 4) end
    ctx.header.flags = flags
    return A.packet.pack(state)
end
