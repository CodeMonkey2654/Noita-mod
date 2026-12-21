-- Wand spell ids, cached stats, and the four flask slots.
local Loadout = {}

-- Ids 1..255 are this vocab. Anything else hashes into 256..510. 0 is empty.
local SPELLS = {
    LIGHT_BULLET = 1, BULLET = 2, HEAVY_BULLET = 3, SLOW_BULLET = 4, DIGGER = 5,
    BOMB = 6, DYNAMITE = 7, GRENADE = 8, BUCKSHOT = 9, SLIMEBALL = 10,
    LIGHTNING = 11, FIREBALL = 12, ICEBALL = 13, ROCKET = 14, DISC_BULLET = 15,
    ARROW = 16, PIPE_BOMB = 17, TNT = 18, SPITTER = 19, BUBBLESHOT = 20,
    AIR_BULLET = 21, TELEPORT_PROJECTILE = 22, CHAIN_BOLT = 23, LASER = 24,
    RUBBER_BALL = 25, MISSILE = 26, POWERDIGGER = 27, CHAINSAW = 28,
    BURST_2 = 29, BURST_3 = 30, SCATTER_2 = 31, DAMAGE = 32, SPEED = 33,
    HEAVY_SHOT = 34, LIFETIME = 35, GRAVITY = 36, ACCELERATING_SHOT = 37,
    WATER = 38, OIL = 39, BLOOD = 40, ACID = 41, MATERIAL_WATER = 42,
}
local SELF_DAMAGE = {BOMB = true, DYNAMITE = true, GRENADE = true, PIPE_BOMB = true, TNT = true}

local PERK_BIT = {
    PROTECTION_FIRE = 1, PROTECTION_RADIOACTIVITY = 2, PROTECTION_EXPLOSION = 3,
    PROTECTION_MELEE = 4, PROTECTION_ELECTRICITY = 5, BREATH_UNDERWATER = 6,
    EDIT_WANDS_EVERYWHERE = 7, REMOVE_FOG_OF_WAR = 8, VAMPIRISM = 10,
    GLASS_CANNON = 11, REPELLING_CAPE = 14, LOW_HP_DAMAGE_BOOST = 16,
}

local stats, spells, charges = {}, {}, {}
local items, materials = {}, {}
for i = 1, 4 * 16 do stats[i] = 0 end
for i = 1, 4 * 26 do
    spells[i], charges[i] = 0, 0
end
for i = 1, 4 * 12 do items[i] = 0 end
for i = 1, 4 do materials[i] = 0 end

local cache_key, cache_stamp = "", -1
local state_classify

local function xor32(a, b)
    if bit and bit.bxor then
        local value = bit.bxor(a, b)
        if value < 0 then value = value + 4294967296 end
        return value
    end
    local out, place = 0, 1
    for _ = 1, 32 do
        if a % 2 ~= b % 2 then out = out + place end
        a = math.floor(a / 2)
        b = math.floor(b / 2)
        place = place * 2
    end
    return out
end

function Loadout.spell_id(name)
    if type(name) ~= "string" or name == "" then return 0 end
    local known = SPELLS[name]
    if known then return known end
    local hash = 2166136261
    for i = 1, #name do
        hash = xor32(hash, string.byte(name, i))
        hash = (hash * 16777619) % 4294967296
    end
    return 256 + (hash % 255)
end

function Loadout.perk_bit(name)
    local known = PERK_BIT[name]
    if known then return known end
    if type(name) ~= "string" or name == "" then return nil end
    return 32 + (Loadout.spell_id(name) % 32)
end

local function field(comp, name)
    if not comp or type(ComponentGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentGetValue2, comp, name)
    if ok and type(value) == "number" then return value end
    return nil
end

local function flag_field(comp, name)
    if not comp or type(ComponentGetValue2) ~= "function" then return false end
    local ok, value = pcall(ComponentGetValue2, comp, name)
    return ok and (value == true or value == 1)
end

local function frame_now()
    if type(GameGetFrameNum) ~= "function" then return 0 end
    local ok, value = pcall(GameGetFrameNum)
    if ok and type(value) == "number" then return value end
    return 0
end

local function object_field(comp, group, name)
    if not comp or type(ComponentObjectGetValue2) ~= "function" then return nil end
    local ok, value = pcall(ComponentObjectGetValue2, comp, group, name)
    if ok and type(value) == "number" then return value end
    if ok and type(value) == "boolean" then return value and 1 or 0 end
    return nil
end

local function zero_loadout()
    for i = 1, #stats do stats[i] = 0 end
    for i = 1, #spells do
        spells[i], charges[i] = 0, 0
    end
    for i = 1, #items do items[i] = 0 end
    for i = 1, #materials do materials[i] = 0 end
end

local function publish(state, dirty)
    state.wand_stats = stats
    state.wand_spells = spells
    state.wand_spell_charges = charges
    state.items = items
    state.item_material = materials
    state.loadout_dirty = dirty
end

local function copy_override(state, override)
    zero_loadout()
    for i = 1, math.min(#override.spells or {}, #spells) do spells[i] = override.spells[i] end
    for i = 1, math.min(#override.charges or {}, #charges) do charges[i] = override.charges[i] end
    for i = 1, math.min(#override.stats or {}, #stats) do stats[i] = override.stats[i] end
    publish(state, true)
end

local function component_of(entity, kind)
    if not entity or type(EntityGetFirstComponentIncludingDisabled) ~= "function" then return nil end
    local ok, comp = pcall(EntityGetFirstComponentIncludingDisabled, entity, kind)
    if ok then return comp end
    return nil
end

local function refresh_live(entity, slot, active)
    local ability = component_of(entity, "AbilityComponent")
    local mana = field(ability, "mana") or 0
    local mana_max = field(ability, "mana_max") or 0
    local now = frame_now()
    local cast_frame = field(ability, "mCastDelayStartFrame")
    local reload_frame = field(ability, "mReloadNextFrameUsable")
    stats[slot * 16 + 2] = active and 1 or 0
    stats[slot * 16 + 8] = mana_max > 0 and mana / mana_max or 0
    stats[slot * 16 + 14] = cast_frame and math.max(0, cast_frame - now) / 60 or 0
    stats[slot * 16 + 15] = reload_frame and math.max(0, reload_frame - now) / 60 or 0
end

local function read_wand(entity, slot, active)
    local base = slot * 16
    local ability = component_of(entity, "AbilityComponent")
    stats[base + 1] = 1
    stats[base + 2] = active and 1 or 0
    local shuffle = object_field(ability, "gun_config", "shuffle_deck_when_empty") or 0
    local per_cast = object_field(ability, "gun_config", "actions_per_round") or 1
    local reload = object_field(ability, "gun_config", "reload_time") or 0
    local delay = object_field(ability, "gunaction_config", "fire_rate_wait") or 0
    local capacity = object_field(ability, "gun_config", "deck_capacity") or 0
    local spread = object_field(ability, "gunaction_config", "spread_degrees") or 0
    local speed = object_field(ability, "gunaction_config", "speed_multiplier") or 1
    local mana = field(ability, "mana") or 0
    local mana_max = field(ability, "mana_max") or 0
    local charge = field(ability, "mana_charge_speed") or 0
    stats[base + 3] = shuffle
    stats[base + 4] = per_cast / 8
    stats[base + 5] = delay / 60
    stats[base + 6] = reload / 60
    stats[base + 7] = math.log(1 + math.max(mana_max, 0)) / 8
    stats[base + 8] = mana_max > 0 and mana / mana_max or 0
    stats[base + 9] = math.log(1 + math.max(charge, 0)) / 7
    stats[base + 10] = capacity / 26
    stats[base + 11] = spread / 45
    stats[base + 12] = speed / 2
    refresh_live(entity, slot, active)
    local self_damage, always = 0, 0
    local children = nil
    if type(EntityGetAllChildren) == "function" then
        local ok_children, listed = pcall(EntityGetAllChildren, entity)
        if ok_children then children = listed end
    end
    if children then
        local written = 0
        for _, child in ipairs(children) do
            local action = component_of(child, "ItemActionComponent")
            local name
            if action and type(ComponentGetValue2) == "function" then
                local ok, value = pcall(ComponentGetValue2, action, "action_id")
                if ok and type(value) == "string" then name = value end
            end
            if name and written < 26 then
                written = written + 1
                local at = slot * 26 + written
                spells[at] = Loadout.spell_id(name)
                local uses = field(action, "uses_remaining")
                local max_uses = field(action, "max_uses")
                if uses == nil or uses < 0 then
                    charges[at] = -1
                elseif max_uses and max_uses > 0 then
                    charges[at] = uses / max_uses
                else
                    charges[at] = uses
                end
                if SELF_DAMAGE[name] then self_damage = 1 end
                if flag_field(component_of(child, "ItemComponent"), "permanently_attached") then
                    always = always + 1
                end
            end
        end
    end
    stats[base + 13] = always / 4
    stats[base + 16] = self_damage
end

local function read_item(entity, slot, active)
    local base = slot * 12
    items[base + 1] = 1
    items[base + 2] = active and 1 or 0
    local material = component_of(entity, "MaterialInventoryComponent")
    items[base + 3] = material and 1 or 0
    local name = ""
    if type(EntityGetName) == "function" then
        local ok_name, value = pcall(EntityGetName, entity)
        if ok_name and type(value) == "string" then name = value end
    end
    if type(name) ~= "string" then name = "" end
    local lower = string.lower(name)
    items[base + 4] = string.find(lower, "pouch", 1, true) and 1 or 0
    items[base + 5] = string.find(lower, "tablet", 1, true) and 1 or 0
    items[base + 6] = (string.find(lower, "egg", 1, true) or string.find(lower, "stone", 1, true)) and 1 or 0
    local fullness = field(material, "count") or 0
    local capacity = field(material, "max") or 0
    items[base + 7] = capacity > 0 and fullness / capacity or (material and 1 or 0)
    local mat_name = ""
    if type(CellFactory_GetName) == "function" then
        local mat_id = field(material, "material_type")
        if mat_id then
            local ok, value = pcall(CellFactory_GetName, mat_id)
            if ok and type(value) == "string" then mat_name = value end
        end
    end
    local class = 0
    if state_classify then class = state_classify(mat_name) end
    materials[slot + 1] = class
    local lower_mat = string.lower(mat_name)
    items[base + 8] = (string.find(lower_mat, "water", 1, true) or string.find(lower, "water", 1, true)) and 1 or 0
    items[base + 9] = (string.find(lower_mat, "lava", 1, true) or string.find(lower_mat, "acid", 1, true)) and 1 or 0
    items[base + 10] = string.find(lower_mat, "ambrosia", 1, true) and 1 or 0
    items[base + 11] = 1
    items[base + 12] = material and 1 or 0
end

function Loadout.bind(classify)
    state_classify = classify
end

local function inventory_children(player)
    if not player or type(EntityGetAllChildren) ~= "function" then return nil end
    local ok, children = pcall(EntityGetAllChildren, player)
    if not ok or not children then return nil end
    for _, child in ipairs(children) do
        local name = ""
        if child and type(EntityGetName) == "function" then
            local ok_name, value = pcall(EntityGetName, child)
            if ok_name and type(value) == "string" then name = value end
        end
        if name == "inventory_quick" then
            local ok_inv, inv = pcall(EntityGetAllChildren, child)
            if ok_inv then return inv or {} end
            return {}
        end
    end
    return {}
end

local function active_id(player)
    local inventory = component_of(player, "Inventory2Component")
    return field(inventory, "mActiveItem") or 0
end

-- EntityGetAllChildren is not slot order. ItemComponent.inventory_slot.x is the quick slot.
local function slot_index(entity)
    local item = component_of(entity, "ItemComponent")
    if not item or type(ComponentGetValue2) ~= "function" then return nil end
    local ok, x, y = pcall(ComponentGetValue2, item, "inventory_slot")
    if ok and type(x) == "number" and x >= 0 and x <= 7 and (y == nil or y == 0) then
        return x + 1
    end
    return nil
end

local function ordered_children(children)
    local by_slot, any = {}, false
    for _, entity in ipairs(children) do
        local index = slot_index(entity)
        if index and by_slot[index] == nil then
            by_slot[index] = entity
            any = true
        end
    end
    if not any then return children end
    local key = {}
    for i = 1, 8 do key[i] = by_slot[i] end
    return key
end

function Loadout.fill(state)
    local override = state.run and state.run.spell_override
    if override then
        copy_override(state, override)
        return
    end
    local children = inventory_children(state.player)
    if not children then
        publish(state, false)
        return
    end
    local active = active_id(state.player)
    local ordered = ordered_children(children)
    local key = {}
    for i = 1, math.min(8, #ordered) do key[i] = ordered[i] end
    local stamp = state.inventory_stamp or 0
    local joined = table.concat(key, ",") .. ":" .. tostring(stamp)
    if joined == cache_key and stamp == cache_stamp then
        for slot = 0, 3 do
            local entity = key[slot + 1]
            if entity then refresh_live(entity, slot, entity == active) end
        end
        publish(state, false)
        return
    end
    zero_loadout()
    for slot = 0, 3 do
        local entity = key[slot + 1]
        if entity then read_wand(entity, slot, entity == active) end
    end
    for slot = 0, 3 do
        local entity = key[slot + 5]
        if entity then read_item(entity, slot, entity == active) end
    end
    cache_key, cache_stamp = joined, stamp
    publish(state, true)
end

return Loadout
