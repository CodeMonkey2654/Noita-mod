-- Write golden frames with the mod packer. Args: repo root, output directory.
local root, out = arg[1], arg[2]
local Packet = dofile(root .. "/mod/files/agent/packet.lua")
local Entities = dofile(root .. "/mod/files/agent/entities.lua")

local function zeros(count, fill)
    local values = {}
    for i = 1, count do values[i] = fill or 0 end
    return values
end

local function sparse(values)
    local parts = {}
    for i = 1, #values do
        local value = values[i]
        if type(value) == "number" and value ~= 0 then
            parts[#parts + 1] = "[" .. tostring(i - 1) .. "," .. string.format("%.17g", value) .. "]"
        end
    end
    return "[" .. table.concat(parts, ",") .. "]"
end

local function header_json(header)
    local echo = {}
    for i = 1, 8 do echo[i] = tostring(header.echo[i]) end
    return table.concat({
        '{"seq":' .. header.seq,
        '"frame":' .. header.frame,
        '"frame_delta":' .. header.frame_delta,
        '"outcome":' .. header.outcome,
        '"mode":' .. header.mode,
        '"biome_id":' .. header.biome_id,
        '"enabled_heads":' .. (header.enabled_heads or 127),
        '"alt_legal":' .. (header.alt_legal or 31),
        '"max_depth_px":' .. header.max_depth_px,
        '"kills":' .. header.kills,
        '"died":' .. (header.died and "true" or "false"),
        '"cleared":' .. (header.cleared and "true" or "false"),
        '"damage_dealt":' .. string.format("%.17g", header.damage_dealt),
        '"damage_taken":' .. string.format("%.17g", header.damage_taken),
        '"gold":' .. header.gold,
        '"echo":[' .. table.concat(echo, ",") .. "]",
        '"echo_cmd":' .. header.echo_cmd,
        '"workshop_steps":' .. (header.workshop_steps or 0),
        '"shop_mask":' .. (header.shop_mask or 0) .. "}",
    }, ",")
end

local function arrays_of(state)
    return {
        grid_fine = state.grid_fine,
        grid_macro = state.grid_macro,
        entities = state.entities,
        entity_type = state.entity_type,
        entity_mask = state.entity_mask,
        entity_grid_pos = state.entity_grid_pos,
        player = state.player,
        wand_stats = state.wand_stats,
        wand_spells = state.wand_spells,
        wand_spell_charges = state.wand_spell_charges,
        items = state.items,
        item_material = state.item_material,
        workshop_spells = state.header.mode == 1 and state.workshop_spells or zeros(64 * 12),
        workshop_spell_ids = state.header.mode == 1 and state.workshop_spell_ids or zeros(64),
        workshop_perks = state.header.mode == 1 and state.workshop_perks or zeros(24),
        workshop_perk_ids = state.header.mode == 1 and state.workshop_perk_ids or zeros(3),
        owned_perks = state.header.mode == 1 and state.owned_perks or zeros(64),
        privileged = state.privileged,
    }
end

local function combat_basic()
    local player = zeros(64)
    player[1], player[2], player[3] = 0.25, -0.5, 1
    player[9], player[13], player[15] = 1, 0.5, 0.125
    player[17], player[57], player[62] = 1, 1, 0.75
    local grid = zeros(64 * 64)
    grid[1], grid[65], grid[4096] = 5, 12, 20
    return {
        header = {
            seq = 4, frame = 120, frame_delta = 4, outcome = 0, mode = 0, biome_id = 1,
            enabled_heads = 127, alt_legal = 31, max_depth_px = 128, kills = 0,
            died = false, cleared = false, damage_dealt = 0.5, damage_taken = 25,
            gold = 40, echo = {2, 1, 6, 1, 1, 0, 0, 4}, echo_cmd = -1,
            workshop_steps = 0, shop_mask = 0,
        },
        grid_fine = grid, grid_macro = zeros(2 * 32 * 32),
        entities = zeros(64 * 24), entity_type = zeros(64), entity_mask = zeros(64),
        entity_grid_pos = zeros(64 * 2), player = player,
        wand_stats = zeros(64), wand_spells = zeros(4 * 26),
        wand_spell_charges = zeros(4 * 26), items = zeros(48), item_material = zeros(4),
        privileged = zeros(64),
    }
end

local function combat_threats()
    local raw = {
        dx = 30, dy = 0, dvx = -60, dvy = 0, hitbox = 8, hp = 1, max_hp = 1, los = 1,
        damage = 0.5, blast = 32, gravity = 0, bounces = 1, windup = 0,
        proj = true, type_id = 33,
    }
    local features, row, col = Entities.featurize(raw)
    local entities = zeros(64 * 24)
    for i = 1, 24 do entities[i] = features[i] end
    local types, mask, pos = zeros(64), zeros(64), zeros(128)
    types[1], mask[1], pos[1], pos[2] = 33, 1, row, col
    local grid = zeros(64 * 64)
    grid[100], grid[101], grid[200] = 14, 11, 6
    local macro = zeros(2 * 32 * 32)
    macro[1], macro[1025] = 12, 1
    local player = zeros(64)
    player[1], player[4], player[8] = -0.125, 1, 1
    local privileged = zeros(64)
    privileged[1], privileged[8], privileged[9] = 7 / 255, 128 / 4096, 512 / 4096
    return {
        header = {
            seq = 9, frame = 400, frame_delta = 4, outcome = 0, mode = 0, biome_id = 2,
            enabled_heads = 127, alt_legal = 31, max_depth_px = 256, kills = 1,
            died = false, cleared = false, damage_dealt = 1, damage_taken = 0,
            gold = 10, echo = {1, 0, 12, 2, 1, 1, 0, 4}, echo_cmd = -1,
            workshop_steps = 0, shop_mask = 0,
        },
        grid_fine = grid, grid_macro = macro, entities = entities, entity_type = types,
        entity_mask = mask, entity_grid_pos = pos, player = player,
        wand_stats = zeros(64), wand_spells = zeros(104), wand_spell_charges = zeros(104),
        items = zeros(48), item_material = zeros(4), privileged = privileged,
    }
end

local function workshop_hm()
    local spells = zeros(64 * 12)
    spells[1], spells[2], spells[8], spells[9] = 1, 0, 0.08, 1
    local ids = zeros(64)
    ids[1] = 6
    local perks = zeros(24)
    perks[1], perks[3] = 1, 0.1
    local perk_ids = zeros(3)
    perk_ids[1] = 1
    local owned = zeros(64)
    owned[1] = 1
    local player = zeros(64)
    player[16], player[62] = 1, 1
    return {
        header = {
            seq = 2, frame = 80, frame_delta = 0, outcome = 0, mode = 1, biome_id = 3,
            enabled_heads = 127, alt_legal = 31, max_depth_px = 64, kills = 0,
            died = false, cleared = false, damage_dealt = 0, damage_taken = 0,
            gold = 500, echo = {0, 0, 0, 0, 0, 0, 0, 0}, echo_cmd = 1,
            workshop_steps = 3, shop_mask = 7,
        },
        grid_fine = zeros(4096), grid_macro = zeros(2048),
        entities = zeros(64 * 24), entity_type = zeros(64), entity_mask = zeros(64),
        entity_grid_pos = zeros(128), player = player,
        wand_stats = zeros(64), wand_spells = zeros(104), wand_spell_charges = zeros(104),
        items = zeros(48), item_material = zeros(4),
        workshop_spells = spells, workshop_spell_ids = ids, workshop_perks = perks,
        workshop_perk_ids = perk_ids, owned_perks = owned, privileged = zeros(64),
    }
end

local function desync_edge()
    local player = zeros(64)
    player[3] = 1
    return {
        header = {
            seq = 15, frame = 900, frame_delta = 0, outcome = 4, mode = 0, biome_id = 0,
            enabled_heads = 127, alt_legal = 31, max_depth_px = 0, kills = 0,
            died = false, cleared = false, damage_dealt = 0, damage_taken = 200,
            gold = 0, echo = {0, 0, 0, 0, 0, 0, 0, 0}, echo_cmd = -2,
            workshop_steps = 0, shop_mask = 0,
        },
        grid_fine = zeros(4096), grid_macro = zeros(2048),
        entities = zeros(64 * 24), entity_type = zeros(64), entity_mask = zeros(64),
        entity_grid_pos = zeros(128), player = player,
        wand_stats = zeros(64), wand_spells = zeros(104), wand_spell_charges = zeros(104),
        items = zeros(48), item_material = zeros(4), privileged = zeros(64),
    }
end

local fixtures = {
    {"combat_basic", combat_basic()},
    {"combat_threats", combat_threats()},
    {"workshop_hm", workshop_hm()},
    {"desync_edge", desync_edge()},
}

local pieces = {
    '{"packet_bytes":' .. Packet.SIZE .. ',"fixtures":[',
}
for index, item in ipairs(fixtures) do
    local name, state = item[1], item[2]
    local packet = Packet.pack(state)
    local handle = assert(io.open(out .. "/" .. name .. ".bin", "wb"))
    handle:write(packet)
    handle:close()
    local arrays = arrays_of(state)
    local body = {
        '{"name":"' .. name .. '"',
        '"header":' .. header_json(state.header),
    }
    for key, values in pairs(arrays) do
        body[#body + 1] = '"' .. key .. '":' .. sparse(values)
    end
    pieces[#pieces + 1] = table.concat(body, ",") .. "}"
    if index < #fixtures then pieces[#pieces + 1] = "," end
end
pieces[#pieces + 1] = "]}\n"
local manifest = assert(io.open(out .. "/manifest.json", "w"))
manifest:write(table.concat(pieces))
manifest:close()
io.write("packed " .. tostring(#fixtures) .. " frames, " .. tostring(Packet.SIZE) .. " bytes\n")
