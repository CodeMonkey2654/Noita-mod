-- Two-scale material grids. One argument: the observation state table.
local Grid = {}

-- Higher priority wins a pooled cell. This is not the class id.
Grid.PRIORITY = {
    [0] = 0, [1] = 1, [2] = 2, [22] = 3, [3] = 4, [4] = 5, [19] = 6,
    [17] = 7, [5] = 8, [6] = 9, [15] = 10, [8] = 11, [7] = 12, [16] = 13,
    [20] = 14, [18] = 15, [23] = 16, [9] = 17, [10] = 18, [21] = 19,
    [13] = 20, [11] = 21, [12] = 22, [14] = 23,
}

-- Editor tile ids (model.lua) to classes. Steel walls are indestructible.
local TILE_CLASS = {0, 2, 1, 4, 5, 12, 1, 19}

-- Longer vanilla names first. Gas rules are applied before this list.
local MAGIC = {
    {"magic_liquid_random_polymorph", 14},
    {"magic_liquid_unstable_polymorph", 14},
    {"magic_liquid_polymorph", 14},
    {"magic_liquid_unstable_teleportation", 16},
    {"magic_liquid_teleportation", 16},
    {"magic_liquid_protection_all", 15},
    {"magic_liquid_hp_regeneration", 17},
    {"magic_liquid_mana_regeneration", 17},
    {"magic_liquid_movement_faster", 17},
    {"magic_liquid_invisibility", 17},
    {"magic_liquid_berserk", 17},
    {"magic_liquid_charm", 17},
}

-- mode "token" requires a non-letter boundary so "soil" is not "oil".
local RULES = {
    {"chaotic_polymorphine", 14, "find"}, {"polymorphine", 14, "find"},
    {"ambrosia", 15, "find"},
    {"unstable_teleportatium", 16, "find"}, {"teleportatium", 16, "find"},
    {"cursed_rock", 4, "find"}, {"brickwork", 4, "find"}, {"brick", 4, "find"},
    {"lava", 12, "find"}, {"molten", 12, "find"},
    {"acid", 11, "find"}, {"poison", 10, "find"}, {"freezing_liquid", 10, "find"}, {"freezing", 10, "find"},
    {"radioactive", 9, "find"}, {"toxic", 9, "find"},
    {"slime", 8, "find"}, {"honey", 8, "find"}, {"mud", 8, "find"},
    {"soil", 1, "token"}, {"dirt", 1, "token"}, {"sand", 1, "token"},
    {"oil", 7, "token"}, {"alcohol", 7, "find"}, {"whiskey", 7, "find"},
    {"blood", 6, "find"}, {"water", 5, "find"}, {"swamp", 5, "find"},
    {"plasma", 13, "find"}, {"fire", 13, "find"},
    {"gold", 19, "find"},
    {"steel", 3, "find"}, {"metal", 3, "find"},
    {"concrete", 2, "find"}, {"ice", 2, "find"}, {"rock", 2, "find"},
    {"snow", 1, "find"}, {"wood", 1, "find"}, {"coal", 1, "find"},
    {"berserkium", 17, "find"}, {"acceleratium", 17, "find"}, {"pheromone", 17, "find"},
}

local by_id, lookup_ready = {}, false
local fine, macro = {}, {}
for i = 1, 64 * 64 do fine[i] = 0 end
for i = 1, 2 * 32 * 32 do macro[i] = 0 end

local function token(lower, word)
    local from = 1
    while from <= #lower do
        local found = string.find(lower, word, from, true)
        if not found then return false end
        local prev = found > 1 and string.sub(lower, found - 1, found - 1) or ""
        local nxt = string.sub(lower, found + #word, found + #word)
        if (prev == "" or string.match(prev, "%a") == nil)
            and (nxt == "" or string.match(nxt, "%a") == nil) then
            return true
        end
        from = found + 1
    end
    return false
end

function Grid.classify(name)
    if type(name) ~= "string" or name == "" or name == "air" then return 0 end
    local lower = string.lower(name)
    -- Benign gases are air. Hazard gases are classified before any liquid or solid substring.
    if token(lower, "steam") or token(lower, "smoke") then return 0 end
    if token(lower, "fumes") or token(lower, "gas") or string.find(lower, "_gas", 1, true) then
        return 18
    end
    for i = 1, #MAGIC do
        if string.find(lower, MAGIC[i][1], 1, true) then return MAGIC[i][2] end
    end
    for i = 1, #RULES do
        local pattern, class, mode = RULES[i][1], RULES[i][2], RULES[i][3]
        if (mode == "token" and token(lower, pattern)) or (mode ~= "token" and string.find(lower, pattern, 1, true)) then
            return class
        end
    end
    if string.find(lower, "liquid", 1, true) then return 23 end
    return 22
end

local function build_lookup()
    if lookup_ready or type(CellFactory_GetName) ~= "function" then return end
    lookup_ready = true
    for id = 0, 512 do
        local ok, name = pcall(CellFactory_GetName, id)
        if ok and type(name) == "string" and name ~= "" then by_id[id] = Grid.classify(name) end
    end
end

local ffi_reader, ffi_failed

-- Chunks are 512px. math.floor divides toward -inf, so negative worlds stay in 0..511.
function Grid.chunk_cell(coord)
    local chunk = math.floor(coord / 512)
    return chunk, coord - chunk * 512
end

local function missing(pointer, ffi)
    return pointer == nil or (ffi ~= nil and pointer == ffi.NULL)
end

local function bind_ffi()
    if ffi_failed or ffi_reader then return ffi_reader end
    if type(require) ~= "function" then
        ffi_failed = true
        return nil
    end
    local ok_w, world = pcall(require, "noitapatcher.nsew.world_ffi")
    local ok_f, ffi = pcall(require, "ffi")
    if not ok_w or type(world) ~= "table" or type(world.get_grid_world) ~= "function" or not ok_f then
        ffi_failed = true
        return nil
    end
    ffi_reader = function(x, y)
        return Grid.read_pixel(world, ffi, x, y)
    end
    return ffi_reader
end

function Grid.install(reader)
    ffi_reader = reader
    ffi_failed = reader == nil
end

-- Every pointer is checked before it is indexed. A NULL cdata segfaults outside pcall.
function Grid.read_pixel(world, ffi, x, y)
    if type(world) ~= "table" or type(world.get_grid_world) ~= "function" then return nil end
    x, y = math.floor(x), math.floor(y)
    local grid = world.get_grid_world()
    if missing(grid, ffi) or missing(grid.vtable, ffi) then return nil end
    local get_map = grid.vtable.get_chunk_map
    if missing(get_map, ffi) then return nil end
    local map = get_map(grid)
    if missing(map, ffi) or missing(map.vtable, ffi) then return nil end
    local get_chunk = map.vtable.get_chunk
    if missing(get_chunk, ffi) then return nil end
    local cx, lx = Grid.chunk_cell(x)
    local cy, ly = Grid.chunk_cell(y)
    if cx < -4096 or cx > 4096 or cy < -4096 or cy > 4096 then return nil end
    if lx < 0 or lx > 511 or ly < 0 or ly > 511 then return nil end
    local chunk = get_chunk(map, cx, cy)
    if missing(chunk, ffi) or missing(chunk.vtable, ffi) then return nil end
    local get_pixel = chunk.vtable.get_pixel
    if missing(get_pixel, ffi) then return nil end
    local pixel = get_pixel(chunk, lx, ly)
    if missing(pixel, ffi) then return nil end
    local id = pixel.material
    if id == nil then id = pixel.material_type end
    if id == nil then return nil end
    return tonumber(id)
end

local function class_of_id(id)
    if id == nil or id == 0 then return 0 end
    local known = by_id[id]
    if known ~= nil then return known end
    return 22
end

local function better(current, class)
    if (Grid.PRIORITY[class] or 0) > (Grid.PRIORITY[current] or 0) then return class end
    return current
end

local function goal_class(room, ox, oy, x, y, class)
    local goal = room and room.goal
    if not goal or class ~= 0 then return class end
    local x0, y0 = ox + goal.x0 * 8, oy + goal.y0 * 8
    local x1, y1 = ox + (goal.x1 + 1) * 8, oy + (goal.y1 + 1) * 8
    if x >= x0 and x < x1 and y >= y0 and y < y1 then return 20 end
    return class
end

local function tile_class(state, x, y)
    local room = state.room
    if not room or not room.tiles then return 0 end
    local width = room.width or 32
    local height = room.height or 20
    local col = math.floor((x - state.ox) / 8)
    local row = math.floor((y - state.oy) / 8)
    if col < 0 or row < 0 or col >= width or row >= height then return 0 end
    local tile = room.tiles[row * width + col + 1] or 1
    return goal_class(room, state.ox, state.oy, x, y, TILE_CLASS[tile] or 0)
end

local function pool(sample, x0, y0, step, n)
    local class = 0
    for row = 0, n - 1 do
        for col = 0, n - 1 do
            class = better(class, sample(x0 + col * step, y0 + row * step))
        end
    end
    return class
end

local function seen(visited, x, y)
    local column = visited[math.floor(x / 16)]
    return column ~= nil and column[math.floor(y / 16)] == true
end

local function mark(visited, x, y)
    local col, row = math.floor(x / 16), math.floor(y / 16)
    local column = visited[col]
    if not column then
        column = {}
        visited[col] = column
    end
    column[row] = true
end

function Grid.fill(state)
    build_lookup()
    local reader = bind_ffi()
    local use_ffi = reader ~= nil
    if use_ffi then
        local ok = pcall(reader, state.cx or 0, state.cy or 0)
        use_ffi = ok
    end
    state.ffi_grid = use_ffi
    local sample = use_ffi and function(x, y)
        local ok, id = pcall(reader, math.floor(x), math.floor(y))
        if not ok or id == nil then return tile_class(state, x, y) end
        return goal_class(state.room, state.ox, state.oy, x, y, class_of_id(id))
    end or function(x, y)
        return tile_class(state, x, y)
    end
    local cx, cy = state.cx or 0, state.cy or 0
    -- Blueprint tiles are uniform 8px, so the 2x2 corners match a 4x4 pool.
    local fine_n, fine_step = use_ffi and 4 or 2, use_ffi and 1 or 2
    for row = 0, 63 do
        local y0 = cy - 80 + row * 4
        for col = 0, 63 do
            local x0 = cx - 128 + col * 4
            fine[row * 64 + col + 1] = pool(sample, x0, y0, fine_step, fine_n)
        end
    end
    local visited = state.visited
    if visited then mark(visited, cx, cy) end
    -- Macro samples every 4px, 16 hits per block.
    for row = 0, 31 do
        local y0 = cy - 160 + row * 16
        for col = 0, 31 do
            local x0 = cx - 256 + col * 16
            local class = pool(sample, x0, y0, 4, 4)
            macro[row * 32 + col + 1] = class
            local visit = 0
            if visited and seen(visited, x0 + 8, y0 + 8) then visit = 1 end
            macro[1024 + row * 32 + col + 1] = visit
        end
    end
    state.grid_fine = fine
    state.grid_macro = macro
end

return Grid
