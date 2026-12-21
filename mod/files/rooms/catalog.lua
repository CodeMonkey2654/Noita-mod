-- Procedural training rooms. The mod loads this file; rooms/*.json is the export.
local Catalog = {}

local function new_room(width, height, name, family, stage, objective)
    local tiles = {}
    for y = 0, height - 1 do
        for x = 0, width - 1 do
            local border = x == 0 or y == 0 or x == width - 1 or y >= height - 2
            tiles[#tiles + 1] = border and 4 or 1
        end
    end
    return {
        width = width, height = height, tiles = tiles, objects = {},
        spawn = (height - 5) * width + 4, objective = objective or 1,
        time = height > 40 and 5 or 4, name = name, family = family, stage = stage,
        loadout = "random",
        goal = {x0 = width - 6, y0 = height - 6, x1 = width - 3, y1 = height - 4},
    }
end

local function paint(room, x, y, material)
    if x <= 0 or y <= 0 or x >= room.width - 1 or y >= room.height - 1 then return end
    room.tiles[y * room.width + x + 1] = material
end

local function spawn_at(room, x, y)
    room.spawn = y * room.width + x + 1
end

local function goal_at(room, x0, y0, x1, y1)
    room.goal = {x0 = x0, y0 = y0, x1 = x1, y1 = y1}
end

local function put(room, x, y, kind)
    if x <= 0 or y <= 0 or x >= room.width - 1 or y >= room.height - 2 then return end
    local index = y * room.width + x + 1
    room.objects[index] = kind
    room.tiles[index] = 1
end

local function gap()
    local room = new_room(32, 20, "gap", "locomotion", 1, 1)
    for x = 2, 10 do paint(room, x, 15, 4) end
    for x = 20, 29 do paint(room, x, 15, 4) end
    for x = 12, 18 do paint(room, x, 18, 6) end
    spawn_at(room, 4, 14)
    goal_at(room, 23, 13, 28, 15)
    return room
end

local function shaft()
    local room = new_room(20, 48, "shaft", "locomotion", 1, 1)
    for y = 8, 40, 8 do
        local left = (y / 8) % 2 == 0
        for x = left and 2 or 8, left and 10 or 17 do paint(room, x, y, 2) end
    end
    spawn_at(room, 4, 4)
    goal_at(room, 12, 42, 17, 45)
    return room
end

local function ledges()
    local room = new_room(48, 24, "ledges", "locomotion", 1, 1)
    for i, y in ipairs({16, 12, 8}) do
        local x0 = 4 + (i - 1) * 12
        for x = x0, x0 + 8 do paint(room, x, y, 4) end
    end
    spawn_at(room, 6, 15)
    goal_at(room, 32, 6, 38, 8)
    return room
end

local function lava_pit()
    local room = new_room(32, 20, "lava_pit", "hazards", 1, 1)
    for x = 8, 22 do paint(room, x, 18, 6) end
    for x = 2, 6 do paint(room, x, 16, 4) end
    for x = 24, 29 do paint(room, x, 16, 4) end
    spawn_at(room, 4, 15)
    goal_at(room, 25, 14, 29, 16)
    return room
end

local function water_channel()
    local room = new_room(40, 20, "water_channel", "hazards", 1, 1)
    for x = 6, 33 do
        paint(room, x, 17, 5)
        paint(room, x, 18, 5)
    end
    spawn_at(room, 3, 15)
    goal_at(room, 34, 14, 37, 16)
    return room
end

local function lava_shelf()
    local room = new_room(32, 28, "lava_shelf", "hazards", 1, 1)
    for x = 4, 27 do paint(room, x, 18, 6) end
    for x = 8, 24 do paint(room, x, 14, 2) end
    spawn_at(room, 3, 12)
    goal_at(room, 26, 22, 29, 25)
    return room
end

local function plug()
    local room = new_room(24, 36, "plug", "digging", 2, 1)
    room.loadout = "dig"
    for y = 14, 20 do
        for x = 2, 21 do paint(room, x, y, 2) end
    end
    spawn_at(room, 4, 6)
    goal_at(room, 16, 28, 21, 32)
    return room
end

local function timber()
    local room = new_room(32, 20, "timber", "digging", 2, 1)
    room.loadout = "dig"
    for y = 8, 17 do paint(room, 16, y, 3) end
    spawn_at(room, 4, 15)
    goal_at(room, 24, 14, 28, 17)
    return room
end

local function breach()
    local room = new_room(28, 40, "breach", "digging", 2, 1)
    room.loadout = "bomb"
    for y = 16, 19 do
        for x = 2, 25 do paint(room, x, y, 2) end
    end
    spawn_at(room, 4, 8)
    goal_at(room, 18, 30, 24, 35)
    return room
end

local function turret()
    local room = new_room(32, 20, "turret", "combat", 2, 2)
    put(room, 26, 15, 1)
    spawn_at(room, 4, 15)
    room.goal = nil
    return room
end

local function cover()
    local room = new_room(36, 24, "cover", "combat", 2, 2)
    for y = 12, 20 do paint(room, 16, y, 4) end
    put(room, 28, 18, 2)
    spawn_at(room, 4, 18)
    room.goal = nil
    return room
end

local function pair()
    local room = new_room(32, 20, "pair", "combat", 2, 2)
    put(room, 20, 15, 1)
    put(room, 26, 15, 2)
    put(room, 24, 12, 3)
    spawn_at(room, 4, 15)
    room.goal = nil
    return room
end

local function descent()
    local room = new_room(32, 64, "descent", "mines_chunks", 3, 1)
    for y = 12, 52, 10 do
        for x = (y % 20 == 12) and 4 or 16, (y % 20 == 12) and 18 or 27 do
            paint(room, x, y, 2)
        end
        paint(room, 8, y + 4, 6)
    end
    put(room, 24, 20, 1)
    put(room, 8, 40, 2)
    put(room, 20, 48, 3)
    spawn_at(room, 4, 6)
    goal_at(room, 22, 56, 28, 60)
    return room
end

local function holy_mountain()
    local room = new_room(48, 32, "holy_mountain", "mines_chunks", 3, 1)
    room.workshop = true
    room.gold = 500
    room.loadout = "spark_bomb"
    spawn_at(room, 8, 20)
    goal_at(room, 36, 24, 44, 28)
    return room
end

Catalog.list = {
    gap(), shaft(), ledges(),
    lava_pit(), water_channel(), lava_shelf(),
    plug(), timber(), breach(),
    turret(), cover(), pair(),
    descent(), holy_mountain(),
}
for index, room in ipairs(Catalog.list) do room.scenario_index = index end

local function lcg(seed)
    local state = (seed or 1) % 2147483647
    if state < 1 then state = 1 end
    return function()
        state = (state * 48271) % 2147483647
        return state
    end
end

local function copy_room(src)
    local room = {}
    for key, value in pairs(src) do room[key] = value end
    room.tiles = {}
    for i = 1, #src.tiles do room.tiles[i] = src.tiles[i] end
    room.objects = {}
    for index, kind in pairs(src.objects) do room.objects[index] = kind end
    if src.goal then
        room.goal = {x0 = src.goal.x0, y0 = src.goal.y0, x1 = src.goal.x1, y1 = src.goal.y1}
    end
    return room
end

local function flip(room)
    local width = room.width
    local tiles, objects = {}, {}
    for y = 0, room.height - 1 do
        for x = 0, width - 1 do
            tiles[y * width + x + 1] = room.tiles[y * width + (width - 1 - x) + 1]
        end
    end
    for index, kind in pairs(room.objects) do
        local x = (index - 1) % width
        local y = math.floor((index - 1) / width)
        objects[y * width + (width - 1 - x) + 1] = kind
    end
    room.tiles, room.objects = tiles, objects
    local sx = (room.spawn - 1) % width
    local sy = math.floor((room.spawn - 1) / width)
    room.spawn = sy * width + (width - 1 - sx) + 1
    if room.goal then
        room.goal.x0, room.goal.x1 = width - 1 - room.goal.x1, width - 1 - room.goal.x0
    end
end

local function air(room, index)
    return room.tiles[index] == 1 and room.objects[index] == nil
end

function Catalog.realize(template, seed)
    local room = copy_room(template)
    local roll = lcg(seed or 1)
    room.seed = (seed or 1) % 256
    room.mirrored = roll() % 2 == 0
    if room.mirrored then flip(room) end
    local width = room.width
    local sx = (room.spawn - 1) % width
    local sy = math.floor((room.spawn - 1) / width)
    local nx = sx + (roll() % 3) - 1
    local dest = sy * width + nx + 1
    if nx > 0 and nx < width - 1 and air(room, dest) and air(room, dest - width) then
        room.spawn = dest
    end
    local moved = {}
    for index, kind in pairs(room.objects) do
        local x = (index - 1) % width
        local y = math.floor((index - 1) / width)
        local tx = x + (roll() % 3) - 1
        local ty = y + (roll() % 3) - 1
        local target = ty * width + tx + 1
        if tx > 0 and ty > 0 and tx < width - 1 and ty < room.height - 2 and air(room, target) then
            moved[target] = kind
        else
            moved[index] = kind
        end
    end
    room.objects = moved
    local shift = (roll() % 3) - 1
    if shift ~= 0 then
        local tiles = {}
        for i = 1, #room.tiles do tiles[i] = room.tiles[i] end
        for y = 1, room.height - 3 do
            for x = 1, width - 2 do
                local index = y * width + x + 1
                local mat = room.tiles[index]
                if mat == 5 or mat == 6 then
                    local nx2 = x + shift
                    local dest_i = y * width + nx2 + 1
                    if nx2 > 0 and nx2 < width - 1 and tiles[dest_i] == 1 then
                        tiles[dest_i] = mat
                        tiles[index] = 1
                    end
                end
            end
        end
        room.tiles = tiles
    end
    if room.loadout == "random" then
        local names = {"spark", "dig", "bomb", "spark_bomb"}
        room.preset_id = (room.seed % #names) + 1
        room.loadout = names[room.preset_id]
    else
        room.preset_id = 1
    end
    return room
end

function Catalog.realize_index(index, seed)
    local template = Catalog.list[index]
    if not template then return nil end
    local room = Catalog.realize(template, seed)
    room.scenario_index = index
    return room
end

local function json_string(value)
    return '"' .. value .. '"'
end

function Catalog.write(directory)
    for _, room in ipairs(Catalog.list) do
        local folder = directory .. "/" .. room.family
        os.execute('mkdir -p "' .. folder .. '"')
        local path = folder .. "/" .. room.name .. ".json"
        local file = io.open(path, "w")
        if not file then error("cannot write " .. path) end
        file:write('{\n  "name": ' .. json_string(room.name)
            .. ',\n  "family": ' .. json_string(room.family)
            .. ',\n  "stage": ' .. tostring(room.stage)
            .. ',\n  "workshop": ' .. (room.workshop and "true" or "false")
            .. ',\n  "blueprint": ' .. json_string(EditorModel.encode(room))
            .. '\n}\n')
        file:close()
    end
end

if NOITA_RL_EXPORT then Catalog.write(NOITA_RL_EXPORT) end

return Catalog
