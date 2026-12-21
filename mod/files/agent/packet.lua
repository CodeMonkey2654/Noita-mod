-- Observation frame. Byte layout: mod/PACKET_SPEC.md.
-- No Noita API. Lua 5.1, LuaJIT, and Lua 5.5.
local Packet = {}
local unpack_ = unpack or table.unpack

Packet.VERSION = 5
Packet.SIZE = 19454
Packet.CRC_AT = 12

local FINE, MACRO = 64 * 64, 2 * 32 * 32
local ENTITIES, FEATURES = 64, 24
local WANDS, STATS, SPELLS, ITEM_N = 4, 16, 26, 12
local WORKSHOP, WFEAT, PERKS, PFEAT, OWNED, PRIV = 64, 12, 3, 8, 64, 64

local crc_table = {}

local function xor_slow(a, b)
    local out, place = 0, 1
    for _ = 1, 32 do
        if a % 2 ~= b % 2 then out = out + place end
        a = math.floor(a / 2)
        b = math.floor(b / 2)
        place = place * 2
    end
    return out
end

local function xor_unsigned(fn)
    return function(a, b)
        local value = fn(a, b)
        if value < 0 then value = value + 4294967296 end
        return value
    end
end

local function native_xor()
    local loader = load or loadstring
    if type(loader) ~= "function" then return nil end
    local chunk = loader("return function(a, b) return (a ~ b) & 4294967295 end")
    if type(chunk) ~= "function" then return nil end
    local ok, fn = pcall(chunk)
    if not ok or type(fn) ~= "function" then return nil end
    local good, value = pcall(fn, 1, 2)
    if good and value == 3 then return fn end
    return nil
end

local function bind_xor()
    local lib = type(bit) == "table" and bit or nil
    if not lib then
        local ok, loaded = pcall(require, "bit")
        if ok and type(loaded) == "table" then lib = loaded end
    end
    if lib and type(lib.bxor) == "function" then return xor_unsigned(lib.bxor) end
    return native_xor() or xor_slow
end

local xor32 = bind_xor()

for n = 0, 255 do
    local c = n
    for _ = 1, 8 do
        local bit = c % 2
        c = math.floor(c / 2)
        if bit == 1 then c = xor32(c, 0xEDB88320) end
    end
    crc_table[n] = c
end

local function crc_byte(c, b)
    return xor32(math.floor(c / 256), crc_table[xor32(c % 256, b)])
end

local function checksum(buf, count)
    local c = 4294967295
    for i = 1, count do
        if i < 13 or i > 16 then c = crc_byte(c, buf[i] or 0) end
    end
    return xor32(c, 4294967295)
end

local function u8(v)
    v = tonumber(v) or 0
    if v ~= v or v < 0 then return 0 end
    if v > 255 then return 255 end
    return math.floor(v)
end

local function put_u16(buf, at, v)
    v = math.floor(tonumber(v) or 0)
    if v < 0 then v = 0 elseif v > 65535 then v = 65535 end
    buf[at] = v % 256
    buf[at + 1] = math.floor(v / 256)
    return at + 2
end

local function put_i16(buf, at, v)
    v = math.floor(tonumber(v) or 0)
    if v < -32768 then v = -32768 elseif v > 32767 then v = 32767 end
    if v < 0 then v = v + 65536 end
    buf[at] = v % 256
    buf[at + 1] = math.floor(v / 256)
    return at + 2
end

local function put_u32(buf, at, v)
    v = math.floor(tonumber(v) or 0)
    if v < 0 then v = 0 elseif v > 4294967295 then v = 4294967295 end
    for _ = 1, 4 do
        buf[at] = v % 256
        v = math.floor(v / 256)
        at = at + 1
    end
    return at
end

local function put_i32(buf, at, v)
    v = math.floor(tonumber(v) or 0)
    if v < -2147483648 then v = -2147483648 elseif v > 2147483647 then v = 2147483647 end
    if v < 0 then v = v + 4294967296 end
    return put_u32(buf, at, v)
end

local function put_i64(buf, at, v)
    v = math.floor(tonumber(v) or 0)
    if v < 0 then v = 0 end
    for _ = 1, 8 do
        buf[at] = v % 256
        v = math.floor(v / 256)
        at = at + 1
    end
    return at
end

local function f32_bytes(value)
    local n = tonumber(value) or 0
    if n ~= n or n == math.huge or n == -math.huge then return 0, 0, 0, 0 end
    local sign = 0
    if n < 0 or (n == 0 and 1 / n < 0) then
        sign = 1
        n = -n
    end
    if n == 0 then return 0, 0, 0, sign * 128 end
    local mantissa, exponent = math.frexp(n)
    if exponent <= -126 then
        local sub = math.floor(n / 2 ^ -149 + 0.5)
        if sub > 8388607 then sub = 8388607 end
        return sub % 256, math.floor(sub / 256) % 256, math.floor(sub / 65536) % 128, sign * 128
    end
    exponent = exponent + 126
    mantissa = math.floor((mantissa * 2 - 1) * 8388608 + 0.5)
    if mantissa == 8388608 then
        mantissa = 0
        exponent = exponent + 1
    end
    if exponent >= 255 then return 0, 0, 128, 127 + sign * 128 end
    return mantissa % 256, math.floor(mantissa / 256) % 256,
        math.floor(mantissa / 65536) % 128 + (exponent % 2) * 128,
        math.floor(exponent / 2) + sign * 128
end

local function put_f32(buf, at, v)
    buf[at], buf[at + 1], buf[at + 2], buf[at + 3] = f32_bytes(v)
    return at + 4
end

local function put_f32s(buf, at, arr, count, live)
    for i = 1, count do
        at = put_f32(buf, at, (live and arr) and arr[i] or 0)
    end
    return at
end

local function put_u8s(buf, at, arr, count, live)
    for i = 1, count do
        buf[at] = (live and arr) and u8(arr[i]) or 0
        at = at + 1
    end
    return at
end

local function put_i64s(buf, at, arr, count, live)
    for i = 1, count do
        at = put_i64(buf, at, (live and arr) and arr[i] or 0)
    end
    return at
end

local frame_buf, chunk_buf = {}, {}
for i = 1, Packet.SIZE do frame_buf[i] = 0 end

local function stringify(buf, count)
    local n = 0
    for i = 1, count, 128 do
        n = n + 1
        chunk_buf[n] = string.char(unpack_(buf, i, math.min(i + 127, count)))
    end
    return table.concat(chunk_buf, "", 1, n)
end

local function stamp(buf)
    local value = checksum(buf, Packet.SIZE)
    for i = 0, 3 do
        buf[13 + i] = value % 256
        value = math.floor(value / 256)
    end
end

local OUTCOME_AT = 23

-- One byte at a time. string.byte(s, 1, n) returns n values, and LuaJIT rejects
-- a 19454-byte slice with "string slice too long".
local function checksum_text(text)
    local c = 4294967295
    for i = 1, #text do
        if i < 13 or i > 16 then c = crc_byte(c, text:byte(i)) end
    end
    return xor32(c, 4294967295)
end

local function crc_bytes(value)
    local chars = {}
    for i = 1, 4 do
        chars[i] = string.char(value % 256)
        value = math.floor(value / 256)
    end
    return table.concat(chars)
end

function Packet.mark_desync(packet)
    if type(packet) ~= "string" or #packet ~= Packet.SIZE then return packet end
    if packet:sub(1, 4) ~= "NRCH" or packet:byte(5) ~= Packet.VERSION then return packet end
    local patched = packet:sub(1, OUTCOME_AT - 1) .. string.char(4) .. packet:sub(OUTCOME_AT + 1)
    return patched:sub(1, 12) .. crc_bytes(checksum_text(patched)) .. patched:sub(17)
end

function Packet.pack(state)
    local header = state.header or {}
    local mode = header.mode == 1 and 1 or 0
    local live = mode == 1
    local buf = frame_buf
    buf[1], buf[2], buf[3], buf[4] = 78, 82, 67, 72
    buf[5], buf[6] = Packet.VERSION, 0
    put_u32(buf, 9, header.seq)
    local at = 17
    at = put_u32(buf, at, header.frame)
    at = put_u16(buf, at, header.frame_delta)
    buf[at] = u8(header.outcome)
    buf[at + 1] = mode
    at = at + 2
    at = put_i64(buf, at, header.biome_id)
    at = put_u16(buf, at, header.enabled_heads or 127)
    at = put_u16(buf, at, header.alt_legal or 31)
    at = put_i32(buf, at, header.max_depth_px)
    at = put_u16(buf, at, header.kills)
    local flags = (header.died and 1 or 0) + (header.cleared and 2 or 0)
    at = put_u16(buf, at, flags)
    at = put_f32(buf, at, header.damage_dealt)
    at = put_f32(buf, at, header.damage_taken)
    at = put_i32(buf, at, header.gold)
    local echo = header.echo or {}
    for i = 1, 8 do
        buf[at] = u8(echo[i])
        at = at + 1
    end
    at = put_i16(buf, at, header.echo_cmd)
    at = put_u16(buf, at, header.workshop_steps)
    at = put_u16(buf, at, header.shop_mask)
    at = put_u8s(buf, at, state.grid_fine, FINE, true)
    at = put_u8s(buf, at, state.grid_macro, MACRO, true)
    at = put_f32s(buf, at, state.entities, ENTITIES * FEATURES, true)
    at = put_i64s(buf, at, state.entity_type, ENTITIES, true)
    at = put_u8s(buf, at, state.entity_mask, ENTITIES, true)
    at = put_f32s(buf, at, state.entity_grid_pos, ENTITIES * 2, true)
    at = put_f32s(buf, at, state.wand_stats, WANDS * STATS, true)
    at = put_i64s(buf, at, state.wand_spells, WANDS * SPELLS, true)
    at = put_f32s(buf, at, state.wand_spell_charges, WANDS * SPELLS, true)
    at = put_f32s(buf, at, state.items, WANDS * ITEM_N, true)
    at = put_i64s(buf, at, state.item_material, WANDS, true)
    at = put_f32s(buf, at, state.player, PRIV, true)
    at = put_f32s(buf, at, state.workshop_spells, WORKSHOP * WFEAT, live)
    at = put_i64s(buf, at, state.workshop_spell_ids, WORKSHOP, live)
    at = put_f32s(buf, at, state.workshop_perks, PERKS * PFEAT, live)
    at = put_i64s(buf, at, state.workshop_perk_ids, PERKS, live)
    at = put_u8s(buf, at, state.owned_perks, OWNED, live)
    at = put_f32s(buf, at, state.privileged, PRIV, true)
    if at - 1 ~= Packet.SIZE then
        error("frame is " .. tostring(at - 1) .. " bytes, expected " .. tostring(Packet.SIZE))
    end
    stamp(buf)
    return stringify(buf, Packet.SIZE)
end

return Packet
