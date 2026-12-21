-- Act-line interpretation. One state table in, one result table out.
-- Combat sends cmd -1. Restart is cmd -2 (and cmd 0 outside the workshop).
-- Workshop indexes: 0 DONE, 1..3 PICK_PERK, 4 REROLL, 5..10 BUY_SHOP_ITEM.
local Actions = {}

Actions.NONE = -1
Actions.RESTART = -2
Actions.DONE = 0
Actions.PICK = 1
Actions.REROLL = 4
Actions.BUY = 5
Actions.MAX_STEPS = 16

local SHOP_SPELLS = {1, 5, 6, 8, 11, 38}
local PERK_IDS = {1, 2, 3, 7, 10, 11, 5, 6}

local function shop(run)
    run.workshop_state = run.workshop_state or {
        steps = 0, reroll_cost = 100, perks = {}, spells = {}, owned = {},
    }
    return run.workshop_state
end

local function roll_offers(run, seed)
    local book = shop(run)
    book.perks = {}
    for i = 1, 3 do
        local id = PERK_IDS[((seed + i - 1) % #PERK_IDS) + 1]
        book.perks[i] = {id = id, picked = 0, cost = book.reroll_cost}
    end
    book.spells = {}
    for i = 1, #SHOP_SPELLS do
        book.spells[i] = {
            id = SHOP_SPELLS[((seed + i - 1) % #SHOP_SPELLS) + 1],
            container = 5, slot = i - 1, price = 80 * i,
            projectile = 1, modifier = 0, digging = SHOP_SPELLS[i] == 5 and 1 or 0,
            hazard = 0, mana = 20, delay = 8, recharge = 0, uses = -1, always = 0,
        }
    end
end

function Actions.open_shop(run, seed)
    roll_offers(run, seed or 1)
    run.workshop = true
    run.workshop_steps = 0
end

local function finish(run)
    run.workshop = false
    return {op = "done"}
end

local function apply_shop(state, run, book, cmd)
    if cmd >= Actions.PICK and cmd < Actions.REROLL then
        local perk = book.perks[cmd]
        if perk and perk.picked == 0 then
            perk.picked = 1
            book.owned[perk.id] = 1
        end
        return {op = "workshop"}
    end
    if cmd == Actions.REROLL then
        local gold = state.gold or 0
        if gold >= book.reroll_cost then
            local paid = book.reroll_cost
            roll_offers(run, cmd + book.steps + (state.aim_bin or 0))
            book.reroll_cost = paid + 50
            return {op = "reroll", gold = gold - paid}
        end
    elseif cmd >= Actions.BUY and cmd <= 10 then
        local offer = book.spells[cmd - Actions.BUY + 1]
        local gold = state.gold or 0
        if offer and offer.price and gold >= offer.price and offer.container == 5 then
            offer.container = 4
            return {op = "buy", gold = gold - offer.price, spell = offer.id}
        end
    end
    return {op = "workshop"}
end

function Actions.interpret(state)
    local cmd = state.command
    if cmd == nil or cmd == Actions.NONE then return nil end
    local run = state.run
    if run and run.workshop and cmd >= Actions.DONE and cmd <= 10 then
        if cmd == Actions.DONE then return finish(run) end
        local book = shop(run)
        if book.steps >= Actions.MAX_STEPS then return finish(run) end
        local result = apply_shop(state, run, book, cmd)
        book.steps = book.steps + 1
        run.workshop_steps = book.steps
        if book.steps >= Actions.MAX_STEPS then
            run.workshop = false
            result.op = "done"
        end
        return result
    end
    if cmd == Actions.RESTART or cmd == 0 then return {op = "restart"} end
    if cmd > 0 and cmd < 100 then return {room = cmd} end
    return nil
end

return Actions
