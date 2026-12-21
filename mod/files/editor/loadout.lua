dofile_once("data/scripts/gun/procedural/gun_action_utils.lua")

local function noita_rl_clear_inventory(player_entity, inventory)
	local inventory_items = EntityGetAllChildren(inventory)
	if inventory_items == nil then
		return
	end
	for _, item_entity in ipairs(inventory_items) do
		GameKillInventoryItem(player_entity, item_entity)
	end
end

local function noita_rl_find_quick_inventory(player_entity)
	local children = EntityGetAllChildren(player_entity)
	if children == nil then
		return nil
	end
	for _, child in ipairs(children) do
		if EntityGetName(child) == "inventory_quick" then
			return child
		end
	end
	return nil
end

local function noita_rl_add_spells_to_wand(wand_entity, spells)
	if spells == nil or #spells == 0 then
		return
	end
	for _, action_id in ipairs(spells) do
		AddGunAction(wand_entity, action_id)
	end
end

local STARTERS = {
	spark = {{entity = "data/entities/items/wand_level_01.xml", spells = {"LIGHT_BULLET"}}},
	dig = {{entity = "data/entities/items/wand_level_01.xml", spells = {"DIGGER"}}},
	bomb = {{entity = "data/entities/items/wand_level_01.xml", spells = {"BOMB"}}},
	spark_bomb = {
		{entity = "data/entities/items/wand_level_01.xml", spells = {"LIGHT_BULLET"}},
		{entity = "data/entities/items/wand_level_01.xml", spells = {"BOMB"}},
	},
}
local STARTER_NAMES = {"spark", "dig", "bomb", "spark_bomb"}

function noita_rl_starter(preset, seed)
	local name = preset
	if preset == nil or preset == "random" then
		name = STARTER_NAMES[((seed or 1) % #STARTER_NAMES) + 1]
	end
	local inventory = STARTERS[name] or STARTERS.spark
	return {player = {hp = 4, gold = 0, inventory = inventory}, preset = name}
end

function noita_rl_apply_loadout(player_entity, scenario)
	if scenario == nil then
		return
	end

	local wallet = 0
	edit_component(player_entity, "WalletComponent", function(comp, vars)
		vars.money = scenario.player.gold
		wallet = vars.money
	end)

	edit_component(player_entity, "DamageModelComponent", function(comp, vars)
		vars.max_hp = scenario.player.hp
		vars.hp = scenario.player.hp
	end)

	local inventory = noita_rl_find_quick_inventory(player_entity)
	if inventory == nil then
		return
	end
	noita_rl_clear_inventory(player_entity, inventory)

	for _, item in ipairs(scenario.player.inventory) do
		local ent = EntityLoad(item.entity, 0, 0)
		if ent ~= nil then
			noita_rl_add_spells_to_wand(ent, item.spells)
			GamePickUpInventoryItem(player_entity, ent, false)
		end
	end
end
