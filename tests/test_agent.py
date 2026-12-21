# Copyright 2026 the Noita RL contributors.
"""RL agent mode: the Lua packet writer and the Python strip decoder must agree exactly."""

import math
from pathlib import Path

import numpy as np
import pytest
from lupa.lua51 import LuaRuntime  # ty: ignore[import-not-found]

from noita_rl.channel import FileChannel
from noita_rl.noita_config import configure
from noita_rl.telemetry.agent_packet import (
    AGENT_COLS,
    PACKET_BYTES,
    RAY_RANGE,
    AgentPacket,
    Objective,
    Reason,
    combat_action_neutral,
    decode_agent_strip,
    observation_dict,
    parse_packet,
)
from test_editor import EDITOR, ROOT, export_two_lessons, game, lua  # noqa: F401

_N14 = 5
_N13 = 101
_N12 = 5
_N11 = 2
_N10 = -0.2
_N9 = 28
_N8 = 60
_N7 = 103
_N6 = 150
_N5 = 123456
_N4 = 123456
_N3 = 2
_N2 = 10
_N1 = 2048

AGENT = ROOT / "mod/files/agent/agent.lua"

# LuaJIT's bit library, which Noita has and plain Lua 5.1 lacks.
BIT = """
bit = {}
function bit.bxor(a, b)
    a, b = a % 4294967296, b % 4294967296
    local r, p = 0, 1
    for _ = 1, 32 do
        local x, y = a % 2, b % 2
        if x ~= y then r = r + p end
        a, b, p = (a - x) / 2, (b - y) / 2, p * 2
    end
    if r >= 2147483648 then r = r - 4294967296 end -- LuaJIT returns signed results
    return r
end
"""

SAMPLE = """
s = {frame = 123456, episode = 7, cmd_seq = 300, room_index = 2, room_count = 3, attempt = 4,
     objective = 2, terminal = true, reason = 2, steps = 600, max_steps = 1800,
     reward = -0.201, episode_return = -3.5, x = 28.25, y = 128, vx = -40.5, vy = 120,
     hp = 2.5, max_hp = 4, gold = 150, on_ground = true, has_goal = true, in_goal = false,
     overlay = true, buttons = 2 + 32 + 1024, aim_x = 0.7071, aim_y = -0.7071,
     mana = 80, mana_max = 120,
     goal_dx = 200.5, goal_dy = -14, goal_dist = 200.99, frame_delta = 4,
     enemies_alive = 2, gold_left = 1,
     enemies = {{dx = 30, dy = -2.5, hp = 1.5}, {dx = -100, dy = 0, hp = 0.25}},
     golds = {{dx = 5, dy = 6}}, rays = {}, liquid_rays = {}}
for i = 1, 16 do s.rays[i] = i * 10; s.liquid_rays[i] = i * 5 end
s.grid = {}; for i = 1, 1024 do s.grid[i] = i % 8 end
s.rays_q = {}
for i = 1, 16 do s.rays_q[i] = math.floor(s.rays[i] / 256 * 255 + 0.5) end
for i = 1, 16 do s.rays_q[16 + i] = math.floor(s.liquid_rays[i] / 256 * 255 + 0.5) end
s.entity_slots = {{dx = 30, dy = -2.5, dvx = 10, dvy = -4, hp_frac = 0.5, type = 10, flags = 1}}
s.echo = {2, 1, 0, 0, 1, 0, 0}
s.player_q = NoitaAgent.build_player_q(s, 1800, 2)
s.loadout_q = {}
"""


@pytest.fixture
def agent(lua: LuaRuntime) -> LuaRuntime:  # noqa: F811
    """Agent."""
    lua.execute(BIT)
    lua.execute(AGENT.read_text())
    return lua


def packed(agent_lua: LuaRuntime) -> bytes:
    """Packed."""
    return bytes(agent_lua.eval("NoitaAgent.pack(s)").values())


def test_lua_packet_round_trips_through_python(agent: LuaRuntime) -> None:
    """Test lua packet round trips through python."""
    agent.execute(SAMPLE)
    data = packed(agent)
    assert len(data) % 3 == 0
    assert len(data) >= PACKET_BYTES
    p = parse_packet(data)
    assert (p.frame, p.episode, p.cmd_seq, p.room_index, p.room_count, p.attempt) == (
        123456,
        7,
        44,
        2,
        3,
        4,
    )
    assert p.objective == Objective.KILL_ALL
    assert p.terminal
    assert p.reason == Reason.DIED
    assert (p.steps, p.max_steps, p.reward, p.episode_return) == (600, 1800, -0.201, -3.5)
    assert (p.x, p.y, p.vx, p.vy, p.gold) == (28.3, 128, -40.5, 120, 150)
    assert p.on_ground
    assert p.has_goal
    assert not p.in_goal
    assert p.overlay
    assert p.buttons == {"right", "fire", "aim_up"}
    assert PACKET_BYTES <= _N1
    obs = observation_dict(p)
    player = obs["player"]
    assert player.shape == (36,)
    assert player[0] == pytest.approx(-40.5 / 200, abs=1e-3)
    assert player[1] == pytest.approx(120 / 200, abs=1e-3)
    assert player[2] == pytest.approx(1)
    assert player[3] == pytest.approx(0.707, abs=1e-3)
    assert player[4] == pytest.approx(-0.707, abs=1e-3)
    assert player[6] == pytest.approx(2.5 / 4, abs=1e-3)
    assert player[26] == pytest.approx(1)
    assert player[32] == pytest.approx(1)  # objective KILL_ALL
    assert player[35] == pytest.approx(1 - 600 / 1800, abs=1e-3)
    assert obs["entity_type"][0] == _N2
    assert obs["entity_mask"][0] == 1
    assert obs["entities"][0, 13] == pytest.approx(1)
    assert obs["grid"].shape == (1, 32, 32)
    assert int(obs["grid"][0, 0, 1]) == _N3
    assert p.rays[0] == pytest.approx(10, rel=0.02)
    assert p.liquid_rays[0] == pytest.approx(5, rel=0.05)
    assert (p.echo_move, p.echo_vert, p.echo_fire) == (2, 1, 1)
    corrupt = bytearray(data)
    corrupt[20] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        parse_packet(bytes(corrupt))


def render(
    data: bytes,
    pitch: float,
    left: int,
    top: int,
    size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Draw the strip like Noita would: cells of `pitch` pixels, plus a window border."""
    rows = math.ceil(math.ceil(len(data) / 3) / AGENT_COLS)
    if size is None:
        size = (max(500, int(top + rows * pitch + 8)), max(800, int(left + AGENT_COLS * pitch + 8)))
    image = np.full((*size, 3), 37, dtype=np.uint8)
    for cell in range(len(data) // 3):
        col, row = cell % AGENT_COLS, cell // AGENT_COLS
        x0, y0 = left + col * pitch, top + row * pitch
        image[math.floor(y0) : math.floor(y0 + pitch), math.floor(x0) : math.floor(x0 + pitch)] = (
            list(data[cell * 3 : cell * 3 + 3])
        )
    return image


@pytest.mark.parametrize(
    ("pitch", "left", "top"), [(4, 10, 33), (3, 8, 31), (6, 0, 0), (4.5, 9, 40)]
)
def test_strip_is_found_and_decoded_at_any_scale(
    agent: LuaRuntime, pitch: float, left: int, top: int
) -> None:
    """Test strip is found and decoded at any scale."""
    agent.execute(SAMPLE)
    image = render(packed(agent), pitch, left, top)
    packet, hint = decode_agent_strip(image)
    assert packet.frame == _N4
    assert packet.rays[15] == pytest.approx(160, rel=0.02)
    again, _ = decode_agent_strip(image, hint)  # the hint skips the search
    assert again.frame == _N5


def test_missing_strip_is_reported() -> None:
    """Test missing strip is reported."""
    with pytest.raises(ValueError, match="not found"):
        decode_agent_strip(np.zeros((300, 300, 3), dtype=np.uint8))


def test_ray_directions_cover_a_full_turn(agent: LuaRuntime) -> None:
    """Test ray directions cover a full turn."""
    dirs = [agent.eval(f"{{NoitaAgent.ray_direction({i})}}") for i in range(1, 17)]
    assert dirs[0][1] == pytest.approx(1)
    assert dirs[4][2] == pytest.approx(1)


AGENT_MOCKS = """
keys_down, held_keys, strip, overlay_drawn, control = {}, {}, {}, false, {}
local color = {1, 1, 1}
function InputIsKeyJustDown(key) return keys_down[key] == true end
function InputIsKeyDown(key) return held_keys[key] == true end
local set_value = ComponentSetValue2
function ComponentSetValue2(component, key, a, b)
    if component == "ControlsComponent" and key ~= "enabled" then
        control[key] = b ~= nil and {a, b} or a
    end
    return set_value(component, key, a, b)
end
function RaytraceSurfaces(x, y, ex, ey)
    return true, x + (ex - x) * 0.25, y + (ey - y) * 0.25
end
function RaytraceSurfacesAndLiquiform(x, y, ex, ey)
    return true, x + (ex - x) * 0.125, y + (ey - y) * 0.125
end
function GuiStartFrame() strip = {}; overlay_drawn = false end
function GuiZSetForNextWidget() end
function GuiColorSetForNextWidget(_, r, g, b) color = {r, g, b} end
function GuiImage(_, id)
    if id >= 3000 and id < 5000 then strip[id - 3000] = color end
end
local text = GuiText
function GuiText(gui, x, y, line)
    if type(line) == "string" and string.find(line, "RL AGENT", 1, true) then
        overlay_drawn = true
    end
end
function GuiGetScreenDimensions() return 640, 360 end
function GameGetCameraPos() return 128, 80 end
function MagicNumbersGetValue() return nil end
"""


def strip_packet(lua_runtime: LuaRuntime) -> AgentPacket:
    """Strip packet."""
    cells = lua_runtime.eval("strip")
    data = []
    for cell in range(len(cells) + 1):  # Lua table keyed from 0; len() counts 1..n
        data += [round(c * 255) for c in cells[cell].values()]
    return parse_packet(bytes(data))


def test_agent_mode_plays_the_course_and_obeys_numpad_commands(game: LuaRuntime) -> None:  # noqa: F811
    """Test agent mode plays the course and obeys numpad commands."""
    game.execute(BIT)
    game.execute(AGENT.read_text())
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    game.execute("""
        settings["noita_rl.course_slot_1"] = "lesson_01,lesson_02"
        settings["noita_rl.mode"] = "agent"
    """)
    game.execute((EDITOR / "editor.lua").read_text())  # a new game in agent mode
    game.execute("frame = 100; boot(); frame = 101; noita_editor_update()")
    p = strip_packet(game)
    assert (p.room_index, p.room_count, p.episode, p.terminal) == (1, 2, 1, False)
    assert p.objective == Objective.REACH_GOAL
    assert p.has_goal
    assert p.goal_dx > _N6
    assert p.rays[0] == pytest.approx(RAY_RANGE * 0.25, rel=0.02)
    assert p.liquid_rays[0] == pytest.approx(RAY_RANGE * 0.125, rel=0.05)
    assert p.reward == pytest.approx(-0.001)
    assert game.eval("overlay_drawn")
    # Python holds D (right) and J (fire): the mod presses them for the player and aims right.
    game.execute("held_keys = {[7] = true, [13] = true}; frame = 102; noita_editor_pre_update()")
    assert game.eval("enabled") is False  # the real keyboard never moves the agent's player
    assert game.eval("control.mButtonDownRight") is True
    assert game.eval("control.mButtonDownFire") is True
    assert game.eval("control.mButtonDownLeftClick") is True
    assert game.eval("control.mButtonDownLeft") is False
    # The gun consumes a click once last-frame catches the press frame, so the stamp stays ahead.
    press_frame = 102
    assert game.eval("control.mButtonFrameFire") == _N7
    assert game.eval("control.mButtonLastFrameFire") == press_frame
    assert tuple(game.eval("control.mAimingVectorNormalized").values()) == (1, 0)
    game.execute("frame = 103; noita_editor_update()")
    p = strip_packet(game)
    assert p.buttons == {"right", "fire"}
    assert (p.aim_x, p.aim_y) == pytest.approx((1, 0))
    # Arrow keys aim: up + left gives a diagonal; letting go of fire keeps the press frame.
    game.execute("held_keys = {[82] = true, [80] = true}; frame = 104; noita_editor_pre_update()")
    ax, ay = game.eval("control.mAimingVectorNormalized").values()
    assert ax == pytest.approx(-0.7071, abs=1e-3)
    assert ay == pytest.approx(-0.7071, abs=1e-3)
    assert game.eval("control.mButtonDownFire") is False
    # W alone jumps and levitates (like vanilla), and the levitation target follows the player.
    game.execute("held_keys = {[26] = true}; py = 100; frame = 105; noita_editor_pre_update()")
    assert game.eval("control.mButtonDownJump") is True
    assert game.eval("control.mButtonDownFly") is True
    assert game.eval("control.mFlyingTargetY") == 100 - 20
    game.execute("py = 60; frame = 106; noita_editor_pre_update()")
    assert game.eval("control.mFlyingTargetY") == 60 - 20  # still climbing: no height cap
    game.execute("held_keys = {}; frame = 107; noita_editor_pre_update()")
    assert game.eval("control.mButtonDownFly") is False
    assert game.eval("control.mFlyingTargetY") == _N8
    game.execute("held_keys = {[7] = true}; py = 130")
    _finish_the_course(game)


def _finish_the_course(runtime: LuaRuntime) -> None:
    """Reach the goal, change rooms, and die."""
    runtime.execute("frame = 130; px, py = 230, 130; noita_editor_update()")  # reach the goal
    packet = strip_packet(runtime)
    assert packet.terminal
    assert packet.reason == Reason.SUCCESS
    assert packet.in_goal
    assert packet.reward == pytest.approx(5 - 0.001 + (216 - 28) * 0.01)
    runtime.execute("noita_editor_pre_update()")
    # Buttons are released while the result shows.
    assert runtime.eval("control.mButtonDownRight") is False
    runtime.execute("frame = 145; noita_editor_update()")
    assert strip_packet(runtime).terminal  # still holding the result
    runtime.execute("frame = 160; noita_editor_update()")
    packet = strip_packet(runtime)
    assert (packet.room_index, packet.episode, packet.terminal) == (2, 2, False)
    assert runtime.eval("px") == 512 + 28

    # Python: "1" then Enter -> back to room 1, as a new episode.
    runtime.execute("keys_down = {[89] = true}; frame = 170; noita_editor_update()")
    runtime.execute("keys_down = {[88] = true}; frame = 171; noita_editor_update()")
    packet = strip_packet(runtime)
    assert (packet.room_index, packet.episode, packet.cmd_seq, packet.attempt) == (1, 3, 1, 1)
    assert runtime.eval("px") == _N9
    # "." restarts the current room; "*" hides the overlay but never the strip.
    runtime.execute("keys_down = {[99] = true, [85] = true}; frame = 172; noita_editor_update()")
    packet = strip_packet(runtime)
    assert (packet.episode, packet.attempt, packet.overlay) == (4, 2, False)
    assert not runtime.eval("overlay_drawn")
    runtime.execute("keys_down = {}; frame = 173; hp = 0; noita_editor_update()")  # dies
    packet = strip_packet(runtime)
    assert packet.terminal
    assert packet.reason == Reason.DIED
    assert packet.reward < _N10


def test_goal_progress_rewards_movement_and_resets_baseline(game: LuaRuntime) -> None:  # noqa: F811
    """Test goal progress rewards movement and resets baseline."""
    game.execute(BIT)
    game.execute(AGENT.read_text())
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    game.execute("""
        settings["noita_rl.course_slot_1"] = "lesson_01,lesson_02"
        settings["noita_rl.mode"] = "agent"
    """)
    game.execute((EDITOR / "editor.lua").read_text())
    game.execute("frame = 100; boot(); frame = 101; noita_editor_update()")
    initial = strip_packet(game).episode_return
    game.execute("px = px + 10; frame = 102; noita_editor_update()")
    assert strip_packet(game).reward == pytest.approx(0.099)
    game.execute("px = px - 10; frame = 103; noita_editor_update()")
    assert strip_packet(game).reward == pytest.approx(-0.101)
    assert strip_packet(game).episode_return - initial == pytest.approx(-0.002)
    game.execute("px = px + 20; frame = 104; noita_editor_update()")
    game.execute("keys_down = {[99] = true}; frame = 105; noita_editor_update()")
    assert strip_packet(game).reward == pytest.approx(-0.001)
    assert strip_packet(game).episode_return == pytest.approx(-0.001)
    # Moving to a different course room resets the baseline at that room's world origin.
    game.execute("keys_down = {[90] = true}; frame = 106; noita_editor_update()")
    game.execute("keys_down = {[88] = true}; frame = 107; noita_editor_update()")
    assert strip_packet(game).room_index == _N11
    assert strip_packet(game).reward == pytest.approx(-0.001)


def test_goal_distance_uses_rectangle_edges_and_world_origin(lua: LuaRuntime) -> None:  # noqa: F811
    """Test goal distance uses rectangle edges and world origin."""
    lua.execute("room = EditorModel.new()")
    distance = lua.eval("function(x, y) return EditorModel.goal_distance(room, 512, 0, x, y) end")
    assert distance(512 + 216, 112) == 0
    assert distance(512 + 230, 130) == 0
    assert distance(512 + 213, 108) == _N12
    lua.execute("room.goal = nil")
    assert distance(0, 0) is None


def test_configure_noita_backs_up_and_sets_background_options(tmp_path: Path) -> None:
    """Test configure noita backs up and sets background options."""
    config = tmp_path / "config.xml"
    original = (
        '<Config application_pause_when_unfocused="1" backbuffer_width="1280" fullscreen="1" />'
    )
    config.write_text(original, encoding="utf-8")
    before, backup = configure(config)
    assert before == {"application_pause_when_unfocused": "1", "fullscreen": "1"}
    text = config.read_text(encoding="utf-8")
    assert 'application_pause_when_unfocused="0"' in text
    assert 'fullscreen="0"' in text
    assert 'backbuffer_width="1280"' in text
    assert backup is not None
    assert backup.read_text(encoding="utf-8") == original
    assert configure(config)[1] is None  # already set: no change, backup kept


FFI_MOCK = """
sleeps = 0
package.preload["ffi"] = function()
    return {
        cdef = function() end,
        load = function() return {Sleep = function() sleeps = sleeps + 1 end} end,
    }
end
"""


def test_file_channel_runs_the_game_in_lockstep_with_python(
    game: LuaRuntime,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Test file channel runs the game in lockstep with python."""
    game.execute(BIT)
    game.execute(FFI_MOCK)
    game.execute(AGENT.read_text())
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    game.execute(f"""
        settings["noita_rl.course_slot_1"] = "lesson_01,lesson_02"
        settings["noita_rl.mode"] = "agent"
        settings["noita_rl.channel"] = [[{tmp_path}]]
    """)
    game.execute((EDITOR / "editor.lua").read_text())
    channel = FileChannel(tmp_path)
    game.execute("frame = 100; boot()")
    # Python's first action is waiting before the mod's first decision frame.
    channel.send([2, 0, 0, 0, 0, 0, 0], repeat=4)
    game.execute("frame = 101; noita_editor_update()")
    seq, p = channel.read()
    assert (seq, p.frame, p.room_index, p.episode) == (0, 101, 1, 1)  # tagged with the seq before
    game.execute("held_keys = {[4] = true}; frame = 102; noita_editor_pre_update()")
    # The buttons come from the action mask (right), not the keyboard (A = left).
    assert game.eval("control.mButtonDownRight") is True
    assert game.eval("control.mButtonDownLeft") is False
    for frame in (102, 103, 104):  # between decisions the game runs without waiting
        game.execute(f"frame = {frame}; noita_editor_update()")
        assert channel.read()[1].frame == _N13
    channel.send(combat_action_neutral(), command=2, repeat=1)  # start course room 2
    game.execute("frame = 105; noita_editor_update()")
    seq, p = channel.read()
    assert (seq, p.frame, p.echo_move, p.buttons) == (1, 105, 2, frozenset({"right"}))
    channel.send(combat_action_neutral(), repeat=4)
    game.execute("frame = 106; noita_editor_update()")  # the command takes effect, then a decision
    seq, p = channel.read()
    assert (seq, p.frame, p.room_index, p.episode, p.cmd_seq) == (2, 106, 2, 2, 1)
    # An episode ending is a decision frame at once, whatever repeat said.
    channel.send(combat_action_neutral(), repeat=4)
    game.execute("frame = 107; hp = 0; noita_editor_update()")
    seq, p = channel.read()
    assert (seq, p.frame, p.terminal, p.reason) == (3, 107, True, Reason.DIED)
    # Python goes quiet: after the timeout the game runs on, reporting every frame.
    game.execute("""(function()
        local i = 1
        while true do
            local name, value = debug.getupvalue(noita_editor_update, i)
            if name == "E" then value.channel.timeout_ms = 5; return end
            i = i + 1
        end
    end)()""")
    game.execute("hp = 4; frame = 111; noita_editor_update(); frame = 112; noita_editor_update()")
    seq, p = channel.read()
    assert (seq, p.frame) == (4, 112)
    assert game.eval("sleeps") >= _N14


def test_crlf_action_presses_right_on_a_windows_channel_path(
    game: LuaRuntime,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A CR LF action file on a backslash channel path still holds right."""
    game.execute(BIT)
    game.execute(FFI_MOCK)
    game.execute(AGENT.read_text())
    joined = game.eval(r"""(function()
        local slash = NoitaAgent.open_channel([[C:\git\Noita-mod\channel]], function() end)
        local trail = NoitaAgent.open_channel([[C:\git\Noita-mod\channel\]], function() end)
        return slash.act .. "\n" .. trail.act
    end)()""")
    assert joined == (
        "C:\\git\\Noita-mod\\channel/noita_rl_act.txt\n"
        "C:\\git\\Noita-mod\\channel\\noita_rl_act.txt"
    )
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    windows = tmp_path / "channel"
    windows.mkdir()
    game.execute(f"""
        settings["noita_rl.course_slot_1"] = "lesson_01,lesson_02"
        settings["noita_rl.mode"] = "agent"
        settings["noita_rl.channel"] = [[{windows.as_posix()}]]
    """)
    game.execute((EDITOR / "editor.lua").read_text())
    game.execute("frame = 100; boot()")
    # The bytes Windows text mode writes: LF translated to CR LF.
    (windows / "noita_rl_act.txt").write_bytes(b"1 2 0 0 0 0 0 0 -1 4\r\n")
    game.execute("frame = 101; noita_editor_update()")
    game.execute("held_keys = {[4] = true}; frame = 102; noita_editor_pre_update()")
    assert game.eval("control.mButtonDownRight") is True
    assert game.eval("control.mButtonDownLeft") is False


def test_send_writes_lf_action_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FileChannel.send must not use text mode, which appends CR on Windows."""

    def refuse_text(*_args: object, **_kwargs: object) -> int:
        message = "text mode would append CR on Windows and the mod would drop the action"
        raise AssertionError(message)

    monkeypatch.setattr(Path, "write_text", refuse_text)
    channel = FileChannel(tmp_path)
    channel.send([2, 0, 0, 0, 0, 0, 0], repeat=4)
    assert channel.act_path.read_bytes() == b"1 2 0 0 0 0 0 0 -1 4\n"


def test_sandboxed_mod_has_no_channel(lua: LuaRuntime, tmp_path: Path) -> None:  # noqa: F811
    """Test sandboxed mod has no channel."""
    lua.execute(BIT)
    lua.execute(AGENT.read_text())
    assert lua.eval(f"NoitaAgent.open_channel([[{tmp_path}]])") is None  # no ffi
    assert lua.eval("NoitaAgent.open_channel('', function() end)") is None
    assert lua.eval(f"NoitaAgent.open_channel([[{tmp_path}]], function() end)") is not None


def test_sixteenth_workshop_step_applies_then_closes(lua: LuaRuntime) -> None:  # noqa: F811
    """Test sixteenth workshop step applies then closes."""
    actions = (ROOT / "mod/files/agent/actions.lua").as_posix()
    lua.execute(f"Actions = dofile([[{actions}]])")
    lua.execute("""
        local run = {workshop = true}
        Actions.open_shop(run, 4)
        run.workshop_state.steps = 15
        run.workshop_steps = 15
        local last = Actions.interpret({command = 1, run = run, gold = 500})
        assert(run.workshop_state.perks[1].picked == 1)
        assert(run.workshop_state.steps == 16 and run.workshop_steps == 16)
        assert(last.op == "done" and run.workshop == false)
        run.workshop = true
        local untouched = run.workshop_state.perks[2].picked
        local guard = Actions.interpret({command = 2, run = run, gold = 500})
        assert(guard.op == "done" and run.workshop == false)
        assert(run.workshop_state.perks[2].picked == untouched)
        assert(run.workshop_state.steps == 16)
    """)


def test_damage_deltas_count_hits_and_deaths(lua: LuaRuntime) -> None:  # noqa: F811
    """Test damage deltas count hits and deaths."""
    lua.execute(AGENT.read_text())
    lua.execute("""
        local book = {}
        assert(NoitaAgent.account_damage(book, {{7, 4}}) == 0)
        assert(NoitaAgent.account_damage(book, {{7, 1.5}}) == 2.5)
        assert(NoitaAgent.account_damage(book, {}) == 4)
        assert(NoitaAgent.account_damage(book, {{7, 3}}) == 4)
    """)


def test_workshop_commands_and_seeded_rooms(lua: LuaRuntime) -> None:  # noqa: F811
    """Test workshop commands and seeded rooms."""
    actions = (ROOT / "mod/files/agent/actions.lua").as_posix()
    catalog = (ROOT / "mod/files/rooms/catalog.lua").as_posix()
    lua.execute(f"Actions = dofile([[{actions}]])\nCatalog = dofile([[{catalog}]])")
    lua.execute("""
        local run = {workshop = true}
        Actions.open_shop(run, 2)
        local pick = Actions.interpret({command = 1, run = run, gold = 500})
        assert(pick.op == "workshop" and run.workshop_state.perks[1].picked == 1)
        local buy = Actions.interpret({command = 5, run = run, gold = 500})
        assert(buy.op == "buy" and buy.gold < 500)
        assert(Actions.interpret({command = 0, run = run, gold = buy.gold}).op == "done")
        assert(run.workshop == false)
        assert(Actions.interpret({command = -1, run = run, gold = 0}) == nil)
        assert(Actions.interpret({command = -2, run = run, gold = 0}).op == "restart")
        assert(Actions.interpret({command = 500, run = run, gold = 0}) == nil)
        assert(#Catalog.list == 14)
        for _, room in ipairs(Catalog.list) do
            local restored = EditorModel.decode(EditorModel.encode(room))
            assert(restored.width == room.width and restored.name == room.name)
            local first = Catalog.realize(room, 11)
            local second = Catalog.realize(room, 11)
            assert(EditorModel.encode(first) == EditorModel.encode(second))
            assert(EditorModel.problem(first) == nil)
        end
    """)


def test_missing_world_ffi_uses_room_tiles(lua: LuaRuntime) -> None:  # noqa: F811
    """Test missing world ffi uses room tiles."""
    grid = (ROOT / "mod/files/agent/grid.lua").as_posix()
    lua.execute(f"Grid = dofile([[{grid}]])")
    lua.execute("""
        local room = EditorModel.new()
        local state = {room = room, ox = 0, oy = 0, cx = 40, cy = 80, visited = {}}
        Grid.fill(state)
        assert(state.ffi_grid == false and #state.grid_fine == 4096)
    """)


def test_vanilla_material_names_keep_their_classes(lua: LuaRuntime) -> None:  # noqa: F811
    """Soil, hazard gases, steam, and vanilla magic liquids classify as named."""
    grid = (ROOT / "mod/files/agent/grid.lua").as_posix()
    lua.execute(f"Grid = dofile([[{grid}]])")
    lua.execute("""
        local expect = {
            soil = 1, oil = 7, crude_oil = 7,
            toxic_gas = 18, poison_gas = 18, acid_gas = 18, radioactive_gas = 18,
            steam = 0, smoke = 0, fumes = 18,
            magic_liquid_polymorph = 14, magic_liquid_random_polymorph = 14,
            magic_liquid_unstable_polymorph = 14,
            magic_liquid_teleportation = 16, magic_liquid_unstable_teleportation = 16,
            magic_liquid_berserk = 17, magic_liquid_movement_faster = 17,
            magic_liquid_charm = 17, magic_liquid_invisibility = 17,
            magic_liquid_mana_regeneration = 17, magic_liquid_hp_regeneration = 17,
            magic_liquid_protection_all = 15,
        }
        for name, class in pairs(expect) do
            assert(Grid.classify(name) == class, name)
        end
        assert(Grid.classify("toxic_sludge") == 9)
        assert(Grid.classify("poison") == 10)
    """)


def test_closest_enemy_survives_a_full_quota(lua: LuaRuntime) -> None:  # noqa: F811
    """The nearest enemy is kept even when the query lists it last."""
    entities = (ROOT / "mod/files/agent/entities.lua").as_posix()
    lua.execute(f"Entities = dofile([[{entities}]])")
    lua.execute("""
        local places = {}
        for i = 1, 19 do places[i] = 100 + i * 10 end
        places[20] = 5
        function EntityGetInRadiusWithTag(_, _, _, tag)
            if tag ~= "enemy" then return {} end
            local ids = {}
            for i = 1, 20 do ids[i] = i end
            return ids
        end
        function EntityGetTransform(id) return places[id], 0 end
        function EntityGetIsAlive() return true end
        function EntityGetFirstComponentIncludingDisabled() return nil end
        local state = {cx = 0, cy = 0, player = 0, spawned = {}}
        Entities.fill(state)
        assert(state.entity_mask[21] == 1)
        assert(math.abs(state.entities[20 * 24 + 1] - 5 / 384) < 1e-6)
        local farthest = 0
        for slot = 20, 35 do
            if state.entity_mask[slot + 1] == 1 then
                farthest = math.max(farthest, state.entities[slot * 24 + 1] * 384)
            end
        end
        assert(farthest < 260)
        assert(state.entity_mask[37] == 0)
    """)


def test_propane_tank_uses_explode_on_damage_radius(lua: LuaRuntime) -> None:  # noqa: F811
    """Barrels expose ExplodeOnDamageComponent.config_explosion, not ExplosiveComponent."""
    entities = (ROOT / "mod/files/agent/entities.lua").as_posix()
    lua.execute(f"Entities = dofile([[{entities}]])")
    lua.execute("""
        local asked = {}
        function EntityGetInRadiusWithTag(_, _, _, tag)
            if tag == "prop" then return {7} end
            return {}
        end
        function EntityGetTransform() return 10, 0 end
        function EntityGetIsAlive() return true end
        function EntityGetFirstComponentIncludingDisabled(_, kind)
            asked[#asked + 1] = kind
            if kind == "ExplodeOnDamageComponent" then return 3 end
            return nil
        end
        function ComponentGetValue2() return nil end
        function ComponentObjectGetValue2(comp, group, name)
            if comp == 3 and group == "config_explosion" and name == "explosion_radius" then
                return 32
            end
            return nil
        end
        local state = {cx = 0, cy = 0, player = 0, spawned = {}}
        Entities.fill(state)
        local saw_real, saw_missing = false, false
        for _, kind in ipairs(asked) do
            if kind == "ExplodeOnDamageComponent" then saw_real = true end
            if kind == "ExplosiveComponent" then saw_missing = true end
        end
        assert(saw_real and not saw_missing)
        assert(math.abs(state.entities[36 * 24 + 16] - 0.5) < 1e-6)
    """)


def test_fire_click_stays_ahead_and_wand_uses_inventory_slot(agent: LuaRuntime) -> None:
    """A held shot stays one frame ahead, and wand 2 is the item at inventory_slot.x = 1."""
    agent.execute("""
        local sets = {}
        function ComponentSetValue2(comp, key, a, b)
            sets[comp] = sets[comp] or {}
            if b ~= nil then sets[comp][key] = {a, b} else sets[comp][key] = a end
        end
        function ComponentGetValue2(comp, key)
            if key ~= "inventory_slot" then
                local saved = sets[comp]
                if saved then return saved[key] end
                return nil
            end
            if comp == 11 then return 1, 0 end
            if comp == 10 then return 0, 0 end
            return nil
        end
        function EntityGetAllChildren(id)
            if id == 1 then return {99} end
            if id == 99 then return {20, 21} end
            return nil
        end
        function EntityGetName(id)
            if id == 99 then return "inventory_quick" end
            return ""
        end
        function EntityGetFirstComponentIncludingDisabled(id, kind)
            if id == 1 and kind == "Inventory2Component" then return 5 end
            if id == 20 and kind == "ItemComponent" then return 11 end
            if id == 21 and kind == "ItemComponent" then return 10 end
            return nil
        end
        function EntityGetTransform() return 0, 0 end
        local now = 50
        function GameGetFrameNum() return now end
        local state = {}
        NoitaAgent.apply_combat(1, "controls", state, {
            move = 0, vert = 0, aim_bin = 0, aim_r = 1, fire = 1, alt = 0, wand = 2, edge = true,
        })
        now = 51
        NoitaAgent.apply_combat(1, "controls", state, {
            move = 0, vert = 0, aim_bin = 0, aim_r = 1, fire = 1, alt = 0, wand = 2,
        })
        _G.controls = sets.controls
        _G.inventory = sets[5]
    """)
    controls = agent.eval("controls")
    inventory = agent.eval("inventory")
    click_frame = 52
    last_frame = 51
    second_wand = 20
    assert controls["mButtonDownFire"] is True
    assert controls["mButtonDownLeftClick"] is True
    assert controls["mButtonFrameFire"] == click_frame
    assert controls["mButtonFrameLeftClick"] == click_frame
    assert controls["mButtonLastFrameFire"] == last_frame
    assert inventory["mActiveItem"] == second_wand
    assert inventory["mActualActiveItem"] == second_wand
    assert inventory["mForceRefresh"] is True


def test_projectile_half_a_second_out_is_still_a_threat(lua: LuaRuntime) -> None:  # noqa: F811
    """t_cpa uses frames, so a shot 30 frames away is inside the 1.5 s horizon."""
    entities = (ROOT / "mod/files/agent/entities.lua").as_posix()
    lua.execute(f"Entities = dofile([[{entities}]])")
    shot = "{dx = 60, dy = 0, dvx = -2, dvy = 0, proj = true, hitbox = 4}"
    threat = lua.eval(f"(Entities.featurize({shot}))[13]")
    norm = lua.eval(f"(Entities.featurize({shot}))[14]")
    assert norm == pytest.approx(30 / 90)
    assert threat > 0
    idle = lua.eval("Entities.attack_windup(1000, 1000)")
    imminent = lua.eval("Entities.attack_windup(1005, 1000)")
    cooldown = lua.eval("Entities.attack_windup(1200, 1000)")
    assert idle == 0
    assert imminent == pytest.approx(1 - 5 / 90)
    assert cooldown == 0


def test_flask_class_and_live_wand_cooldowns(lua: LuaRuntime) -> None:  # noqa: F811
    """A bound classifier fills the flask, and cooldowns move while the wand id stays."""
    grid = (ROOT / "mod/files/agent/grid.lua").as_posix()
    loadout = (ROOT / "mod/files/agent/loadout.lua").as_posix()
    lua.execute(f"Grid = dofile([[{grid}]])\nLoadout = dofile([[{loadout}]])")
    lua.execute("""
        Loadout.bind(Grid.classify)
        local wand, spell, decoy, flask = 10, 50, 51, 11
        function EntityGetAllChildren(id)
            if id == 1 then return {99} end
            if id == 99 then return {wand, 0, 0, 0, flask} end
            if id == wand then return {spell, decoy} end
            return nil
        end
        function EntityGetName(id)
            if id == 99 then return "inventory_quick" end
            if id == flask then return "potion" end
            return ""
        end
        function EntityGetFirstComponentIncludingDisabled(id, kind)
            if id == wand and kind == "AbilityComponent" then return 7 end
            if id == spell and kind == "ItemActionComponent" then return 8 end
            if id == spell and kind == "ItemComponent" then return 9 end
            if id == decoy and kind == "ItemActionComponent" then return 4 end
            if id == decoy and kind == "ItemComponent" then return 5 end
            if id == flask and kind == "MaterialInventoryComponent" then return 6 end
            return nil
        end
        function CellFactory_GetName() return "lava" end
        local now, reload_at, mana = 1000, 1060, 40
        function GameGetFrameNum() return now end
        function ComponentGetValue2(comp, key)
            if key == "action_id" and comp == 8 then return "LIGHT_BULLET" end
            if key == "action_id" and comp == 4 then return "ALWAYS_CAST_LIGHT" end
            if key == "permanently_attached" then return comp == 9 end
            if key == "mana" then return mana end
            if key == "mana_max" then return 100 end
            if key == "mCastDelayStartFrame" then return now end
            if key == "mReloadNextFrameUsable" then return reload_at end
            if key == "material_type" then return 3 end
            if key == "mActiveItem" then return wand end
            return nil
        end
        function ComponentObjectGetValue2() return nil end
        local state = {player = 1, run = {}}
        Loadout.fill(state)
        assert(state.item_material[1] == 12)
        assert(state.wand_spells[1] == 1)
        assert(math.abs(state.wand_stats[13] - 0.25) < 1e-6)
        assert(math.abs(state.wand_stats[15] - 1) < 1e-6)
        local spell = state.wand_spells[1]
        now, reload_at, mana = 1030, 1030, 10
        Loadout.fill(state)
        assert(state.wand_spells[1] == spell)
        assert(state.item_material[1] == 12)
        assert(state.wand_stats[15] == 0)
        assert(math.abs(state.wand_stats[8] - 0.1) < 1e-6)
    """)


def test_body_status_reads_stains_perks_and_world_flags(agent: LuaRuntime) -> None:
    """Polymorph, stains, perk flags, and holy-mountain globals survive a nil API."""
    agent.execute("""
        function EntityHasTag(_, tag) return tag == "polymorphed_player" end
        function EntityGetFirstComponentIncludingDisabled(_, kind)
            if kind == "StatusEffectDataComponent" then return 3 end
            return nil
        end
        function ComponentGetValue2(_, key)
            if key == "stain_effects" then
                return {{effect = "fire", amount = 0.25}, {effect = "oil", amount = 40}}
            end
            return nil
        end
        function GameHasFlagRun(name) return name == "PERK_PICKED_PROTECTION_FIRE" end
        function GlobalsGetValue(name) return name == "hm_collapsed" and "1" or "0" end
        local body = NoitaAgent.body_flags(1)
        assert(body.polymorphed == 1)
        assert(math.abs(body.stains[1] - 0.25) < 1e-6)
        assert(math.abs(body.stains[6] - 0.4) < 1e-6)
        assert(body.perks[1] == 1 and body.perks[2] == 0)
        assert(body.hm_collapsed == 1 and body.steve_spawned == 0)
        function EntityGetFirstComponentIncludingDisabled() error("dead") end
        function GameHasFlagRun() error("dead") end
        function GlobalsGetValue() error("dead") end
        local quiet = NoitaAgent.body_flags(1)
        assert(quiet.polymorphed == 1 and quiet.stains[1] == 0 and quiet.hm_collapsed == 0)
    """)


def test_new_room_depth_starts_at_the_spawn(game: LuaRuntime) -> None:  # noqa: F811
    """A restarted room does not treat y = 0 as depth already traveled."""
    game.execute(BIT)
    game.execute(AGENT.read_text())
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    game.execute("""
        settings["noita_rl.course_slot_1"] = "lesson_01"
        settings["noita_rl.mode"] = "agent"
    """)
    game.execute((EDITOR / "editor.lua").read_text())
    game.execute("frame = 100; boot()")
    depth = game.eval("""(function()
        local i = 1
        while true do
            local name, value = debug.getupvalue(noita_editor_update, i)
            if name == "E" then return value.run.max_depth end
            i = i + 1
        end
    end)()""")
    spawn_y = game.eval("py")
    assert spawn_y != 0
    assert depth == spawn_y


def test_chunk_math_and_null_pixels_fall_back(lua: LuaRuntime) -> None:  # noqa: F811
    """Negative worlds stay inside a chunk, and a NULL cell uses the room tile."""
    grid = (ROOT / "mod/files/agent/grid.lua").as_posix()
    lua.execute(f"Grid = dofile([[{grid}]])")
    lua.execute("""
        local samples = {
            {-513, -2, 511}, {-512, -1, 0}, {-1, -1, 511},
            {0, 0, 0}, {511, 0, 511}, {512, 1, 0},
        }
        for _, sample in ipairs(samples) do
            local chunk, local_px = Grid.chunk_cell(sample[1])
            assert(chunk == sample[2] and local_px == sample[3])
        end
        local null = setmetatable({}, {__index = function() error("dereferenced NULL") end})
        local ffi = {NULL = null}
        local seen = {}
        local world = {get_grid_world = function()
            return {vtable = {get_chunk_map = function()
                return {vtable = {get_chunk = function(_, cx)
                    seen.cx = cx
                    if cx < 0 then return null end
                    return {vtable = {get_pixel = function(_, lx, ly)
                        if lx == 0 and ly == 0 then return null end
                        return {material = 12}
                    end}}
                end}}
            end}}
        end}
        assert(Grid.read_pixel(world, ffi, -513, 0) == nil and seen.cx == -2)
        assert(Grid.read_pixel(world, ffi, 512, 1) == 12)
        Grid.install(function() return nil end)
        local room = EditorModel.new()
        local state = {room = room, ox = 0, oy = 0, cx = 128, cy = 80, visited = {}}
        Grid.fill(state)
        assert(state.grid_fine[1] == 4)
    """)


def test_atomic_write_replaces_a_file_rename_refuses(agent: LuaRuntime, tmp_path: Path) -> None:
    """Windows and Wine refuse os.rename onto an existing file; the frame still lands whole."""
    dest = tmp_path / "noita_rl_obs.bin"
    dest.write_bytes(b"stale")
    agent.execute(f"""
        local real, dest = os.rename, [[{dest.as_posix()}]]
        os.rename = function(source, target)
            local existing = io.open(target, "rb")
            if existing then existing:close(); return nil, "File exists" end
            return real(source, target)
        end
        assert(NoitaAgent.atomic_write(dest, "fresh-frame") == true)
        os.rename = real
    """)
    assert dest.read_bytes() == b"fresh-frame"
    assert not dest.with_name("noita_rl_obs.bin.tmp").exists()


def test_grid_pos_uses_pixel_centers(lua: LuaRuntime) -> None:  # noqa: F811
    """align_corners maps the corner cell centers to -1 and +1."""
    entities = (ROOT / "mod/files/agent/entities.lua").as_posix()
    lua.execute(f"Entities = dofile([[{entities}]])")
    lua.execute("""
        local function pair(dx, dy)
            local row, col = Entities.grid_pos(dx, dy)
            return col, row
        end
        local col, row = pair(-126, -78)
        assert(math.abs(col + 1) < 1e-6 and math.abs(row + 1) < 1e-6)
        col, row = pair(126, 174)
        assert(math.abs(col - 1) < 1e-6 and math.abs(row - 1) < 1e-6)
        col, row = pair(-86, -38)
        _G.sample_col, _G.sample_row = col, row
    """)
    column = float(lua.eval("sample_col"))
    row = float(lua.eval("sample_row"))
    assert (column + 1) / 2 * 63 == pytest.approx(10)
    assert (row + 1) / 2 * 63 == pytest.approx(10)


def test_bad_action_line_releases_controls(game: LuaRuntime, tmp_path: Path) -> None:  # noqa: F811
    """Test bad action line releases controls."""
    game.execute(BIT)
    game.execute(FFI_MOCK)
    game.execute(AGENT.read_text())
    game.execute(AGENT_MOCKS)
    export_two_lessons(game)
    game.execute(f"""
        settings["noita_rl.course_slot_1"] = "lesson_01"
        settings["noita_rl.mode"] = "agent"
        settings["noita_rl.channel"] = [[{tmp_path}]]
    """)
    game.execute((EDITOR / "editor.lua").read_text())
    (tmp_path / "noita_rl_act.txt").write_text("1 2\n", encoding="ascii")
    game.execute("frame = 100; boot()")
    game.execute("""(function()
        local i = 1
        while true do
            local name, value = debug.getupvalue(noita_editor_update, i)
            if name == "E" then value.channel.timeout_ms = 2; return end
            i = i + 1
        end
    end)()""")
    game.execute("frame = 101; noita_editor_update()")
    assert (
        game.eval("""(function()
        local i = 1
        while true do
            local name, value = debug.getupvalue(noita_editor_update, i)
            if name == "E" then
                return value.channel.desync == true and value.channel.force_release == true
            end
            i = i + 1
        end
    end)()""")
        is True
    )
    game.execute("frame = 102; noita_editor_pre_update()")
    assert game.eval("control.mButtonDownLeft") is not True
    assert game.eval("control.mButtonDownFire") is not True
