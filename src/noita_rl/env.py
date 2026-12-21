"""Module helpers."""

# Copyright 2026 the Noita RL contributors.
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import gymnasium as gym
import numpy as np

from noita_rl.channel import NO_COMMAND, FileChannel
from noita_rl.settings import Settings
from noita_rl.telemetry.agent_packet import (
    BUTTONS,
    COMBAT_ACTION_SPACE,
    AgentPacket,
    Reason,
    clamp_combat_action,
    combat_action_neutral,
    decode_agent_strip,
    observation_dict,
    observation_space,
)

_N10 = 999
_N9 = -0.3
_N8 = 0.3
_N7 = -0.3
_N6 = 0.3
_N5 = 0.5
_N4 = 0.5
_N3 = 2
_N2 = 2
_N1 = 2

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

MOVEMENT_ACTIONS = ((), ("left",), ("right",), ("jump",), ("left", "jump"), ("right", "jump"))
ObservationDict = dict[str, np.ndarray]
InfoDict = dict[str, Any]
StepResult = tuple[ObservationDict, float, bool, bool, InfoDict]


class WindowInput(Protocol):
    """Keys the Windows debug path sends into a running Noita window."""

    def hold(self, buttons: set[str] | frozenset[str]) -> None:
        """Hold exactly these action keys."""

    def release_all(self) -> None:
        """Release every held action key."""

    def send_agent_command(self, room: int) -> None:
        """Restart the episode in a 1-based course room."""


class GameProcess(Protocol):
    """A headless Noita this environment can start, watch, and close."""

    @property
    def workdir(self) -> Path:
        """Directory that owns this game's files."""

    @property
    def channel_dir(self) -> Path:
        """Directory where the lockstep channel files live."""

    def start(self) -> None:
        """Launch the game."""

    def restart(self) -> None:
        """Replace a dead game with a new process."""

    def running(self) -> bool:
        """Report whether the game process is still alive."""

    def close(self) -> None:
        """Stop the game and its display."""


def _movement_buttons(action: np.ndarray, names: set[str]) -> None:
    """Add movement and combat keys for one action."""
    if action[0] == 1:
        names.add("left")
    elif action[0] == _N1:
        names.add("right")
    if action[1] == 1:
        names.update({"jump", "up"})
    elif action[1] == _N2:
        names.add("down")
    if action[4] == 1:
        names.add("fire")
    if action[5] == 1:
        names.add("kick")
    elif action[5] == _N3:
        names.add("interact")


def _aim_buttons(action: np.ndarray, names: set[str]) -> None:
    """Add aim keys when the aim vector leaves the dead zone."""
    angle = (int(action[2]) % 24) * (2 * math.pi / 24)
    if abs(math.cos(angle)) <= _N5 and abs(math.sin(angle)) <= _N4:
        return
    if math.cos(angle) > _N6:
        names.add("aim_right")
    elif math.cos(angle) < _N7:
        names.add("aim_left")
    if math.sin(angle) > _N8:
        names.add("aim_down")
    elif math.sin(angle) < _N9:
        names.add("aim_up")


def combat_to_buttons(action: np.ndarray) -> frozenset[str]:
    """Map a combat action onto the key set used by the Windows debug path."""
    action = np.asarray(action, dtype=np.int64).reshape(-1)
    names: set[str] = set()
    _movement_buttons(action, names)
    _aim_buttons(action, names)
    return frozenset(name for name in names if name in BUTTONS)


def _as_combat_action(
    action: object, *, allow_combat: bool = False, allow_water: bool = False
) -> np.ndarray:
    """As combat action."""
    parsed = np.asarray(action, dtype=np.int64).reshape(-1)
    if parsed.shape != (7,) or not COMBAT_ACTION_SPACE.contains(parsed):
        msg = f"Action {action!r} is outside {COMBAT_ACTION_SPACE}"
        raise ValueError(msg)
    return clamp_combat_action(parsed, allow_combat=allow_combat, allow_water=allow_water)


class NoitaRLEnv(gym.Env):
    """
    Train on a saved course in an already running Noita RL-agent session.

    Start a new game with Mode = RL agent and a saved course selected. Keep the
    window unminimized and disable pause on loss of focus. Only one environment
    may control a game. reset(options={"room": N}) selects a 1-based course room;
    otherwise resets advance after success and retry after failure. The last room
    wraps to room 1. A reset during an unfinished attempt retries that room.
    The constructor's room is the starting room, not a fixed training target.

    Observations are a Dict. Actions are the 7-head combat MultiDiscrete.
    action_repeat targets game frames, not captures. The game
    runs during Python computation: exact timing and deterministic resets are not
    available. seed seeds Gym's RNG only, not the running Noita simulation.
    """

    metadata = {"render_modes": []}  # noqa: RUF012
    realtime = True  # the game keeps running while Python computes (see training.Trainer)

    def __init__(
        self,
        *,
        room: int = 1,
        settings: Settings | None = None,
        auto_launch: bool = False,
        allow_combat: bool = False,
        allow_water: bool = False,
    ) -> None:
        """Init ."""
        super().__init__()
        self.settings = settings or Settings()
        self._validate_room(room)
        if self.settings.action_repeat < 1:
            msg = "action_repeat must be at least one game frame"
            raise ValueError(msg)
        if self.settings.step_timeout_s <= 0 or self.settings.frame_wait_s <= 0:
            msg = "step_timeout_s and frame_wait_s must be positive"
            raise ValueError(msg)
        self.room = room
        self.completed_courses = 0
        self.allow_combat = allow_combat
        self.allow_water = allow_water
        self.action_space = COMBAT_ACTION_SPACE
        self.observation_space = observation_space()
        self._auto_launch = auto_launch
        self._process = None
        self._capture = None
        self._input: WindowInput | None = None
        self._window = None
        self._hint = None
        self._packet: AgentPacket | None = None
        self._queued: list[AgentPacket | BaseException] = []
        self._assume_connected = False
        self._needs_reset = True

    def bind_input(self, control: WindowInput) -> None:
        """Install the keyboard sender used by reset and step."""
        self._input = control

    def assume_connected(self) -> None:
        """Skip attaching to a real window. Tests feed packets directly."""
        self._assume_connected = True

    def queue_observations(self, packets: Sequence[AgentPacket | BaseException]) -> None:
        """Return these packets, in order, from the next frame reads."""
        self._queued.extend(packets)

    @property
    def last_packet(self) -> AgentPacket:
        """Return the packet from the latest reset or step."""
        if self._packet is None:
            msg = "Call reset() before reading the latest packet."
            raise RuntimeError(msg)
        return self._packet

    @staticmethod
    def _validate_room(room: int) -> None:
        """Validate room."""
        if (
            isinstance(room, bool)
            or not isinstance(room, (int, np.integer))
            or not 1 <= room <= _N10
        ):
            msg = "room must be a 1-based course room number (1..999)"
            raise ValueError(msg)

    def _connect(self) -> None:
        """Attach to a running Noita window."""
        if self._assume_connected:
            return
        # Windows-only modules stay inside this method so macOS tests can import the env.
        from noita_rl.platform.windows.capture import PrintWindowCapture  # noqa: PLC0415
        from noita_rl.platform.windows.input import NoitaWindowInput  # noqa: PLC0415
        from noita_rl.platform.windows.process import (  # noqa: PLC0415
            WindowsProcessController,
            make_dpi_aware,
        )

        make_dpi_aware()
        if self._input is not None:
            self._input.release_all()
        if self._process is None:
            self._process = WindowsProcessController(str(self.settings.noita_exe), [])
        window = self._process.find_window(self.settings.window_title)
        if window is None:
            if not self._auto_launch:
                msg = "Start Noita in RL agent mode with a saved course before reset()."
                raise RuntimeError(msg)
            if not self._process.is_running():
                self._process.launch()
            window = self._process.wait_for_window(
                self.settings.window_title, self.settings.launch_timeout_s
            )
        self._window = window
        self._input = NoitaWindowInput(window.hwnd)
        self._capture = PrintWindowCapture()
        self._hint = None

    def _read_packet(self) -> AgentPacket:
        """Read the next telemetry packet from the window or a queued test frame."""
        if self._queued:
            item = self._queued.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        from noita_rl.platform.windows.process import client_area  # noqa: PLC0415

        capture, window = self._capture, self._window
        if capture is None or window is None:
            msg = "Call reset() before reading a frame."
            raise RuntimeError(msg)
        pixels = capture.capture(client_area(window.hwnd))
        packet, self._hint = decode_agent_strip(pixels, self._hint)
        return packet

    def _wait_packet(self, accept: Callable[[AgentPacket], bool], deadline: float) -> AgentPacket:
        """Wait packet."""
        error = None
        while time.monotonic() < deadline:
            try:
                packet = self._read_packet()
            except ValueError as exc:
                error = exc
            else:
                if accept(packet):
                    return packet
            time.sleep(min(self.settings.frame_wait_s, 0.01))
        msg = (
            "No matching course telemetry arrived. Check RL agent mode, an unminimized "
            "window, and pause-on-unfocus disabled."
        )
        raise TimeoutError(msg) from error

    def _info(self, packet: AgentPacket, elapsed_frames: int = 0) -> dict[str, Any]:
        """Info."""
        return {
            "frame": packet.frame,
            "episode_id": packet.episode,
            "room": packet.room_index,
            "attempt": packet.attempt,
            "steps": packet.steps,
            "max_steps": packet.max_steps,
            "episode_return": packet.episode_return,
            "elapsed_frames": elapsed_frames,
            "is_success": packet.terminal and packet.reason == Reason.SUCCESS,
            "reason": packet.reason.name.lower(),
            "telemetry": packet,
            "room_count": packet.room_count,
            "completed_courses": self.completed_courses,
            "course_complete": packet.terminal
            and packet.reason == Reason.SUCCESS
            and packet.room_index == packet.room_count,
        }

    def _require_room(self, room: int, before: AgentPacket) -> None:
        """Reject a room number the loaded course does not contain."""
        if room > before.room_count:
            msg = f"Course has {before.room_count} rooms; requested room {room}"
            raise ValueError(msg)
        if self._input is None:
            msg = "Noita input is not connected."
            raise RuntimeError(msg)

    def _reset_ack(self, before: AgentPacket, room: int) -> Callable[[AgentPacket], bool]:
        """Accept the packet that acknowledges a room command."""

        def accept(packet: AgentPacket) -> bool:
            return (
                packet.cmd_seq == (before.cmd_seq + 1) % 256
                and packet.episode != before.episode
                and packet.room_index == room
                and not packet.terminal
            )

        return accept

    def _frame_ready(self, previous: AgentPacket, packet: AgentPacket) -> bool:
        """Accept the next decision frame, or fail if the episode changed first."""
        if packet.episode != previous.episode or packet.cmd_seq != previous.cmd_seq:
            msg = (
                "Noita changed episodes before Python captured the ending. "
                "The transition cannot be recovered; call reset(). "
                "Keep training updates short enough to observe the 30-frame terminal hold."
            )
            raise RuntimeError(msg)
        return packet.frame > previous.frame and (
            packet.terminal or packet.frame - previous.frame >= self.settings.action_repeat
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObservationDict, InfoDict]:
        """Reset."""
        super().reset(seed=seed)
        room = (options or {}).get("room", self.room)
        self._validate_room(room)
        self._needs_reset = True
        try:
            self._connect()
            before = self._wait_packet(
                lambda _packet: True, time.monotonic() + self.settings.step_timeout_s
            )
            self._require_room(room, before)
        except Exception:
            if self._input is not None:
                self._input.release_all()
            raise
        return self._finish_reset(room, before)

    def _finish_reset(self, room: int, before: AgentPacket) -> tuple[ObservationDict, InfoDict]:
        """Send the room command and wait for the matching episode."""
        control = self._input
        if control is None:
            msg = "Noita input is not connected."
            raise RuntimeError(msg)
        try:
            control.send_agent_command(int(room))
            packet = self._wait_packet(
                self._reset_ack(before, room), time.monotonic() + self.settings.step_timeout_s
            )
        except Exception:
            control.release_all()
            raise
        self._packet = packet
        self.room = room
        self._needs_reset = False
        return observation_dict(packet), self._info(packet)

    def step(self, action: object) -> StepResult:
        """Step."""
        if self._needs_reset:
            msg = "Call reset() before stepping or after an episode ends/errors."
            raise gym.error.ResetNeeded(msg)
        action = _as_combat_action(
            action, allow_combat=self.allow_combat, allow_water=self.allow_water
        )
        previous = self._packet
        control = self._input
        if previous is None or control is None:
            msg = "Call reset() before stepping or after an episode ends/errors."
            raise gym.error.ResetNeeded(msg)
        try:
            control.hold(combat_to_buttons(action))
            packet = self._wait_packet(
                lambda seen: self._frame_ready(previous, seen),
                time.monotonic() + self.settings.step_timeout_s,
            )
            # Stop inputs during policy inference/updates and on all terminal paths.
            control.release_all()
        except Exception:
            self._needs_reset = True
            control.release_all()
            raise
        return self._transition(previous, packet)

    def _transition(self, previous: AgentPacket, packet: AgentPacket) -> StepResult:
        """Return the Gym step between two packets of the same episode."""
        reward = float(packet.episode_return - previous.episode_return)
        truncated = bool(packet.terminal and packet.reason == Reason.TIMEOUT)
        terminated = bool(packet.terminal and not truncated)
        self._packet = packet
        self._needs_reset = packet.terminal
        # Update the target only from an ending actually returned to the learner.
        # The game may auto-advance while PPO computes; reset must not advance twice.
        if packet.terminal and packet.reason == Reason.SUCCESS:
            self.room = packet.room_index % packet.room_count + 1
            if packet.room_index == packet.room_count:
                self.completed_courses += 1
        else:
            self.room = packet.room_index
        return (
            observation_dict(packet),
            reward,
            terminated,
            truncated,
            self._info(packet, packet.frame - previous.frame),
        )

    def close(self) -> None:
        # Leave the user's game open; no process restart is needed for training.
        """Close."""
        self._needs_reset = True
        if self._input is not None:
            self._input.release_all()
        self._input = None
        self._window = None
        self._packet = None


class HeadlessNoitaEnv(NoitaRLEnv):
    """
    A Noita instance this env launches and owns (Linux: Wine + Xvfb), in lockstep.

    The game waits for every action (noita_rl.channel.FileChannel), so the env is not
    real time: slow updates, other envs in a VecEnv and Python pauses cost nothing but
    wall-clock time. Same observations, actions, rewards and course progression as
    NoitaRLEnv. If the game stops answering (a Wine crash), the instance is restarted
    and the episode is returned as truncated, so one crash doesn't end a long run.
    """

    realtime = False

    def __init__(  # noqa: PLR0913
        self,
        *,
        game_dir: str | Path,
        workdir: str | Path,
        rooms: Sequence[str] = ("flat", "step"),
        room: int = 1,
        action_repeat: int = 4,
        allow_combat: bool = False,
        allow_water: bool = False,
        render_threads: int = 2,
        overlay: bool = False,
        step_timeout_s: float = 60.0,
        launch_timeout_s: float = 180.0,
        max_restarts: int = 20,
        instance: GameProcess | None = None,
    ) -> None:
        """Init ."""
        super().__init__(
            room=room,
            settings=Settings(action_repeat=action_repeat),
            allow_combat=allow_combat,
            allow_water=allow_water,
        )
        if not rooms:
            msg = "rooms: give at least one course room"
            raise ValueError(msg)
        if instance is None:
            instance = _make_instance(
                Path(game_dir),
                Path(workdir),
                list(rooms),
                render_threads=render_threads,
                overlay=overlay,
            )
        self.instance: GameProcess = instance
        self.step_timeout_s = step_timeout_s
        self.launch_timeout_s = launch_timeout_s
        self.max_restarts = max_restarts
        self.restarts = 0
        self.channel = None

    def _alive(self) -> bool:
        """Alive."""
        return self.instance.running()

    def _attach(self, *, restart: bool) -> None:
        """(Re)start the game and attach to it, retrying a failed start."""
        self.channel = None
        while True:
            if restart:
                self.restarts += 1
                if self.restarts > self.max_restarts:
                    msg = (
                        f"Noita crashed {self.restarts} times in {self.instance.workdir}; giving up"
                    )
                    raise RuntimeError(msg)
                self.instance.restart()
            else:
                self.instance.start()
            channel = FileChannel(self.instance.channel_dir)
            try:
                channel.sync(self.launch_timeout_s, alive=self._alive)
            except TimeoutError:
                restart = True
                continue
            self.channel = channel
            return

    def _act(self, action: np.ndarray, command: int, repeat: int) -> AgentPacket:
        """Send one action and return the packet the game answers with."""
        channel = self.channel
        if channel is None:
            msg = "Headless Noita is not connected."
            raise RuntimeError(msg)
        return channel.act(action, command, repeat, self.step_timeout_s, alive=self._alive)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObservationDict, InfoDict]:
        """Reset."""
        gym.Env.reset(self, seed=seed)
        room = (options or {}).get("room", self.room)
        self._validate_room(room)
        self._needs_reset = True
        neutral = combat_action_neutral()
        for _ in range(3):  # a crash during the reset gets a restart and another try
            try:
                if self.channel is None:
                    self._attach(restart=False)
                elif not self._alive():
                    self._attach(restart=True)
                channel = self.channel
                if channel is None:
                    msg = "Headless Noita is not connected."
                    raise RuntimeError(msg)
                before = channel.read(channel.seq, self.step_timeout_s, alive=self._alive)[1]
                if room > before.room_count:
                    msg = f"Course has {before.room_count} rooms; requested room {room}"
                    raise ValueError(msg)
                packet = self._act(neutral, room, 1)
                # The command takes effect on the next frame; step single frames until it has.
                for _ in range(10):
                    if (
                        packet.episode != before.episode
                        and packet.room_index == room
                        and not packet.terminal
                    ):
                        break
                    packet = self._act(neutral, NO_COMMAND, 1)
                else:
                    msg = (
                        f"Noita did not start room {room} (last packet: room "
                        f"{packet.room_index}, episode {packet.episode})"
                    )
                    raise RuntimeError(msg)
            except TimeoutError:
                self._attach(restart=True)
                continue
            self._packet, self.room, self._needs_reset = packet, room, False
            return observation_dict(packet), self._info(packet)
        msg = f"Could not reset Noita in {self.instance.workdir}"
        raise RuntimeError(msg)

    def _cut_short(self, previous: AgentPacket, reason: str) -> StepResult:
        """End the episode early after a crash or a missed observation."""
        self._needs_reset = True
        info = self._info(previous)
        info.update(reason=reason, is_success=False, course_complete=False)
        return observation_dict(previous), 0.0, False, True, info

    def step(self, action: object) -> StepResult:
        """Step."""
        if self._needs_reset:
            msg = "Call reset() before stepping or after an episode ends/errors."
            raise gym.error.ResetNeeded(msg)
        action = _as_combat_action(
            action, allow_combat=self.allow_combat, allow_water=self.allow_water
        )
        previous = self._packet
        if previous is None:
            msg = "Call reset() before stepping or after an episode ends/errors."
            raise gym.error.ResetNeeded(msg)
        try:
            packet = self._act(action, NO_COMMAND, self.settings.action_repeat)
        except TimeoutError:
            # The game died or stopped answering: restart it and end this episode as cut short.
            self._attach(restart=True)
            return self._cut_short(previous, "crash")
        if packet.episode != previous.episode:
            # Only possible if the game stopped waiting for us (its own timeout): cut the
            # episode rather than return a transition across two attempts.
            return self._cut_short(previous, "desync")
        echo = np.array(
            [
                packet.echo_move,
                packet.echo_vert,
                packet.echo_aim_bin,
                packet.echo_aim_r,
                packet.echo_fire,
                packet.echo_alt,
                packet.echo_wand,
            ],
            dtype=np.int64,
        )
        if not np.array_equal(echo, action):
            return self._cut_short(previous, "echo_mismatch")
        return self._transition(previous, packet)

    def close(self) -> None:
        """Close."""
        self._needs_reset = True
        self.channel = None
        self.instance.close()


def _make_instance(
    game_dir: Path,
    workdir: Path,
    rooms: Sequence[str],
    *,
    render_threads: int,
    overlay: bool,
) -> GameProcess:
    """
    Launch the platform-specific headless game.

    Linux and macOS runners import POSIX-only modules such as fcntl. Those
    imports stay inside this function so Windows can import the env.
    """
    if sys.platform == "darwin":
        from noita_rl.platform.darwin.instance import DarwinNoitaInstance  # noqa: PLC0415

        return DarwinNoitaInstance(game_dir, workdir, rooms, overlay=overlay)
    if sys.platform == "linux":
        from noita_rl.platform.linux.instance import NoitaInstance  # noqa: PLC0415

        return NoitaInstance(
            game_dir,
            workdir,
            rooms,
            render_threads=render_threads,
            overlay=overlay,
        )
    message = "Headless Noita instances run on Linux and macOS"
    raise RuntimeError(message)
