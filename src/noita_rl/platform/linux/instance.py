# Copyright 2026 the Noita RL contributors.
"""
Launch and own one headless Noita: Xvfb display, Wine prefix, private game directory.

    instance = NoitaInstance(game_dir, workdir / "env0", rooms)
    instance.start()            # returns once the game process is up
    ... FileChannel(instance.channel_dir) ...
    instance.close()            # kills the game, Wine and Xvfb

The Noita install (`game_dir`) is shared and may be read-only (a Singularity bind). Each
instance gets symlinks to it plus its own mods/, save00/, save_shared/ and Wine prefix, and
runs with -always_store_userdata_in_workdir, so instances never touch each other's files.
`-gamemode 4` starts the noita_rl game mode (the 5th, after Noita's four) with no clicks.

Findings this relies on (Wine 9, Mesa llvmpipe, Ubuntu 24.04):
* A Wine virtual desktop is needed: without one, a click on the window stops rendering.
* llvmpipe sizes its thread pool from the host's CPUs, not the job's: set LP_NUM_THREADS.
* Noita shows release notes unless config.xml records the current version hash, and a mod
  disclaimer unless mods_disclaimer_accepted="1"; provision() writes both.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Self

from noita_rl.provision import Room, provision

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

MOD_SOURCE = Path(__file__).resolve().parents[4] / "mod"
SKIP = {"mods", "save00", "save_shared", "logger.txt", "crashes"}
GAMEMODE_INDEX = 4  # Noita's 4 built-in modes come first


class NoitaInstance:
    """NoitaInstance."""

    def __init__(  # noqa: PLR0913
        self,
        game_dir: Path,
        workdir: Path,
        rooms: Sequence[Room | str],
        *,
        width: int = 1280,
        height: int = 720,
        internal_size: tuple[int, int] | None = None,
        render_threads: int = 2,
        overlay: bool = False,
        mod_source: Path = MOD_SOURCE,
        prefix_template: Path | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        """Init ."""
        self.game_dir = Path(game_dir)
        self.workdir = Path(workdir)
        self.rooms = list(rooms)
        self.width, self.height, self.internal_size = width, height, internal_size
        self.render_threads = render_threads
        self.overlay = overlay
        self.mod_source = Path(mod_source)
        # Shared by the instances in one workdir parent: a Wine prefix template and a staged copy
        # of the mod. A directory of our own: Wine refuses a prefix whose parent isn't ours.
        self.shared = self.workdir.parent / "noita_rl_shared"
        self.prefix_template = Path(prefix_template or self.shared / "wine_prefix_template")
        self.log = log
        self.game = self.workdir / "game"
        self.prefix = self.workdir / "prefix"
        self.display: int | None = None
        self._xvfb: subprocess.Popen | None = None
        self._wine: subprocess.Popen | None = None
        self._xvfb_log: BinaryIO | None = None
        self._noita_log: BinaryIO | None = None

    @property
    def channel_dir(self) -> Path:
        """Channel dir."""
        return self.game

    # ----- setup --------------------------------------------------------------------------

    def _wine_env(self) -> dict[str, str]:
        """Wine env."""
        env = dict(os.environ)
        env.update(
            WINEPREFIX=str(self.prefix),
            WINEARCH="win32",
            WINEDEBUG="-all",
            WINEDLLOVERRIDES="mscoree,mshtml=",
            DISPLAY=f":{self.display}",
            LIBGL_ALWAYS_SOFTWARE="1",
            GALLIUM_DRIVER="llvmpipe",
            LP_NUM_THREADS=str(self.render_threads),
        )
        return env

    def _ensure_prefix(self) -> None:
        """Create one Wine prefix template and copy it for this instance."""
        if (self.prefix / "system.reg").exists():
            return
        template = self.prefix_template
        template.parent.mkdir(parents=True, exist_ok=True)
        with (template.parent / (template.name + ".lock")).open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (template / "system.reg").exists():
                self.log(f"Creating Wine prefix template {template}")
                env = self._wine_env()
                env["WINEPREFIX"] = str(template)
                subprocess.run(
                    ["wineboot", "--init"],  # noqa: S607
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=300,
                )
                subprocess.run(
                    ["wineserver", "-w"],  # noqa: S607
                    env=env,
                    check=False,
                    timeout=120,
                )
        shutil.rmtree(self.prefix, ignore_errors=True)
        shutil.copytree(template, self.prefix, symlinks=True)

    def _staged_mod(self) -> Path:
        """
        Stage one copy of the mod in scratch.

        Many instances copying from a slow or flaky bind mount at the same moment can fail.
        """
        staged = self.shared / "mod_source"
        self.shared.mkdir(parents=True, exist_ok=True)
        with (self.shared / "mod_source.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (staged / "mod.xml").exists():
                tmp = staged.with_name("mod_source.tmp")
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(self.mod_source, tmp)
                shutil.rmtree(staged, ignore_errors=True)
                tmp.rename(staged)
        return staged

    def _build_game_dir(self) -> None:
        """Build game dir."""
        shutil.rmtree(self.game, ignore_errors=True)
        (self.game / "mods").mkdir(parents=True)
        (self.game / "crashes").mkdir()
        for entry in self.game_dir.iterdir():
            if entry.name not in SKIP:
                (self.game / entry.name).symlink_to(entry)
        mod = self.game / "mods" / "noita_rl"
        shutil.copytree(self._staged_mod(), mod)
        # The file channel needs io and ffi, which only unrestricted mods get. Only this
        # private copy asks for them; the mod in the repo stays sandboxed for Windows users.
        xml = (mod / "mod.xml").read_text(encoding="utf-8")
        unrestricted = xml.replace(
            'request_no_api_restrictions="0"', 'request_no_api_restrictions="1"'
        )
        if 'request_no_api_restrictions="1"' not in unrestricted:
            msg = f"Can't enable the file channel: no request_no_api_restrictions in {mod}"
            raise RuntimeError(msg)
        (mod / "mod.xml").write_text(unrestricted, encoding="utf-8")
        provision(
            self.game,
            self.rooms,
            overlay=self.overlay,
            width=self.width,
            height=self.height,
            internal_size=self.internal_size,
            sandbox=False,
            extra={"noita_rl.channel": "."},
        )  # the channel files live in the game dir

    def _start_xvfb(self) -> None:
        """Start xvfb."""
        read, write = os.pipe()
        self._xvfb_log = (self.workdir / "xvfb.log").open("wb")
        self._xvfb = subprocess.Popen(  # noqa: S603
            [  # noqa: S607
                "Xvfb",
                "-displayfd",
                str(write),
                "-screen",
                "0",
                f"{self.width}x{self.height}x24",
                "-nolisten",
                "tcp",
            ],
            pass_fds=(write,),
            stdout=subprocess.DEVNULL,
            stderr=self._xvfb_log,
            start_new_session=True,
            preexec_fn=_die_with_parent,  # noqa: PLW1509
        )
        os.close(write)
        with os.fdopen(read) as pipe:  # Xvfb picks a free display and reports it here
            number = pipe.readline().strip()
        if not number:
            msg = f"Xvfb did not start; see {self.workdir / 'xvfb.log'}"
            raise RuntimeError(msg)
        self.display = int(number)

    # ----- lifecycle ----------------------------------------------------------------------

    def start(self) -> None:
        """Start."""
        self.close()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._start_xvfb()
        self._ensure_prefix()
        self._build_game_dir()
        for stale in ("noita_rl_obs.bin", "noita_rl_act.txt"):
            (self.game / stale).unlink(missing_ok=True)
        command = [
            "wine",
            "explorer",
            f"/desktop=noita,{self.width}x{self.height}",
            "noita.exe",
            "-no_logo_splashes",
            "-always_store_userdata_in_workdir",
            "-gamemode",
            str(GAMEMODE_INDEX),
        ]
        self._noita_log = (self.workdir / "noita.log").open("wb")
        self._wine = subprocess.Popen(  # noqa: S603
            command,
            cwd=self.game,
            env=self._wine_env(),
            stdout=self._noita_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_die_with_parent,  # noqa: PLW1509
        )
        self.log(f"Started Noita on display :{self.display} in {self.workdir}")

    def running(self) -> bool:
        """Report whether the game process is still alive."""
        return self._wine is not None and self._wine.poll() is None

    def close(self) -> None:
        """Close."""
        if self._wine is not None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    ["wineserver", "-k"],  # noqa: S607
                    env=self._wine_env(),
                    check=False,
                    timeout=20,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            _kill_group(self._wine)
            self._wine = None
        if self._xvfb is not None:
            _kill_group(self._xvfb)
            self._xvfb = None
        self.display = None
        for handle in (self._noita_log, self._xvfb_log):
            if handle is not None:
                handle.close()
        self._noita_log = None
        self._xvfb_log = None

    def restart(self) -> None:
        """Restart."""
        self.log(f"Restarting Noita in {self.workdir}")
        self.start()

    def __enter__(self) -> Self:
        """Enter ."""
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit ."""
        self.close()


def _die_with_parent() -> None:
    """
    Ask the kernel to signal this child when its parent dies.

    A crashed trainer must not leave games and X servers running on a shared node.
    """
    pr_set_pdeathsig = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(pr_set_pdeathsig, signal.SIGKILL)


def _kill_group(process: subprocess.Popen) -> None:
    """Kill group."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 5
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
