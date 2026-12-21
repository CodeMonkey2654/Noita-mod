# Copyright 2026 the Noita RL contributors.
"""
Launch one Noita under CrossOver on macOS.

Uses a dedicated ``noita_rl`` Wine prefix and never writes into an existing CrossOver
bottle (the Helldivers Steam bottle stays untouched). Install Noita (Steam app 881100)
separately and pass that game directory in. CrossOver on Apple Silicon is unreliable
with 32-bit Noita; if the process does not start, train real physics on Windows or Rosie.
The toy environment does not need this launcher.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from noita_rl.platform.linux.instance import GAMEMODE_INDEX, MOD_SOURCE, SKIP, NoitaInstance
from noita_rl.provision import provision

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

CROSSOVER_WINE = Path("/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin/wine")
CROSSOVER_WINE64 = Path("/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin/wine64")
BOTTLE_ROOT = Path.home() / "Library/Application Support/CrossOver/Bottles/noita_rl"


class DarwinNoitaInstance(NoitaInstance):
    """CrossOver-backed instance. No Xvfb: CrossOver owns the display."""

    def __init__(  # noqa: PLR0913
        self,
        game_dir: Path,
        workdir: Path,
        rooms: Sequence[str],
        *,
        overlay: bool = False,
        mod_source: Path = MOD_SOURCE,
        bottle: Path | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        """Init ."""
        super().__init__(
            game_dir,
            workdir,
            rooms,
            overlay=overlay,
            mod_source=mod_source,
            prefix_template=bottle or BOTTLE_ROOT,
            log=log,
        )
        self._wine_bin = CROSSOVER_WINE64 if CROSSOVER_WINE64.is_file() else CROSSOVER_WINE

    def _wine_env(self) -> dict[str, str]:
        """Wine env."""
        env = dict(os.environ)
        env.update(
            WINEPREFIX=str(self.prefix), WINEDEBUG="-all", WINEDLLOVERRIDES="mscoree,mshtml="
        )
        return env

    def _ensure_prefix(self) -> None:
        """Ensure prefix."""
        if (self.prefix / "system.reg").exists():
            return
        template = self.prefix_template
        template.parent.mkdir(parents=True, exist_ok=True)
        if not (template / "system.reg").exists():
            if not self._wine_bin.is_file():
                msg = (
                    f"CrossOver wine not found at {self._wine_bin}. "
                    "Install CrossOver, then install Noita (Steam 881100) and set NOITA_GAME_DIR."
                )
                raise FileNotFoundError(msg)
            self.log(f"Initializing dedicated CrossOver prefix at {template}")
            env = self._wine_env()
            env["WINEPREFIX"] = str(template)
            subprocess.run(  # noqa: S603
                [str(self._wine_bin), "wineboot", "--init"],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=300,
            )
        shutil.rmtree(self.prefix, ignore_errors=True)
        shutil.copytree(template, self.prefix, symlinks=True)

    def _build_game_dir(self) -> None:
        """Build game dir."""
        if not self.game_dir.is_dir():
            msg = (
                f"Noita is not installed at {self.game_dir}. Install Steam app 881100 into a "
                "CrossOver bottle and point NOITA_GAME_DIR at steamapps/common/Noita. "
                "The toy baseline does not need the game."
            )
            raise FileNotFoundError(msg)
        shutil.rmtree(self.game, ignore_errors=True)
        (self.game / "mods").mkdir(parents=True)
        (self.game / "crashes").mkdir()
        for entry in self.game_dir.iterdir():
            if entry.name not in SKIP:
                (self.game / entry.name).symlink_to(entry)
        mod = self.game / "mods" / "noita_rl"
        shutil.copytree(self._staged_mod(), mod)
        xml = (mod / "mod.xml").read_text(encoding="utf-8")
        unrestricted = xml.replace(
            'request_no_api_restrictions="0"', 'request_no_api_restrictions="1"'
        )
        if 'request_no_api_restrictions="1"' not in unrestricted:
            msg = f"Can't enable the file channel in {mod}"
            raise RuntimeError(msg)
        (mod / "mod.xml").write_text(unrestricted, encoding="utf-8")
        provision(
            self.game,
            self.rooms,
            overlay=self.overlay,
            width=self.width,
            height=self.height,
            sandbox=False,
            extra={"noita_rl.channel": "."},
        )

    def start(self) -> None:
        """Start."""
        if not self._wine_bin.is_file():
            msg = (
                f"CrossOver wine not found at {self._wine_bin}. "
                "Install CrossOver before noita-rl headless."
            )
            raise FileNotFoundError(msg)
        self.close()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._ensure_prefix()
        self._build_game_dir()
        for stale in ("noita_rl_obs.bin", "noita_rl_act.txt"):
            (self.game / stale).unlink(missing_ok=True)
        command = [
            str(self._wine_bin),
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
        )
        self.log(f"Started Noita under CrossOver in {self.workdir}")

    def close(self) -> None:
        """Close."""
        if self._wine is not None:
            proc = self._wine
            self._wine = None
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=15)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                proc.kill()
        self._xvfb = None
        self.display = None
        if self._noita_log is not None:
            self._noita_log.close()
            self._noita_log = None
