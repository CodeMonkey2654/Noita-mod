# Copyright 2026 the Noita RL contributors.
"""Execute train.sbatch's bash logic and load its environment into Settings."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tests.unit.noita_rl.evaluation.cases import check

# System32 bash.exe on Windows is the WSL launcher, not a native POSIX bash.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="train.sbatch needs native POSIX bash; Windows System32 bash.exe is WSL",
)

_ROOT = Path(__file__).resolve().parents[4]
_SCRIPT = _ROOT / "linux" / "rosie" / "train.sbatch"
_BASH = shutil.which("bash")
_REJECTED = ("0", "08", "65", "abc")
_MIN_ENVS = 1
_MAX_ENVS = 64
_SEED = "7"
_REJECT_CODE = 2
_PROBE = """
from noita_rl.settings import Settings
settings = Settings()
print(settings.environment.kind)
print(settings.environment.n_envs)
print(settings.environment.channel_dir)
print(settings.agent.device)
print(settings.run.seed)
"""


def _bash_path() -> str:
    if _BASH is None:
        message = "bash is required"
        raise RuntimeError(message)
    return _BASH


def _environment(root: Path, **extra: str) -> dict[str, str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", str(root)),
        "USER": os.environ.get("USER", "tester"),
        "SCRATCH": str(root / "scratch"),
        "CHANNEL_ROOT": str(root / "shm"),
    }
    env.update(extra)
    return env


def _run(env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [_bash_path(), str(_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def _sections(log: Path) -> tuple[set[str], dict[str, str]]:
    text = log.read_text(encoding="utf-8")
    head, env_text = text.split("#env\n", 1)
    names = {line for line in head.splitlines() if line and line != "#dirs"}
    assignments: dict[str, str] = {}
    for line in env_text.splitlines():
        if line:
            key, value = line.split("=", 1)
            assignments[key] = value
    return names, assignments


class TestTrainSbatch:
    """NUM_ENVS, the tmpfs slots, the EXIT trap, and the Settings env contract."""

    def test_rejected_counts_delete_both_trees(self, tmp_path: Path) -> None:
        """0, a leading zero, 65, and a word exit 2 and still run the trap."""
        for value in _REJECTED:
            root = tmp_path / f"bad-{value}"
            scratch = root / "scratch"
            channel = root / "shm"
            scratch.mkdir(parents=True)
            channel.mkdir()
            (scratch / "marker").write_text("x", encoding="utf-8")
            (channel / "marker").write_text("x", encoding="utf-8")
            completed = _run(_environment(root, NUM_ENVS=value))
            check(completed.stderr, condition=(completed.returncode == _REJECT_CODE))
            check("expected", condition=("NUM_ENVS" in completed.stderr))
            check("expected", condition=(not scratch.exists()))
            check("expected", condition=(not channel.exists()))

    def test_counts_create_both_slots_and_the_trap_deletes_them(self, tmp_path: Path) -> None:
        """Every legal count creates env_i and noita_rl_env_i, then removes them."""
        for count in range(_MIN_ENVS, _MAX_ENVS + 1):
            root = tmp_path / f"n{count}"
            root.mkdir()
            log = root / "dry.txt"
            completed = _run(
                _environment(
                    root,
                    NUM_ENVS=str(count),
                    NOITA_RL_DRY_RUN="1",
                    NOITA_RL_DRY_RUN_LOG=str(log),
                ),
            )
            check(completed.stderr, condition=(completed.returncode == 0))
            check("expected", condition=(not (root / "scratch").exists()))
            check("expected", condition=(not (root / "shm").exists()))
            names, _assignments = _sections(log)
            expected = {f"env_{index}" for index in range(count)}
            expected.update(f"noita_rl_env_{index}" for index in range(count))
            check(str(sorted(names ^ expected)), condition=(names == expected))

    def test_exported_variables_load_in_settings(self, tmp_path: Path) -> None:
        """The container environment is exactly what Settings accepts."""
        root = tmp_path / "settings"
        root.mkdir()
        log = root / "dry.txt"
        channel = root / "shm"
        completed = _run(
            _environment(
                root,
                NUM_ENVS="64",
                RUN__SEED=_SEED,
                NOITA_RL_DRY_RUN="1",
                NOITA_RL_DRY_RUN_LOG=str(log),
                ENVIRONMENT__NOITA__PLATFORM="linux",
                ENCODER__WIDTH="32",
            ),
        )
        check(completed.stderr, condition=(completed.returncode == 0))
        _names, assignments = _sections(log)
        check("expected", condition=("ENVIRONMENT__NOITA__PLATFORM" not in assignments))
        check("expected", condition=("ENCODER__WIDTH" not in assignments))
        check("expected", condition=(assignments["ENVIRONMENT__KIND"] == "noita"))
        check("expected", condition=(assignments["ENVIRONMENT__N_ENVS"] == "64"))
        check("expected", condition=(assignments["ENVIRONMENT__CHANNEL_DIR"] == str(channel)))
        check("expected", condition=(assignments["RUN__SEED"] == _SEED))
        check("expected", condition=(assignments["HOME"] == "/scratch/home"))
        check("expected", condition=(not channel.exists()))
        loaded = _load(assignments)
        expected = "\n".join(["noita", "64", str(channel), "cpu", _SEED])
        check(loaded, condition=(loaded == expected))


def _load(assignments: dict[str, str]) -> str:
    child = {"PATH": os.environ["PATH"], "PYTHONPATH": str(_ROOT / "src")}
    child.update(assignments)
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _PROBE],
        check=False,
        capture_output=True,
        text=True,
        env=child,
    )
    detail = completed.stderr or completed.stdout
    check(detail, condition=(completed.returncode == 0))
    return completed.stdout.strip()
