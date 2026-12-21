# Copyright 2026 the Noita RL contributors.
"""One command line for noita_rl_act.txt."""

from __future__ import annotations

from dataclasses import dataclass

_LIMITS = (3, 3, 24, 3, 2, 5, 5)


def _bounded(value: int, limit: int, label: str) -> None:
    if value < 0 or value >= limit:
        message = f"{label} must be in 0..{limit - 1}"
        raise ValueError(message)


@dataclass(frozen=True, slots=True, kw_only=True)
class Command:
    """Ten integers written as one ASCII line."""

    seq: int
    move: int
    vert: int
    aim_bin: int
    aim_r: int
    fire: int
    alt: int
    wand: int
    cmd: int
    repeat: int

    def __post_init__(self) -> None:
        """Reject a command the mod cannot apply."""
        if self.seq < 0 or self.repeat < 0:
            message = "seq and repeat must be non-negative"
            raise ValueError(message)
        values = (self.move, self.vert, self.aim_bin, self.aim_r, self.fire, self.alt, self.wand)
        labels = ("move", "vert", "aim_bin", "aim_r", "fire", "alt", "wand")
        for value, limit, label in zip(values, _LIMITS, labels, strict=True):
            _bounded(value, limit, label)

    def line(self) -> str:
        """Return the single ASCII line."""
        return (
            f"{self.seq} {self.move} {self.vert} {self.aim_bin} {self.aim_r} "
            f"{self.fire} {self.alt} {self.wand} {self.cmd} {self.repeat}\n"
        )

    def with_seq(self, seq: int) -> Command:
        """Return a copy tagged with the lockstep sequence."""
        return Command(
            seq=seq,
            move=self.move,
            vert=self.vert,
            aim_bin=self.aim_bin,
            aim_r=self.aim_r,
            fire=self.fire,
            alt=self.alt,
            wand=self.wand,
            cmd=self.cmd,
            repeat=self.repeat,
        )
