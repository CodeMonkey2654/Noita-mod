# Copyright 2026 the Noita RL contributors.
"""
Read Noita's save00/mod_settings.bin, where ModSettingSet() values are persisted.

Layout (worked out from real files; little-endian header, big-endian body):
    u32 compressed_size, u32 uncompressed_size, then the body, FastLZ-compressed
    unless both sizes are equal.
    body: u64 count, then per entry:
        u32 name_len, name, u32 current_type, u32 next_type, current value, next value
    value types: 0 none (no bytes), 1 bool (u32), 2 number (f64), 3 string (u32 len + bytes)
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

_N7 = 3
_N6 = 2
_N5 = 2
_N4 = 255
_N3 = 255
_N2 = 6
_N1 = 32

Value = bool | float | str | None


def default_mod_settings_path() -> Path:
    """Default mod settings path."""
    base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")).parent
    return base / "LocalLow" / "Nolla_Games_Noita" / "save00" / "mod_settings.bin"


def _fastlz_match(out: bytearray, data: bytes, ip: int, ctrl: int, level: int) -> int:
    """Copy one FastLZ back-reference and return the next input offset."""
    length = (ctrl >> 5) - 1
    ofs = (ctrl & 31) << 8
    ref = len(out) - ofs - 1
    if length == _N2:
        if level == 1:
            length += data[ip]
            ip += 1
        else:
            while True:
                code = data[ip]
                ip += 1
                length += code
                if code != _N3:
                    break
    code = data[ip]
    ip += 1
    ref -= code
    if level == _N5 and code == _N4 and ofs == 31 << 8:  # far match: 16-bit distance
        ref = len(out) - ((data[ip] << 8) + data[ip + 1]) - 8191 - 1
        ip += 2
    if ref < 0:
        msg = "Corrupt FastLZ stream (reference before start)"
        raise ValueError(msg)
    for i in range(length + 3):  # byte by byte: matches may overlap
        out.append(out[ref + i])
    return ip


def fastlz_decompress(data: bytes, expected_size: int) -> bytes:
    # FastLZ picks level 2 for inputs over 64 KiB, e.g. once many rooms are exported.
    """Fastlz decompress."""
    level = (data[0] >> 5) + 1
    if level not in (1, 2):
        msg = f"Unsupported FastLZ level {level}"
        raise ValueError(msg)
    out = bytearray()
    ip = 1
    ctrl = data[0] & 31
    while True:
        if ctrl >= _N1:
            ip = _fastlz_match(out, data, ip, ctrl, level)
        else:
            out += data[ip : ip + ctrl + 1]
            ip += ctrl + 1
        if ip >= len(data):
            break
        ctrl = data[ip]
        ip += 1
    if len(out) != expected_size:
        msg = f"FastLZ size mismatch: got {len(out)}, expected {expected_size}"
        raise ValueError(msg)
    return bytes(out)


def parse_mod_settings(raw: bytes) -> dict[str, Value]:
    """Return the current value of every setting the running game sees."""
    compressed, uncompressed = struct.unpack_from("<II", raw, 0)
    body = raw[8 : 8 + compressed]
    if compressed != uncompressed:
        body = fastlz_decompress(body, uncompressed)
    pos = 0

    def take(n: int) -> bytes:
        """Take."""
        nonlocal pos
        if pos + n > len(body):
            msg = "Truncated mod settings file"
            raise ValueError(msg)
        chunk = body[pos : pos + n]
        pos += n
        return chunk

    def value(kind: int) -> Value:
        """Value."""
        if kind == 0:
            return None
        if kind == 1:
            return struct.unpack(">I", take(4))[0] != 0
        if kind == _N6:
            return struct.unpack(">d", take(8))[0]
        if kind == _N7:
            (length,) = struct.unpack(">I", take(4))
            return take(length).decode("utf-8", "replace")
        msg = f"Unknown mod setting value type {kind}"
        raise ValueError(msg)

    (count,) = struct.unpack(">Q", take(8))
    settings: dict[str, Value] = {}
    for _ in range(count):
        (name_len,) = struct.unpack(">I", take(4))
        name = take(name_len).decode("utf-8", "replace")
        current_type, next_type = struct.unpack(">II", take(8))
        settings[name] = value(current_type)
        value(next_type)
    return settings


def read_mod_settings(path: Path | None = None) -> dict[str, Value]:
    """Read mod settings."""
    return parse_mod_settings((path or default_mod_settings_path()).read_bytes())


def encode_mod_settings(settings: dict[str, Value]) -> bytes:
    """
    Build a mod_settings.bin with each value as both the current and the next value.

    The body is stored as FastLZ literal runs (see fastlz_literals).
    Setting both values matters: on a new game, Noita copies a setting's next value
    into its current one (MOD_SETTING_SCOPE_NEW_GAME).
    """

    def value(v: Value) -> tuple[int, bytes]:
        """Value."""
        if v is None:
            return 0, b""
        if isinstance(v, bool):
            return 1, struct.pack(">I", int(v))
        if isinstance(v, (int, float)):
            return 2, struct.pack(">d", float(v))
        data = str(v).encode("utf-8")
        return 3, struct.pack(">I", len(data)) + data

    body = bytearray(struct.pack(">Q", len(settings)))
    for name, v in settings.items():
        encoded = name.encode("utf-8")
        kind, data = value(v)
        body += (
            struct.pack(">I", len(encoded)) + encoded + struct.pack(">II", kind, kind) + data + data
        )
    packed = fastlz_literals(bytes(body))
    return struct.pack("<II", len(packed), len(body)) + packed


def fastlz_literals(data: bytes) -> bytes:
    """
    Build a valid FastLZ level-1 stream made only of literal runs.

    Noita ignores a mod_settings.bin whose body is stored uncompressed, and a stream of
    literal runs (a control byte n < 32, then n + 1 bytes) is the simplest one it accepts.
    """
    out = bytearray()
    for start in range(0, len(data), 32):
        chunk = data[start : start + 32]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)


def write_mod_settings(path: Path, settings: dict[str, Value]) -> None:
    """Write mod settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_mod_settings(settings))
