# Copyright 2026 the Noita RL contributors.
"""
Decode the telemetry strip from an X display and report game FPS.

PYTHONPATH=src python3 linux/probe.py :1 [seconds]
"""

import sys
import time

import numpy as np
from Xlib import X, display  # ty: ignore[import-not-found]

from noita_rl.telemetry.agent_packet import decode_agent_strip

_N1 = 2

d = display.Display(sys.argv[1])
root = d.screen().root
seconds = float(sys.argv[2]) if len(sys.argv) > _N1 else 5.0


def grab(w: int | None = None, h: int = 80) -> np.ndarray:
    """Grab."""
    width = min(1280, root.get_geometry().width) if w is None else w
    raw = root.get_image(0, 0, width, h, X.ZPixmap, 0xFFFFFFFF)
    return np.frombuffer(raw.data, np.uint8).reshape(h, width, 4)[:, :, 2::-1]


hint = None
first: tuple[float, object] | None = None
last: tuple[float, object] | None = None
reads, errors = 0, 0
t0 = time.monotonic()
while time.monotonic() - t0 < seconds:
    t = time.perf_counter()
    try:
        packet, hint = decode_agent_strip(grab(), hint)
    except ValueError as e:
        errors += 1
        err = e
        continue
    reads += 1
    first = first or (time.monotonic(), packet)
    last = (time.monotonic(), packet)
    grab_ms = (time.perf_counter() - t) * 1000
if first is None or last is None:
    sys.exit(f"no packet decoded ({errors} errors): {err}")
(ta, a), (tb, b) = first, last
p = b
