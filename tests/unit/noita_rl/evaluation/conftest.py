# Copyright 2026 the Noita RL contributors.
"""Point this package at the source modules pytest would otherwise shadow."""

from __future__ import annotations

import sys
from pathlib import Path

_PACKAGE = __package__
if _PACKAGE is None:
    message = "evaluation tests must be imported as a package"
    raise ImportError(message)
_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_module = sys.modules[_PACKAGE]
_source = _ROOT / "src" / "noita_rl" / "evaluation"
if str(_source) not in _module.__path__:
    _module.__path__.append(str(_source))
