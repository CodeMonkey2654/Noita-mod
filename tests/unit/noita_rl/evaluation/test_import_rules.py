# Copyright 2026 the Noita RL contributors.
"""Import boundaries for evaluation."""

from __future__ import annotations

import ast
from pathlib import Path

from tests.unit.noita_rl.evaluation.cases import check

_ROOT = Path(__file__).resolve().parents[4] / "src" / "noita_rl" / "evaluation"
_FORBIDDEN = ("torch", "mlflow", "noita_rl.environment.noita")


def _private(module: str) -> bool:
    return any(part.startswith("_") and not part.startswith("__") for part in module.split("."))


def _modules(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.append(node.module)
    return found


class TestImportRules:
    """Evaluation/ stays off Noita adapters, torch, and private modules."""

    def test_sources_are_public_and_allowed(self) -> None:
        """No source module imports a forbidden or underscore module."""
        sources = sorted(path for path in _ROOT.glob("*.py"))
        check("expected", condition=(len(sources) > 0))
        for path in sources:
            stem = path.stem
            check("expected", condition=(not (stem.startswith("_") and not stem.startswith("__"))))
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for module in _modules(tree):
                check("expected", condition=(not _private(module)))
                check("expected", condition=(not module.startswith(_FORBIDDEN)))
                check("expected", condition=("noita_rl.environment.noita" not in module))

    def test_every_module_has_a_mirrored_test(self) -> None:
        """Each source file other than ``__init__`` has ``test_<file>.py``."""
        tests = Path(__file__).resolve().parent
        for path in _ROOT.glob("*.py"):
            if path.name == "__init__.py":
                continue
            check("expected", condition=((tests / f"test_{path.name}").is_file()))
