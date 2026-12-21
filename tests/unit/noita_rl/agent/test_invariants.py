# Copyright 2026 the Noita RL contributors.
"""Static invariants for the agent package."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from .support import check, same

_ROOT = Path(__file__).resolve().parents[4] / "src" / "noita_rl" / "agent"
_TESTS = Path(__file__).resolve().parent
_VERSION = re.compile(r"\bv[45]\b")
_FORBIDDEN = ("noita_rl.environment.noita", "mlflow", "stable_baselines3")


def _compact(name: str) -> str:
    return name.replace("_", "").lower()


def _modules(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.append(node.module)
    return found


def _forbidden(module: str) -> bool:
    return any(module == name or module.startswith(f"{name}.") for name in _FORBIDDEN)


def _uses_any(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "Any":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "Any":
            return True
        if isinstance(node, ast.ImportFrom) and any(alias.name == "Any" for alias in node.names):
            return True
    return False


def _public_classes(tree: ast.AST) -> list[str]:
    if not isinstance(tree, ast.Module):
        return []
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    ]


class TestInvariants:
    """The agent package stays minimal and isolated."""

    def test_package_init_is_empty(self) -> None:
        """``__init__.py`` is a zero-byte file."""
        init = _ROOT / "__init__.py"
        same(init.stat().st_size, 0)
        same(init.read_bytes(), b"")

    def test_sources_have_one_public_class_and_legal_imports(self) -> None:
        """Each module is public, typed, and free of forbidden imports."""
        sources = sorted(path for path in _ROOT.glob("*.py"))
        check(bool(sources), "expected agent modules")
        for path in sources:
            text = path.read_text(encoding="utf-8")
            check(not path.stem.startswith("_") or path.name == "__init__.py", path.name)
            check("# noqa" not in text, path.name)
            check("# type: ignore" not in text, path.name)
            check(_VERSION.search(text) is None, path.name)
            if path.name == "__init__.py":
                continue
            tree = ast.parse(text)
            check(not _uses_any(tree), path.name)
            classes = _public_classes(tree)
            check(len(classes) <= 1, path.name)
            if len(classes) == 1:
                same(_compact(path.stem), _compact(classes[0]))
            for module in _modules(tree):
                check(not _forbidden(module), module)
            mirror = _TESTS / f"test_{path.name}"
            check(mirror.is_file(), mirror.name)
