"""Griffe extension to statically resolve ``lazy_loader.attach`` exports.

``sleap_io/__init__.py`` uses ``lazy_loader.attach`` for fast package imports.
Using Griffe's global ``force_inspection: true`` works around lazy loading,
but forces runtime inspection on every submodule, causing mkdocstrings to
duplicate imported model classes and their source code onto every submodule
reference page (bloating each docs build by ~10x).

This extension parses the ``lazy.attach(...)`` call in ``sleap_io/__init__.py``
statically via AST and registers proper Griffe ``Alias`` entries and
``exports`` on the root ``sleap_io`` package so that static AST analysis works
everywhere without ``force_inspection: true``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import griffe


def _parse_lazy_attach(init_path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Extract ``submodules`` and ``submod_attrs`` from a ``lazy.attach`` call."""
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_attach = (isinstance(func, ast.Attribute) and func.attr == "attach") or (
            isinstance(func, ast.Name) and func.id == "attach"
        )
        if not is_attach:
            continue
        submodules: list[str] = []
        submod_attrs: dict[str, list[str]] = {}
        for kw in node.keywords:
            if kw.arg == "submodules":
                submodules = ast.literal_eval(kw.value)
            elif kw.arg == "submod_attrs":
                submod_attrs = ast.literal_eval(kw.value)
        if submodules or submod_attrs:
            return submodules, submod_attrs
    return [], {}


class LazyLoaderExtension(griffe.Extension):
    """Register ``sleap_io`` lazy-loaded re-exports as static Griffe aliases."""

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        """Populate aliases and exports on the root ``sleap_io`` package."""
        if pkg.name != "sleap_io":
            return

        # Register module-level __getattr__ attribute CENTROID_SKELETON statically
        # so the top-level alias sleap_io.CENTROID_SKELETON resolves cleanly.
        try:
            centroid_mod = pkg["model.centroid"]
        except KeyError:
            centroid_mod = None
        if centroid_mod is not None and "CENTROID_SKELETON" not in centroid_mod.members:
            attr = griffe.Attribute(
                "CENTROID_SKELETON",
                annotation="Skeleton",
                parent=centroid_mod,
            )
            attr.docstring = griffe.Docstring(
                "Lazily initialized shared single-node ``Skeleton(['centroid'])`` "
                "instance (backwards-compatible alias for "
                ":func:`get_centroid_skeleton`).",
                parent=attr,
            )
            centroid_mod.members["CENTROID_SKELETON"] = attr

        filepath = pkg.filepath
        if not isinstance(filepath, Path) or not filepath.is_file():
            return

        submodules, submod_attrs = _parse_lazy_attach(filepath)
        if not submodules and not submod_attrs:
            return

        exports: list[str] = ["__version__", *submodules]
        for submod, attrs in submod_attrs.items():
            for attr_name in attrs:
                exports.append(attr_name)
                if attr_name not in pkg.members:
                    pkg.members[attr_name] = griffe.Alias(
                        attr_name,
                        f"sleap_io.{submod}.{attr_name}",
                        parent=pkg,
                    )

        pkg.exports = exports
