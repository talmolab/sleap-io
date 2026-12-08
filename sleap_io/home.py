"""The shared per-user SLEAP folder (`~/.sleap`) and its layout.

This module is the written source of truth for where the SLEAP tools keep their
per-user state. sleap-io itself stores nothing there (its remote cache is opt-in
and lives wherever `cache_storage=` points), but it is the lowest layer of the
stack, so the layout is defined here and documented in `docs/sleap-home.md`.
sleap-connect (Python, no sleap-io dependency), sleap-app (Rust) and sleap-nn keep
hand-made copies of these constants; that page lists where.

Layout (`LAYOUT_VERSION` 1):

    ~/.sleap/            root, moved by `$SLEAP_HOME`
      <version>/         legacy SLEAP (<= 1.6): never touched by the new tools
      models/            sleap-nn model cache (not secret)
      connect/           sleap-connect worker state (sensitive)
      app/               sleap-app desktop state (sensitive)
      io/                reserved for sleap-io

Legacy SLEAP names its folders after its version (`1.6.3`), and very old
versions left loose `*.yaml` files at the top level. Every folder of the new
layout is a lowercase word that does not start with a digit, so the two can
never collide.

Attributes:
    LAYOUT_VERSION: Version of the layout described here. Bump it (and every
        copy in the other repositories) when a folder is added or renamed.
    ROOT_DIR_NAME: Name of the root folder inside the user's home folder.
    ROOT_ENV: Environment variable that moves the root folder.
    FOLDERS: Each tool folder inside the root, mapped to the tool that owns it.
    SENSITIVE_FOLDERS: Folders that hold keys, tokens or the paired-device
        list. They must be created owner-only and never be shared with a paired
        device, exposed to a job or reachable from the app's WebView.
    LEGACY_DIR_NAMES: Per-user folders each tool used before this layout, newest
        first. A tool imports the first one that is a real folder (not a link) the
        first time it runs with no override set.
    FOLDER_ENVS: Environment variables that point one folder somewhere else
        (most specific override; wins over `ROOT_ENV`), newest name first.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

LAYOUT_VERSION = 1

ROOT_DIR_NAME = ".sleap"
ROOT_ENV = "SLEAP_HOME"

FOLDERS: dict[str, str] = {
    "models": "sleap-nn",
    "connect": "sleap-connect",
    "app": "sleap-app",
    "io": "sleap-io",
}

SENSITIVE_FOLDERS: tuple[str, ...] = ("connect", "app")

LEGACY_DIR_NAMES: dict[str, tuple[str, ...]] = {
    "connect": (".sleap-connect", ".sleap-rtc"),
    "app": (".sleap-app",),
}

FOLDER_ENVS: dict[str, tuple[str, ...]] = {
    "models": ("SLEAP_NN_MODEL_CACHE",),
    "connect": ("SLEAP_CONNECT_HOME", "SLEAP_RTC_HOME"),
}

_FOLDER_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")


def is_legacy_sleap_name(name: str) -> bool:
    """Whether `name` is (or could be) a folder or file legacy SLEAP owns.

    Legacy SLEAP (<= 1.6) keeps one folder per installed version (`1.6.3`,
    `1.4.1a2`, ...) and, in its oldest releases, loose `*.yaml` files.

    Args:
        name: A name directly inside the root folder.

    Returns:
        True if the name starts with a digit or is a YAML file.
    """
    return name[:1].isdigit() or name.endswith((".yaml", ".yml"))


def is_valid_folder_name(name: str) -> bool:
    """Whether `name` may be used for a tool folder in the layout.

    Args:
        name: A proposed folder name.

    Returns:
        True for lowercase words (letters, digits, `-`, `_`) that start with a
        letter, which keeps them clear of legacy SLEAP's version folders and of
        hidden or temporary names.
    """
    return bool(_FOLDER_NAME.match(name)) and not is_legacy_sleap_name(name)


def sleap_home(
    *, home: str | os.PathLike | None = None, env: Mapping[str, str] | None = None
) -> Path:
    """The root of the shared per-user SLEAP folder.

    Args:
        home: The user's home folder. Defaults to `Path.home()`.
        env: Environment to read `$SLEAP_HOME` from. Defaults to `os.environ`.

    Returns:
        `$SLEAP_HOME` (with `~` expanded) if set and not empty, else
        `<home>/.sleap`. The folder is not created.
    """
    env = os.environ if env is None else env
    override = env.get(ROOT_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    base = Path(home) if home is not None else Path.home()
    return base / ROOT_DIR_NAME


def sleap_home_path(
    name: str,
    *,
    home: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Where one tool folder of the layout lives.

    Args:
        name: A key of `FOLDERS` (`"models"`, `"connect"`, `"app"` or `"io"`).
        home: The user's home folder. Defaults to `Path.home()`.
        env: Environment to read overrides from. Defaults to `os.environ`.

    Returns:
        The folder's own override (see `FOLDER_ENVS`) if one is set, else
        `sleap_home() / name`. The folder is not created.

    Raises:
        ValueError: If `name` is not a folder of the layout.
    """
    if name not in FOLDERS:
        raise ValueError(
            f"Unknown SLEAP folder {name!r}; expected one of {sorted(FOLDERS)}."
        )
    env = os.environ if env is None else env
    for var in FOLDER_ENVS.get(name, ()):
        override = env.get(var, "").strip()
        if override:
            return Path(override).expanduser()
    return sleap_home(home=home, env=env) / name


def legacy_paths(name: str, *, home: str | os.PathLike | None = None) -> list[Path]:
    """The per-user folders a tool used before the shared layout, newest first.

    Args:
        name: A key of `FOLDERS`.
        home: The user's home folder. Defaults to `Path.home()`.

    Returns:
        Their paths (which may not exist). Empty for folders that are new.

    Raises:
        ValueError: If `name` is not a folder of the layout.
    """
    if name not in FOLDERS:
        raise ValueError(
            f"Unknown SLEAP folder {name!r}; expected one of {sorted(FOLDERS)}."
        )
    base = Path(home) if home is not None else Path.home()
    return [base / old for old in LEGACY_DIR_NAMES.get(name, ())]


def sensitive_paths(
    *, home: str | os.PathLike | None = None, env: Mapping[str, str] | None = None
) -> list[Path]:
    """Every path that holds SLEAP secrets, for exclusion lists.

    Covers the sensitive folders where they resolve now (honoring overrides), in
    `$SLEAP_HOME` and in `~/.sleap` even when an override points elsewhere (an
    earlier run may have left secrets there), and the legacy folder names (which
    may be compatibility links to the new ones). Model caches and legacy SLEAP's
    preferences are deliberately not included: they hold nothing secret, and jobs
    on a worker read and fill the model cache.

    Args:
        home: The user's home folder. Defaults to `Path.home()`.
        env: Environment to read overrides from. Defaults to `os.environ`.

    Returns:
        Unique paths (not resolved, not required to exist), in a stable order.
    """
    base = Path(home) if home is not None else Path.home()
    out: list[Path] = []
    for name in SENSITIVE_FOLDERS:
        candidates = [
            sleap_home_path(name, home=base, env=env),
            sleap_home(home=base, env=env) / name,
            base / ROOT_DIR_NAME / name,
            *legacy_paths(name, home=base),
        ]
        for path in candidates:
            if path not in out:
                out.append(path)
    return out
