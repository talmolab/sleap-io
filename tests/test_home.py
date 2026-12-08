"""Tests for the shared per-user SLEAP folder layout (`sleap_io.home`)."""

import re
from pathlib import Path

import pytest

import sleap_io as sio
from sleap_io import home

DOCS_PAGE = Path(__file__).resolve().parents[1] / "docs" / "sleap-home.md"


def test_root_defaults_to_dot_sleap_in_home(tmp_path):
    assert home.sleap_home(home=tmp_path, env={}) == tmp_path / ".sleap"


def test_root_env_override(tmp_path):
    env = {"SLEAP_HOME": str(tmp_path / "elsewhere")}
    assert home.sleap_home(home=tmp_path, env=env) == tmp_path / "elsewhere"


def test_blank_root_override_is_ignored(tmp_path):
    assert home.sleap_home(home=tmp_path, env={"SLEAP_HOME": "  "}) == (
        tmp_path / ".sleap"
    )


def test_root_override_expands_user():
    assert home.sleap_home(env={"SLEAP_HOME": "~/x"}) == Path.home() / "x"


def test_folder_paths(tmp_path):
    for name in home.FOLDERS:
        assert home.sleap_home_path(name, home=tmp_path, env={}) == (
            tmp_path / ".sleap" / name
        )


def test_folder_paths_follow_root_override(tmp_path):
    env = {"SLEAP_HOME": str(tmp_path / "root")}
    assert home.sleap_home_path("app", home=tmp_path, env=env) == (
        tmp_path / "root" / "app"
    )


def test_folder_override_wins_over_root_override(tmp_path):
    env = {
        "SLEAP_HOME": str(tmp_path / "root"),
        "SLEAP_CONNECT_HOME": str(tmp_path / "connect-here"),
        "SLEAP_NN_MODEL_CACHE": str(tmp_path / "models-here"),
    }
    assert home.sleap_home_path("connect", home=tmp_path, env=env) == (
        tmp_path / "connect-here"
    )
    assert home.sleap_home_path("models", home=tmp_path, env=env) == (
        tmp_path / "models-here"
    )


def test_old_connect_override_still_works(tmp_path):
    env = {"SLEAP_RTC_HOME": str(tmp_path / "rtc")}
    assert home.sleap_home_path("connect", home=tmp_path, env=env) == tmp_path / "rtc"


def test_unknown_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown SLEAP folder"):
        home.sleap_home_path("1.6.3", home=tmp_path, env={})
    with pytest.raises(ValueError, match="Unknown SLEAP folder"):
        home.legacy_paths("prefs", home=tmp_path)


def test_resolving_creates_nothing(tmp_path):
    home.sleap_home_path("connect", home=tmp_path, env={})
    home.sensitive_paths(home=tmp_path, env={})
    assert list(tmp_path.iterdir()) == []


def test_legacy_paths(tmp_path):
    assert home.legacy_paths("connect", home=tmp_path) == [
        tmp_path / ".sleap-connect",
        tmp_path / ".sleap-rtc",
    ]
    assert home.legacy_paths("app", home=tmp_path) == [tmp_path / ".sleap-app"]
    assert home.legacy_paths("models", home=tmp_path) == []


def test_layout_names_cannot_collide_with_legacy_sleap():
    for name in home.FOLDERS:
        assert home.is_valid_folder_name(name)
        assert not home.is_legacy_sleap_name(name)


@pytest.mark.parametrize(
    "name", ["1.6.3", "1.4.1a2", "0.9", "preferences.yaml", "colors.yml"]
)
def test_legacy_sleap_names(name):
    assert home.is_legacy_sleap_name(name)
    assert not home.is_valid_folder_name(name)


@pytest.mark.parametrize("name", [".hidden", "Models", "", "a b", "-x"])
def test_invalid_folder_names(name):
    assert not home.is_valid_folder_name(name)


def test_sensitive_paths_cover_new_and_legacy_names(tmp_path):
    paths = home.sensitive_paths(home=tmp_path, env={})
    assert paths == [
        tmp_path / ".sleap" / "connect",
        tmp_path / ".sleap-connect",
        tmp_path / ".sleap-rtc",
        tmp_path / ".sleap" / "app",
        tmp_path / ".sleap-app",
    ]


def test_sensitive_paths_leave_models_and_legacy_prefs_out(tmp_path):
    paths = home.sensitive_paths(home=tmp_path, env={})
    assert tmp_path / ".sleap" not in paths
    assert tmp_path / ".sleap" / "models" not in paths


def test_sensitive_paths_follow_overrides(tmp_path):
    env = {
        "SLEAP_HOME": str(tmp_path / "root"),
        "SLEAP_CONNECT_HOME": str(tmp_path / "worker"),
    }
    paths = home.sensitive_paths(home=tmp_path, env=env)
    assert tmp_path / "worker" in paths
    assert tmp_path / "root" / "app" in paths
    # An earlier run without `SLEAP_CONNECT_HOME` may have left secrets here.
    assert tmp_path / "root" / "connect" in paths
    # The default locations stay excluded too.
    assert tmp_path / ".sleap" / "connect" in paths
    assert tmp_path / ".sleap" / "app" in paths


def test_top_level_exports():
    assert sio.sleap_home is home.sleap_home
    assert sio.sleap_home_path is home.sleap_home_path


def _docs_table() -> dict[str, str]:
    text = DOCS_PAGE.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([A-Z_]+)` \| (.+?) \|$", text, re.MULTILINE)
    return dict(rows)


def test_docs_table_matches_the_constants():
    """`docs/sleap-home.md` is the spec the other repos copy; keep it in step."""
    table = _docs_table()
    assert table["LAYOUT_VERSION"] == f"`{home.LAYOUT_VERSION}`"
    assert table["ROOT_DIR_NAME"] == f"`{home.ROOT_DIR_NAME}`"
    assert table["ROOT_ENV"] == f"`{home.ROOT_ENV}`"
    assert table["FOLDERS"] == ", ".join(
        f"`{name}` ({owner})" for name, owner in home.FOLDERS.items()
    )
    assert table["SENSITIVE_FOLDERS"] == ", ".join(
        f"`{name}`" for name in home.SENSITIVE_FOLDERS
    )
    assert table["LEGACY_DIR_NAMES"] == "; ".join(
        f"`{name}`: " + ", ".join(f"`{old}`" for old in olds)
        for name, olds in home.LEGACY_DIR_NAMES.items()
    )
    assert table["FOLDER_ENVS"] == "; ".join(
        f"`{name}`: " + ", ".join(f"`{var}`" for var in vars_)
        for name, vars_ in home.FOLDER_ENVS.items()
    )
