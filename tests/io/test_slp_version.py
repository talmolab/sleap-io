"""Tests for the SLP layout a save writes (`slp_version`) and the shared save options.

By default a save writes the 2.x layout that sleap-io < 0.10 and SLEAP can open,
unless the labels were loaded from a format 3.0 file or hold content only format
3.0 can store. The layout is decided once per save, and once for files written
together.
"""

from __future__ import annotations

import os
import re
import warnings

import click
import h5py
import numpy as np
import pytest
from click.testing import CliRunner

import sleap_io as sio
from sleap_io import (
    Instance,
    LabeledFrame,
    Labels,
    LabelsSet,
    PredictedInstance,
    Skeleton,
    Video,
    load_slp,
    save_slp,
)
from sleap_io.codecs.dictionary import from_dict, to_dict
from sleap_io.io.cli import SLP_SAVE_OPTION_NAMES, cli
from sleap_io.io.format_defaults import V3_DEFAULTS_ENV
from sleap_io.io.slp import (
    LabelImageWriter,
    SlpLayoutWarning,
    merge_label_images,
    resolve_slp_version,
)
from sleap_io.model.instance import PointState
from sleap_io.model.label_image import UserLabelImage


def _plain(output: str) -> str:
    """Return command output without colours, box lines or line wrapping."""
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    output = re.sub(r"[│╭╮╰╯─]", " ", output)
    return " ".join(output.split())


def _format_id(path) -> float:
    with h5py.File(path, "r") as f:
        return float(f["metadata"].attrs["format_id"])


def _is_v3(path) -> bool:
    """Whether a file is in format 3.0, checked by its tables, not only its number."""
    with h5py.File(path, "r") as f:
        is_group = isinstance(f["points"], h5py.Group) if "points" in f else None
    v3 = _format_id(path) >= 3.0
    if is_group is not None:
        # The format number and the layout of the tables always agree.
        assert is_group == v3
    return v3


def _labels(n_frames: int = 2) -> Labels:
    """Labels that the 2.x layout stores: a hidden point with no coordinates."""
    skeleton = Skeleton(["a", "b", "c"])
    video = Video("video.mp4", open_backend=False)
    frames = []
    for i in range(n_frames):
        inst = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]) + i, skeleton=skeleton
        )
        inst.points["visible"][1] = False  # Hidden, with no location (absent).
        inst.points["xy"][1] = np.nan
        frames.append(LabeledFrame(video=video, frame_idx=i, instances=[inst]))
    return Labels(frames)


def _with_unlabeled(labels: Labels) -> Labels:
    inst = labels[0].instances[0]
    inst.points["labeled"][2] = False
    inst.points["visible"][2] = False
    return labels


def _with_occluded(labels: Labels) -> Labels:
    labels[0].instances[0].points["xy"][1] = [3.0, 4.0]  # Hidden, with coordinates.
    return labels


def _with_metadata(labels: Labels) -> Labels:
    labels[0].instances[0].metadata = {"note": "checked"}
    return labels


def _with_point_metadata(labels: Labels) -> Labels:
    labels[0].instances[0].point_metadata["vis_prob"] = np.array([0.9, 0.2, 0.8])
    return labels


def _with_pred_point_metadata(labels: Labels) -> Labels:
    skel = labels.skeletons[0]
    pred = PredictedInstance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        skeleton=skel,
        point_scores=np.array([0.8, 0.9, 0.7]),
        score=0.9,
        point_metadata={"p_visible": np.array([0.95, 0.1, 0.85])},
    )
    labels[0].instances.append(pred)
    return labels


@pytest.fixture(autouse=True)
def _no_switch(monkeypatch):
    """Run each test with the format 3.0 defaults off, whatever the environment."""
    monkeypatch.delenv(V3_DEFAULTS_ENV, raising=False)
    sio.set_v3_defaults(None)
    yield
    sio.set_v3_defaults(None)


# --- The rule -----------------------------------------------------------------


def test_new_labels_are_saved_in_the_2x_layout(tmp_path):
    """New labels that fit the 2.x layout get it, with no warning."""
    path = tmp_path / "labels.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(_labels(), str(path))
    assert not _is_v3(path)
    with h5py.File(path, "r") as f:
        points = f["points"][()]
    assert not points["visible"][1]
    assert np.isnan(points["x"][1]) and np.isnan(points["y"][1])


@pytest.mark.parametrize(
    "make, reason",
    [
        (_with_unlabeled, "1 point(s) marked as not labeled"),
        (_with_occluded, "1 occluded point(s)"),
        (_with_metadata, "metadata on points, instances, frames or bounding boxes"),
        (
            _with_point_metadata,
            "metadata on points, instances, frames or bounding boxes",
        ),
        (
            _with_pred_point_metadata,
            "metadata on points, instances, frames or bounding boxes",
        ),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_content_only_3_0_stores_gives_3_0_with_one_warning(
    tmp_path, make, reason, lazy
):
    """Content the 2.x layout can't store makes the save write format 3.0."""
    labels = make(_labels())
    if lazy:
        # Lazy labels with this content come from a format 3.0 file; forget that,
        # so that the content check of the lazy store decides.
        through = tmp_path / "through.slp"
        save_slp(labels, str(through), slp_version="v3")
        labels = load_slp(str(through), lazy=True)
        labels._source_format_id = None
    path = tmp_path / "labels.slp"
    with pytest.warns(SlpLayoutWarning, match="can't store") as record:
        save_slp(labels, str(path))
    assert len([w for w in record if w.category is SlpLayoutWarning]) == 1
    assert reason in str(record[0].message)
    # The warning names the caller's line, not a line inside sleap-io.
    assert record[0].filename == __file__
    assert _is_v3(path)


def test_unknown_columns_need_3_0(tmp_path, slp_typical):
    """Unknown columns kept from a newer file make the save write format 3.0."""
    newer = tmp_path / "newer.slp"
    save_slp(load_slp(slp_typical), str(newer), slp_version="v3")
    with h5py.File(newer, "r+") as f:
        n = len(f["points/x"])
        f["points"].create_dataset("future_column", data=np.arange(n))
    for lazy in (False, True):
        labels = load_slp(str(newer), lazy=lazy)
        labels._source_format_id = None
        with pytest.warns(SlpLayoutWarning, match="unknown columns"):
            assert resolve_slp_version(labels) == "v3"


@pytest.mark.parametrize("lazy", [False, True])
def test_a_3_0_file_stays_3_0(tmp_path, lazy):
    """A file loaded as format 3.0 is saved as format 3.0, with no warning."""
    v3_file = tmp_path / "v3.slp"
    save_slp(_labels(), str(v3_file), slp_version="v3")
    labels = load_slp(str(v3_file), lazy=lazy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for derived in (
            labels,
            labels.copy(),
            labels.extract([0]),
            labels.materialize() if lazy else labels,
        ):
            path = tmp_path / "out.slp"
            save_slp(derived, str(path))
            assert _is_v3(path)
    # And a 2.x file stays 2.x.
    v2_file = tmp_path / "v2.slp"
    save_slp(load_slp(str(v3_file), lazy=lazy), str(v2_file), slp_version="v2")
    save_slp(load_slp(str(v2_file), lazy=lazy), str(tmp_path / "again.slp"))
    assert not _is_v3(tmp_path / "again.slp")


def test_explicit_versions(tmp_path):
    """`"v2"` and `"v3"` always write their layout; `legacy_format` is `"v2"`."""
    path = tmp_path / "labels.slp"
    save_slp(_labels(), str(path), slp_version="v3")
    assert _is_v3(path)
    save_slp(load_slp(str(path)), str(path), slp_version="v2")
    assert not _is_v3(path)
    save_slp(load_slp(str(path)), str(path), legacy_format=True)
    assert not _is_v3(path)
    # Strict 2.x: unlabeled points still raise unless they may be dropped.
    with pytest.raises(ValueError, match="unlabeled"):
        save_slp(_with_unlabeled(_labels()), str(path), slp_version="v2")
    with pytest.warns(UserWarning, match="hidden points"):
        save_slp(
            _with_unlabeled(_labels()),
            str(path),
            slp_version="v2",
            unlabeled_as="absent",
        )
    assert not _is_v3(path)
    with pytest.raises(ValueError, match="slp_version must be one of"):
        save_slp(_labels(), str(path), slp_version="3.0")
    with pytest.raises(ValueError, match="can't be combined"):
        save_slp(_labels(), str(path), slp_version="v3", legacy_format=True)


def test_layout_is_decided_before_the_target_is_touched(tmp_path):
    """A refused save leaves the existing file as it was."""
    path = tmp_path / "labels.slp"
    save_slp(_labels(), str(path))
    before = path.read_bytes()
    with pytest.raises(ValueError):
        save_slp(_labels(), str(path), slp_version="nope")
    assert path.read_bytes() == before


# --- The switch -----------------------------------------------------------------


def test_the_switch_turns_on_3_0_and_explicit_options_win(tmp_path, monkeypatch):
    """The switch makes `"auto"` write format 3.0; explicit options still win."""
    path = tmp_path / "labels.slp"
    sio.set_v3_defaults(True)
    assert sio.get_v3_defaults()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(_labels(), str(path))
    assert _is_v3(path)
    save_slp(_labels(), str(path), slp_version="v2")
    assert not _is_v3(path)
    sio.set_v3_defaults(None)

    for value, on in (("1", True), ("TRUE", True), ("on", True), ("0", False)):
        monkeypatch.setenv(V3_DEFAULTS_ENV, value)
        assert sio.get_v3_defaults() is on
        save_slp(_labels(), str(path))
        assert _is_v3(path) is on
    # A value set in code wins over the environment.
    monkeypatch.setenv(V3_DEFAULTS_ENV, "1")
    sio.set_v3_defaults(False)
    assert not sio.get_v3_defaults()
    sio.set_v3_defaults(None)
    monkeypatch.delenv(V3_DEFAULTS_ENV)

    with sio.v3_defaults():
        assert sio.get_v3_defaults()
        with sio.v3_defaults(False):
            assert not sio.get_v3_defaults()
        assert sio.get_v3_defaults()
    assert not sio.get_v3_defaults()
    with pytest.raises(TypeError):
        sio.set_v3_defaults("yes")


# --- Several files, one layout ----------------------------------------------------


def test_labels_set_save_shares_one_layout(tmp_path):
    """If one file of a set needs format 3.0, all are written in it, warned once."""
    labels_set = LabelsSet(
        {"train": _with_metadata(_labels()), "val": _labels(), "test": _labels()}
    )
    with pytest.warns(SlpLayoutWarning) as record:
        labels_set.save(tmp_path, embed=False)
    assert len([w for w in record if w.category is SlpLayoutWarning]) == 1
    assert all(_is_v3(tmp_path / f"{n}.slp") for n in ("train", "val", "test"))

    out = tmp_path / "plain"
    LabelsSet({"train": _labels(), "val": _labels()}).save(
        out, embed=False, compression="gzip"
    )
    assert not any(_is_v3(out / f"{n}.slp") for n in ("train", "val"))
    with h5py.File(out / "train.slp", "r") as f:
        assert f["points"].compression == "gzip"


def test_make_training_splits_passes_the_save_options(tmp_path):
    """`make_training_splits` takes the save options for its files."""
    labels = _labels(10)
    labels.make_training_splits(
        0.6, n_val=0.2, n_test=0.2, save_dir=tmp_path, embed=False, seed=0
    )
    assert not any(_is_v3(tmp_path / f"{n}.slp") for n in ("train", "val", "test"))
    labels.make_training_splits(
        0.6,
        n_val=0.2,
        save_dir=tmp_path / "v3",
        embed=False,
        seed=0,
        slp_version="v3",
    )
    assert all(_is_v3(tmp_path / "v3" / f"{n}.slp") for n in ("train", "val"))


def test_sio_split_shares_one_layout(tmp_path):
    """`sio split` writes its files in one layout."""
    # A format 3.0 source: every split is format 3.0.
    src = tmp_path / "labels.slp"
    save_slp(_labels(10), str(src), slp_version="v3")
    out = tmp_path / "split3"
    result = CliRunner().invoke(cli, ["split", str(src), "-o", str(out), "--seed", "0"])
    assert result.exit_code == 0, result.output
    assert all(_is_v3(out / f"{n}.slp") for n in ("train", "val"))

    plain = tmp_path / "plain.slp"
    save_slp(_labels(10), str(plain))
    out = tmp_path / "split2"
    result = CliRunner().invoke(
        cli, ["split", str(plain), "-o", str(out), "--seed", "0"]
    )
    assert result.exit_code == 0, result.output
    assert not any(_is_v3(out / f"{n}.slp") for n in ("train", "val"))


def test_resolve_slp_version_for_a_set():
    """One decision for several labels: format 3.0 if any needs it."""
    plain = [_labels(), _labels()]
    assert resolve_slp_version(plain) == "v2"
    with pytest.warns(SlpLayoutWarning):
        assert resolve_slp_version(plain + [_with_unlabeled(_labels())]) == "v3"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_slp_version([_with_metadata(_labels())], warn=False) == "v3"
        assert resolve_slp_version(plain, "v3") == "v3"
        assert resolve_slp_version(plain, legacy_format=True) == "v2"


# --- The label image writers --------------------------------------------------------


def test_label_image_writers_default_to_the_2x_layout(tmp_path):
    """`LabelImageWriter` and `merge_label_images` write 2.x unless told otherwise."""
    data = (np.arange(35, dtype=np.int32).reshape(5, 7) % 3).astype(np.int32)
    paths = []
    for name, version in (("a", "auto"), ("b", "auto"), ("c", "v3")):
        path = str(tmp_path / f"{name}.slp")
        with LabelImageWriter(
            path, video=Video("cam.mp4"), slp_version=version
        ) as writer:
            writer.add(UserLabelImage(data=data))
        paths.append(path)
    assert not _is_v3(paths[0]) and _is_v3(paths[2])
    np.testing.assert_array_equal(load_slp(paths[0]).label_images[0].data, data)

    merged = str(tmp_path / "merged.slp")
    merge_label_images(paths[:2], merged)
    assert not _is_v3(merged)
    assert len(load_slp(merged).label_images) == 2
    # A format 3.0 source keeps the merged file in format 3.0.
    merge_label_images(paths, merged)
    assert _is_v3(merged)
    merge_label_images(paths, merged, slp_version="v2")
    assert not _is_v3(merged)


# --- Commands -----------------------------------------------------------------------

# Commands that never write an SLP file. Every other command must take the shared
# save options, so that a new command that writes SLP files can't miss them.
COMMANDS_THAT_WRITE_NO_SLP = {"download", "export", "render", "show"}


def _commands(group: click.Group, prefix: str = ""):
    for name, command in sorted(group.commands.items()):
        if isinstance(command, click.Group):
            yield from _commands(command, f"{prefix}{name} ")
        else:
            yield f"{prefix}{name}", command


def test_every_command_that_writes_slp_takes_the_save_options():
    """Walk the command list: each SLP-writing command has the shared options."""
    missing = {}
    for name, command in _commands(cli):
        params = {p.name for p in command.params}
        if name in COMMANDS_THAT_WRITE_NO_SLP:
            continue
        lacking = [o for o in SLP_SAVE_OPTION_NAMES if o not in params]
        if lacking:
            missing[name] = lacking
    assert missing == {}
    names = {name for name, _ in _commands(cli)}
    # The exempt list names real commands, so it can't silently go stale.
    assert COMMANDS_THAT_WRITE_NO_SLP <= names


@pytest.mark.parametrize("version, v3", [("auto", False), ("v2", False), ("v3", True)])
def test_commands_write_the_chosen_layout(tmp_path, version, v3):
    """A sample of commands writes the layout `--slp-version` picks."""
    src = tmp_path / "labels.slp"
    save_slp(_labels(4), str(src))
    runs = {
        "convert": ["convert", str(src), "-o", str(tmp_path / "convert.slp")],
        "merge": ["merge", str(src), str(src), "-o", str(tmp_path / "merge.slp")],
        "unsplit": ["unsplit", str(src), str(src), "-o", str(tmp_path / "us.slp")],
        "fix": ["fix", str(src), "-o", str(tmp_path / "fix.slp")],
        "filenames": [
            "filenames",
            str(src),
            "-o",
            str(tmp_path / "filenames.slp"),
            "--filename",
            "other.mp4",
        ],
    }
    for name, args in runs.items():
        result = CliRunner().invoke(cli, [*args, "--slp-version", version])
        assert result.exit_code == 0, (name, result.output)
        out = args[args.index("-o") + 1]
        assert _is_v3(out) is v3, name


def test_command_option_errors(tmp_path):
    """Contradicting options are refused before anything is written."""
    src = tmp_path / "labels.slp"
    save_slp(_labels(), str(src))
    out = tmp_path / "out.slp"
    for args, message in (
        (["--legacy-format", "--slp-version", "v3"], "can't be combined"),
        (["--unlabeled-as", "absent"], "--unlabeled-as only applies"),
        (["--slp-version", "v3", "--unlabeled-as", "absent"], "only applies"),
    ):
        result = CliRunner().invoke(cli, ["convert", str(src), "-o", str(out), *args])
        assert result.exit_code != 0
        assert message in _plain(result.output)
        assert not os.path.exists(out)
    # `jpeg` is accepted, as in Python.
    result = CliRunner().invoke(
        cli, ["convert", str(src), "-o", str(out), "--image-format", "jpeg"]
    )
    assert result.exit_code == 0, result.output


# --- Review follow-ups ---------------------------------------------------------------


@pytest.mark.parametrize("version, v3", [("auto", False), ("v3", True)])
def test_options_reach_the_save_of_more_commands(
    tmp_path, slp_minimal_pkg, version, v3
):
    """`embed`, `unembed`, `split` and `transform` (embedded) save as asked."""
    plain = tmp_path / "plain.slp"
    save_slp(_labels(10), str(plain))
    outputs = {
        "embed": (
            ["embed", slp_minimal_pkg, "-o", str(tmp_path / "e.pkg.slp")],
            tmp_path / "e.pkg.slp",
        ),
        "unembed": (
            ["unembed", slp_minimal_pkg, "-o", str(tmp_path / "u.slp")],
            tmp_path / "u.slp",
        ),
        "split": (
            ["split", str(plain), "-o", str(tmp_path / "s"), "--seed", "0"],
            tmp_path / "s" / "train.slp",
        ),
        "transform": (
            [
                "transform",
                slp_minimal_pkg,
                "--scale",
                "0.5",
                "-o",
                str(tmp_path / "t.pkg.slp"),
            ],
            tmp_path / "t.pkg.slp",
        ),
    }
    for name, (args, out) in outputs.items():
        result = CliRunner().invoke(
            cli, [*args, "--slp-version", version, "--compression", "gzip"]
        )
        assert result.exit_code == 0, (name, result.output)
        assert _is_v3(out) is v3, name
        with h5py.File(out, "r") as f:
            table = f["points/x"] if v3 else f["points"]
            assert table.compression == "gzip", name


def test_a_save_sets_the_layout_the_next_save_keeps(tmp_path):
    """After a save, the next default save keeps the layout just written."""
    path = tmp_path / "labels.slp"
    labels = _labels()
    save_slp(labels, str(path), slp_version="v3")
    save_slp(labels, str(path))
    assert _is_v3(path)

    labels = load_slp(str(path))
    save_slp(labels, str(path), slp_version="v2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(path))
    assert not _is_v3(path)


def test_a_refused_2x_set_writes_nothing(tmp_path):
    """A strict 2.x set that one file can't fit is refused before any is written."""
    labels_set = LabelsSet({"train": _labels(), "val": _with_unlabeled(_labels())})
    with pytest.raises(ValueError, match="unlabeled"):
        labels_set.save(tmp_path / "out", embed=False, slp_version="v2")
    assert not (tmp_path / "out" / "train.slp").exists()

    src = tmp_path / "labels.slp"
    labels = _labels(10)
    for lf in labels:
        _with_unlabeled(Labels([lf]))
    save_slp(labels, str(src), slp_version="v3")
    result = CliRunner().invoke(
        cli, ["split", str(src), "-o", str(tmp_path / "s"), "--slp-version", "v2"]
    )
    assert result.exit_code != 0
    assert not (tmp_path / "s" / "train.slp").exists()


def test_a_mixed_set_warns(tmp_path):
    """A set where only some labels come from format 3.0 files says so."""
    v3_file = tmp_path / "v3.slp"
    save_slp(_labels(), str(v3_file), slp_version="v3")
    with pytest.warns(SlpLayoutWarning, match="come from format 3.0 files"):
        assert resolve_slp_version([load_slp(str(v3_file)), _labels()]) == "v3"


def test_bad_image_quality_is_refused_before_work(tmp_path):
    """`--image-quality` without a format is refused before the command runs."""
    src = tmp_path / "labels.slp"
    save_slp(_labels(), str(src))
    result = CliRunner().invoke(
        cli, ["fix", str(src), "-o", str(tmp_path / "o.slp"), "--image-quality", "5"]
    )
    assert result.exit_code != 0
    assert "--image-quality" in _plain(result.output)
    assert not (tmp_path / "o.slp").exists()


def test_slp_save_options_include_preview_embeddings_and_preserve_unknown():
    """Shared save options include preview, save_embedding_vectors, preserve_unknown."""
    for name in ("preview", "save_embedding_vectors", "preserve_unknown"):
        assert name in SLP_SAVE_OPTION_NAMES


@pytest.mark.parametrize("bad_preview", ["bogus", "-1", "1.5", ""])
def test_bad_preview_option_is_refused_before_work(tmp_path, bad_preview):
    """Invalid `--preview` values fail eagerly before anything is written."""
    src = tmp_path / "labels.slp"
    save_slp(_labels(), str(src))
    out = tmp_path / "out.slp"
    result = CliRunner().invoke(
        cli, ["convert", str(src), "-o", str(out), "--preview", bad_preview]
    )
    assert result.exit_code != 0
    assert "--preview" in _plain(result.output)
    assert not out.exists()


def test_preview_option_captures_and_omits_previews(
    tmp_path, centered_pair_low_quality_path
):
    """`--preview 1` captures `/preview` from external video; `--preview none` omits."""
    skeleton = Skeleton(["a", "b"])
    video = Video.from_filename(centered_pair_low_quality_path)
    inst = Instance.from_numpy(
        np.array([[10.0, 20.0], [30.0, 40.0]]), skeleton=skeleton
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])

    src = tmp_path / "src.slp"
    save_slp(labels, str(src), preview=False)
    with h5py.File(src, "r") as f:
        assert "preview" not in f

    # `convert` normally loads with open_videos=False, so `--preview 1` must
    # open the external video to capture the preview frame.
    out_with = tmp_path / "with_preview.slp"
    result = CliRunner().invoke(
        cli, ["convert", str(src), "-o", str(out_with), "--preview", "1"]
    )
    assert result.exit_code == 0, result.output
    with h5py.File(out_with, "r") as f:
        assert "preview" in f

    # `--preview none` strips/omits the preview even when the input had one.
    out_without = tmp_path / "without_preview.slp"
    result = CliRunner().invoke(
        cli, ["convert", str(out_with), "-o", str(out_without), "--preview", "none"]
    )
    assert result.exit_code == 0, result.output
    with h5py.File(out_without, "r") as f:
        assert "preview" not in f

    # `fix --preview true` also opens external videos and captures a preview.
    out_fix = tmp_path / "fixed_preview.slp"
    result = CliRunner().invoke(
        cli, ["fix", str(src), "-o", str(out_fix), "--preview", "true"]
    )
    assert result.exit_code == 0, result.output
    with h5py.File(out_fix, "r") as f:
        assert "preview" in f


def test_preserve_unknown_and_save_embedding_vectors(tmp_path):
    """`--preserve-unknown` and `--save-embedding-vectors` reach `save_slp`."""
    from sleap_io.model.embedding import Embedding

    labels = _labels(1)
    labels[0].instances[0].identity_embedding = Embedding(
        vector=np.array([1.0, 2.0, 3.0], dtype=np.float32)
    )
    src = tmp_path / "src.slp"
    save_slp(labels, str(src), save_embedding_vectors=True)

    # Inject an unknown top-level dataset into the source SLP file.
    with h5py.File(src, "r+") as f:
        f.create_dataset("custom_future_group", data=np.array([7, 8, 9]))

    # Default convert drops unknown top-level entries and embedding vectors.
    out_default = tmp_path / "default.slp"
    res = CliRunner().invoke(cli, ["convert", str(src), "-o", str(out_default)])
    assert res.exit_code == 0, res.output
    with h5py.File(out_default, "r") as f:
        assert "custom_future_group" not in f
        assert "embeddings" not in f

    # Passing both flags preserves unknown top-level data and writes /embeddings.
    out_keep = tmp_path / "keep.slp"
    res = CliRunner().invoke(
        cli,
        [
            "convert",
            str(src),
            "-o",
            str(out_keep),
            "--preserve-unknown",
            "--save-embedding-vectors",
        ],
    )
    assert res.exit_code == 0, res.output
    with h5py.File(out_keep, "r") as f:
        assert "custom_future_group" in f
        np.testing.assert_array_equal(f["custom_future_group"][()], [7, 8, 9])
        assert "embeddings" in f


# --- Occluded estimates -------------------------------------------------------


def _occluded_labels() -> Labels:
    """Labels built in memory with an occluded user point and predicted point."""
    labels = _with_occluded(_labels(1))
    skeleton = labels.skeletons[0]
    pred = PredictedInstance.from_numpy(
        np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
        skeleton=skeleton,
        point_scores=np.array([0.9, 0.2, 0.8]),
        score=0.5,
    )
    pred.points["visible"][1] = False  # Hidden, with an estimated position.
    labels[0].instances.append(pred)
    return labels


def _states(labels: Labels) -> list[list[int]]:
    return [list(inst.point_states) for inst in labels[0].instances]


@pytest.mark.parametrize("lazy", [False, True])
def test_occluded_estimates_survive_the_default_round_trip(tmp_path, lazy):
    """A default save of occluded estimates writes format 3.0, which keeps them."""
    labels = _occluded_labels()
    path = tmp_path / "occluded.slp"
    with pytest.warns(SlpLayoutWarning, match="2 occluded point"):
        save_slp(labels, str(path))
    assert _is_v3(path)
    loaded = load_slp(str(path), lazy=lazy)
    assert _states(loaded) == _states(labels)
    assert _states(loaded)[0][1] == PointState.OCCLUDED
    assert _states(loaded)[1][1] == PointState.OCCLUDED
    np.testing.assert_array_equal(
        loaded[0].instances[0].points["xy"][1], labels[0].instances[0].points["xy"][1]
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_explicit_v2_writes_occluded_estimates_with_a_warning(tmp_path, lazy):
    """`slp_version="v2"` writes the coordinates and warns they read back absent."""
    labels = _occluded_labels()
    if lazy:
        through = tmp_path / "through.slp"
        save_slp(labels, str(through), slp_version="v3")
        labels = load_slp(str(through), lazy=True)
    path = tmp_path / "v2.slp"
    with pytest.warns(UserWarning, match="2 occluded point") as record:
        save_slp(labels, str(path), slp_version="v2")
    assert not any(w.category is SlpLayoutWarning for w in record)
    assert not _is_v3(path)
    raw = load_slp(str(path), clean_legacy_points=False)
    assert _states(raw)[0][1] == PointState.OCCLUDED
    np.testing.assert_array_equal(raw[0].instances[0].points["xy"][1], [3.0, 4.0])
    assert _states(load_slp(str(path)))[0][1] == PointState.ABSENT


@pytest.mark.parametrize("lazy", [False, True])
def test_raw_legacy_labels_keep_the_2x_layout(
    tmp_path, slp_legacy_hidden_complete, lazy
):
    """Stale hidden coordinates of an old file loaded raw don't force format 3.0."""
    raw = load_slp(slp_legacy_hidden_complete, lazy=lazy, clean_legacy_points=False)
    expected = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    # The fixture has a hidden point with stale coordinates.
    assert PointState.OCCLUDED in _states(expected)[0]
    derived = [raw, raw.copy(), raw.extract([0])]
    if lazy:
        derived.append(raw.materialize())
    for i, labels in enumerate(derived):
        path = tmp_path / f"out{i}.slp"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_slp(labels, str(path))
            # The next save keeps the layout just written.
            save_slp(labels, str(tmp_path / f"again{i}.slp"))
        assert not _is_v3(path), i
        assert not _is_v3(tmp_path / f"again{i}.slp"), i
        back = load_slp(str(path), clean_legacy_points=False)
        for got, want in zip(back[0].instances, expected[0].instances):
            np.testing.assert_array_equal(got.points["xy"], want.points["xy"])
            np.testing.assert_array_equal(got.points["visible"], want.points["visible"])


def test_cleaning_raw_legacy_labels_ends_the_exception(
    tmp_path, slp_legacy_hidden_complete
):
    """Once cleaned, an occluded estimate set on old labels needs format 3.0."""
    for labels in (
        load_slp(slp_legacy_hidden_complete),
        load_slp(slp_legacy_hidden_complete, clean_legacy_points=False),
    ):
        labels.clean_legacy_points()
        inst = labels[0].instances[0]
        assert inst.point_states[1] == PointState.ABSENT
        inst.points["xy"][1] = [1.5, 2.5]  # A new occluded estimate.
        path = tmp_path / "estimated.slp"
        with pytest.warns(SlpLayoutWarning, match="1 occluded point"):
            save_slp(labels, str(path))
        assert _is_v3(path)
        assert load_slp(str(path))[0].instances[0].point_states[1] == (
            PointState.OCCLUDED
        )


def test_raw_legacy_labels_saved_as_3_0_keep_stale_positions(
    tmp_path, slp_legacy_hidden_complete
):
    """Saved as format 3.0, raw old labels' stale positions become estimates."""
    raw = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    path = tmp_path / "v3.slp"
    save_slp(raw, str(path), slp_version="v3")
    assert raw.source_format_id == 3.0
    assert load_slp(str(path))[0].instances[0].point_states[1] == (PointState.OCCLUDED)


def test_resolve_slp_version_counts_occluded_estimates_per_labels(
    slp_legacy_hidden_complete,
):
    """In a set, raw old labels don't count, but other labels' estimates do."""
    raw = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_slp_version([raw, _labels()]) == "v2"
    with pytest.warns(SlpLayoutWarning, match="occluded"):
        assert resolve_slp_version([raw, _with_occluded(_labels())]) == "v3"


def test_sio_convert_and_occluded_estimates(tmp_path, slp_legacy_hidden_complete):
    """`sio convert` follows the rule: raw old files stay 2.x, estimates need 3.0."""
    expected = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)

    raw_out = tmp_path / "raw.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlpLayoutWarning)
        result = CliRunner().invoke(
            cli,
            [
                "convert",
                slp_legacy_hidden_complete,
                "-o",
                str(raw_out),
                "--no-clean-legacy-points",
            ],
        )
    assert result.exit_code == 0, result.output
    assert not _is_v3(raw_out)
    back = load_slp(str(raw_out), clean_legacy_points=False)
    np.testing.assert_array_equal(
        back[0].instances[0].points["xy"], expected[0].instances[0].points["xy"]
    )

    clean_out = tmp_path / "clean.slp"
    result = CliRunner().invoke(
        cli, ["convert", slp_legacy_hidden_complete, "-o", str(clean_out)]
    )
    assert result.exit_code == 0, result.output
    assert not _is_v3(clean_out)
    assert load_slp(str(clean_out))[0].instances[0].point_states[1] == (
        PointState.ABSENT
    )

    src = tmp_path / "estimates.slp"
    save_slp(_occluded_labels(), str(src), slp_version="v3")
    v3_out = tmp_path / "estimates_out.slp"
    result = CliRunner().invoke(cli, ["convert", str(src), "-o", str(v3_out)])
    assert result.exit_code == 0, result.output
    assert _is_v3(v3_out)
    assert _states(load_slp(str(v3_out)))[0][1] == PointState.OCCLUDED

    v2_out = tmp_path / "estimates_v2.slp"
    with pytest.warns(UserWarning, match="occluded point"):
        result = CliRunner().invoke(
            cli, ["convert", str(src), "-o", str(v2_out), "--slp-version", "v2"]
        )
    assert result.exit_code == 0, result.output
    assert not _is_v3(v2_out)


@pytest.mark.parametrize("how", ["hide", "new_instance", "merge"])
def test_raw_legacy_exemption_covers_points_changed_after_load(
    tmp_path, slp_legacy_hidden_complete, how
):
    """The exemption is per labels: estimates set after a raw load are stale too."""
    raw = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    if how == "hide":
        inst = raw[0].instances[0]
        node = int(np.flatnonzero(inst.points["visible"])[0])
        inst.points["visible"][node] = False  # Keeps its coordinates.
    elif how == "new_instance":
        node = 0
        new = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=raw.skeletons[0]
        )
        new.points["visible"][node] = False
        raw[0].instances.append(new)
        inst = new
    else:
        fresh = Labels(
            [
                LabeledFrame(
                    video=raw.videos[0],
                    frame_idx=raw[0].frame_idx + 1,
                    instances=[
                        Instance.from_numpy(
                            np.array([[1.0, 2.0], [3.0, 4.0]]),
                            skeleton=raw.skeletons[0],
                        )
                    ],
                )
            ]
        )
        fresh[0].instances[0].points["visible"][0] = False
        raw.merge(fresh)
        node = 0
        inst = raw.find(raw.videos[0], raw[0].frame_idx + 1)[0].instances[0]
    assert inst.point_states[node] == PointState.OCCLUDED
    path = tmp_path / "raw.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(raw, str(path))
    assert not _is_v3(path)
    # The estimate is written, but a default load clears it as a stale position.
    assert PointState.OCCLUDED in [
        s
        for lf in load_slp(str(path), clean_legacy_points=False)
        for i in lf.instances
        for s in i.point_states
    ]
    cleaned = load_slp(str(path))
    assert PointState.OCCLUDED not in [
        s for lf in cleaned for i in lf.instances for s in i.point_states
    ]


def test_merge_into_empty_labels_takes_the_raw_legacy_mark(
    tmp_path, slp_legacy_hidden_complete
):
    """Labels with no frames take on the exemption of raw old labels merged in."""
    raw = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    merged = Labels()
    merged.merge(raw)
    assert merged.source_format_id == raw.source_format_id
    path = tmp_path / "merged.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(merged, str(path))
    assert not _is_v3(path)

    # Labels that already have frames keep their own (in-memory) value, so the
    # stale positions merged in count as occluded estimates.
    target = _labels(1)
    target.merge(raw)
    assert target.source_format_id is None
    with pytest.warns(SlpLayoutWarning, match="occluded"):
        save_slp(target, str(tmp_path / "target.slp"))

    # Cleaned old labels carry no exemption into empty labels.
    empty = Labels()
    empty.merge(load_slp(slp_legacy_hidden_complete))
    assert empty.source_format_id is None


@pytest.mark.parametrize("rebuild", ["frames", "dict"])
def test_rebuilt_raw_legacy_labels_lose_the_exemption(
    tmp_path, slp_legacy_hidden_complete, rebuild
):
    """New labels from raw old labels' frames, or the dict codec, count estimates."""
    raw = load_slp(slp_legacy_hidden_complete, clean_legacy_points=False)
    if rebuild == "frames":
        rebuilt = Labels(raw.labeled_frames)
    else:
        rebuilt = from_dict(to_dict(raw))
    assert rebuilt.source_format_id is None
    path = tmp_path / "rebuilt.slp"
    with pytest.warns(SlpLayoutWarning, match="occluded"):
        save_slp(rebuilt, str(path))
    assert _is_v3(path)
    # Cleaning first keeps the 2.x layout.
    raw.clean_legacy_points()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(Labels(raw.labeled_frames), str(tmp_path / "cleaned.slp"))
    assert not _is_v3(tmp_path / "cleaned.slp")


@pytest.mark.parametrize("lazy", [False, True])
def test_explicit_v2_refuses_unlabeled_points_before_warning(tmp_path, lazy):
    """A `v2` save refused for unlabeled points doesn't warn about estimates."""
    labels = _with_unlabeled(_occluded_labels())
    if lazy:
        through = tmp_path / "through.slp"
        save_slp(labels, str(through), slp_version="v3")
        labels = load_slp(str(through), lazy=True)
    path = tmp_path / "refused.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="unlabeled"):
            save_slp(labels, str(path), slp_version="v2")
    assert not path.exists()
