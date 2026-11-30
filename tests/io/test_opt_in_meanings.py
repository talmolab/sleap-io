"""Tests for the readings that are opt-in in sleap-io 0.10.

By default, operations keep what sleap-io 0.9 did wherever a newer reading would
create content only SLP format 3.0 stores: Ultralytics visibility codes, nodes
added by skeleton changes and merges, and upcasting hidden points in files older
than format 3.0 to unlabeled. Files older than format 3.0 clean stale hidden
coordinates to `PointState.ABSENT` by default (`clean_legacy_points=True`);
`clean_legacy_points=False` preserves raw stored legacy points verbatim, and
`legacy_hidden="unlabeled"` explicitly upcasts legacy hidden points to unlabeled.
"""

from __future__ import annotations

import shutil
import warnings

import h5py
import numpy as np
import pytest

import sleap_io as sio
from sleap_io import Instance, LabeledFrame, Labels, Skeleton, Video, load_slp, save_slp
from sleap_io.io.format_defaults import V3_DEFAULTS_ENV
from sleap_io.io.ultralytics import denormalize_coordinates
from sleap_io.model.instance import PointsArray

STATES = sio.PointState


@pytest.fixture(autouse=True)
def _no_switch(monkeypatch):
    """Run each test with the format 3.0 defaults off, whatever the environment."""
    monkeypatch.delenv(V3_DEFAULTS_ENV, raising=False)
    sio.set_v3_defaults(None)
    yield
    sio.set_v3_defaults(None)


# --- Ultralytics ------------------------------------------------------------------


def test_ultralytics_default_reading_is_the_pre_0_10_one():
    """v=0 reads as hidden and v=1 as visible, unless asked otherwise."""
    rows = [(0.5, 0.25, 0), (0.25, 0.5, 1), (0.125, 0.125, 2), (0.5, 0.5, -1)]
    points = denormalize_coordinates(rows, (400, 800))
    # Columns: x, y, visible, verified, labeled. Nothing is verified, and codes
    # of 0 or below are hidden with no location, as sleap-io 0.9 read them.
    assert np.isnan(points[0, :2]).all()
    np.testing.assert_array_equal(points[0, 2:], [0, 0, 1])
    np.testing.assert_array_equal(points[1], [200, 200, 1, 0, 1])
    assert np.isnan(points[3, :2]).all()
    np.testing.assert_array_equal(points[3, 2:], [0, 0, 1])

    rows = rows[:3]
    ternary = denormalize_coordinates(rows, (400, 800), visibility_encoding="ternary")
    assert ternary[0, 4] == 0  # v=0 is unlabeled.
    assert ternary[1, 2] == 0  # v=1 is occluded.
    with sio.v3_defaults():
        np.testing.assert_array_equal(
            denormalize_coordinates(rows, (400, 800)), ternary
        )


def test_ultralytics_dataset_reads_without_unlabeled_points(ultralytics_dataset):
    """A dataset read with the defaults holds no point marked as not labeled."""
    labels = sio.load_ultralytics(ultralytics_dataset)
    assert all(inst.points["labeled"].all() for inst in labels.instances)
    assert sio.resolve_slp_version(labels) == "v2"


# --- Skeleton changes and merges ----------------------------------------------------


def _instance() -> Instance:
    skeleton = Skeleton(["a", "b"])
    return Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton)


def _assert_hidden(points, index):
    assert points["labeled"][index]
    assert not points["visible"][index]
    assert np.isnan(points["xy"][index]).all()


@pytest.mark.parametrize("how", ["update", "replace_instance", "replace_labels"])
def test_new_nodes_are_hidden_by_default(how):
    """Nodes added by a skeleton change are hidden, as before 0.10."""
    inst = _instance()
    labels = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, instances=[inst])])
    if how == "update":
        inst.skeleton.add_node("c")
        inst.update_skeleton()
    elif how == "replace_instance":
        inst.replace_skeleton(Skeleton(["a", "b", "c"]))
    else:
        labels.replace_skeleton(Skeleton(["a", "b", "c"]))
        inst = labels[0].instances[0]
    _assert_hidden(inst.points, 2)
    assert inst.point_states[2] == STATES.ABSENT
    assert sio.resolve_slp_version(labels) == "v2"


def test_new_nodes_unlabeled_is_opt_in():
    """`unmapped="unlabeled"` or the switch marks new nodes as not labeled."""
    inst = _instance()
    inst.replace_skeleton(Skeleton(["a", "b", "c"]), unmapped="unlabeled")
    assert inst.point_states[2] == STATES.UNLABELED
    with sio.v3_defaults():
        inst = _instance()
        inst.replace_skeleton(Skeleton(["a", "b", "c"]))
        assert inst.point_states[2] == STATES.UNLABELED
        inst = _instance()
        inst.replace_skeleton(Skeleton(["a", "b", "c"]), unmapped="absent")
        assert inst.point_states[2] == STATES.ABSENT
    with pytest.raises(ValueError, match="unmapped must be one of"):
        _instance().replace_skeleton(Skeleton(["a"]), unmapped="nope")


@pytest.mark.parametrize("unmapped, state", [(None, 3), ("unlabeled", 0)])
def test_merge_fills_missing_nodes(unmapped, state):
    """A merge into a larger skeleton fills missing nodes as `unmapped` says."""
    video = Video("v.mp4")
    big = Skeleton(["a", "b", "c"])
    base = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[Instance.from_numpy(np.ones((3, 2)), skeleton=big)],
            )
        ]
    )
    small = Skeleton(["c", "b"])
    other = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=1,
                instances=[Instance.from_numpy(np.ones((2, 2)), skeleton=small)],
            )
        ]
    )
    base.merge(other, skeleton="overlap", unmapped=unmapped)
    merged = base.find(video, 1)[0].instances[0]
    assert merged.skeleton is big
    assert merged.point_states[0] == state


# --- Loading files older than format 3.0 --------------------------------------------


@pytest.mark.parametrize("lazy", [False, True])
def test_old_files_clean_points_by_default(tmp_path, slp_legacy_hidden_complete, lazy):
    """By default, legacy hidden points lose stale coordinates and read as ABSENT."""
    labels = load_slp(slp_legacy_hidden_complete, lazy=lazy)
    user, _, pred = labels[0].instances
    # Hidden user point loses its stale coordinates and stays labeled (ABSENT).
    assert not user.points["visible"][1]
    assert user.points["labeled"][1]
    assert np.isnan(user.points["xy"][1]).all()
    assert user.point_states[1] == STATES.ABSENT
    assert user.points["verified"][1]
    # Visible predicted point with NaN coordinates becomes hidden (ABSENT).
    assert not pred.points["visible"][1]
    assert pred.points["labeled"][1]
    assert np.isnan(pred.points["xy"][1]).all()
    assert pred.point_states[1] == STATES.ABSENT
    # numpy() returns NaN for hidden points, as sleap-io 0.9 did.
    assert np.isnan(user.numpy()[1]).all()
    # Saving back stays in 2.x layout without warnings (all points stay labeled).
    out = tmp_path / "resaved_cleaned.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(out))
    with h5py.File(out, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0


@pytest.mark.parametrize("lazy", [False, True])
def test_old_files_preserve_raw_points_with_clean_legacy_points_false(
    tmp_path, slp_legacy_hidden_complete, lazy
):
    """`clean_legacy_points=False` keeps raw stored legacy points for round-trips."""
    with h5py.File(slp_legacy_hidden_complete, "r") as f:
        raw_points = f["points"][()]
        raw_pred = f["pred_points"][()]
    for labels in (
        load_slp(slp_legacy_hidden_complete, lazy=lazy, clean_legacy_points=False),
        _load_with_switch(slp_legacy_hidden_complete, lazy, clean_legacy_points=False),
    ):
        user, _, pred = labels[0].instances
        # The hidden user point keeps its stored coordinates.
        assert not user.points["visible"][1]
        np.testing.assert_array_equal(
            user.points["xy"][1], [raw_points["x"][1], raw_points["y"][1]]
        )
        assert user.point_states[1] == STATES.OCCLUDED
        # The visible predicted point without a location stays visible.
        assert pred.points["visible"][1] and np.isnan(pred.points["xy"][1]).all()
        # numpy() still masks hidden points, as sleap-io 0.9 did.
        assert np.isnan(user.numpy()[1]).all()

    # Saved back, the points match what the file stored bit-for-bit.
    out = tmp_path / "resaved.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(
            load_slp(slp_legacy_hidden_complete, lazy=lazy, clean_legacy_points=False),
            str(out),
        )
    with h5py.File(out, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0
        for name, raw in (("points", raw_points), ("pred_points", raw_pred)):
            saved = f[name][()]
            for field in ("x", "y", "visible"):
                np.testing.assert_array_equal(saved[field], raw[field])
            np.testing.assert_array_equal(saved["complete"], raw["complete"])


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_hidden_unlabeled_is_opt_in(tmp_path, slp_legacy_hidden_complete, lazy):
    """`legacy_hidden="unlabeled"` upcasts legacy hidden points to UNLABELED."""
    # Even with v3_defaults on, legacy hidden points stay ABSENT unless opted in.
    with sio.v3_defaults():
        user_v3, _, pred_v3 = load_slp(slp_legacy_hidden_complete, lazy=lazy)[
            0
        ].instances
        assert user_v3.point_states[1] == STATES.ABSENT
        assert pred_v3.point_states[1] == STATES.ABSENT

    labels = load_slp(slp_legacy_hidden_complete, lazy=lazy, legacy_hidden="unlabeled")
    user, other, pred = labels[0].instances
    # Visible points remain VISIBLE and labeled.
    assert user.point_states[0] == STATES.VISIBLE
    assert user.points["labeled"][0] and user.points["visible"][0]
    assert np.isfinite(user.points["xy"][0]).all()
    assert other.point_states.tolist() == [STATES.VISIBLE, STATES.VISIBLE]
    # Hidden user point is upcast to UNLABELED with NaN coordinates.
    assert not user.points["visible"][1]
    assert not user.points["labeled"][1]
    assert np.isnan(user.points["xy"][1]).all()
    assert user.point_states[1] == STATES.UNLABELED
    # Visible predicted point with NaN coordinates becomes hidden -> UNLABELED.
    assert not pred.points["visible"][1]
    assert not pred.points["labeled"][1]
    assert np.isnan(pred.points["xy"][1]).all()
    assert pred.point_states[1] == STATES.UNLABELED
    # Unlabeled points require format 3.0 on save.
    assert sio.resolve_slp_version(labels, warn=False) == "v3"
    out = tmp_path / "upcast.slp"
    save_slp(labels, str(out), slp_version="v3")
    reloaded = load_slp(str(out), lazy=lazy)
    assert reloaded[0].instances[0].point_states.tolist() == [
        STATES.VISIBLE,
        STATES.UNLABELED,
    ]
    assert reloaded[0].instances[2].point_states.tolist() == [
        STATES.VISIBLE,
        STATES.UNLABELED,
    ]


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_point_option_validation(slp_legacy_hidden_complete, lazy):
    """Invalid `clean_legacy_points` or `legacy_hidden` values raise eagerly."""
    with pytest.raises(TypeError, match="clean_legacy_points must be a bool or None"):
        load_slp(slp_legacy_hidden_complete, lazy=lazy, clean_legacy_points="yes")
    for bad in ("occluded", "nan", None, True):
        with pytest.raises(ValueError, match="legacy_hidden must be one of"):
            load_slp(slp_legacy_hidden_complete, lazy=lazy, legacy_hidden=bad)
    with pytest.raises(ValueError, match="can't be combined"):
        load_slp(
            slp_legacy_hidden_complete,
            lazy=lazy,
            clean_legacy_points=False,
            legacy_hidden="unlabeled",
        )


def _load_with_switch(path, lazy, **kwargs):
    with sio.v3_defaults():
        return load_slp(path, lazy=lazy, **kwargs)


@pytest.mark.parametrize("lazy", [False, True])
def test_format_3_0_files_are_not_cleaned_or_upcast(tmp_path, lazy):
    """Format 3.0 point states (including OCCLUDED and ABSENT) are untouched."""
    skeleton = Skeleton(["vis", "occ", "abs", "unl"])
    points = PointsArray.empty(4)
    points["name"] = skeleton.node_names
    points["xy"] = [[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [np.nan, np.nan]]
    points["visible"] = [True, False, False, False]
    points["labeled"] = [True, True, True, False]
    inst = Instance(points=points, skeleton=skeleton)
    labels = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, instances=[inst])])
    v3 = tmp_path / "v3.slp"
    save_slp(labels, str(v3), slp_version="v3")

    expected_states = [
        STATES.VISIBLE,
        STATES.OCCLUDED,
        STATES.ABSENT,
        STATES.UNLABELED,
    ]
    for kwargs in (
        {},
        {"clean_legacy_points": True},
        {"clean_legacy_points": False},
        {"legacy_hidden": "unlabeled"},
    ):
        loaded = load_slp(str(v3), lazy=lazy, **kwargs)[0].instances[0]
        np.testing.assert_array_equal(loaded.point_states, expected_states)
        np.testing.assert_array_equal(loaded.points["xy"][1], [3.0, 4.0])


def test_load_file_honours_legacy_point_options(tmp_path, slp_legacy_hidden_complete):
    """`clean_legacy_points` and `legacy_hidden` reach the reader via `load_file`."""
    path = tmp_path / "copy.slp"
    shutil.copy(slp_legacy_hidden_complete, path)
    assert sio.load_file(str(path))[0].instances[0].point_states[1] == STATES.ABSENT
    assert (
        sio.load_file(str(path), clean_legacy_points=False)[0]
        .instances[0]
        .point_states[1]
        == STATES.OCCLUDED
    )
    assert (
        sio.load_file(str(path), legacy_hidden="unlabeled")[0]
        .instances[0]
        .point_states[1]
        == STATES.UNLABELED
    )
    assert (
        sio.load_file(str(path), lazy=True, legacy_hidden="unlabeled")[0]
        .instances[0]
        .point_states[1]
        == STATES.UNLABELED
    )


# --- The old field name ---------------------------------------------------------------


def test_complete_is_an_alias_of_verified():
    """`points["complete"]` reads and writes `verified`, with a warning."""
    points = PointsArray.empty(3)
    with pytest.warns(DeprecationWarning, match='now called "verified"'):
        points["complete"] = [True, False, True]
    np.testing.assert_array_equal(points["verified"], [True, False, True])
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(points["complete"], [True, False, True])
    with pytest.warns(DeprecationWarning):
        assert points[["xy", "complete"]].dtype.names == ("xy", "verified")
    inst = _instance()
    with pytest.warns(DeprecationWarning):
        inst.points["complete"][0] = True
    assert inst.points["verified"][0]
    # Other keys don't warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        points["visible"]
        points[0]
        points[["xy", "visible"]]


def test_complete_alias_on_single_points():
    """`points[i]["complete"]`, rows of an instance and iteration work too."""
    inst = _instance()
    with pytest.warns(DeprecationWarning) as record:
        assert not inst.points[0]["complete"]
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning):
        inst.points[1]["complete"] = True
    assert inst.points["verified"][1]
    with pytest.warns(DeprecationWarning):
        assert inst["b"]["complete"]
    with pytest.warns(DeprecationWarning):
        assert [bool(p["complete"]) for p in inst.points] == [False, True]
    with pytest.warns(DeprecationWarning) as record:
        inst.points[np.str_("complete")]
    assert record[0].filename == __file__
    # The points dtype still equals the plain structured dtype.
    assert inst.points.dtype == np.dtype(inst.points.dtype.descr)


def test_default_imports_mark_nothing_verified(tmp_path):
    """As sleap-io 0.9, imported keypoints are not marked as verified."""
    from tests.io.test_coco import _write_keypoint_coco

    path = _write_keypoint_coco(tmp_path, [[10, 11, 2, 20, 21, 1, 0, 0, 0, 1, 1, 2]])
    inst = sio.load_coco(str(path))[0].instances[0]
    assert not inst.points["verified"].any()
    inst = sio.load_coco(str(path), visibility_encoding="ternary")[0].instances[0]
    assert inst.points["verified"][0]


def test_load_labels_set_takes_the_legacy_point_options(
    tmp_path, slp_legacy_hidden_complete
):
    """`load_labels_set` forwards `clean_legacy_points` and `legacy_hidden`."""
    folder = tmp_path / "set"
    folder.mkdir()
    shutil.copy(slp_legacy_hidden_complete, folder / "train.slp")
    cleaned = sio.load_labels_set(str(folder))["train"][0].instances[0]
    assert cleaned.point_states[1] == STATES.ABSENT
    kept = sio.load_labels_set(str(folder), clean_legacy_points=False)["train"][
        0
    ].instances[0]
    assert kept.point_states[1] == STATES.OCCLUDED
    upcast = sio.load_labels_set(str(folder), legacy_hidden="unlabeled")["train"][
        0
    ].instances[0]
    assert upcast.point_states[1] == STATES.UNLABELED
    assert np.isnan(upcast.points["xy"][1]).all()


@pytest.mark.parametrize("lazy", [False, True])
def test_all_hidden_old_instance_is_empty_by_default(tmp_path, lazy):
    """An all-hidden legacy instance is empty by default and non-empty if uncleaned."""
    skeleton = Skeleton(["a", "b"])
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton)
    inst.points["visible"] = False
    labels = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, instances=[inst])])
    path = tmp_path / "old.slp"
    save_slp(labels, str(path), slp_version="v2")
    default_inst = load_slp(str(path), lazy=lazy)[0].instances[0]
    assert default_inst.is_empty
    assert default_inst.point_states.tolist() == [STATES.ABSENT, STATES.ABSENT]
    raw_inst = load_slp(str(path), lazy=lazy, clean_legacy_points=False)[0].instances[0]
    assert not raw_inst.is_empty
    assert raw_inst.point_states.tolist() == [STATES.OCCLUDED, STATES.OCCLUDED]
    upcast_inst = load_slp(str(path), lazy=lazy, legacy_hidden="unlabeled")[
        0
    ].instances[0]
    assert upcast_inst.is_empty
    assert upcast_inst.point_states.tolist() == [STATES.UNLABELED, STATES.UNLABELED]


@pytest.mark.parametrize("lazy", [False, True])
def test_clean_legacy_points_in_memory(tmp_path, slp_legacy_hidden_complete, lazy):
    """`Labels.clean_legacy_points` matches the load options, only for old files."""
    labels = load_slp(slp_legacy_hidden_complete, lazy=lazy, clean_legacy_points=False)
    assert labels.source_format_id is not None and labels.source_format_id < 3.0
    reference = load_slp(slp_legacy_hidden_complete)
    copy = labels.copy()
    split = labels.extract([0])
    assert labels.clean_legacy_points() == 2  # One hidden user point, one pred.
    assert labels.clean_legacy_points() == 0  # Already clean.
    for got, want in zip(labels[0].instances, reference[0].instances):
        np.testing.assert_array_equal(got.point_states, want.point_states)
        np.testing.assert_array_equal(got.points["xy"], want.points["xy"])
    # Upcasting already-cleaned legacy labels in memory marks hidden points UNLABELED.
    assert labels.clean_legacy_points(legacy_hidden="unlabeled") == 2
    assert labels.clean_legacy_points(legacy_hidden="unlabeled") == 0
    upcast_ref = load_slp(slp_legacy_hidden_complete, legacy_hidden="unlabeled")
    for got, want in zip(labels[0].instances, upcast_ref[0].instances):
        np.testing.assert_array_equal(got.point_states, want.point_states)
        np.testing.assert_array_equal(got.points["xy"], want.points["xy"])
    # The mark follows copies and extracts.
    assert copy.source_format_id == labels.source_format_id
    assert copy.clean_legacy_points() == 2
    assert split.clean_legacy_points(legacy_hidden="unlabeled") == 2
    assert split[0].instances[0].point_states[1] == STATES.UNLABELED

    # Invalid `legacy_hidden` raises even for non-legacy labels.
    with pytest.raises(ValueError, match="legacy_hidden must be one of"):
        labels.clean_legacy_points(legacy_hidden="occluded")

    # Labels from a format 3.0 file, or built in memory, are left alone.
    v3 = tmp_path / "v3.slp"
    save_slp(
        load_slp(slp_legacy_hidden_complete, clean_legacy_points=False),
        str(v3),
        slp_version="v3",
    )
    from_v3 = load_slp(str(v3), lazy=lazy)
    assert from_v3.source_format_id == 3.0
    assert from_v3.clean_legacy_points() == 0
    assert from_v3.clean_legacy_points(legacy_hidden="unlabeled") == 0
    assert from_v3[0].instances[0].point_states[1] == STATES.OCCLUDED
    built = Labels(
        [LabeledFrame(video=Video("v.mp4"), frame_idx=0, instances=[_instance()])]
    )
    built[0].instances[0].points["visible"][1] = False
    assert built.source_format_id is None
    assert built.clean_legacy_points() == 0
    assert built.clean_legacy_points(legacy_hidden="unlabeled") == 0


def test_source_format_id_follows_saves(tmp_path):
    """A save sets `source_format_id` to the format just written."""
    inst = _instance()
    inst.points["visible"][1] = False  # An occluded estimate.
    labels = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, instances=[inst])])
    # Saved in the 2.x layout on request: occluded estimates need format 3.0, so an
    # explicit "v2" warns that loading the file clears them.
    with pytest.warns(UserWarning, match="occluded"):
        save_slp(labels, str(tmp_path / "a.slp"), slp_version="v2")
    # Built in memory, saved in the 2.x layout: still not an old file, so the
    # clean-up leaves its occluded estimate alone.
    assert labels.source_format_id is None
    assert labels.clean_legacy_points() == 0
    save_slp(labels, str(tmp_path / "b.slp"), slp_version="v3")
    assert labels.source_format_id == 3.0
    # Loaded from an old file, saved in the 2.x layout: still an old file.
    old = load_slp(str(tmp_path / "a.slp"))
    save_slp(old, str(tmp_path / "c.slp"))
    assert old.source_format_id is not None and old.source_format_id < 3.0
    # Saved in the 2.x layout, an occluded estimate reads back as stale and is
    # cleaned by default (or in memory when loaded with clean_legacy_points=False);
    # format 3.0 keeps it.
    assert load_slp(str(tmp_path / "a.slp"))[0].instances[0].point_states[1] == (
        STATES.ABSENT
    )
    raw_old = load_slp(str(tmp_path / "a.slp"), clean_legacy_points=False)
    assert raw_old.clean_legacy_points() == 1
    from_v3 = load_slp(str(tmp_path / "b.slp"))
    assert from_v3[0].instances[0].point_states[1] == STATES.OCCLUDED
    assert from_v3.clean_legacy_points() == 0


def test_old_file_without_format_id_counts_as_old(tmp_path, slp_legacy_hidden_complete):
    """An old-layout file with no `format_id` is an old file for the clean-up."""
    path = tmp_path / "no_format.slp"
    shutil.copy(slp_legacy_hidden_complete, path)
    with h5py.File(path, "r+") as f:
        del f["metadata"].attrs["format_id"]
    labels = load_slp(str(path))
    assert labels.source_format_id == 1.0
    assert labels[0].instances[0].point_states[1] == STATES.ABSENT
    raw = load_slp(str(path), clean_legacy_points=False)
    assert raw.source_format_id == 1.0
    assert raw.clean_legacy_points() > 0


def test_slp_module_readers_take_legacy_point_options(
    tmp_path, slp_legacy_hidden_complete
):
    """Direct `slp` module readers forward `clean_legacy_points` and `legacy_hidden`."""
    from sleap_io.io import slp

    assert (
        slp.read_labels(slp_legacy_hidden_complete, legacy_hidden="unlabeled")[0]
        .instances[0]
        .point_states[1]
        == STATES.UNLABELED
    )
    assert (
        slp._read_labels_lazy(slp_legacy_hidden_complete, legacy_hidden="unlabeled")[0]
        .instances[0]
        .point_states[1]
        == STATES.UNLABELED
    )
    assert (
        slp.read_labels(slp_legacy_hidden_complete, clean_legacy_points=False)[0]
        .instances[0]
        .point_states[1]
        == STATES.OCCLUDED
    )
    assert (
        slp._read_labels_lazy(slp_legacy_hidden_complete, clean_legacy_points=False)[0]
        .instances[0]
        .point_states[1]
        == STATES.OCCLUDED
    )
    folder = tmp_path / "slp_set"
    folder.mkdir()
    shutil.copy(slp_legacy_hidden_complete, folder / "split.slp")
    labels_set = slp.read_labels_set(str(folder), legacy_hidden="unlabeled")
    assert labels_set["split"][0].instances[0].point_states[1] == STATES.UNLABELED


@pytest.mark.parametrize("lazy", [False, True])
def test_remote_url_load_honours_legacy_point_options(
    httpserver, slp_legacy_hidden_complete, lazy
):
    """URL loads in `load_slp` honour `clean_legacy_points` and `legacy_hidden`."""
    from pathlib import Path

    raw_bytes = Path(slp_legacy_hidden_complete).read_bytes()
    httpserver.expect_request("/legacy.slp").respond_with_data(
        raw_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/legacy.slp")

    default = load_slp(url, open_videos=False, lazy=lazy, stream_mode="download")
    assert default[0].instances[0].point_states[1] == STATES.ABSENT

    kept = load_slp(
        url,
        open_videos=False,
        lazy=lazy,
        stream_mode="download",
        clean_legacy_points=False,
    )
    assert kept[0].instances[0].point_states[1] == STATES.OCCLUDED

    upcast = load_slp(
        url,
        open_videos=False,
        lazy=lazy,
        stream_mode="download",
        legacy_hidden="unlabeled",
    )
    assert upcast[0].instances[0].point_states[1] == STATES.UNLABELED
    assert np.isnan(upcast[0].instances[0].points["xy"][1]).all()
