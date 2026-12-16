"""Tests for the sleap_io.model.record_metadata module."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from sleap_io import Instance, LabeledFrame, PredictedInstance, Skeleton, Video
from sleap_io.model.bbox import UserBoundingBox
from sleap_io.model.record_metadata import (
    PointMetadata,
    RecordMetadata,
    merge_metadata,
    metadata_column_kinds,
    metadata_kind,
    normalize_metadata_value,
    normalize_point_metadata_values,
    point_metadata_column_kinds,
    remap_point_metadata,
    to_metadata,
    to_point_metadata,
)


def test_normalize_metadata_value_scalars():
    """Python scalars pass through and numpy scalars become Python scalars."""
    assert normalize_metadata_value(None) is None
    assert normalize_metadata_value(True) is True
    assert normalize_metadata_value("a") == "a"
    assert normalize_metadata_value(3) == 3
    assert normalize_metadata_value(2.5) == 2.5

    for value, expected_type in [
        (np.bool_(True), bool),
        (np.int64(3), int),
        (np.uint8(3), int),
        (np.float32(2.5), float),
        (np.str_("a"), str),
    ]:
        normalized = normalize_metadata_value(value)
        assert type(normalized) is expected_type
        assert normalized == value


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, (1,), np.array([1]), b"x"])
def test_normalize_metadata_value_rejects_nested(value):
    """Nested and non-scalar values raise."""
    with pytest.raises(TypeError, match="JSON-encode"):
        normalize_metadata_value(value)


def test_metadata_kind():
    """Each normalized value maps to one kind, with bool distinct from int."""
    assert metadata_kind(True) == "bool"
    assert metadata_kind(1) == "int"
    assert metadata_kind(1.0) == "float"
    assert metadata_kind("1") == "str"


def test_record_metadata_validates_on_set():
    """Invalid keys and values raise when they are set."""
    md = RecordMetadata({"area": np.float64(1.5)}, iscrowd=np.bool_(False))
    assert md == {"area": 1.5, "iscrowd": False}
    assert type(md["iscrowd"]) is bool

    with pytest.raises(TypeError):
        md["bbox"] = [1, 2, 3, 4]
    with pytest.raises(TypeError):
        md.update({"bbox": [1, 2]})
    with pytest.raises(TypeError):
        md.setdefault("bbox", {"x": 1})
    with pytest.raises(TypeError):
        md |= {"bbox": [1]}
    with pytest.raises(TypeError, match="strings"):
        md[1] = 1
    with pytest.raises(ValueError, match="non-empty"):
        md[""] = 1
    with pytest.raises(ValueError, match="'/'"):
        md["a/b"] = 1
    assert "bbox" not in md


@pytest.mark.parametrize("key", [".", ".."])
def test_record_metadata_rejects_dot_keys(key):
    """`.` and `..` can't be stored as HDF5 group names, so they are rejected."""
    md = RecordMetadata()
    with pytest.raises(ValueError, match="'.' or '..'"):
        md[key] = 1
    with pytest.raises(ValueError, match="'.' or '..'"):
        RecordMetadata({key: 1})
    assert md == {}
    # Keys that only contain dots are fine.
    md["..."] = 1
    md[".a"] = 2
    assert md == {"...": 1, ".a": 2}


def test_record_metadata_rejects_nul_keys():
    """HDF5 truncates names at a NUL character, so such keys are rejected."""
    md = RecordMetadata()
    with pytest.raises(ValueError, match="NUL"):
        md["a\x00b"] = 1
    assert md == {}


@pytest.mark.parametrize("key", [".", ".."])
def test_metadata_on_records_rejects_dot_keys(key):
    """Instance, frame and box metadata reject `.` and `..` keys when set."""
    inst = Instance.empty(Skeleton(["A"]))
    lf = LabeledFrame(video=Video("test.mp4"), frame_idx=0)
    box = UserBoundingBox(x1=0, y1=0, x2=1, y2=1)
    for record in (inst, lf, box):
        with pytest.raises(ValueError, match="'.' or '..'"):
            record.metadata[key] = 1
        with pytest.raises(ValueError, match="'.' or '..'"):
            record.metadata = {key: 1}
        assert record.metadata == {}


def test_record_metadata_dict_methods():
    """setdefault, |= and copy keep the validated type."""
    md = RecordMetadata()
    assert md.setdefault("id", np.int32(7)) == 7
    assert md.setdefault("id", 8) == 7
    md |= {"name": "a"}
    assert md == {"id": 7, "name": "a"}

    md_copy = md.copy()
    assert isinstance(md_copy, RecordMetadata)
    assert md_copy == md and md_copy is not md


def test_record_metadata_none_means_missing():
    """None is stored as a missing value."""
    md = RecordMetadata(score=None)
    assert md["score"] is None


def test_record_metadata_pickle_and_copy():
    """Pickling and copying keep the type and items."""
    md = RecordMetadata(a=1, b="x")
    for restored in (pickle.loads(pickle.dumps(md)), copy.deepcopy(md)):
        assert isinstance(restored, RecordMetadata)
        assert restored == md


def test_to_metadata():
    """The converter accepts mappings and None and rejects other types."""
    assert to_metadata(None) == {}
    md = RecordMetadata(a=1)
    assert to_metadata(md) is md
    assert isinstance(to_metadata({"a": 1}), RecordMetadata)
    with pytest.raises(TypeError, match="dict"):
        to_metadata([("a", 1)])
    with pytest.raises(TypeError):
        to_metadata({"a": [1]})


def test_merge_metadata_target_wins():
    """Merging combines keys, the target winning ties."""
    merged = merge_metadata({"a": 1, "b": 2}, {"b": 20, "c": 30})
    assert merged == {"a": 1, "b": 2, "c": 30}
    assert isinstance(merged, RecordMetadata)


def _records(*values):
    """Make records whose metadata key "k" holds each value."""
    return [SimpleNamespace(metadata=RecordMetadata(k=value)) for value in values]


@pytest.mark.parametrize(
    "values,kind",
    [
        ((True, False), "bool"),
        ((1, 2), "int"),
        ((1.5, 2.5), "float"),
        (("a", "b"), "str"),
        ((1, 2.5), "float"),
        ((2.5, 1), "float"),
        ((None, 1), "int"),
        ((2**60, 3), "int"),
    ],
)
def test_metadata_column_kinds(values, kind):
    """Records sharing a kind (or mixing int and float) give one kind per key."""
    assert metadata_column_kinds(_records(*values), "instances") == {"k": kind}


def test_metadata_column_kinds_all_none():
    """Keys whose values are all None have no kind."""
    assert metadata_column_kinds(_records(None, None), "instances") == {}


@pytest.mark.parametrize(
    "values", [(True, 1), (1, "1"), (1.0, "a"), (False, 0.0), ("a", True)]
)
def test_metadata_column_kinds_rejects_mixes(values):
    """Mixing kinds other than int with float raises."""
    with pytest.raises(TypeError, match="mixes"):
        metadata_column_kinds(_records(*values), "instances")


@pytest.mark.parametrize("values", [(2**60, 1.5), (1.5, 2**60), (-(2**60), 0.5)])
def test_metadata_column_kinds_rejects_big_int_float_mix(values):
    """Integers beyond 2^53 can't be widened to float."""
    with pytest.raises(TypeError, match="2\\^53"):
        metadata_column_kinds(_records(*values), "instances")


def test_metadata_on_records():
    """Instances, frames and boxes validate metadata on construction and set."""
    skel = Skeleton(["A"])
    inst = Instance.empty(skel)
    assert inst.metadata == {}
    inst.metadata["ann_id"] = np.int64(5)
    assert type(inst.metadata["ann_id"]) is int

    inst.metadata = {"iscrowd": False}
    assert isinstance(inst.metadata, RecordMetadata)
    with pytest.raises(TypeError):
        inst.metadata = {"bbox": [0, 0, 1, 1]}

    lf = LabeledFrame(video=Video("test.mp4"), frame_idx=0, metadata={"image_id": 1})
    assert isinstance(lf.metadata, RecordMetadata)
    with pytest.raises(TypeError):
        lf.metadata["file"] = {"name": "a"}

    box = UserBoundingBox(x1=0, y1=0, x2=1, y2=1, metadata={"area": 1.0})
    assert box.metadata == {"area": 1.0}
    with pytest.raises(TypeError):
        UserBoundingBox(x1=0, y1=0, x2=1, y2=1, metadata={"bbox": [1]})


def test_record_metadata_shallow_copy():
    """`copy.copy` returns an independent `RecordMetadata`."""
    md = RecordMetadata(a=1)
    md_copy = copy.copy(md)
    md_copy["b"] = 2
    assert isinstance(md_copy, RecordMetadata)
    assert md == {"a": 1}


def test_set_attrs_state_defaults_plain_fields():
    """Fields missing from a state get their plain (non-factory) defaults too."""
    inst = Instance.empty(Skeleton(["A"]), tracking_score=0.5)
    state = inst.__getstate__()
    del state["tracking_score"]
    restored = Instance.__new__(Instance)
    restored.__setstate__(state)
    assert restored.tracking_score is None


def test_normalize_point_metadata_values_arrays_and_sequences():
    """Arrays and sequences of supported scalars normalize to canonical 1-D arrays."""
    arr_b = normalize_point_metadata_values(np.array([True, False]), n_points=2)
    assert arr_b.dtype == bool and arr_b.tolist() == [True, False]

    arr_i = normalize_point_metadata_values(
        np.array([1, 2], dtype=np.int32), n_points=2
    )
    assert arr_i.dtype == np.int64 and arr_i.tolist() == [1, 2]

    arr_u = normalize_point_metadata_values(
        np.array([0, 255], dtype=np.uint8), n_points=2
    )
    assert arr_u.dtype == np.int64 and arr_u.tolist() == [0, 255]

    arr_f = normalize_point_metadata_values(
        np.array([0.25, np.nan], dtype=np.float32), n_points=2
    )
    assert arr_f.dtype == np.float64
    assert arr_f[0] == 0.25 and np.isnan(arr_f[1])

    arr_s = normalize_point_metadata_values(np.array(["a", "bb"]), n_points=2)
    assert arr_s.dtype == object and arr_s.tolist() == ["a", "bb"]

    # Sequences with None and int+float widening.
    assert normalize_point_metadata_values([True, False]).dtype == bool
    assert normalize_point_metadata_values([1, 2]).dtype == np.int64
    mixed_f = normalize_point_metadata_values([1, 2.5, None])
    assert mixed_f.dtype == np.float64
    assert mixed_f[0] == 1.0 and mixed_f[1] == 2.5 and np.isnan(mixed_f[2])

    sparse_b = normalize_point_metadata_values([True, None, False])
    assert sparse_b.dtype == object and sparse_b.tolist() == [True, None, False]

    sparse_i = normalize_point_metadata_values([1, None, 3])
    assert sparse_i.dtype == object and sparse_i.tolist() == [1, None, 3]

    all_none = normalize_point_metadata_values([None, None], n_points=2)
    assert all_none.dtype == object and all_none.tolist() == [None, None]

    # Returned array is an independent copy of caller input.
    src = np.array([1.0, 2.0])
    out = normalize_point_metadata_values(src, n_points=2)
    src[0] = 99.0
    assert out[0] == 1.0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        1,
        1.5,
        "ab",
        b"ab",
        {"a": 1},
        [True, 1],
        [1, "a"],
        ["a", np.nan],
        [True, np.nan],
        [[1], [2]],
        [2**60, 1.5],
        [-(2**60), np.nan],
        np.array([1 + 2j, 3 + 4j]),
        np.array([b"a", b"b"]),
    ],
)
def test_normalize_point_metadata_values_rejects_invalid_types(bad):
    """Unsupported shapes/types and mixed kinds raise TypeError."""
    with pytest.raises(TypeError):
        normalize_point_metadata_values(bad)


def test_normalize_point_metadata_values_rejects_bad_shapes_and_overflow():
    """Non-1-D shapes, mismatched lengths and int64 overflow raise."""
    with pytest.raises(ValueError, match="1-D"):
        normalize_point_metadata_values(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="1-D"):
        normalize_point_metadata_values(np.array(1.0))
    with pytest.raises(ValueError, match="skeleton nodes"):
        normalize_point_metadata_values([1.0, 2.0], n_points=3)
    with pytest.raises(ValueError, match="skeleton nodes"):
        normalize_point_metadata_values(np.array([1.0, 2.0]), n_points=3)
    with pytest.raises(OverflowError):
        normalize_point_metadata_values(np.array([2**63], dtype=np.uint64))
    with pytest.raises(OverflowError):
        normalize_point_metadata_values([2**63])


def test_point_metadata_dict_methods_equality_copy_pickle():
    """PointMetadata validates on mutation and supports eq, copy and pickle."""
    pm = PointMetadata({"p": [0.5, None]}, n_points=2)
    assert pm.n_points == 2
    assert pm["p"].dtype == np.float64
    assert pm.setdefault("flag", [True, False]).tolist() == [True, False]
    assert pm.setdefault("flag", [False, False]).tolist() == [True, False]
    pm |= {"note": ["a", None]}

    # Atomic update: invalid entry leaves existing state untouched.
    with pytest.raises(ValueError, match="skeleton nodes"):
        pm.update({"good": [1, 2], "bad": [1, 2, 3]})
    assert "good" not in pm

    # Invalid keys rejected.
    for bad_key in ("", "a/b", ".", "..", "a\x00b"):
        with pytest.raises(ValueError):
            pm[bad_key] = [1, 2]
    with pytest.raises(TypeError, match="strings"):
        pm[1] = [1, 2]

    # NaN-aware, strict bool-vs-int equality.
    pm_same = PointMetadata(
        {
            "p": np.array([0.5, np.nan]),
            "flag": np.array([True, False]),
            "note": ["a", None],
        },
        n_points=2,
    )
    assert pm == pm_same
    assert not (pm != pm_same)
    pm_int_flag = PointMetadata(
        {
            "p": np.array([0.5, np.nan]),
            "flag": np.array([1, 0]),
            "note": ["a", None],
        },
        n_points=2,
    )
    assert pm != pm_int_flag
    assert PointMetadata() == {}

    # | and ror return PointMetadata with copied arrays.
    merged = pm | {"extra": [10, 20]}
    assert isinstance(merged, PointMetadata)
    assert merged.n_points == 2
    rmerged = {"extra": [10, 20]} | pm
    assert isinstance(rmerged, PointMetadata)
    assert rmerged["extra"].tolist() == [10, 20]

    # copy, deepcopy and pickle produce independent arrays and keep n_points.
    for restored in (
        pm.copy(),
        copy.copy(pm),
        copy.deepcopy(pm),
        pickle.loads(pickle.dumps(pm)),
    ):
        assert isinstance(restored, PointMetadata)
        assert restored == pm
        assert restored.n_points == 2
        assert restored["p"] is not pm["p"]
        restored["p"][0] = 0.0
        assert pm["p"][0] == 0.5


def test_to_point_metadata_and_column_kinds():
    """to_point_metadata binds lengths and point_metadata_column_kinds checks kinds."""
    assert to_point_metadata(None, n_points=3).n_points == 3
    pm_unbound = PointMetadata({"a": [1, 2]})
    bound = to_point_metadata(pm_unbound, n_points=2)
    assert bound is pm_unbound and bound.n_points == 2
    with pytest.raises(ValueError, match="expected 3"):
        to_point_metadata(pm_unbound, n_points=3)
    with pytest.raises(TypeError, match="dict"):
        to_point_metadata([("a", [1, 2])])

    skel = Skeleton(["A", "B"])
    i0 = Instance.empty(skel)
    i1 = Instance.empty(skel)
    i0.point_metadata["k_int_float"] = [1, None]
    i1.point_metadata["k_int_float"] = [2.5, np.nan]
    i0.point_metadata["k_all_nan"] = [np.nan, np.nan]
    i1.point_metadata["k_all_none"] = [None, None]
    i0.point_metadata["k_bool"] = [True, False]
    i1.point_metadata["k_str"] = ["x", "y"]
    assert point_metadata_column_kinds([i0, i1], "points") == {
        "k_int_float": "float",
        "k_bool": "bool",
        "k_str": "str",
    }

    # In-place mutation of an object array to an invalid mix is caught before save.
    i1.point_metadata["k_str"][0] = 123
    with pytest.raises(TypeError, match="mixes"):
        point_metadata_column_kinds([i0, i1], "points")

    # INT64_MIN doesn't overflow abs(), and mixing with float raises 2^53 error.
    p0 = PredictedInstance.empty(skel)
    p1 = PredictedInstance.empty(skel)
    p0.point_metadata["big"] = np.array([-(2**63), 0], dtype=np.int64)
    assert point_metadata_column_kinds([p0, p1], "pred_points") == {"big": "int"}
    p1.point_metadata["big"] = [1.5, 2.5]
    with pytest.raises(TypeError, match="2\\^53"):
        point_metadata_column_kinds([p0, p1], "pred_points")


def test_remap_point_metadata():
    """Remapping reorders, expands with missing values, and compacts on subsetting."""
    pm = PointMetadata(
        {
            "p": [0.1, 0.2, 0.3],
            "flag": [True, False, None],
            "idx": [10, 20, 30],
            "tag": ["a", "b", "c"],
        },
        n_points=3,
    )
    # Reorder all nodes -> dense arrays stay dense.
    reordered = remap_point_metadata(pm, [2, 0, 1], [0, 1, 2], new_n=3)
    assert reordered["idx"].dtype == np.int64
    assert reordered["idx"].tolist() == [20, 30, 10]
    assert reordered["p"].tolist() == [0.2, 0.3, 0.1]

    # Expand with an unmapped node -> unmapped slot becomes missing (NaN / None).
    expanded = remap_point_metadata(pm, [0, 2], [0, 1], new_n=3)
    assert (
        expanded["p"][0] == 0.1
        and np.isnan(expanded["p"][1])
        and expanded["p"][2] == 0.2
    )
    assert expanded["idx"].dtype == object and expanded["idx"].tolist() == [
        10,
        None,
        20,
    ]
    assert expanded["flag"].tolist() == [True, None, False]

    # Subsetting out the None node compacts sparse bool back to bool dtype.
    subset = remap_point_metadata(pm, [0, 1], [0, 1], new_n=2)
    assert subset["flag"].dtype == bool and subset["flag"].tolist() == [True, False]

    # Disjoint mapping drops empty columns and sets n_points.
    disjoint = remap_point_metadata(pm, [], [], new_n=4)
    assert disjoint == {} and disjoint.n_points == 4

    # In-place numpy scalars (np.float32(nan), np.bool_) in object arrays.
    pm_mut = PointMetadata({"k": [1, None], "b": [True, None]}, n_points=2)
    pm_mut["k"][1] = np.float32(np.nan)
    pm_mut["b"][1] = np.bool_(False)
    pm_ref = PointMetadata({"k": [1.0, np.nan], "b": [True, False]}, n_points=2)
    assert pm_mut == pm_ref
    assert pm_mut != PointMetadata({"k": [1.0, np.nan], "b": [1, 0]}, n_points=2)
    # Remapping only the np.float32(nan) node treats it as missing and omits `k`.
    only_nan = remap_point_metadata(pm_mut, [0], [1], new_n=1)
    assert "k" not in only_nan
    assert only_nan["b"].dtype == bool and only_nan["b"].tolist() == [False]


def test_point_metadata_rejects_bad_n_points():
    """The expected point count must be a non-negative integer."""
    with pytest.raises(TypeError, match="non-negative int"):
        PointMetadata(n_points=True)
    with pytest.raises(ValueError, match="non-negative"):
        PointMetadata(n_points=-1)


def test_point_metadata_inequality_and_unsupported_operands():
    """Differing keys, lengths and values compare unequal; non-mappings don't merge."""
    pm = PointMetadata({"a": [1, None]})
    assert pm != PointMetadata({"b": [1, None]})
    assert pm != PointMetadata({"a": [1, None, 2]})
    assert pm != PointMetadata({"a": [None, 1]})
    assert pm != PointMetadata({"a": [2, None]})
    assert pm != {"a": [1, None]}  # A list isn't a column.
    assert pm != 3
    with pytest.raises(TypeError):
        pm | 3
    with pytest.raises(TypeError):
        3 | pm


def test_to_point_metadata_rebinds_empty_to_new_length():
    """An empty mapping bound to one length can be reused for another, unchanged."""
    empty = PointMetadata(n_points=2)
    rebound = to_point_metadata(empty, n_points=3)
    assert rebound == {} and rebound.n_points == 3
    assert empty.n_points == 2


def test_point_metadata_column_kinds_checks_arrays_changed_in_place():
    """Object arrays are validated again, since they can be changed in place."""
    inst = Instance.empty(Skeleton(["A", "B", "C"]))

    inst.point_metadata["k"] = [2**60, None, None]
    assert point_metadata_column_kinds([inst], "points") == {"k": "int"}
    inst.point_metadata["k"][1] = 0.5
    with pytest.raises(TypeError, match=r"'k' in points: .*2\^53"):
        point_metadata_column_kinds([inst], "points")

    inst.point_metadata["k"] = [1, None, None]
    inst.point_metadata["k"][1] = 2**63
    with pytest.raises(OverflowError, match="'k' in points"):
        point_metadata_column_kinds([inst], "points")


def test_point_metadata_column_kinds_empty_skeleton_and_replaced_points():
    """Zero-node columns have no kind; a length that stops matching raises."""
    no_nodes = Instance.empty(Skeleton([]))
    no_nodes.point_metadata["k"] = np.array([], dtype=bool)
    inst = Instance.empty(Skeleton(["A", "B"]))
    inst.point_metadata["k"] = ["x", "y"]
    assert point_metadata_column_kinds([no_nodes, inst], "points") == {"k": "str"}

    inst.points = inst.points[:1]
    with pytest.raises(ValueError, match="has length 2, expected 1"):
        point_metadata_column_kinds([inst], "points")


def test_remap_point_metadata_drops_float_left_all_missing():
    """A float column whose remaining nodes are all NaN is omitted."""
    pm = PointMetadata({"p": [0.5, np.nan]})
    assert remap_point_metadata(pm, [0], [1], new_n=1) == {}
