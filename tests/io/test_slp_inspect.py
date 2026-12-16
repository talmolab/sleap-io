"""Tests for lightweight SLP and Analysis HDF5 inspection."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

import sleap_io as sio
from sleap_io.io._slp_inspect import (
    AnalysisH5Info,
    SlpFileInfo,
    TableInfo,
    count_legacy_point_issues,
    inspect_analysis_h5_file,
    inspect_slp_file,
)
from sleap_io.io.format_defaults import v3_defaults
from sleap_io.model.bbox import UserBoundingBox
from sleap_io.model.centroid import UserCentroid
from sleap_io.model.event import EventType, PredictedEvent, UserEvent
from sleap_io.model.instance import Instance, PredictedInstance
from sleap_io.model.labeled_frame import LabeledFrame
from sleap_io.model.labels import Labels
from sleap_io.model.preview import PreviewFrame
from sleap_io.model.skeleton import Skeleton
from sleap_io.model.video import Video
from sleap_io.version import __version__

SLP_DATA_DIR = Path(__file__).parent.parent / "data" / "slp"


def _make_sample_labels() -> Labels:
    """Create a small in-memory Labels with user and predicted instances."""
    skel = Skeleton(["head", "tail"])
    video = Video.from_filename("fake_video.mp4")

    user_pts = Instance.from_numpy(
        np.array([[10.0, 20.0], [30.0, 40.0]]), skeleton=skel
    )
    user_pts.points["verified"] = [True, False]

    pred_pts = PredictedInstance.from_numpy(
        np.array([[12.0, 22.0], [np.nan, np.nan]]),
        skeleton=skel,
        point_scores=np.array([0.9, 0.1]),
        score=0.85,
    )

    lf = LabeledFrame(video=video, frame_idx=0, instances=[user_pts, pred_pts])
    return Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])


# ---------------------------------------------------------------------------
# Real legacy / mixed fixture tests
# ---------------------------------------------------------------------------


def test_inspect_all_slp_fixtures_roundtrip_json():
    """Every real .slp test fixture inspects cleanly and serializes to JSON."""
    slp_files = sorted(SLP_DATA_DIR.glob("*.slp"))
    assert len(slp_files) > 0
    for path in slp_files:
        info = inspect_slp_file(path)
        assert isinstance(info, SlpFileInfo), f"Failed on {path.name}"
        assert info.readable is True
        assert info.unreadable_reason is None
        serialized = json.dumps(info.to_dict())
        parsed = json.loads(serialized)
        assert parsed["layout"] == info.layout
        assert parsed["format_label"] == info.format_label()


def test_inspect_v2_compound_fixture():
    info = inspect_slp_file(SLP_DATA_DIR / "typical.slp")
    assert info is not None
    assert info.format_id == 1.2
    assert info.effective_format_id == 1.2
    assert info.layout == "v2_compound"
    assert info.sleap_16_compatible is True
    assert info.readable is True
    assert info.compression == "uncompressed"
    assert info.has_embedded_videos is False
    assert info.embedded_image_formats == []
    assert info.unknown_toplevel == []
    assert info.unknown_columns == {}
    assert info.v3_reasons == []
    assert info.resave_layout == "v2"
    assert info.point_states == {
        "visible": 6,
        "occluded": 0,
        "absent": 0,
        "unlabeled": 0,
        "verified": 6,
        "total": 6,
    }
    assert info.legacy_points == {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }
    assert info.format_label() == (
        "SLP 1.2 (2.x compound, uncompressed — SLEAP 1.6 compatible)"
    )


def test_inspect_h5wasm_flat2d_fixture():
    info = inspect_slp_file(SLP_DATA_DIR / "legacy_h5wasm_flat.slp")
    assert info is not None
    assert info.format_id == 1.2
    assert info.layout == "v2_flat2d"
    assert info.sleap_16_compatible is True
    assert info.readable is True
    assert info.compression == "uncompressed"
    assert info.unknown_columns == {}
    table_map = {t.name: t for t in info.tables}
    for name in ("/frames", "/instances", "/points", "/pred_points"):
        assert table_map[name].layout == "flat2d"
    assert info.format_label() == "SLP 1.2 (2.x flat-2D / sleap-io.js, uncompressed)"


def test_inspect_mixed_layout_fixture():
    info = inspect_slp_file(SLP_DATA_DIR / "mixed_layout.slp")
    assert info is not None
    assert info.format_id == 3.0
    assert info.effective_format_id == 3.0
    assert info.layout == "mixed"
    assert info.sleap_16_compatible is False
    assert info.readable is True
    assert info.legacy_points is None
    assert info.resave_layout == "v3"
    table_map = {t.name: t for t in info.tables}
    assert table_map["/frames"].layout == "compound"
    assert table_map["/instances"].layout == "compound"
    assert table_map["/points"].layout == "columnar"
    assert table_map["/pred_points"].layout == "columnar"
    assert info.point_states["unlabeled"] == 1
    assert any("not labeled" in r for r in info.v3_reasons)
    assert "mixed layout" in info.format_label()
    assert "requires sleap-io >= 0.10" in info.format_label()


def test_inspect_legacy_tables_fixture_not_mixed():
    """2.8 file with columnar /bboxes and compound tables is v2_compound."""
    info = inspect_slp_file(SLP_DATA_DIR / "legacy_tables.slp")
    assert info is not None
    assert info.format_id == 2.8
    assert info.layout == "v2_compound"
    assert info.sleap_16_compatible is True
    assert info.unknown_toplevel == []
    assert info.unknown_columns == {}
    table_map = {t.name: t for t in info.tables}
    assert table_map["/bboxes"].layout == "columnar"
    assert table_map["/rois"].layout == "compound"
    assert table_map["/masks"].layout == "compound"
    assert table_map["/label_images"].layout == "compound"
    assert table_map["/label_images/objects"].layout == "compound"
    assert table_map["/identity/links"].layout == "compound"
    assert table_map["/categories/links"].layout == "compound"
    assert table_map["/session_data/frame_groups"].layout == "compound"
    assert table_map["/session_data/instance_groups"].layout == "compound"
    assert table_map["/session_data/instance_group_members"].layout == "compound"


def test_inspect_legacy_hidden_complete_fixture():
    info = inspect_slp_file(SLP_DATA_DIR / "legacy_hidden_complete.slp")
    assert info is not None
    assert info.point_states == {
        "visible": 4,
        "occluded": 1,
        "absent": 1,
        "unlabeled": 0,
        "verified": 6,
        "total": 6,
    }
    assert info.legacy_points == {
        "stale_hidden_coords": 1,
        "visible_nan": 1,
        "total_affected": 2,
    }


def test_inspect_embedded_pkg_fixtures():
    info = inspect_slp_file(SLP_DATA_DIR / "minimal_instance.pkg.slp")
    assert info is not None
    assert info.has_embedded_videos is True
    assert info.embedded_image_formats == ["png"]

    info2 = inspect_slp_file(SLP_DATA_DIR / "legacy_negative_frames.pkg.slp")
    assert info2 is not None
    assert info2.has_embedded_videos is True
    assert info2.embedded_image_formats == ["png"]
    assert info2.format_id == 1.4
    assert info2.format_label() == (
        "SLP 1.4 (2.x compound, uncompressed — SLEAP 1.6 compatible)"
    )


# ---------------------------------------------------------------------------
# Empty files & missing format_id (legacy 1.0)
# ---------------------------------------------------------------------------


def test_inspect_empty_hdf5_file(tmp_path):
    p = tmp_path / "empty.slp"
    with h5py.File(p, "w"):
        pass

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id is None
    assert info.effective_format_id is None
    assert info.layout == "empty"
    assert info.compression == "none"
    assert info.readable is True
    assert info.sleap_16_compatible is False
    assert info.tables == []
    assert info.legacy_points is None


def test_inspect_metadata_only_empty_slp(tmp_path):
    p = tmp_path / "meta_only.slp"
    with h5py.File(p, "w") as f:
        grp = f.create_group("metadata")
        grp.attrs["format_id"] = 3.0

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id == 3.0
    assert info.layout == "empty"
    assert info.compression == "none"
    assert info.sleap_16_compatible is False


def test_inspect_saved_empty_labels_v2_and_v3(tmp_path):
    p_v2 = tmp_path / "empty_v2.slp"
    p_v3 = tmp_path / "empty_v3.slp"
    sio.save_slp(Labels(), p_v2, slp_version="v2")
    sio.save_slp(Labels(), p_v3, slp_version="v3")

    info_v2 = inspect_slp_file(p_v2)
    assert info_v2 is not None
    assert info_v2.layout == "v2_compound"
    assert info_v2.compression == "uncompressed"
    assert info_v2.sleap_16_compatible is True

    info_v3 = inspect_slp_file(p_v3)
    assert info_v3 is not None
    assert info_v3.layout == "v3_columnar"
    assert info_v3.compression == "uncompressed"
    assert info_v3.sleap_16_compatible is False


def test_inspect_legacy_1_0_without_format_id(tmp_path):
    p = tmp_path / "no_format_id.slp"
    pts_dtype = np.dtype(
        [("x", "f8"), ("y", "f8"), ("visible", "?"), ("complete", "?")]
    )
    with h5py.File(p, "w") as f:
        f.create_group("metadata")  # intentionally no format_id attr
        f.create_dataset(
            "points",
            data=np.array([(10.0, 20.0, False, True)], dtype=pts_dtype),
        )
        f.create_dataset("pred_points", data=np.empty(0, dtype=pts_dtype))

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id is None
    assert info.effective_format_id == 1.0
    assert info.layout == "v2_compound"
    assert info.sleap_16_compatible is True
    assert info.legacy_points == {
        "stale_hidden_coords": 1,
        "visible_nan": 0,
        "total_affected": 1,
    }
    assert info.format_label() == (
        "SLP 1.0 (2.x compound, uncompressed — SLEAP 1.6 compatible)"
    )


# ---------------------------------------------------------------------------
# SLP 3.0 columnar, compression modes, secondary tables, events, centroids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("compression", "expected"),
    [
        (None, "uncompressed"),
        ("gzip", "gzip"),
        ("lzf", "lzf"),
    ],
)
def test_inspect_v3_columnar_and_compression(tmp_path, compression, expected):
    labels = _make_sample_labels()
    # Remove predicted instances so /pred_points has 0 rows — must NOT report "mixed"!
    labels.labeled_frames[0].instances = [labels.labeled_frames[0].instances[0]]
    p = tmp_path / f"v3_{expected}.slp"
    sio.save_slp(labels, p, slp_version="v3", compression=compression)

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id == 3.0
    assert info.effective_format_id == 3.0
    assert info.layout == "v3_columnar"
    assert info.compression == expected
    assert info.sleap_16_compatible is False
    assert info.readable is True
    assert info.legacy_points is None
    assert info.resave_layout == "v3"
    assert info.format_label() == (
        f"SLP 3.0 (columnar, {expected} — requires sleap-io >= 0.10)"
    )


def test_inspect_mixed_compression(tmp_path):
    labels = _make_sample_labels()
    p = tmp_path / "v3_mixed_comp.slp"
    sio.save_slp(labels, p, slp_version="v3", compression="gzip")

    # Replace /points/x with uncompressed dataset to create per-table mixed compression.
    with h5py.File(p, "a") as f:
        x_data = f["points/x"][:]
        del f["points/x"]
        f["points"].create_dataset("x", data=x_data)

    info = inspect_slp_file(p)
    assert info is not None
    table_map = {t.name: t for t in info.tables}
    assert table_map["/points"].compression == "mixed"
    assert info.compression == "mixed"


def test_inspect_v3_all_tables_centroids_and_events(tmp_path):
    labels = sio.load_slp(SLP_DATA_DIR / "legacy_tables.slp", open_videos=False)
    labels.labeled_frames[0].centroids.append(UserCentroid(x=5.0, y=6.0))
    ev_type = EventType(name="groom")
    labels.event_types.append(ev_type)
    labels.events.append(
        UserEvent(
            type=ev_type,
            video=labels.videos[0],
            start_frame=0,
            end_frame=2,
            metadata={"note": "abc"},
        )
    )
    labels.events.append(
        PredictedEvent(
            type=ev_type,
            video=labels.videos[0],
            start_frame=1,
            end_frame=3,
            score=0.9,
            scores=np.array([0.8, 0.9, 0.95], dtype=np.float32),
        )
    )

    p = tmp_path / "v3_full.slp"
    sio.save_slp(labels, p, slp_version="v3", compression="gzip")

    info = inspect_slp_file(p)
    assert info is not None
    assert info.layout == "v3_columnar"
    assert info.compression == "gzip"
    assert info.unknown_toplevel == []
    assert info.unknown_columns == {}
    table_map = {t.name: t for t in info.tables}
    assert table_map["/centroids"].layout == "columnar"
    assert table_map["/centroids"].rows == 1
    assert table_map["/events"].layout == "columnar"
    assert table_map["/events"].rows == 2
    assert table_map["/events"].unknown_columns == []
    assert table_map["/events"].compression is None
    assert table_map["/rois"].layout == "columnar"
    assert table_map["/masks"].layout == "columnar"
    assert table_map["/label_images"].layout == "columnar"
    assert table_map["/label_images/objects"].layout == "columnar"
    assert table_map["/session_data/frame_groups"].layout == "columnar"


# ---------------------------------------------------------------------------
# Point states, record metadata, unknown columns/toplevel, resave_layout
# ---------------------------------------------------------------------------


def test_inspect_all_point_states_and_record_metadata(tmp_path):
    skel = Skeleton(["n0", "n1", "n2", "n3"])
    video = Video.from_filename("fake.mp4")

    inst = Instance.from_numpy(
        np.array(
            [
                [10.0, 20.0],  # visible + verified
                [30.0, 40.0],  # occluded (hidden + labeled + finite)
                [np.nan, np.nan],  # absent (hidden + labeled + nan)
                [np.nan, np.nan],  # unlabeled (hidden + not labeled)
            ]
        ),
        skeleton=skel,
    )
    inst.points["visible"] = [True, False, False, False]
    inst.points["labeled"] = [True, True, True, False]
    inst.points["verified"] = [True, True, False, False]
    inst.metadata["area"] = 123.5
    inst.metadata["ann_id"] = 7
    inst.point_metadata["p_vis"] = [0.9, 0.2, np.nan, np.nan]

    bbox = UserBoundingBox(x1=0, y1=0, x2=10, y2=10, metadata={"tag": "roi1"})
    lf = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[inst],
        bboxes=[bbox],
        metadata={"split": "train", "reviewed": True},
    )
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])

    p = tmp_path / "v3_states_meta.slp"
    sio.save_slp(labels, p, slp_version="v3")

    info = inspect_slp_file(p)
    assert info is not None
    assert info.point_states == {
        "visible": 1,
        "occluded": 1,
        "absent": 1,
        "unlabeled": 1,
        "verified": 2,
        "total": 4,
    }
    assert info.record_metadata == {
        "points": {"p_vis": "float"},
        "pred_points": {},
        "frames": {"split": "str", "reviewed": "bool"},
        "instances": {"area": "float", "ann_id": "int"},
        "bboxes": {"tag": "str"},
    }
    assert info.v3_reasons == [
        "1 point(s) marked as not labeled",
        "metadata on points, instances, frames or bounding boxes",
    ]
    assert info.resave_layout == "v3"
    assert info.unknown_columns == {}


def test_inspect_unknown_columns_and_unknown_toplevel(tmp_path):
    labels = _make_sample_labels()
    p = tmp_path / "v3_unknown.slp"
    sio.save_slp(labels, p, slp_version="v3")

    with h5py.File(p, "a") as f:
        f["points"].create_dataset("future_z", data=np.zeros(2, dtype=np.float64))
        f["instances"].create_dataset("future_tag", data=np.array([1, 2], dtype="i8"))
        f.create_group("future_extension")
        f.create_dataset("custom_blob", data=np.array([1, 2, 3]))

    info = inspect_slp_file(p)
    assert info is not None
    assert info.unknown_toplevel == ["custom_blob", "future_extension"]
    assert info.unknown_columns == {
        "/instances": ["future_tag"],
        "/points": ["future_z"],
    }
    table_map = {t.name: t for t in info.tables}
    assert table_map["/points"].unknown_columns == ["future_z"]
    assert table_map["/instances"].unknown_columns == ["future_tag"]
    assert any("unknown columns" in r for r in info.v3_reasons)


def test_inspect_resave_layout_respects_v3_defaults():
    path = SLP_DATA_DIR / "typical.slp"
    with v3_defaults(False):
        assert inspect_slp_file(path).resave_layout == "v2"
    with v3_defaults(True):
        assert inspect_slp_file(path).resave_layout == "v3"


# ---------------------------------------------------------------------------
# Embedded videos & /preview
# ---------------------------------------------------------------------------


def test_inspect_embedded_video_formats_without_pkg_suffix(tmp_path):
    labels = _make_sample_labels()
    p = tmp_path / "plain_name.slp"
    sio.save_slp(labels, p, slp_version="v3")

    with h5py.File(p, "a") as f:
        v0 = f.create_group("video0")
        ds0 = v0.create_dataset("video", data=np.zeros((1, 4), dtype=np.uint8))
        ds0.attrs["format"] = "jpg"
        v1 = f.create_group("video1")
        ds1 = v1.create_dataset("video", data=np.zeros((1, 4), dtype=np.uint8))
        ds1.attrs["format"] = b"PNG"

    info = inspect_slp_file(p)
    assert info is not None
    assert info.has_embedded_videos is True
    assert info.embedded_image_formats == ["jpg", "png"]
    assert info.unknown_toplevel == []


def test_inspect_preview_group(tmp_path):
    labels = _make_sample_labels()
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    pf = PreviewFrame.from_image(labels.videos[0], frame_idx=0, image=img)
    labels.preview_frames = [pf]

    p = tmp_path / "with_preview.slp"
    sio.save_slp(labels, p, slp_version="v3", preview=True)

    info = inspect_slp_file(p)
    assert info is not None
    assert info.preview is not None
    assert info.preview["count"] == 1
    assert info.preview["format_version"] == 1
    assert info.preview["total_bytes"] == len(pf.data)
    assert info.preview["frames"] == [
        {
            "video": 0,
            "frame_idx": 0,
            "width": pf.width,
            "height": pf.height,
            "orig_width": 48,
            "orig_height": 32,
        }
    ]
    assert info.unknown_toplevel == []


def test_inspect_preview_group_non_numeric_format_version(tmp_path):
    labels = _make_sample_labels()
    labels.preview_frames = [
        PreviewFrame.from_image(
            labels.videos[0], frame_idx=0, image=np.zeros((8, 8), dtype=np.uint8)
        )
    ]
    p = tmp_path / "odd_preview.slp"
    sio.save_slp(labels, p, slp_version="v3")
    with h5py.File(p, "a") as f:
        f["preview"].attrs["format_version"] = "v1"

    info = inspect_slp_file(p)
    assert info is not None
    assert info.preview is not None
    assert info.preview["format_version"] is None
    assert info.preview["status"] == "invalid"
    assert info.preview["count"] == 1


@pytest.mark.parametrize(
    "version, expected", [(None, (1, "ok")), (2, (2, "newer")), (1, (1, "ok"))]
)
def test_inspect_preview_group_status(tmp_path, version, expected):
    labels = _make_sample_labels()
    labels.preview_frames = [
        PreviewFrame.from_image(
            labels.videos[0], frame_idx=0, image=np.zeros((8, 8), dtype=np.uint8)
        )
    ]
    p = tmp_path / "status_preview.slp"
    sio.save_slp(labels, p, slp_version="v3")
    with h5py.File(p, "a") as f:
        if version is None:
            del f["preview"].attrs["format_version"]
        else:
            f["preview"].attrs["format_version"] = version

    info = inspect_slp_file(p)
    assert (info.preview["format_version"], info.preview["status"]) == expected
    assert info.to_dict()["preview"]["status"] == expected[1]


# ---------------------------------------------------------------------------
# Unreadable future files (format_id >= 4.0 and unsupported required_features)
# ---------------------------------------------------------------------------


def test_inspect_unreadable_v4_file(tmp_path):
    labels = _make_sample_labels()
    p = tmp_path / "future_v4.slp"
    sio.save_slp(labels, p, slp_version="v3")

    with h5py.File(p, "a") as f:
        f["metadata"].attrs["format_id"] = 4.0
        f.create_group("v4_new_group")

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id == 4.0
    assert info.effective_format_id == 4.0
    assert info.readable is False
    assert info.unreadable_reason is not None
    assert "4.0" in info.unreadable_reason
    assert "upgrade" in info.unreadable_reason.lower()
    assert info.sleap_16_compatible is False
    assert info.layout == "v3_columnar"
    assert info.unknown_toplevel == ["v4_new_group"]
    assert len(info.tables) == 4
    assert info.format_label() == (
        f"SLP 4.0 (unsupported by sleap-io {__version__} — upgrade required)"
    )


def test_inspect_unreadable_required_features(tmp_path):
    labels = _make_sample_labels()
    p = tmp_path / "future_features.slp"
    sio.save_slp(labels, p, slp_version="v3")

    with h5py.File(p, "a") as f:
        f["metadata"].attrs["required_features"] = ["quantum_pose", "holo_mask"]

    info = inspect_slp_file(p)
    assert info is not None
    assert info.format_id == 3.0
    assert info.readable is False
    assert info.sleap_16_compatible is False
    assert info.required_features == ["quantum_pose", "holo_mask"]
    assert info.unsupported_features == ["holo_mask", "quantum_pose"]
    assert info.unreadable_reason is not None
    assert "holo_mask" in info.unreadable_reason
    assert "quantum_pose" in info.unreadable_reason
    assert "unsupported features" in info.format_label()


def test_inspect_v4_with_other_table_layout_does_not_crash(tmp_path):
    p = tmp_path / "future_weird.slp"
    with h5py.File(p, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["format_id"] = 4.5
        f.create_dataset("points", data=np.zeros((2, 3, 4), dtype=np.float32))

    info = inspect_slp_file(p)
    assert info is not None
    assert info.readable is False
    assert info.layout == "unknown"
    assert len(info.tables) == 1
    assert info.tables[0].layout == "other"
    assert info.point_states["total"] == 0


# ---------------------------------------------------------------------------
# Remote URL synthesis & lazy non-materialization
# ---------------------------------------------------------------------------


def test_inspect_remote_url_synthesizes_from_lazy_labels_without_materializing(
    tmp_path,
):
    labels = sio.load_slp(
        SLP_DATA_DIR / "legacy_hidden_complete.slp",
        open_videos=False,
        lazy=True,
        clean_legacy_points=False,
    )
    assert labels.is_lazy

    with patch("sleap_io.io._remote.open_url") as mock_open:
        info = inspect_slp_file("https://example.com/remote.slp", labels=labels)
        mock_open.assert_not_called()

    assert labels.is_lazy  # Must NOT materialize frames!
    assert info is not None
    assert info.format_id == 1.2
    assert info.effective_format_id == 1.2
    assert info.layout == "v2_compound"
    assert info.sleap_16_compatible is True
    assert info.readable is True
    assert info.point_states == {
        "visible": 4,
        "occluded": 1,
        "absent": 1,
        "unlabeled": 0,
        "verified": 6,
        "total": 6,
    }
    assert info.legacy_points == {
        "stale_hidden_coords": 1,
        "visible_nan": 1,
        "total_affected": 2,
    }


def test_inspect_remote_url_synthesizes_from_eager_v3_labels(tmp_path):
    skel = Skeleton(["a", "b"])
    video = Video.from_filename("fake.mp4")
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [np.nan, np.nan]]), skeleton=skel)
    inst.points["visible"] = [True, False]
    inst.points["labeled"] = [True, False]
    inst.metadata["k"] = "val"
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    labels.preview_frames = [PreviewFrame.from_image(video, frame_idx=0, image=img)]

    p = tmp_path / "src_v3.slp"
    sio.save_slp(labels, p, slp_version="v3", preview=True)
    loaded = sio.load_slp(p, open_videos=False, lazy=False)

    info = inspect_slp_file("https://example.com/v3.slp", labels=loaded)
    assert info is not None
    assert info.format_id == 3.0
    assert info.layout == "v3_columnar"
    assert info.point_states["unlabeled"] == 1
    assert info.record_metadata["instances"] == {"k": "str"}
    assert info.preview is not None
    assert info.preview["count"] == 1
    assert info.legacy_points is None
    assert info.resave_layout == "v3"


def test_inspect_remote_url_without_labels_uses_open_url(tmp_path):
    raw_bytes = (SLP_DATA_DIR / "typical.slp").read_bytes()
    with patch(
        "sleap_io.io._remote.open_url",
        return_value=io.BytesIO(raw_bytes),
    ) as mock_open:
        info = inspect_slp_file(
            "https://example.com/typical.slp", headers={"Authorization": "Bearer tok"}
        )
        mock_open.assert_called_once_with(
            "https://example.com/typical.slp", headers={"Authorization": "Bearer tok"}
        )

    assert info is not None
    assert info.format_id == 1.2
    assert info.layout == "v2_compound"


def test_inspect_remote_url_unavailable_returns_none():
    with patch(
        "sleap_io.io._remote.open_url", side_effect=OSError("network unreachable")
    ):
        assert inspect_slp_file("https://example.com/missing.slp") is None


# ---------------------------------------------------------------------------
# Non-SLP files
# ---------------------------------------------------------------------------


def test_inspect_non_slp_files_return_none(tmp_path):
    assert inspect_slp_file(tmp_path / "does_not_exist.slp") is None

    txt = tmp_path / "not_hdf5.json"
    txt.write_text('{"hello": "world"}')
    assert inspect_slp_file(txt) is None
    assert inspect_analysis_h5_file(txt) is None

    jabs = tmp_path / "jabs.h5"
    with h5py.File(jabs, "w") as f:
        f.create_group("poseest")
    assert inspect_slp_file(jabs) is None
    assert inspect_analysis_h5_file(jabs) is None

    raw_vid = tmp_path / "video.h5"
    with h5py.File(raw_vid, "w") as f:
        f.create_dataset("frames", data=np.zeros((2, 8, 8, 3), dtype=np.uint8))
    assert inspect_slp_file(raw_vid) is None
    assert inspect_analysis_h5_file(raw_vid) is None


# ---------------------------------------------------------------------------
# Analysis HDF5 inspection
# ---------------------------------------------------------------------------


def test_inspect_analysis_h5_saved_presets(tmp_path):
    labels = sio.load_slp(str(SLP_DATA_DIR / "typical.slp"), open_videos=False)

    for preset in ("matlab", "standard"):
        p = tmp_path / f"analysis_{preset}.h5"
        sio.save_analysis_h5(labels, p, preset=preset)

        assert inspect_slp_file(p) is None
        info = inspect_analysis_h5_file(p)
        assert isinstance(info, AnalysisH5Info)
        assert info.preset == preset
        assert info.sleap_io_version == __version__
        assert info.include_occluded is False
        assert "pose" in info.modalities
        assert "tracks" in info.datasets
        assert info.datasets["tracks"]["compression"] == "gzip"
        assert isinstance(info.datasets["tracks"]["dims"], list)
        assert len(info.datasets["tracks"]["shape"]) == 4
        assert info.format_label() == (
            f"Analysis HDF5 (preset: {preset}, sleap-io {__version__})"
        )
        # Verify JSON serialization
        parsed = json.loads(json.dumps(info.to_dict()))
        assert parsed["preset"] == preset
        assert parsed["format_label"] == info.format_label()


def test_inspect_analysis_h5_full_v3_bridge_modalities(tmp_path):
    p = tmp_path / "full_bridge.analysis.h5"
    with h5py.File(p, "w") as f:
        f.attrs["format"] = "analysis"
        f.attrs["preset"] = "standard"
        f.attrs["sleap_io_version"] = "0.10.0a0"

        ds_tracks = f.create_dataset(
            "tracks",
            data=np.zeros((2, 1, 2, 2), dtype=np.float64),
            compression="gzip",
        )
        ds_tracks.attrs["dims"] = json.dumps(["frame", "track", "node", "xy"])
        ds_tracks.attrs["include_occluded"] = True

        f.create_dataset("track_occupancy", data=np.ones((2, 1), dtype=np.uint8))
        f.create_dataset("point_states", data=np.full((2, 1, 2), 2, dtype=np.int8))
        f.create_dataset("identity_names", data=np.array([b"mouse1"]))
        f.create_dataset("category_names", data=np.array([b"adult"]))
        bb = f.create_group("bboxes")
        bb.create_dataset("x1", data=np.array([0.0]))
        bb_md = bb.create_group("metadata")
        bb_md.create_group("tag").create_dataset("values", data=np.array([b"a"]))
        f.create_group("centroids").create_dataset("x", data=np.array([1.0]))
        f.create_group("rois").create_dataset("geojson", data=np.array([b"{}"]))
        f.create_group("masks").create_dataset(
            "data", data=np.zeros((1, 4, 4), dtype=np.uint8)
        )
        f.create_group("label_images").create_dataset(
            "data", data=np.zeros((1, 4, 4), dtype=np.int32)
        )
        f.create_group("events").create_dataset("start_frame", data=np.array([0]))
        f.create_dataset("tracks_3d", data=np.zeros((2, 1, 2, 3), dtype=np.float64))
        f.create_group("embeddings").create_dataset(
            "identity_vectors", data=np.zeros((1, 8), dtype=np.float32)
        )
        f.create_group("frame_metadata")

    assert inspect_slp_file(p) is None
    info = inspect_analysis_h5_file(p)
    assert info is not None
    assert info.preset == "standard"
    assert info.include_occluded is True
    assert info.modalities == [
        "pose",
        "point_states",
        "identities",
        "categories",
        "bboxes",
        "centroids",
        "rois",
        "masks",
        "label_images",
        "events",
        "3d",
        "embeddings",
        "record_metadata",
    ]
    assert "bboxes/x1" in info.datasets
    assert "embeddings/identity_vectors" in info.datasets


def test_inspect_analysis_h5_legacy_and_pose_free(tmp_path):
    # Legacy file without @format or @preset attrs.
    legacy_p = tmp_path / "legacy_analysis.h5"
    with h5py.File(legacy_p, "w") as f:
        f.create_dataset("tracks", data=np.zeros((1, 2, 2, 3), dtype=np.float64))
        f.create_dataset("track_occupancy", data=np.ones((3, 1), dtype=np.uint8))

    info_legacy = inspect_analysis_h5_file(legacy_p)
    assert info_legacy is not None
    assert info_legacy.preset is None
    assert info_legacy.sleap_io_version is None
    assert info_legacy.include_occluded is False
    assert info_legacy.modalities == ["pose"]
    assert info_legacy.format_label() == "Analysis HDF5"

    # Pose-free file with @format="analysis" and only /bboxes.
    pose_free_p = tmp_path / "pose_free.analysis.h5"
    with h5py.File(pose_free_p, "w") as f:
        f.attrs["format"] = "analysis"
        f.attrs["preset"] = "matlab"
        f.create_group("bboxes").create_dataset("x1", data=np.array([1.0]))

    assert inspect_slp_file(pose_free_p) is None
    info_pf = inspect_analysis_h5_file(pose_free_p)
    assert info_pf is not None
    assert info_pf.modalities == ["bboxes"]
    assert info_pf.format_label() == "Analysis HDF5 (preset: matlab)"

    # An SLP file must return None from inspect_analysis_h5_file.
    assert inspect_analysis_h5_file(SLP_DATA_DIR / "typical.slp") is None


# ---------------------------------------------------------------------------
# count_legacy_point_issues
# ---------------------------------------------------------------------------


def test_count_legacy_point_issues_eager_and_lazy():
    path = SLP_DATA_DIR / "legacy_hidden_complete.slp"
    eager = sio.load_slp(path, open_videos=False, lazy=False, clean_legacy_points=False)
    lazy = sio.load_slp(path, open_videos=False, lazy=True, clean_legacy_points=False)

    issues_eager = count_legacy_point_issues(eager)
    issues_lazy = count_legacy_point_issues(lazy)

    assert lazy.is_lazy  # Must NOT materialize!
    assert issues_eager == {
        "stale_hidden_coords": 1,
        "visible_nan": 1,
        "total_affected": 2,
    }
    assert issues_lazy == issues_eager

    assert eager.clean_legacy_points() == 2
    assert lazy.clean_legacy_points() == 2
    assert count_legacy_point_issues(eager) == {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }
    assert count_legacy_point_issues(lazy) == {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }


def test_count_legacy_point_issues_returns_zeros_for_v3_and_in_memory(tmp_path):
    skel = Skeleton(["a", "b"])
    video = Video.from_filename("fake.mp4")
    inst = Instance.from_numpy(np.array([[10.0, 20.0], [30.0, 40.0]]), skeleton=skel)
    # Hidden point with coordinates (occluded estimate, NOT legacy stale).
    inst.points["visible"] = [True, False]
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    in_mem = Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])

    assert in_mem.source_format_id is None
    assert count_legacy_point_issues(in_mem) == {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }

    p = tmp_path / "v3_occluded.slp"
    sio.save_slp(in_mem, p, slp_version="v3")
    loaded_v3 = sio.load_slp(p, open_videos=False, lazy=True)
    assert loaded_v3.source_format_id == 3.0
    assert count_legacy_point_issues(loaded_v3) == {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }
    assert loaded_v3.is_lazy


def test_table_info_to_dict():
    ti = TableInfo(
        name="/points",
        layout="columnar",
        compression="gzip",
        rows=10,
        unknown_columns=["extra"],
    )
    assert ti.to_dict() == {
        "name": "/points",
        "layout": "columnar",
        "compression": "gzip",
        "rows": 10,
        "unknown_columns": ["extra"],
    }


def test_inspect_remote_url_lazy_unknown_columns_and_metadata(tmp_path):
    skel = Skeleton(["a", "b"])
    video = Video.from_filename("fake.mp4")
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skel)
    inst.metadata["score_v2"] = 1.5
    bbox = UserBoundingBox(x1=0, y1=0, x2=5, y2=5, metadata={"kind": "box"})
    lf = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[inst],
        bboxes=[bbox],
        metadata={"batch": 3},
    )
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])
    p = tmp_path / "v3_remote_lazy.slp"
    sio.save_slp(labels, p, slp_version="v3")

    with h5py.File(p, "a") as f:
        f["points"].create_dataset("extra_col", data=np.array([1, 2], dtype="i8"))

    lazy_loaded = sio.load_slp(p, open_videos=False, lazy=True)
    assert lazy_loaded.is_lazy

    info = inspect_slp_file("https://example.com/v3_lazy.slp", labels=lazy_loaded)
    assert lazy_loaded.is_lazy  # Still not materialized!
    assert info is not None
    assert info.unknown_columns == {"/points": ["extra_col"]}
    assert info.record_metadata == {
        "points": {},
        "pred_points": {},
        "frames": {"batch": "int"},
        "instances": {"score_v2": "float"},
        "bboxes": {"kind": "str"},
    }
    assert any("unknown columns" in r for r in info.v3_reasons)
    assert any("metadata" in r for r in info.v3_reasons)
    assert info.resave_layout == "v3"


def test_inspect_legacy_compound_bboxes_and_empty_required_features(tmp_path):
    p = tmp_path / "legacy_17.slp"
    bbox_dtype = np.dtype(
        [
            ("x_center", "f8"),
            ("y_center", "f8"),
            ("width", "f8"),
            ("height", "f8"),
            ("angle", "f8"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("instance", "i4"),
            ("is_predicted", "u1"),
            ("score", "f4"),
        ]
    )
    pts_dtype = np.dtype(
        [("x", "f8"), ("y", "f8"), ("visible", "?"), ("complete", "?")]
    )
    with h5py.File(p, "w") as f:
        meta = f.create_group("metadata")
        meta.attrs["format_id"] = 1.7
        meta.attrs["required_features"] = h5py.Empty("S1")
        f.create_dataset("points", data=np.empty(0, dtype=pts_dtype))
        f.create_dataset(
            "bboxes",
            data=np.array(
                [(5.0, 5.0, 10.0, 10.0, 0.0, 0, 0, -1, -1, 0, np.nan)],
                dtype=bbox_dtype,
            ),
        )

    info = inspect_slp_file(p)
    assert info is not None
    assert info.readable is True
    assert info.required_features == []
    assert info.layout == "v2_compound"
    assert info.sleap_16_compatible is True
    table_map = {t.name: t for t in info.tables}
    assert table_map["/bboxes"].layout == "compound"
    assert table_map["/bboxes"].rows == 1
    assert table_map["/bboxes"].unknown_columns == []


def test_inspect_analysis_h5_uint8_include_occluded(tmp_path):
    p = tmp_path / "h5wasm_analysis.h5"
    with h5py.File(p, "w") as f:
        f.attrs["format"] = b"analysis"
        f.attrs["preset"] = b"standard"
        ds = f.create_dataset("tracks", data=np.zeros((1, 1, 1, 2), dtype=np.float64))
        ds.attrs["include_occluded"] = np.uint8(1)
        ds.attrs["dims"] = b'["frame", "track", "node", "xy"]'
        f.create_dataset("track_occupancy", data=np.ones((1, 1), dtype=np.uint8))

    info = inspect_analysis_h5_file(p)
    assert info is not None
    assert info.preset == "standard"
    assert info.include_occluded is True
    assert info.datasets["tracks"]["dims"] == ["frame", "track", "node", "xy"]


def test_inspect_v3_skeletons_json(tmp_path):
    """A 3.0 file's /skeletons_json is known and its required feature supported."""
    p = tmp_path / "v3_skeletons.slp"
    sio.save_slp(_make_sample_labels(), p, slp_version="v3")

    info = inspect_slp_file(p)
    assert info is not None
    assert info.readable is True
    assert info.required_features == ["skeletons_json"]
    assert info.unsupported_features == []
    assert info.unknown_toplevel == []


def test_inspect_labels_with_invalid_point_metadata():
    """Labels whose point metadata can't be saved can still be inspected."""
    labels = _make_sample_labels()
    user = labels[0].instances[0]
    user.point_metadata["k"] = ["a", "b"]
    url = "https://example.com/labels.slp"
    assert inspect_slp_file(url, labels=labels).record_metadata["points"] == {
        "k": "str"
    }

    user.points = user.points[:1]  # One value too many.
    assert inspect_slp_file(url, labels=labels).record_metadata["points"] == {}

    user.point_metadata = {"k": ["a"]}
    user.point_metadata["k"][0] = [1]  # Not a scalar.
    assert inspect_slp_file(url, labels=labels).record_metadata["points"] == {}
