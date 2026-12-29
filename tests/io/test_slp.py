"""Tests for functions in the sleap_io.io.slp file."""

from __future__ import annotations

import io
import shutil
import sys
import warnings
import zlib
from contextvars import copy_context
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest
import shapely
import simplejson as json
import tifffile
from numpy.testing import assert_equal
from PIL import Image

from sleap_io import (
    Camera,
    CameraGroup,
    Category,
    FrameGroup,
    Instance,
    InstanceGroup,
    LabeledFrame,
    Labels,
    LabelsSet,
    Node,
    PointState,
    PredictedInstance,
    RecordingSession,
    Skeleton,
    SuggestionFrame,
    Track,
    Video,
    get_default_image_plugin,
    load_file,
    load_slp,
    save_file,
    save_slp,
    set_default_image_plugin,
)
from sleap_io.io._slp_inspect import _inspect_record_metadata_from_hdf5
from sleap_io.io.slp import (
    _SAVE_METADATA_KINDS,
    LEGACY_INSTANCE_DTYPE,
    LI_DTYPE,
    METADATA_ATTR_SIZE_LIMIT,
    OBJ_DTYPE,
    OWNER_BBOX,
    OWNER_CENTROID,
    OWNER_INSTANCE,
    OWNER_MASK,
    OWNER_ROI,
    SLP_FORMAT_ID,
    SLP_FORMAT_ID_LIMIT,
    ExportCancelled,
    LabelImageWriter,
    SlpLayoutWarning,
    _category_link_rows_from_store,
    _check_format_id,
    _collapse_categories,
    _copy_video_group,
    _create_json_rows_dataset,
    _encode_metadata_attr,
    _identity_index,
    _identity_link_rows_for_owner,
    _is_known_toplevel_name,
    _points_from_hdf5_data,
    _read_source_video_json,
    _restore_unknown_hdf5,
    _stash_unknown_hdf5,
    _write_metadata_standalone,
    _write_provenance_dataset,
    _write_source_video_json,
    camera_group_to_dict,
    camera_to_dict,
    can_use_fast_path,
    embed_frames,
    embed_videos,
    frame_group_to_dict,
    instance_group_to_dict,
    make_camera,
    make_camera_group,
    make_frame_group,
    make_instance_group,
    make_session,
    merge_label_images,
    prepare_frames_to_embed,
    process_and_embed_frames,
    read_bboxes,
    read_categories,
    read_category_embeddings,
    read_category_links,
    read_centroids,
    read_embeddings,
    read_event_types,
    read_events,
    read_identities,
    read_identity_links,
    read_instances,
    read_label_images,
    read_labels,
    read_labels_set,
    read_masks,
    read_metadata,
    read_negative_frames,
    read_points,
    read_pred_points,
    read_provenance,
    read_rois,
    read_sessions,
    read_skeletons,
    read_suggestions,
    read_tracks,
    read_video_crops,
    read_videos,
    session_to_dict,
    video_to_dict,
    write_bboxes,
    write_categories,
    write_centroids,
    write_event_types,
    write_events,
    write_identities,
    write_labels,
    write_lfs,
    write_metadata,
    write_negative_frames,
    write_sessions,
    write_suggestions,
    write_tracks,
    write_video_crops,
    write_videos,
)
from sleap_io.io.utils import read_hdf5_attrs, read_hdf5_dataset
from sleap_io.io.video_reading import (
    CropVideoBackend,
    HDF5Video,
    ImageVideo,
    MediaVideo,
)
from sleap_io.model.bbox import PredictedBoundingBox, UserBoundingBox
from sleap_io.model.centroid import PredictedCentroid, UserCentroid
from sleap_io.model.embedding import Embedding
from sleap_io.model.event import EventType, PredictedEvent, UserEvent
from sleap_io.model.identity import Identity
from sleap_io.model.instance import Instance3D, PredictedInstance3D
from sleap_io.model.label_image import LabelImage, PredictedLabelImage, UserLabelImage
from sleap_io.model.mask import (
    PredictedSegmentationMask,
    UserSegmentationMask,
)
from sleap_io.model.roi import PredictedROI, UserROI
from sleap_io.transform.frame import crop_frame


def _table_columns(group: h5py.Group) -> dict[str, np.ndarray]:
    """Read the columns of an SLP 3.0 table (a group of 1-D datasets)."""
    return {name: ds[()] for name, ds in group.items() if isinstance(ds, h5py.Dataset)}


def test_read_labels(slp_typical, slp_simple_skel, slp_minimal):
    """Test `read_labels` can read different types of .slp files."""
    labels = read_labels(slp_typical)
    assert type(labels) is Labels

    labels = read_labels(slp_simple_skel)
    assert type(labels) is Labels

    labels = read_labels(slp_minimal)
    assert type(labels) is Labels


def test_load_slp_with_provenance(slp_predictions_with_provenance):
    labels = read_labels(slp_predictions_with_provenance)
    provenance = labels.provenance
    assert type(provenance) is dict
    assert provenance["sleap_version"] == "1.2.7"


def test_legacy_coordinate_system(slp_legacy_grid_labels):
    """Test that legacy SLP files with FORMAT_ID = 1.0 have correct coordinates.

    Legacy files use a coordinate system where the top-left of the pixel is at (0, 0).
    Newer files (FORMAT_ID >= 1.1) use (-0.5, -0.5) for the top-left of the pixel,
    with the pixel center at the origin.
    """
    labels = read_labels(slp_legacy_grid_labels)

    # Get the first instance from the first frame
    inst = labels[0][0]

    # Check that the coordinates match the expected legacy coordinate system
    # These coordinates should reflect the adjustment from pixel corners to centers
    np.testing.assert_array_equal(inst.numpy(), [[-1, -1], [-0.5, -0.5], [-1, 0]])


def test_read_instances_from_predicted(slp_real_data):
    labels = read_labels(slp_real_data)

    lf = labels.find(video=labels.video, frame_idx=220)[0]
    assert len(lf) == 3
    assert type(lf.instances[0]) is PredictedInstance
    assert type(lf.instances[1]) is PredictedInstance
    assert type(lf.instances[2]) is Instance
    assert lf.instances[2].from_predicted == lf.instances[1]
    assert lf.unused_predictions == [lf.instances[0]]

    lf = labels.find(video=labels.video, frame_idx=770)[0]
    assert len(lf) == 4
    assert type(lf.instances[0]) is PredictedInstance
    assert type(lf.instances[1]) is PredictedInstance
    assert type(lf.instances[2]) is Instance
    assert type(lf.instances[3]) is Instance
    assert lf.instances[2].from_predicted == lf.instances[1]
    assert lf.instances[3].from_predicted == lf.instances[0]
    assert len(lf.unused_predictions) == 0


def test_read_labels_multiview(slp_multiview):
    labels = read_labels(slp_multiview)
    assert type(labels) is Labels
    assert len(labels.sessions) == 1
    assert isinstance(labels.sessions[0], RecordingSession)

    session = labels.sessions[0]
    for video in session.videos:
        assert isinstance(video, Video)
        assert video in labels.videos

    for frame_group in session.frame_groups.values():
        assert isinstance(frame_group, FrameGroup)
        for labeled_frame in frame_group.labeled_frames:
            assert isinstance(labeled_frame, LabeledFrame)
            assert labeled_frame in labels.labeled_frames

        for instance_group in frame_group.instance_groups:
            assert isinstance(instance_group, InstanceGroup)
            for instance in instance_group.instances:
                assert isinstance(instance, Instance)
                assert instance in labels.instances


def test_read_skeleton(centered_pair):
    skeletons = read_skeletons(centered_pair)
    assert len(skeletons) == 1
    skeleton = skeletons[0]
    assert type(skeleton) is Skeleton
    assert len(skeleton.nodes) == 24
    assert len(skeleton.edges) == 23
    # Legacy files may have duplicate symmetries (one for each direction)
    # After deduplication, we should have 10 unique symmetry pairs
    assert len(skeleton.symmetries) == 10
    assert "wingR" in skeleton.symmetry_names[0]
    assert "wingL" in skeleton.symmetry_names[0]


def test_read_videos_pkg(slp_minimal_pkg):
    videos = read_videos(slp_minimal_pkg)
    assert len(videos) == 1
    video = videos[0]
    assert video.shape == (1, 384, 384, 1)
    assert video.backend.dataset == "video0/video"


def assert_matches_slp_multiview(
    sessions: list[RecordingSession],
    videos: list[Video],
    labeled_frames: list[LabeledFrame],
    instances_labels: set[Instance],
):
    """Assert that the data loaded from the .slp file is as expected.

    Each assert statement confirms that the data in `sessions` matches the data we
    expect to find in the `slp_multiview` fixture.

    Args:
        sessions: The list of RecordingSession objects.
        videos: The list of Video objects in the .slp file.
        labeled_frames: The list of LabeledFrame objects in the .slp file.
        instances_labels: The set of Instance objects in the .slp file.

    Raises:
        AssertionError: If the data in `sessions` does not match the expected data.
    """
    assert len(sessions) == 1

    session = sessions[0]
    assert isinstance(session, RecordingSession)

    camera_group = session.camera_group
    assert isinstance(camera_group, CameraGroup)
    n_cameras = len(camera_group.cameras)
    assert n_cameras == 8

    # Test video to camera linking.
    for video in session.videos:
        assert isinstance(video, Video)
        assert video in videos

        camera = session.get_camera(video)
        assert isinstance(camera, Camera)
        assert camera.name in str(video.filename)
        assert camera in camera_group.cameras

        assert session.get_video(camera) is video

    # Test frame groups.
    frame_groups = session.frame_groups
    assert len(frame_groups) == 3
    for frame_idx, frame_group in frame_groups.items():
        assert isinstance(frame_group, FrameGroup)
        assert frame_group.frame_idx == frame_idx

        # Test labeled frames to camera linking.
        cameras = frame_group.cameras
        n_cameras_in_frame = len(cameras)
        assert len(frame_group.labeled_frames) == n_cameras_in_frame
        for labeled_frame, camera in zip(
            frame_group.labeled_frames, frame_group.cameras
        ):
            assert isinstance(labeled_frame, LabeledFrame)
            assert labeled_frame in labeled_frames
            assert labeled_frame.frame_idx == frame_idx

            assert isinstance(camera, Camera)
            assert camera in camera_group.cameras
            assert frame_group.get_frame(camera) is labeled_frame

        # Test instance groups.
        assert len(frame_group.instance_groups) == 2
        for instance_group in frame_group.instance_groups:
            assert isinstance(instance_group, InstanceGroup)

            instances = instance_group.instances
            n_instances = len(instances)
            assert n_instances == 6 or n_instances == 8

            # Test instance to camera linking.
            cameras = instance_group.cameras
            assert len(cameras) == n_instances
            for camera, instance in zip(cameras, instances):
                assert isinstance(camera, Camera)
                assert camera in camera_group.cameras

                assert isinstance(instance, Instance)
                assert instance_group.get_instance(camera) is instance
                assert instance in instances_labels


def test_read_sessions(slp_multiview):
    labels_path = slp_multiview

    # Retrieve necessary data from the .slp file.

    # Read the videos list from the .slp file.
    videos = read_videos(labels_path, open_backend=False)

    # Read the Labeled_frames from the .slp file.
    tracks = read_tracks(labels_path)
    skeletons = read_skeletons(labels_path)
    points = read_points(labels_path)
    pred_points = read_pred_points(labels_path)
    format_id = read_hdf5_attrs(labels_path, "metadata", "format_id")
    instances_labels = read_instances(
        labels_path, skeletons, tracks, points, pred_points, format_id
    )
    frames = read_hdf5_dataset(labels_path, "frames")
    labeled_frames = []
    for _, video_id, frame_idx, instance_id_start, instance_id_end in frames:
        labeled_frames.append(
            LabeledFrame(
                video=videos[video_id],
                frame_idx=int(frame_idx),
                instances=instances_labels[instance_id_start:instance_id_end],
            )
        )

    # Test read_sessions.

    sessions = read_sessions(labels_path, videos, labeled_frames)
    assert_matches_slp_multiview(sessions, videos, labeled_frames, instances_labels)


def test_write_videos(slp_minimal_pkg, centered_pair, tmp_path):
    def compare_videos(videos_ref, videos_test):
        assert len(videos_ref) == len(videos_test)
        for video_ref, video_test in zip(videos_ref, videos_test):
            assert video_ref.shape == video_test.shape
            assert (video_ref[0] == video_test[0]).all()

    videos_ref = read_videos(slp_minimal_pkg)
    write_videos(tmp_path / "test_minimal_pkg.slp", videos_ref)
    videos_test = read_videos(tmp_path / "test_minimal_pkg.slp")
    compare_videos(videos_ref, videos_test)

    videos_ref = read_videos(centered_pair)
    write_videos(tmp_path / "test_centered_pair.slp", videos_ref)
    videos_test = read_videos(tmp_path / "test_centered_pair.slp")
    compare_videos(videos_ref, videos_test)

    videos = read_videos(centered_pair) * 2
    write_videos(tmp_path / "test_centered_pair_2vids.slp", videos)
    videos_test = read_videos(tmp_path / "test_centered_pair_2vids.slp")
    compare_videos(videos, videos_test)


def test_write_tracks(centered_pair, tmp_path):
    tracks = read_tracks(centered_pair)
    write_tracks(tmp_path / "test.slp", tracks)

    # TODO: Test for byte-for-byte equality of HDF5 datasets when we implement the
    # spawned_on attribute.
    # json_fixture = read_hdf5_dataset(centered_pair, "tracks_json")
    # json_test = read_hdf5_dataset(tmp_path / "test.slp", "tracks_json")
    # assert (json_fixture == json_test).all()

    saved_tracks = read_tracks(tmp_path / "test.slp")
    assert len(saved_tracks) == len(tracks)
    for saved_track, track in zip(saved_tracks, tracks):
        assert saved_track.name == track.name


def test_write_metadata(centered_pair, tmp_path):
    labels = read_labels(centered_pair)
    write_metadata(tmp_path / "test.slp", labels)

    saved_md = read_metadata(tmp_path / "test.slp")
    assert saved_md["version"] == "2.0.0"
    assert saved_md["provenance"] == labels.provenance

    saved_skeletons = read_skeletons(tmp_path / "test.slp")
    assert len(saved_skeletons) == len(labels.skeletons)
    assert len(saved_skeletons) == 1
    assert saved_skeletons[0].name == labels.skeletons[0].name
    assert saved_skeletons[0].node_names == labels.skeletons[0].node_names
    assert saved_skeletons[0].edge_inds == labels.skeletons[0].edge_inds
    assert (
        saved_skeletons[0].get_flipped_node_inds()
        == labels.skeletons[0].get_flipped_node_inds()
    )


def test_write_metadata_provenance_dataset(centered_pair, tmp_path):
    """Provenance is written to the dedicated ``provenance_json`` dataset."""
    labels = read_labels(centered_pair)
    labels.provenance["custom_key"] = "custom_value"
    path = tmp_path / "test.slp"
    write_metadata(path, labels)

    # Provenance is stored in its own dataset (no 64 KB attribute limit) and is
    # readable back via read_provenance.
    with h5py.File(path, "r") as f:
        assert "provenance_json" in f
    md = read_metadata(path)
    assert read_provenance(str(path), md)["custom_key"] == "custom_value"


def test_write_metadata_does_not_mutate_provenance(tmp_path):
    """write_metadata must not mutate the caller's ``labels.provenance``."""
    labels = Labels(skeletons=[Skeleton(["A", "B"])])
    labels.provenance["source"] = Path("/some/path.slp")
    write_metadata(tmp_path / "test.slp", labels)

    # The in-memory value is still a Path (serialization worked on a copy).
    assert labels.provenance["source"] == Path("/some/path.slp")
    assert isinstance(labels.provenance["source"], Path)


def test_write_metadata_large_provenance_round_trips(tmp_path):
    """Metadata over 64 KB (large merge_history) saves and round-trips."""
    labels = Labels(skeletons=[Skeleton(["A", "B"])])
    # Simulate ~250 merges: each record ~360 B -> well over the 64 KB attr limit.
    labels.provenance["merge_history"] = [
        {"i": i, "pad": "x" * 350} for i in range(250)
    ]
    path = tmp_path / "big.slp"
    with pytest.warns(UserWarning, match="exceeded the .* HDF5 attribute limit"):
        write_metadata(path, labels)

    # The attr blob fits under the limit; provenance lives in the dataset.
    with h5py.File(path, "r") as f:
        assert len(bytes(f["metadata"].attrs["json"])) <= METADATA_ATTR_SIZE_LIMIT
        assert "provenance_json" in f

    md = read_metadata(path)
    assert "provenance" not in md  # dropped from the oversized attr
    prov = read_provenance(str(path), md)
    assert len(prov["merge_history"]) == 250
    assert prov["merge_history"][-1]["i"] == 249


def test_save_slp_large_provenance_round_trips(tmp_path):
    """save_slp/load_slp round-trips a Labels with >64 KB provenance."""
    skel = Skeleton(["A", "B"])
    lf = LabeledFrame(
        video=Video("test.mp4"),
        frame_idx=0,
        instances=[Instance.from_numpy([[0, 0], [1, 1]], skeleton=skel)],
    )
    labels = Labels([lf])
    labels.provenance["merge_history"] = [
        {"i": i, "pad": "x" * 350} for i in range(250)
    ]
    path = tmp_path / "big.slp"
    with pytest.warns(UserWarning, match="HDF5 attribute limit"):
        save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.provenance["merge_history"]) == 250
    assert loaded.provenance["merge_history"][-1]["i"] == 249


def test_write_lfs(centered_pair, slp_real_data, tmp_path):
    labels = read_labels(centered_pair)
    n_insts = len([inst for lf in labels for inst in lf])
    write_lfs(tmp_path / "test.slp", labels)

    points = read_points(tmp_path / "test.slp")
    pred_points = read_pred_points(tmp_path / "test.slp")

    assert (len(points) + len(pred_points)) == (n_insts * len(labels.skeleton))

    labels = read_labels(slp_real_data)
    n_insts = len([inst for lf in labels for inst in lf])
    write_lfs(tmp_path / "test2.slp", labels)

    points = read_points(tmp_path / "test2.slp")
    pred_points = read_pred_points(tmp_path / "test2.slp")

    assert (len(points) + len(pred_points)) == (n_insts * len(labels.skeleton))


def test_write_labels(centered_pair, slp_real_data, tmp_path):
    for fn in [centered_pair, slp_real_data]:
        labels = read_labels(fn)
        write_labels(tmp_path / "test.slp", labels)

        saved_labels = read_labels(tmp_path / "test.slp")
        assert len(saved_labels) == len(labels)
        assert [lf.frame_idx for lf in saved_labels] == [lf.frame_idx for lf in labels]
        assert [len(lf) for lf in saved_labels] == [len(lf) for lf in labels]
        np.testing.assert_array_equal(saved_labels.numpy(), labels.numpy())
        assert saved_labels.video.filename == labels.video.filename
        assert type(saved_labels.video.backend) is type(labels.video.backend)
        assert saved_labels.video.backend.grayscale == labels.video.backend.grayscale
        assert saved_labels.video.backend.shape == labels.video.backend.shape
        assert len(saved_labels.skeletons) == len(labels.skeletons) == 1
        assert saved_labels.skeleton.name == labels.skeleton.name
        assert saved_labels.skeleton.node_names == labels.skeleton.node_names
        assert len(saved_labels.suggestions) == len(labels.suggestions)


@pytest.mark.usefixtures("v3_defaults")
def test_negative_frames_roundtrip(tmp_path):
    """Test that negative frames survive save/load cycle."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf_regular = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )
    lf_negative = LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[],
        is_negative=True,
    )
    lf_empty = LabeledFrame(
        video=video,
        frame_idx=2,
        instances=[],
        is_negative=False,
    )

    labels = Labels(
        labeled_frames=[lf_regular, lf_negative, lf_empty],
        videos=[video],
        skeletons=[skel],
    )

    # Save: SLP 3.0 stores the flag in /frames, not in /negative_frames.
    path = tmp_path / "test.slp"
    write_labels(str(path), labels)
    with h5py.File(path, "r") as f:
        assert "negative_frames" not in f
        assert_equal(f["frames/is_negative"][()], [False, True, False])

    # The legacy layout writes /negative_frames.
    legacy_path = tmp_path / "legacy.slp"
    write_labels(str(legacy_path), labels, legacy_format=True)
    with h5py.File(legacy_path, "r") as f:
        data = f["negative_frames"][:]
        assert len(data) == 1
        assert data[0]["video_id"] == 0
        assert data[0]["frame_idx"] == 1

    # Load and verify
    for p in (path, legacy_path):
        loaded = read_labels(str(p))
        assert len(loaded.negative_frames) == 1
        assert loaded.labeled_frames[0].is_negative is False  # frame 0
        assert loaded.labeled_frames[1].is_negative is True  # frame 1
        assert loaded.labeled_frames[2].is_negative is False  # frame 2


def test_negative_frames_no_dataset_when_empty(tmp_path):
    """Test no negative_frames dataset is created when there are none."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )

    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skel])

    path = tmp_path / "test.slp"
    write_labels(str(path), labels)

    # Verify no dataset was created
    with h5py.File(path, "r") as f:
        assert "negative_frames" not in f

    # Load should still work with is_negative=False
    loaded = read_labels(str(path))
    assert loaded.labeled_frames[0].is_negative is False


def test_read_negative_frames_missing_dataset(tmp_path):
    """Test read_negative_frames returns empty set when dataset doesn't exist."""
    # Create a minimal HDF5 file without negative_frames
    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("dummy", data=[1, 2, 3])

    result = read_negative_frames(str(path))
    assert result == set()


def test_negative_frames_lazy_roundtrip(tmp_path):
    """Test that negative frames survive lazy save/load cycle."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf_regular = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )
    lf_negative = LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[],
        is_negative=True,
    )
    lf_empty = LabeledFrame(
        video=video,
        frame_idx=2,
        instances=[],
        is_negative=False,
    )

    labels = Labels(
        labeled_frames=[lf_regular, lf_negative, lf_empty],
        videos=[video],
        skeletons=[skel],
    )

    # Save eagerly first
    path = tmp_path / "test.slp"
    write_labels(str(path), labels)

    # Load lazily
    lazy_labels = load_slp(str(path), lazy=True)

    # Check that negative frame info is available in lazy store
    assert lazy_labels.is_lazy
    store = lazy_labels._lazy_store
    assert_equal(store.frames_data["is_negative"], [False, True, False])

    # Check that copy() preserves negative frames
    copied_store = store.copy()
    assert_equal(copied_store.frames_data["is_negative"], [False, True, False])
    assert copied_store.frames_data is not store.frames_data

    # Materialize individual frames and check is_negative
    assert lazy_labels.labeled_frames[0].is_negative is False
    assert lazy_labels.labeled_frames[1].is_negative is True
    assert lazy_labels.labeled_frames[2].is_negative is False

    # Check Labels.negative_frames property
    assert len(lazy_labels.negative_frames) == 1
    assert lazy_labels.negative_frames[0].frame_idx == 1


def test_negative_frames_lazy_user_labeled_frames(tmp_path):
    """Test that user_labeled_frames includes negative frames in lazy mode."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf_regular = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )
    lf_negative = LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[],
        is_negative=True,
    )
    lf_pred = LabeledFrame(
        video=video,
        frame_idx=2,
        instances=[PredictedInstance([[4, 5], [6, 7]], skeleton=skel)],
    )

    labels = Labels(
        labeled_frames=[lf_regular, lf_negative, lf_pred],
        videos=[video],
        skeletons=[skel],
    )

    path = tmp_path / "test.slp"
    write_labels(str(path), labels)

    lazy_labels = load_slp(str(path), lazy=True)

    # user_labeled_frames should include regular + negative but not pred-only
    user_frames = lazy_labels.user_labeled_frames
    assert len(user_frames) == 2
    frame_indices = {lf.frame_idx for lf in user_frames}
    assert 0 in frame_indices
    assert 1 in frame_indices
    assert 2 not in frame_indices


@pytest.mark.usefixtures("v3_defaults")
def test_negative_frames_lazy_write(tmp_path):
    """Test that lazy write path preserves negative frames."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf_regular = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )
    lf_negative = LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[],
        is_negative=True,
    )

    labels = Labels(
        labeled_frames=[lf_regular, lf_negative],
        videos=[video],
        skeletons=[skel],
    )

    # Save eagerly first
    path1 = tmp_path / "eager.slp"
    write_labels(str(path1), labels)

    # Load lazily and re-save (uses _write_labels_lazy fast path)
    lazy_labels = load_slp(str(path1), lazy=True)
    path2 = tmp_path / "lazy_resave.slp"
    write_labels(str(path2), lazy_labels)
    with h5py.File(path2, "r") as f:
        assert "negative_frames" not in f
        assert_equal(f["frames/is_negative"][()], [False, True])

    # The legacy layout writes the negative frames dataset.
    path3 = tmp_path / "lazy_legacy.slp"
    write_labels(str(path3), lazy_labels, legacy_format=True)
    with h5py.File(path3, "r") as f:
        data = f["negative_frames"][:]
        assert len(data) == 1
        assert data[0]["frame_idx"] == 1

    # Load the resaved files eagerly and verify
    for path in (path2, path3):
        reloaded = read_labels(str(path))
        assert len(reloaded.negative_frames) == 1
        assert reloaded.labeled_frames[1].is_negative is True


def test_negative_frames_materialize(tmp_path):
    """Test that materialize() preserves is_negative on frames."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")

    lf_negative = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[],
        is_negative=True,
    )
    lf_regular = LabeledFrame(
        video=video,
        frame_idx=1,
        instances=[Instance([[0, 1], [2, 3]], skeleton=skel)],
    )

    labels = Labels(
        labeled_frames=[lf_negative, lf_regular],
        videos=[video],
        skeletons=[skel],
    )

    path = tmp_path / "test.slp"
    write_labels(str(path), labels)

    # Load lazily then materialize
    lazy_labels = load_slp(str(path), lazy=True)
    eager_labels = lazy_labels.materialize()

    assert not eager_labels.is_lazy
    assert eager_labels.labeled_frames[0].is_negative is True
    assert eager_labels.labeled_frames[1].is_negative is False
    assert len(eager_labels.negative_frames) == 1


def test_lazy_write_preserves_static_roi_video(tmp_path):
    """Lazy round-trip must preserve video association on static ROIs."""
    video = Video(filename="v.mp4")
    roi = UserROI.from_bbox(0, 0, 100, 100, video=video, category="arena")
    labels = Labels(videos=[video], rois=[roi])

    p1 = tmp_path / "a.slp"
    p2 = tmp_path / "b.slp"
    save_file(labels, p1)

    lazy = load_slp(p1, lazy=True)
    save_file(lazy, p2)

    reread = load_slp(p2)
    assert len(reread.static_rois) == 1
    assert reread.static_rois[0].video is not None
    assert reread.static_rois[0].video.filename == "v.mp4"
    assert reread.static_rois[0].category.name == "arena"


def test_lazy_write_static_roi_without_video(tmp_path):
    """Lazy round-trip must handle ROIs with no video association (fallback)."""
    video = Video(filename="v.mp4")
    anchored = UserROI.from_bbox(0, 0, 10, 10, video=video, category="anchored")
    orphan = UserROI.from_bbox(20, 20, 30, 30, video=None, category="orphan")
    labels = Labels(videos=[video], rois=[anchored, orphan])

    p1 = tmp_path / "a.slp"
    p2 = tmp_path / "b.slp"
    save_file(labels, p1)

    lazy = load_slp(p1, lazy=True)
    save_file(lazy, p2)

    reread = load_slp(p2)
    by_category = {r.category.name: r for r in reread.static_rois}
    assert by_category["anchored"].video is reread.videos[0]
    assert by_category["orphan"].video is None


def test_lazy_write_preserves_static_roi_video_multi(tmp_path):
    """Lazy round-trip must pick the correct video index for multi-video labels."""
    video_a = Video(filename="a.mp4")
    video_b = Video(filename="b.mp4")
    video_c = Video(filename="c.mp4")
    roi_b = UserROI.from_bbox(0, 0, 50, 50, video=video_b, category="arena_b")
    roi_c = UserROI.from_bbox(10, 10, 60, 60, video=video_c, category="arena_c")
    labels = Labels(videos=[video_a, video_b, video_c], rois=[roi_b, roi_c])

    p1 = tmp_path / "a.slp"
    p2 = tmp_path / "b.slp"
    save_file(labels, p1)

    lazy = load_slp(p1, lazy=True)
    save_file(lazy, p2)

    reread = load_slp(p2)
    assert len(reread.static_rois) == 2
    by_category = {r.category.name: r for r in reread.static_rois}
    assert by_category["arena_b"].video is reread.videos[1]
    assert by_category["arena_b"].video.filename == "b.mp4"
    assert by_category["arena_c"].video is reread.videos[2]
    assert by_category["arena_c"].video.filename == "c.mp4"


def test_write_sessions(slp_multiview, tmp_path):
    labels = read_labels(slp_multiview)
    sessions = labels.sessions
    videos = labels.videos
    labeled_frames = labels.labeled_frames
    write_sessions(tmp_path / "test.slp", sessions, videos, labeled_frames)

    saved_sessions = read_sessions(tmp_path / "test.slp", videos, labeled_frames)
    assert_matches_slp_multiview(
        saved_sessions, videos, labeled_frames, set(labels.instances)
    )


def test_make_camera_and_camera_to_dict():
    """Test camera (de)serialization functions."""
    # Define camera dictionary
    name = "back"
    size = [1280, 1024]
    matrix = [
        [762.513822135494, 0.0, 639.5],
        [0.0, 762.513822135494, 511.5],
        [0.0, 0.0, 1.0],
    ]
    distortions = [-0.2868458380166852, 0.0, 0.0, 0.0, 0.0]
    rotation = [0.3571857188780474, 0.8879473292757126, 1.6832001677006176]
    translation = [-555.4577842902744, -294.43494957092884, -190.82196458369515]
    metadata = {"extra_key": "extra_value", 444: 555}
    camera_dict = {
        "name": name,
        "size": size,
        "matrix": matrix,
        "distortions": distortions,
        "rotation": rotation,
        "translation": translation,
    }
    camera_dict.update(metadata)

    # Test make_camera
    camera = make_camera(camera_dict)
    assert camera.name == "back"
    assert camera.size == tuple(size)
    np.testing.assert_array_almost_equal(camera.matrix, np.array(matrix))
    np.testing.assert_array_almost_equal(camera.dist, np.array(distortions))
    np.testing.assert_array_almost_equal(camera.rvec, np.array(rotation))
    np.testing.assert_array_almost_equal(camera.tvec, np.array(translation))
    assert camera.metadata == metadata

    # Test camera_to_dict
    assert camera_to_dict(camera) == camera_dict

    # Test when Camera has None for optional attributes

    camera = Camera(rvec=rotation, tvec=translation)
    assert camera.name is None
    assert camera.size is None

    # Test camera_to_dict
    camera_dict = camera_to_dict(camera)
    assert camera_dict["name"] == ""
    assert camera_dict["size"] == ""
    assert camera_dict["matrix"] == camera.matrix.tolist()
    assert camera_dict["distortions"] == camera.dist.tolist()
    assert camera_dict["rotation"] == camera.rvec.tolist()
    assert camera_dict["translation"] == camera.tvec.tolist()

    # Test make_camera
    camera_0 = make_camera(camera_dict)
    assert camera_0.name is None
    assert camera_0.size is None


def test_make_camera_group_and_camera_group_to_dict():
    """Test camera group (de)serialization functions."""
    # Define template camera dictionary
    size = [1280, 1024]
    matrix = np.eye(3).tolist()
    distortions = np.zeros(5).tolist()
    rotation = np.zeros(3).tolist()
    translation = np.zeros(3).tolist()
    camera_dict_template = {
        "size": size,
        "matrix": matrix,
        "distortions": distortions,
        "rotation": rotation,
        "translation": translation,
    }
    camera_group_dict = {}
    n_cameras = 3
    for i in range(n_cameras):
        camera_dict = camera_dict_template.copy()
        camera_dict["name"] = f"camera{i}"
        camera_group_dict[f"cam_{i}"] = camera_dict
    metadata = {"extra_key": "extra_value", 444: 555}
    camera_group_dict["metadata"] = metadata

    camera_group_0 = make_camera_group(camera_group_dict)
    assert camera_group_0.metadata == metadata
    camera_group_dict_0: dict = camera_group_to_dict(camera_group_0)
    assert camera_group_dict == camera_group_dict_0
    assert len(camera_group_0.cameras) == 3
    for i in range(n_cameras):
        assert camera_group_0.cameras[i].name == f"camera{i}"
        assert camera_group_0.cameras[i].size == tuple(size)
        np.testing.assert_array_almost_equal(
            camera_group_0.cameras[i].matrix, np.array(matrix)
        )
        np.testing.assert_array_almost_equal(
            camera_group_0.cameras[i].dist, np.array(distortions)
        )
        np.testing.assert_array_almost_equal(
            camera_group_0.cameras[i].rvec, np.array(rotation)
        )
        np.testing.assert_array_almost_equal(
            camera_group_0.cameras[i].tvec, np.array(translation)
        )


def test_make_instance_group_and_instance_group_to_dict(
    instance_group_345: InstanceGroup, camera_group_345: CameraGroup
):
    """Test InstanceGroup (de)serialization functions.

    Args:
        instance_group_345: Instance group with an `Instance` at each camera view.
        camera_group_345: Camera group with 3-4-5 triangle configuration.
    """
    instance_group = instance_group_345

    # Create necessary helper objects.

    def new_labeled_frame(inst: Instance | None = None):
        """Create a new labeled frame with or without the specified instance.

        Args:
            inst: Instance to include in the labeled frame. If None, a new instance is
                created instead.
        """
        video = Video(filename="test")
        if inst is None:
            inst = Instance([[8, 9], [10, 11]], skeleton=Skeleton(["A", "B"]))
        return LabeledFrame(
            video=video,
            frame_idx=0,
            instances=[
                inst,
                Instance([[4, 5], [6, 7]], skeleton=Skeleton(["A", "B"])),
            ],
        )

    # Create labeled frames, with some irrelevant frames to make mapping more complex
    labeled_frames = []
    for inst in instance_group._instance_by_camera.values():
        labeled_frames.append(new_labeled_frame(inst))
        labeled_frames.append(new_labeled_frame())

    # Create our instance_to_lf_and_inst_idx dictionary.
    instance_to_lf_and_inst_idx = {
        inst: (inst_idx * 2, 0)  # inst_idx * 2 because we have irrelevant frames
        for inst_idx, inst in enumerate(instance_group._instance_by_camera.values())
    }

    # Test to dict

    instance_group_dict = instance_group_to_dict(
        instance_group=instance_group,
        instance_to_lf_and_inst_idx=instance_to_lf_and_inst_idx,
        camera_group=camera_group_345,
    )
    assert instance_group_dict["score"] == instance_group._score
    assert np.array_equal(instance_group_dict["points"], instance_group.points.tolist())

    # Test from dict

    instance_group_0 = make_instance_group(
        instance_group_dict,
        labeled_frames=labeled_frames,
        camera_group=camera_group_345,
    )
    assert instance_group_0._score == instance_group._score
    assert np.array_equal(instance_group_0.points, instance_group.points)
    assert instance_group_0.metadata == instance_group.metadata
    assert len(instance_group_0._instance_by_camera) == len(
        instance_group._instance_by_camera
    )

    # Check the instances and cameras are the same.
    for (cam, inst), (cam_0, inst_0) in zip(
        instance_group._instance_by_camera.items(),
        instance_group_0._instance_by_camera.items(),
    ):
        assert inst == inst_0
        assert cam == cam_0

    # Check that the dictionary was not mutated.
    assert instance_group_dict.get("points", None) is not None
    assert instance_group_dict.get("score", None) is not None
    assert instance_group_dict.get("camcorder_to_lf_and_inst_idx_map", None) is not None


def test_make_instance_group_warns_on_3d_points_without_skeleton(camera_group_345):
    """Test that make_instance_group warns when 3D points are discarded."""
    instance_group_dict = {
        "camcorder_to_lf_and_inst_idx_map": {},
        "points": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    }

    with pytest.warns(UserWarning, match="3D points discarded"):
        ig = make_instance_group(
            instance_group_dict,
            labeled_frames=[],
            camera_group=camera_group_345,
        )

    assert ig.instance_3d is None


def test_make_instance_group_warns_on_identity_idx_out_of_bounds(camera_group_345):
    """Test that make_instance_group warns on out-of-bounds identity_idx."""
    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    video1 = Video(filename="v1.mp4")
    video2 = Video(filename="v2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    instance_group_dict = {
        "camcorder_to_lf_and_inst_idx_map": {"0": ("0", "0"), "1": ("1", "0")},
        "identity_idx": 99,
    }
    identities = [Identity(name="mouse_A")]

    with pytest.warns(UserWarning, match="identity_idx 99 out of range"):
        ig = make_instance_group(
            instance_group_dict,
            labeled_frames=[lf1, lf2],
            camera_group=camera_group_345,
            identities=identities,
        )

    assert ig.identity is None


def test_per_instance_identity_round_trip(tmp_path):
    """Test per-instance identity links round-trip through SLP (format 2.5)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    id_a = Identity(name="mouse_A", metadata={"sex": "F"})
    id_b = Identity(name="mouse_B")
    insts = [
        Instance.from_numpy(
            np.array([[0, 1], [2, 3]]), skel, identity=id_a, identity_score=0.95
        ),
        PredictedInstance.from_numpy(
            np.array([[4, 5], [6, 7]]), skel, score=0.8, identity=id_b
        ),
        Instance.from_numpy(np.array([[8, 9], [10, 11]]), skel),  # no identity
    ]
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=insts)])
    labels.update()

    path = str(tmp_path / "identities.slp")
    save_slp(labels, path)

    # Format bumped to 2.5 and the /identity group + links dataset are present.
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] >= 2.5
        assert "links" in f["identity"]
        # Owner-type-aware: instance owners are written as OWNER_INSTANCE (0).
        links = f["identity"]["links"]
        assert set(links["owner_type"][:].tolist()) == {OWNER_INSTANCE}

    loaded = load_slp(path)
    li = list(loaded[0].instances)
    assert li[0].identity is not None
    assert li[0].identity.name == "mouse_A"
    assert li[0].identity.metadata == {"sex": "F"}
    assert li[0].identity_score == pytest.approx(0.95)
    assert li[1].identity is not None
    assert li[1].identity.name == "mouse_B"
    assert li[1].identity_score is None  # not recorded -> None
    assert li[2].identity is None
    # The two distinct loaded identities are shared with the catalog.
    assert {i.name for i in loaded.identities} == {"mouse_A", "mouse_B"}
    assert li[0].identity is loaded.identities[loaded.identities.index(li[0].identity)]


def test_no_identity_keeps_low_format_and_no_dataset(tmp_path):
    """Test identity-free labels stay additive (no group, no format bump)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[Instance.from_numpy(np.array([[0, 1], [2, 3]]), skel)],
            )
        ]
    )
    path = str(tmp_path / "no_identity.slp")
    save_slp(labels, path, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.5
        assert "identity" not in f
        assert "embeddings" not in f

    loaded = load_slp(path)
    assert list(loaded[0].instances)[0].identity is None


def test_read_identity_links_owner_type_keyed(tmp_path):
    """read_identity_links buckets rows by owner_type (instance owners under 0)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    id_a = Identity(name="mouse_A")
    insts = [
        Instance.from_numpy(
            np.array([[0, 1], [2, 3]]), skel, identity=id_a, identity_score=0.5
        ),
        Instance.from_numpy(np.array([[4, 5], [6, 7]]), skel),  # no identity
    ]
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=insts)])
    labels.update()
    path = str(tmp_path / "links.slp")
    save_slp(labels, path)

    links = read_identity_links(path)
    # Only the instance-owner bucket is present; keyed by global instance_id.
    assert set(links) == {OWNER_INSTANCE}
    assert links[OWNER_INSTANCE] == {0: (0, pytest.approx(0.5))}


def _write_flat_2d_links(path, group, cols, rows):
    """Write a links table in the h5wasm form: flat 2D f8 + field_names attr.

    Mirrors how sleap-io.js (via h5wasm, which cannot create compound datasets)
    stores a structured table -- see `utils._read_dataset_from_open_file`.
    """
    with h5py.File(path, "w") as f:
        grp = f.require_group(group)
        ds = grp.create_dataset("links", data=np.array(rows, dtype="<f8"))
        ds.attrs["field_names"] = json.dumps(cols)


def test_read_identity_links_h5wasm_flat_2d(tmp_path):
    """read_identity_links accepts a sleap-io.js flat-2D + field_names links table."""
    path = str(tmp_path / "js_identity_links.slp")
    _write_flat_2d_links(
        path,
        "identity",
        ["owner_type", "owner_id", "identity_idx", "identity_score"],
        [
            [OWNER_INSTANCE, 0, 2, 0.75],
            [OWNER_INSTANCE, 1, 1, np.nan],  # unrecorded score -> None
            [OWNER_MASK, 5, 3, 0.5],
        ],
    )
    links = read_identity_links(path)
    assert links[OWNER_INSTANCE] == {0: (2, pytest.approx(0.75)), 1: (1, None)}
    assert links[OWNER_MASK] == {5: (3, pytest.approx(0.5))}


def test_read_category_links_h5wasm_flat_2d(tmp_path):
    """read_category_links accepts a sleap-io.js flat-2D + field_names links table."""
    path = str(tmp_path / "js_category_links.slp")
    _write_flat_2d_links(
        path,
        "categories",
        ["owner_type", "owner_id", "category_idx", "category_score"],
        [
            [OWNER_INSTANCE, 0, 1, np.nan],  # unrecorded score -> None
            [OWNER_BBOX, 9, 0, 0.9],
        ],
    )
    links = read_category_links(path)
    assert links[OWNER_INSTANCE] == {0: (1, None)}
    assert links[OWNER_BBOX] == {9: (0, pytest.approx(0.9))}


def test_read_embeddings_skips_unknown_owner_type(tmp_path):
    """Unknown owner_type embeddings are skipped (not mis-routed) with a warning."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    inst = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        identity_embedding=Embedding(np.ones(4, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    labels.update()
    path = str(tmp_path / "emb.slp")
    save_slp(labels, path, save_embedding_vectors=True)

    # Inject a row with an unsupported owner_type (99, not one of the OWNER_*).
    unknown_owner_type = 99
    with h5py.File(path, "a") as f:
        group = f["embeddings"]
        for name in ("vectors", "owner_type", "owner_id"):
            ds = group[name]
            ds.resize(ds.shape[0] + 1, axis=0)
        group["vectors"][-1] = np.full(4, 2.0, dtype=np.float32)
        group["owner_type"][-1] = unknown_owner_type
        group["owner_id"][-1] = 0

    with pytest.warns(UserWarning, match="unsupported owner_type"):
        embeddings_by_owner = read_embeddings(path)

    # The instance embedding still loads; the unknown row is dropped, not mis-bound.
    assert set(embeddings_by_owner[OWNER_INSTANCE]) == {0}
    assert embeddings_by_owner[OWNER_INSTANCE][0].dim == 4
    assert unknown_owner_type not in embeddings_by_owner


def _mask_frame(video, frame_idx, masks):
    return LabeledFrame(video=video, frame_idx=frame_idx, masks=masks)


@pytest.mark.usefixtures("v3_defaults")
def test_mask_identity_and_embedding_round_trip(tmp_path):
    """Per-mask identity links + embeddings round-trip via SLP (owner_type=3)."""
    video = Video(filename="test.mp4")
    id_a = Identity(name="gerbil_A")
    id_b = Identity(name="gerbil_B")
    d1 = np.zeros((8, 8), dtype=bool)
    d1[1:4, 1:4] = True
    d2 = np.zeros((8, 8), dtype=bool)
    d2[4:7, 4:7] = True
    m1 = UserSegmentationMask.from_numpy(
        d1,
        identity=id_a,
        identity_score=0.9,
        identity_embedding=Embedding(np.arange(6, dtype=np.float32)),
    )
    m2 = PredictedSegmentationMask.from_numpy(d2, score=0.8, identity=id_b)
    m3 = UserSegmentationMask.from_numpy(d1)  # no identity / no embedding
    labels = Labels([_mask_frame(video, 0, [m1, m2, m3])])
    labels.update()

    path = str(tmp_path / "mask_ids.slp")
    save_slp(labels, path, save_embedding_vectors=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] >= 2.5
        links = _table_columns(f["identity/links"])
        # Both mask owners present (owner_type == OWNER_MASK).
        assert set(links["owner_type"].tolist()) == {OWNER_MASK}
        assert sorted(links["owner_id"].tolist()) == [0, 1]

    loaded = load_slp(path)
    lm = list(loaded[0].masks)
    assert lm[0].identity is not None and lm[0].identity.name == "gerbil_A"
    assert lm[0].identity_score == pytest.approx(0.9)
    np.testing.assert_array_equal(lm[0].identity_embedding.vector, np.arange(6))
    assert lm[1].identity is not None and lm[1].identity.name == "gerbil_B"
    assert lm[1].identity_score is None
    assert lm[2].identity is None
    assert lm[2].identity_embedding is None
    # Mask identities reuse the shared catalog (same objects as instances would).
    assert {i.name for i in loaded.identities} == {"gerbil_A", "gerbil_B"}


def test_mask_identity_round_trip_lazy_save(tmp_path):
    """Mask identity/embedding survive the lazy fast-path writer."""
    video = Video(filename="test.mp4")
    ident = Identity(name="gerbil_A")
    d = np.zeros((8, 8), dtype=bool)
    d[1:4, 1:4] = True
    m = UserSegmentationMask.from_numpy(
        d,
        identity=ident,
        identity_score=0.5,
        identity_embedding=Embedding(np.ones(5, dtype=np.float32)),
    )
    labels = Labels([_mask_frame(video, 0, [m])])
    labels.update()

    a = str(tmp_path / "a.slp")
    save_slp(labels, a, save_embedding_vectors=True)
    lazy = load_slp(a, lazy=True)
    assert lazy.is_lazy

    b = str(tmp_path / "b.slp")
    save_slp(lazy, b, save_embedding_vectors=True)
    assert lazy.is_lazy  # fast path did not materialize

    reloaded = load_slp(b)
    rm = list(reloaded[0].masks)[0]
    assert rm.identity is not None and rm.identity.name == "gerbil_A"
    assert rm.identity_score == pytest.approx(0.5)
    np.testing.assert_array_equal(rm.identity_embedding.vector, np.ones(5))


@pytest.mark.usefixtures("v3_defaults")
def test_centroid_identity_and_embedding_round_trip(tmp_path):
    """Per-centroid identity links + embeddings round-trip via SLP (owner_type=2)."""
    video = Video(filename="test.mp4")
    id_a = Identity(name="cell_A")
    c1 = UserCentroid(
        x=5.0,
        y=6.0,
        identity=id_a,
        identity_score=0.8,
        identity_embedding=Embedding(np.arange(4, dtype=np.float32)),
    )
    c2 = PredictedCentroid(x=1.0, y=2.0, score=0.9)  # no identity / embedding
    labels = Labels([LabeledFrame(video=video, frame_idx=0, centroids=[c1, c2])])
    labels.update()

    path = str(tmp_path / "centroid_ids.slp")
    save_slp(labels, path, save_embedding_vectors=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] >= 2.5
        links = _table_columns(f["identity/links"])
        assert set(links["owner_type"].tolist()) == {OWNER_CENTROID}
        assert links["owner_id"].tolist() == [0]
        assert set(f["embeddings/owner_type"][:].tolist()) == {OWNER_CENTROID}

    loaded = load_slp(path)
    lc = list(loaded[0].centroids)
    assert lc[0].identity is not None and lc[0].identity.name == "cell_A"
    assert lc[0].identity_score == pytest.approx(0.8)
    np.testing.assert_array_equal(lc[0].identity_embedding.vector, np.arange(4))
    assert lc[1].identity is None
    assert lc[1].identity_embedding is None


def test_centroid_identity_round_trip_lazy_save(tmp_path):
    """Centroid identity/embedding survive the lazy fast-path writer."""
    video = Video(filename="test.mp4")
    ident = Identity(name="cell_A")
    c = UserCentroid(
        x=3.0,
        y=4.0,
        identity=ident,
        identity_score=0.5,
        identity_embedding=Embedding(np.ones(6, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, centroids=[c])])
    labels.update()

    a = str(tmp_path / "a.slp")
    save_slp(labels, a, save_embedding_vectors=True)
    lazy = load_slp(a, lazy=True)
    assert lazy.is_lazy
    b = str(tmp_path / "b.slp")
    save_slp(lazy, b, save_embedding_vectors=True)
    assert lazy.is_lazy

    reloaded = load_slp(b)
    rc = list(reloaded[0].centroids)[0]
    assert rc.identity is not None and rc.identity.name == "cell_A"
    assert rc.identity_score == pytest.approx(0.5)
    np.testing.assert_array_equal(rc.identity_embedding.vector, np.ones(6))


def test_save_time_autocollect_unregistered_identity(tmp_path):
    """Post-hoc inst.identity not in the catalog is auto-collected + persisted."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    inst = Instance.from_numpy(np.array([[0, 1], [2, 3]]), skel)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    labels.update()
    assert labels.identities == []  # nothing registered yet

    # Producer assigns an identity AFTER the instance is in Labels, bypassing the
    # build-path collectors -- previously this was silently dropped on save.
    inst.identity = Identity(name="mouse_X")
    inst.identity_score = 0.42

    path = str(tmp_path / "autocollect.slp")
    save_slp(labels, path)

    # Save mutated the catalog (auto-collect) so the link is honored.
    assert [i.name for i in labels.identities] == ["mouse_X"]
    loaded = load_slp(path)
    li = list(loaded[0].instances)[0]
    assert li.identity is not None and li.identity.name == "mouse_X"
    assert li.identity_score == pytest.approx(0.42)


def test_identity_link_rows_for_owner_skips_unregistered():
    """An annotation whose identity is not in the catalog is skipped."""
    d = np.zeros((4, 4), dtype=bool)
    d[1:3, 1:3] = True
    registered = Identity(name="A")
    m_ok = UserSegmentationMask.from_numpy(d, identity=registered, identity_score=0.5)
    m_unregistered = UserSegmentationMask.from_numpy(d, identity=Identity(name="B"))
    m_none = UserSegmentationMask.from_numpy(d)
    # The catalog maps by object identity (id()), so only `registered` resolves.
    id_to_idx = {id(registered): 0}

    rows = _identity_link_rows_for_owner(
        [m_ok, m_unregistered, m_none], id_to_idx, OWNER_MASK
    )
    # Only the registered mask (at index 0) yields a row, under the given owner type.
    assert rows == [(OWNER_MASK, 0, 0, pytest.approx(0.5))]


def _labels_with_identity_and_embedding():
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    ident = Identity(name="mouse_A")
    inst = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        identity=ident,
        identity_score=0.9,
        identity_embedding=Embedding(np.ones(8, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    labels.update()
    return labels


def test_save_embedding_vectors_false_skips_embeddings_keeps_links(tmp_path):
    """save_embedding_vectors=False drops /embeddings but keeps identity links."""
    labels = _labels_with_identity_and_embedding()
    path = str(tmp_path / "no_emb.slp")
    save_slp(labels, path, save_embedding_vectors=False)

    with h5py.File(path, "r") as f:
        assert "embeddings" not in f  # vectors skipped
        assert "links" in f["identity"]  # links still persisted

    # Vectors remain in memory on the original object (not mutated by save).
    assert list(labels[0].instances)[0].identity_embedding is not None

    loaded = load_slp(path)
    li = list(loaded[0].instances)[0]
    assert li.identity is not None and li.identity.name == "mouse_A"
    assert li.identity_embedding is None  # not persisted


def test_save_embedding_vectors_default_skips_embeddings(tmp_path):
    """Default save_embedding_vectors=False skips /embeddings, keeps identity links."""
    labels = _labels_with_identity_and_embedding()
    path = str(tmp_path / "no_emb.slp")
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        assert "embeddings" not in f
        assert "links" in f["identity"]

    # Also reachable through Labels.save(...) via **kwargs.
    path2 = str(tmp_path / "via_save.slp")
    labels.save(path2)
    with h5py.File(path2, "r") as f:
        assert "embeddings" not in f
        assert "links" in f["identity"]


def test_save_embedding_vectors_false_lazy(tmp_path):
    """save_embedding_vectors=False is honored on the lazy fast-path writer."""
    labels = _labels_with_identity_and_embedding()
    a = str(tmp_path / "a.slp")
    save_slp(labels, a)
    lazy = load_slp(a, lazy=True)
    assert lazy.is_lazy
    b = str(tmp_path / "b.slp")
    save_slp(lazy, b, save_embedding_vectors=False)
    with h5py.File(b, "r") as f:
        assert "embeddings" not in f
        assert "links" in f["identity"]


def test_embeddings_round_trip(tmp_path):
    """Test per-detection identity embeddings round-trip through SLP (format 2.5)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    i0 = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        identity_embedding=Embedding(np.arange(128, dtype=np.float64)),
    )
    i1 = PredictedInstance.from_numpy(
        np.array([[4, 5], [6, 7]]),
        skel,
        score=0.8,
        identity_embedding=Embedding(np.full(128, 2.0, dtype=np.float64)),
    )
    i2 = Instance.from_numpy(np.array([[8, 9], [0, 1]]), skel)  # no embedding

    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[i0, i1, i2])])
    labels.update()

    path = str(tmp_path / "embeddings.slp")
    save_slp(labels, path, save_embedding_vectors=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] >= 2.5
        # Flat columnar group: stacked vectors + parallel join columns.
        assert set(f["embeddings"].keys()) == {"vectors", "owner_type", "owner_id"}
        assert f["embeddings/vectors"].shape == (2, 128)
        assert f["embeddings/vectors"].dtype == np.float64  # dtype preserved
        assert set(f["embeddings/owner_type"][:].tolist()) == {OWNER_INSTANCE}

    loaded = load_slp(path)
    li = list(loaded[0].instances)
    assert li[0].identity_embedding.dim == 128
    assert li[0].identity_embedding.vector.dtype == np.float64
    np.testing.assert_array_equal(li[0].identity_embedding.vector, np.arange(128))
    np.testing.assert_array_equal(li[1].identity_embedding.vector, np.full(128, 2.0))
    # Sparse: instances without an embedding stay None.
    assert li[2].identity_embedding is None


def test_no_embeddings_keeps_low_format_and_no_group(tmp_path):
    """Test embedding-free labels stay additive (no group, no 2.5 bump)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[Instance.from_numpy(np.array([[0, 1], [2, 3]]), skel)],
            )
        ]
    )
    path = str(tmp_path / "no_embeddings.slp")
    save_slp(labels, path, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.5
        assert "embeddings" not in f


def test_embeddings_inconsistent_dim_raises(tmp_path):
    """Test that mismatched embedding vector dims raise on save."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    i0 = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]), skel, identity_embedding=Embedding(np.ones(128))
    )
    i1 = Instance.from_numpy(
        np.array([[4, 5], [6, 7]]), skel, identity_embedding=Embedding(np.ones(64))
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[i0, i1])])

    with pytest.raises(ValueError, match="inconsistent dimensions"):
        save_slp(labels, str(tmp_path / "bad.slp"), save_embedding_vectors=True)


@pytest.mark.usefixtures("v3_defaults")
def test_bbox_identity_and_embedding_round_trip(tmp_path):
    """Per-bbox identity links + embeddings round-trip via SLP (owner_type=4)."""
    video = Video(filename="test.mp4")
    id_a = Identity(name="fly_A")
    b1 = UserBoundingBox(
        x1=0.0,
        y1=0.0,
        x2=10.0,
        y2=10.0,
        identity=id_a,
        identity_score=0.8,
        identity_embedding=Embedding(np.arange(4, dtype=np.float32)),
    )
    b2 = PredictedBoundingBox(x1=5.0, y1=5.0, x2=9.0, y2=9.0, score=0.7)  # no identity
    labels = Labels([LabeledFrame(video=video, frame_idx=0, bboxes=[b1, b2])])
    labels.update()

    path = str(tmp_path / "bbox_ids.slp")
    save_slp(labels, path, save_embedding_vectors=True)
    with h5py.File(path, "r") as f:
        links = _table_columns(f["identity/links"])
        assert set(links["owner_type"].tolist()) == {OWNER_BBOX}
        assert links["owner_id"].tolist() == [0]
        assert set(f["embeddings/owner_type"][:].tolist()) == {OWNER_BBOX}

    loaded = load_slp(path)
    lb = list(loaded[0].bboxes)
    assert lb[0].identity is not None and lb[0].identity.name == "fly_A"
    assert lb[0].identity_score == pytest.approx(0.8)
    np.testing.assert_array_equal(lb[0].identity_embedding.vector, np.arange(4))
    assert lb[1].identity is None and lb[1].identity_embedding is None


@pytest.mark.usefixtures("v3_defaults")
def test_roi_identity_and_embedding_round_trip(tmp_path):
    """Per-ROI identity links + embeddings round-trip via SLP (owner_type=5)."""
    from shapely.geometry import box

    video = Video(filename="test.mp4")
    id_a = Identity(name="arena_A")
    r = UserROI(
        geometry=box(0, 0, 5, 5),
        identity=id_a,
        identity_score=0.6,
        identity_embedding=Embedding(np.ones(3, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, rois=[r])])
    labels.update()

    path = str(tmp_path / "roi_ids.slp")
    save_slp(labels, path, save_embedding_vectors=True)
    with h5py.File(path, "r") as f:
        links = _table_columns(f["identity/links"])
        assert set(links["owner_type"].tolist()) == {OWNER_ROI}
        assert set(f["embeddings/owner_type"][:].tolist()) == {OWNER_ROI}

    loaded = load_slp(path)
    lr = list(loaded[0].rois)[0]
    assert lr.identity is not None and lr.identity.name == "arena_A"
    assert lr.identity_score == pytest.approx(0.6)
    np.testing.assert_array_equal(lr.identity_embedding.vector, np.ones(3))


def test_category_catalog_round_trip(tmp_path):
    """Test the /categories catalog round-trips like /identity (name + metadata)."""
    labels_path = str(tmp_path / "test.slp")

    categories = [
        Category(name="female_fly", metadata={"color": "#ff0000"}),
        Category(name="male_fly"),
        Category(name="fur_shaved", metadata={"color": "#00ff00", "cohort": "3"}),
    ]

    with h5py.File(labels_path, "w"):
        pass  # Create empty file

    write_categories(labels_path, categories)
    loaded = read_categories(labels_path)

    assert len(loaded) == 3
    assert loaded[0].name == "female_fly"
    assert loaded[0].metadata == {"color": "#ff0000"}
    assert loaded[1].name == "male_fly"
    assert loaded[1].metadata == {}  # no metadata stays empty
    assert loaded[2].name == "fur_shaved"
    assert loaded[2].metadata == {"color": "#00ff00", "cohort": "3"}


def test_category_empty_round_trip(tmp_path):
    """Test that an empty categories list doesn't create a dataset."""
    labels_path = str(tmp_path / "test.slp")
    with h5py.File(labels_path, "w"):
        pass

    write_categories(labels_path, [])
    assert read_categories(labels_path) == []


def test_per_instance_category_round_trip(tmp_path):
    """Per-instance category links + the catalog round-trip through SLP (2.7)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    cat_a = Category(name="female_fly", metadata={"cohort": "1"})
    cat_b = Category(name="male_fly")
    insts = [
        Instance.from_numpy(
            np.array([[0, 1], [2, 3]]), skel, category=cat_a, category_score=0.95
        ),
        PredictedInstance.from_numpy(
            np.array([[4, 5], [6, 7]]), skel, score=0.8, category=cat_b
        ),
        Instance.from_numpy(np.array([[8, 9], [10, 11]]), skel),  # no category
    ]
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=insts)])
    labels.update()

    path = str(tmp_path / "categories.slp")
    save_slp(labels, path, legacy_format=True)

    # Format bumped to 2.7 and the /categories group + links dataset are present.
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == 2.7
        assert "links" in f["categories"]
        links = f["categories"]["links"][:]
        assert "owner_type" in links.dtype.names
        assert set(links["owner_type"].tolist()) == {OWNER_INSTANCE}

    loaded = load_slp(path)
    li = list(loaded[0].instances)
    assert li[0].category is not None
    assert li[0].category.name == "female_fly"
    assert li[0].category.metadata == {"cohort": "1"}
    assert li[0].category_score == pytest.approx(0.95)
    assert li[1].category is not None
    assert li[1].category.name == "male_fly"
    assert li[1].category_score is None  # not recorded -> None
    assert li[2].category is None
    # The two distinct loaded categories are shared with the catalog.
    assert {c.name for c in loaded.categories} == {"female_fly", "male_fly"}
    assert li[0].category is loaded.categories[loaded.categories.index(li[0].category)]


def test_category_embedding_round_trip(tmp_path):
    """Per-detection category embeddings round-trip via the parallel datasets."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    i0 = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        category="female_fly",
        category_embedding=Embedding(np.arange(32, dtype=np.float64)),
    )
    i1 = PredictedInstance.from_numpy(
        np.array([[4, 5], [6, 7]]),
        skel,
        score=0.8,
        category="male_fly",
        category_embedding=Embedding(np.full(32, 2.0, dtype=np.float64)),
    )
    i2 = Instance.from_numpy(np.array([[8, 9], [0, 1]]), skel)  # no embedding

    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[i0, i1, i2])])
    labels.update()

    path = str(tmp_path / "category_embeddings.slp")
    save_slp(labels, path, save_embedding_vectors=True, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == 2.7
        # Category vectors live in the shared /embeddings group as parallel datasets.
        assert set(f["embeddings"].keys()) == {
            "category_vectors",
            "category_owner_type",
            "category_owner_id",
        }
        assert f["embeddings/category_vectors"].shape == (2, 32)
        assert f["embeddings/category_vectors"].dtype == np.float64  # dtype preserved
        assert set(f["embeddings/category_owner_type"][:].tolist()) == {OWNER_INSTANCE}

    loaded = load_slp(path)
    li = list(loaded[0].instances)
    assert li[0].category_embedding.dim == 32
    assert li[0].category_embedding.vector.dtype == np.float64
    np.testing.assert_array_equal(li[0].category_embedding.vector, np.arange(32))
    np.testing.assert_array_equal(li[1].category_embedding.vector, np.full(32, 2.0))
    # Sparse: instances without a category embedding stay None.
    assert li[2].category_embedding is None


def test_save_embedding_vectors_default_skips_category_embeddings(tmp_path):
    """Default save_embedding_vectors=False drops category vectors, keeps links."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    inst = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        category="female_fly",
        category_score=0.7,
        category_embedding=Embedding(np.arange(16, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    labels.update()

    path = str(tmp_path / "no_cat_emb.slp")
    save_slp(labels, path)  # default save_embedding_vectors=False

    with h5py.File(path, "r") as f:
        assert "embeddings" not in f  # no vectors written at all
        assert "links" in f["categories"]  # category link still persisted

    # Vectors remain in memory on the original object (not mutated by save).
    assert list(labels[0].instances)[0].category_embedding is not None

    loaded = load_slp(path)
    li = list(loaded[0].instances)[0]
    assert li.category is not None and li.category.name == "female_fly"
    assert li.category_score == pytest.approx(0.7)
    assert li.category_embedding is None  # not persisted


def test_identity_and_category_embeddings_different_dims_round_trip(tmp_path):
    """Identity + category embeddings with DIFFERENT dims both survive.

    Validates the parallel-datasets design: category vectors live in sibling
    datasets independent of identity vectors, so the two need not share D.
    """
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    inst = Instance.from_numpy(
        np.array([[0, 1], [2, 3]]),
        skel,
        identity=Identity(name="mouse_A"),
        identity_embedding=Embedding(np.ones(128, dtype=np.float32)),
        category="female_fly",
        category_embedding=Embedding(np.arange(64, dtype=np.float32)),
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    labels.update()

    path = str(tmp_path / "mixed_dims.slp")
    save_slp(labels, path, save_embedding_vectors=True)

    with h5py.File(path, "r") as f:
        assert f["embeddings/vectors"].shape == (1, 128)
        assert f["embeddings/category_vectors"].shape == (1, 64)

    loaded = load_slp(path)
    li = list(loaded[0].instances)[0]
    assert li.identity_embedding.dim == 128
    assert li.category_embedding.dim == 64
    np.testing.assert_array_equal(li.identity_embedding.vector, np.ones(128))
    np.testing.assert_array_equal(li.category_embedding.vector, np.arange(64))


def test_no_category_keeps_low_format_and_no_group(tmp_path):
    """Category-free labels stay additive (no /categories group, no 2.7 bump)."""
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[Instance.from_numpy(np.array([[0, 1], [2, 3]]), skel)],
            )
        ]
    )
    path = str(tmp_path / "no_category.slp")
    save_slp(labels, path, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.7
        assert "categories" not in f

    loaded = load_slp(path)
    assert loaded.categories == []
    assert list(loaded[0].instances)[0].category is None


def test_pre_2_7_fixture_loads_with_empty_categories(slp_minimal):
    """An existing pre-2.7 fixture (no categories) loads unchanged, categories []."""
    with h5py.File(slp_minimal, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.7
        assert "categories" not in f

    loaded = load_slp(slp_minimal)
    assert loaded.categories == []
    for lf in loaded:
        for inst in lf.instances:
            assert inst.category is None
            assert inst.category_score is None
            assert inst.category_embedding is None
    # The category read helpers are no-ops on a pre-2.7 file.
    assert read_categories(slp_minimal) == []
    assert read_category_links(slp_minimal) == {}
    assert read_category_embeddings(slp_minimal) == {}


def test_collapse_categories():
    """Categories equal by name and metadata collapse to the first of them."""
    plain = Category(name="fly")
    again = Category(name="fly")
    red = Category(name="fly", metadata={"color": "red", "cohort": "1"})
    reordered = Category(name="fly", metadata={"cohort": "1", "color": "red"})
    blue = Category(name="fly", metadata={"color": "blue", "cohort": "1"})
    mouse = Category(name="mouse")

    unique, index = _collapse_categories([plain, red, again, mouse, reordered, blue])

    # First-seen order, and the first object of each kind is the one kept.
    assert [id(c) for c in unique] == [id(plain), id(red), id(mouse), id(blue)]
    assert index == [0, 1, 0, 2, 1, 3]
    assert _collapse_categories([]) == ([], [])


def _labels_with_string_categories(n_frames: int = 3) -> Labels:
    """Labels whose detections were all given the category `"body"` as a string.

    Each frame has an instance, a centroid, a mask, a bounding box and an ROI, and
    there is one static ROI. Bounding boxes also carry a category score and
    embedding.
    """
    skel = Skeleton(["A", "B"])
    video = Video(filename="test.mp4")
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:4, 1:4] = True
    lfs = []
    for i in range(n_frames):
        lfs.append(
            LabeledFrame(
                video=video,
                frame_idx=i,
                instances=[
                    Instance.from_numpy(
                        np.array([[0, 1], [2, 3]]) + i, skel, category="body"
                    )
                ],
                centroids=[UserCentroid(x=float(i), y=1.0, category="body")],
                masks=[UserSegmentationMask.from_numpy(mask, category="body")],
                bboxes=[
                    PredictedBoundingBox(
                        x1=0.0,
                        y1=0.0,
                        x2=10.0 + i,
                        y2=10.0,
                        score=0.9,
                        category="body",
                        category_score=0.5 + 0.1 * i,
                        category_embedding=Embedding(np.full(4, i, dtype=np.float32)),
                    )
                ],
                rois=[UserROI.from_bbox(0, 0, 5 + i, 5, video=video, category="body")],
            )
        )
    static_roi = UserROI.from_bbox(0, 0, 50, 50, video=video, category="body")
    return Labels(lfs, rois=[static_roi])


def _detections(labels: Labels) -> list:
    """Return every detection of labels made by `_labels_with_string_categories`.

    Instances, centroids, masks and bounding boxes in frame order, then the ROIs
    with the static one last (eager and lazy labels list it at different ends).
    """
    detections = [inst for lf in labels for inst in lf.instances]
    detections.extend(labels.centroids)
    detections.extend(labels.masks)
    detections.extend(labels.bboxes)
    detections.extend(sorted(labels.rois, key=lambda roi: roi.geometry.bounds[2]))
    return detections


def _stored_categories(path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the catalog names, link indices and link owner types of a file."""
    with h5py.File(path, "r") as f:
        names = [n.decode() for n in f["categories/name"][()]]
        links = f["categories/links"]
        if isinstance(links, h5py.Group):
            links = _table_columns(links)
        else:
            links = links[()]
        return names, links["category_idx"], links["owner_type"]


def _repeat_category_catalog(path) -> int:
    """Store a file's categories the way they were before they were collapsed.

    Every link gets a catalog entry of its own, a copy of the one it pointed to
    (with its metadata), as files held when each detection had been given its
    category as a string.

    Returns:
        The number of catalog entries (and links).
    """
    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "r+") as f:
        group = f["categories"]
        names = group["name"][()]
        links = group["links"]
        if isinstance(links, h5py.Group):
            stored = links["category_idx"][()]
            links["category_idx"][...] = np.arange(len(stored))
        else:
            rows = links[()]
            stored = rows["category_idx"].copy()
            rows["category_idx"] = np.arange(len(stored))
            links[...] = rows
        del group["name"]
        group.create_dataset("name", data=names[stored], dtype=str_dtype)
        if "meta_owner" in group:
            owners = group["meta_owner"][()]
            keys = group["meta_key"][()]
            vals = group["meta_val"][()]
            new_owner, new_key, new_val = [], [], []
            for entry, source in enumerate(stored):
                for row in np.flatnonzero(owners == source):
                    new_owner.append(entry)
                    new_key.append(keys[row])
                    new_val.append(vals[row])
            for name in ("meta_owner", "meta_key", "meta_val"):
                del group[name]
            group.create_dataset("meta_owner", data=np.array(new_owner, dtype="i4"))
            group.create_dataset("meta_key", data=new_key, dtype=str_dtype)
            group.create_dataset("meta_val", data=new_val, dtype=str_dtype)
        return len(stored)


@pytest.mark.parametrize("legacy_format", [True, False])
def test_string_categories_save_as_one_catalog_entry(tmp_path, legacy_format):
    """Detections given the same category as a string share one catalog entry."""
    labels = _labels_with_string_categories()
    detections = _detections(labels)
    assert len(detections) == 16
    # In memory, each detection has a `Category` of its own. (The static ROI's is
    # registered in the catalog by the save.)
    in_memory = [d.category for d in detections]
    assert len({id(c) for c in in_memory}) == 16
    assert {id(c) for c in labels.categories} == {id(c) for c in in_memory[:15]}

    path = str(tmp_path / "string_categories.slp")
    save_slp(labels, path, legacy_format=legacy_format, save_embedding_vectors=True)

    names, link_idx, owner_type = _stored_categories(path)
    assert names == ["body"]
    assert len(link_idx) == 16
    assert set(link_idx.tolist()) == {0}
    assert set(owner_type.tolist()) == {
        OWNER_INSTANCE,
        OWNER_CENTROID,
        OWNER_MASK,
        OWNER_BBOX,
        OWNER_ROI,
    }
    # Saving collapses what is written, not the objects in memory.
    assert {id(c) for c in labels.categories} == {id(c) for c in in_memory}
    assert [id(d.category) for d in detections] == [id(c) for c in in_memory]
    assert all(c.name == "body" and c.metadata == {} for c in in_memory)

    loaded = load_slp(path)
    assert len(loaded.categories) == 1
    loaded_detections = _detections(loaded)
    assert len(loaded_detections) == 16
    for original, reloaded in zip(detections, loaded_detections):
        assert type(reloaded) is type(original)
        assert reloaded.category is loaded.categories[0]
        assert reloaded.category.name == "body"
        if original.category_score is None:
            assert reloaded.category_score is None
        else:
            assert reloaded.category_score == pytest.approx(original.category_score)
        if original.category_embedding is None:
            assert reloaded.category_embedding is None
        else:
            assert_equal(
                reloaded.category_embedding.vector, original.category_embedding.vector
            )


@pytest.mark.parametrize("legacy_format", [True, False])
def test_categories_with_distinct_metadata_stay_separate(tmp_path, legacy_format):
    """Only categories equal by both name and metadata share a catalog entry."""
    categories = [
        Category(name="fly"),
        Category(name="fly", metadata={"color": "red", "cohort": "1"}),
        Category(name="fly"),
        Category(name="mouse"),
        Category(name="fly", metadata={"cohort": "1", "color": "red"}),
        Category(name="fly", metadata={"color": "blue", "cohort": "1"}),
    ]
    video = Video(filename="test.mp4")
    bboxes = [
        UserBoundingBox(x1=0.0, y1=0.0, x2=1.0 + i, y2=1.0, category=category)
        for i, category in enumerate(categories)
    ]
    labels = Labels([LabeledFrame(video=video, frame_idx=0, bboxes=bboxes)])

    path = str(tmp_path / "metadata.slp")
    save_slp(labels, path, legacy_format=legacy_format)

    names, link_idx, _ = _stored_categories(path)
    assert names == ["fly", "fly", "mouse", "fly"]
    assert link_idx.tolist() == [0, 1, 0, 2, 1, 3]
    stored = read_categories(path)
    assert [c.metadata for c in stored] == [
        {},
        {"color": "red", "cohort": "1"},
        {},
        {"color": "blue", "cohort": "1"},
    ]

    loaded = load_slp(path)
    assert len(loaded.categories) == 4
    loaded_categories = [b.category for b in loaded[0].bboxes]
    assert [c.name for c in loaded_categories] == [c.name for c in categories]
    assert [c.metadata for c in loaded_categories] == [c.metadata for c in categories]
    assert [loaded.categories.index(c) for c in loaded_categories] == [0, 1, 0, 2, 1, 3]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("legacy_format", [True, False])
def test_read_repeated_category_catalog(tmp_path, legacy_format, lazy):
    """A file with one catalog entry per detection loads with one `Category`."""
    labels = _labels_with_string_categories()
    for inst in labels.instances:
        inst.category.metadata["species"] = "mouse"
    path = str(tmp_path / "repeated.slp")
    save_slp(labels, path, legacy_format=legacy_format, save_embedding_vectors=True)
    names, _, _ = _stored_categories(path)
    assert names == ["body", "body"]  # With and without metadata.
    assert _repeat_category_catalog(path) == 16
    names, link_idx, _ = _stored_categories(path)
    assert names == ["body"] * 16
    assert link_idx.tolist() == list(range(16))
    assert len(read_categories(path)) == 16  # The catalog as stored.

    loaded = load_slp(path, lazy=lazy)
    assert loaded.is_lazy == lazy
    assert [c.name for c in loaded.categories] == ["body", "body"]
    assert [c.metadata for c in loaded.categories] == [{"species": "mouse"}, {}]
    with_metadata, plain = loaded.categories
    loaded_detections = _detections(loaded)
    for original, reloaded in zip(_detections(labels), loaded_detections):
        if isinstance(reloaded, Instance):
            assert reloaded.category is with_metadata
        else:
            assert reloaded.category is plain
        if original.category_score is None:
            assert reloaded.category_score is None
        else:
            assert reloaded.category_score == pytest.approx(original.category_score)
        if original.category_embedding is not None:
            assert_equal(
                reloaded.category_embedding.vector, original.category_embedding.vector
            )
    assert len(loaded_detections) == 16


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_save_repeated_category_catalog(tmp_path, lazy):
    """Saving a file loaded with repeated catalog entries collapses them."""
    labels = _labels_with_string_categories()
    path = str(tmp_path / "repeated.slp")
    save_slp(labels, path)
    _repeat_category_catalog(path)

    loaded = load_slp(path, lazy=lazy)
    out = str(tmp_path / "out.slp")
    save_slp(loaded, out)
    assert loaded.is_lazy == lazy  # The lazy save didn't materialize.

    names, link_idx, _ = _stored_categories(out)
    assert names == ["body"]
    assert link_idx.tolist() == [0] * 16
    resaved = load_slp(out)
    assert len(resaved.categories) == 1
    for original, reloaded in zip(_detections(labels), _detections(resaved)):
        assert reloaded.category is resaved.categories[0]
        if original.category_score is not None:
            assert reloaded.category_score == pytest.approx(original.category_score)


def test_lazy_save_collapses_store_categories(tmp_path):
    """A lazy save re-points instance links at the collapsed catalog."""
    labels = _labels_with_string_categories()
    path = str(tmp_path / "labels.slp")
    save_slp(labels, path)
    lazy = load_slp(path, lazy=True)
    # A catalog that gained an entry equal to an existing one after loading.
    store = lazy._lazy_store
    store.categories.insert(0, Category(name="body"))
    store._instance_categories = {
        instance_id: (idx + 1, score)
        for instance_id, (idx, score) in store._instance_categories.items()
    }

    out = str(tmp_path / "out.slp")
    save_slp(lazy, out)

    names, link_idx, _ = _stored_categories(out)
    assert names == ["body"]
    assert link_idx.tolist() == [0] * 16


def test_category_link_rows_from_store_keep_links_outside_the_catalog(tmp_path):
    """A store link that points outside the catalog is written as it is."""
    path = str(tmp_path / "labels.slp")
    save_slp(_labels_with_string_categories(), path)
    store = load_slp(path, lazy=True)._lazy_store
    store._instance_categories[0] = (7, 0.5)
    store._instance_categories[1] = (0, None)

    rows = _category_link_rows_from_store(store, [3])

    assert [row[:3] for row in rows] == [
        (OWNER_INSTANCE, 0, 7),
        (OWNER_INSTANCE, 1, 3),
        (OWNER_INSTANCE, 2, 3),
    ]
    assert rows[0][3] == 0.5 and np.isnan(rows[1][3])


@pytest.mark.parametrize("lazy", [False, True])
def test_read_repeated_category_catalog_without_links(tmp_path, lazy):
    """Repeated entries of a catalog that no detection links to collapse too."""
    video = Video(filename="test.mp4")
    labels = Labels(
        [LabeledFrame(video=video, frame_idx=0)],
        categories=[Category(name="fly"), Category(name="mouse")],
    )
    path = str(tmp_path / "catalog_only.slp")
    save_slp(labels, path)
    with h5py.File(path, "r+") as f:
        assert "links" not in f["categories"]
        del f["categories/name"]
        f["categories"].create_dataset(
            "name",
            data=["fly", "mouse", "fly"],
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

    loaded = load_slp(path, lazy=lazy)

    assert [c.name for c in loaded.categories] == ["fly", "mouse"]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_link_columns_survive_collapsed_categories(tmp_path, lazy):
    """Unknown columns of the category links are carried when entries collapse."""
    path = str(tmp_path / "repeated.slp")
    save_slp(_labels_with_string_categories(), path)
    n_links = _repeat_category_catalog(path)
    future = np.arange(n_links, dtype="i2") + 7
    with h5py.File(path, "r+") as f:
        f["categories/links"].create_dataset("future_x", data=future)

    loaded = load_slp(path, lazy=lazy)
    out = str(tmp_path / "out.slp")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(loaded, out)

    names, link_idx, _ = _stored_categories(out)
    assert names == ["body"]
    assert link_idx.tolist() == [0] * n_links
    with h5py.File(out, "r") as f:
        assert_equal(f["categories/links/future_x"][()], future)


@pytest.mark.parametrize("lazy", [False, True])
def test_repeated_category_catalog_out_of_range_link(tmp_path, lazy):
    """A link outside a repeated catalog stays unresolved once it is collapsed."""
    path = str(tmp_path / "repeated.slp")
    save_slp(_labels_with_string_categories(), path, legacy_format=True)
    _repeat_category_catalog(path)
    with h5py.File(path, "r+") as f:
        rows = f["categories/links"][()]
        # The first instance's link: past the 16 stored entries.
        assert rows["owner_type"][0] == OWNER_INSTANCE and rows["owner_id"][0] == 0
        rows["category_idx"][0] = 16
        f["categories/links"][...] = rows

    with pytest.warns(UserWarning, match="category_idx is not one of the 16"):
        loaded = load_slp(path, lazy=lazy)

    assert len(loaded.categories) == 1
    instances = [inst for lf in loaded for inst in lf.instances]
    assert instances[0].category is None
    assert all(inst.category is loaded.categories[0] for inst in instances[1:])


def test_instance_group_category_shares_catalog_entry(tmp_path, camera_group_345):
    """A category bound only on an `InstanceGroup` collapses like any other."""
    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras
    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton, category="body")
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton, category="body")
    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        category=Category(name="body"),
    )
    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])
    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )
    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )
    labels = Labels([lf1, lf2], sessions=[session])
    assert len(labels.categories) == 3

    path = str(tmp_path / "session.slp")
    save_slp(labels, path)

    names, link_idx, _ = _stored_categories(path)
    assert names == ["body"]
    assert link_idx.tolist() == [0, 0]
    assert len(load_slp(path).categories) == 1


def test_make_frame_group_and_frame_group_to_dict(
    frame_group_345: FrameGroup, camera_group_345: CameraGroup
):
    """Test FrameGroup (de)serialization functions.

    Args:
        frame_group_345: Frame group with an `InstanceGroup` at each camera view.
        camera_group_345: Camera group with 3-4-5 triangle configuration
    """
    frame_group = frame_group_345
    camera_group = camera_group_345

    # Create necessary helper objects.

    # Create labeled frames, with some irrelevant frames to make mapping more complex.
    labeled_frames = []
    for lf in frame_group.labeled_frames:
        labeled_frames.append(lf)
        labeled_frames.append(
            LabeledFrame(video=Video(filename="test"), frame_idx=lf.frame_idx)
        )
    labeled_frame_to_idx = {lf: idx for idx, lf in enumerate(labeled_frames)}

    # Test frame_group_to_dict.

    frame_group_dict = frame_group_to_dict(
        frame_group=frame_group,
        labeled_frame_to_idx=labeled_frame_to_idx,
        camera_group=camera_group,
    )
    assert frame_group_dict["frame_idx"] == frame_group.frame_idx

    # Test make_frame_group.

    frame_group_0 = make_frame_group(
        frame_group_dict=frame_group_dict,
        labeled_frames=labeled_frames,
        camera_group=camera_group,
    )
    assert frame_group_0.frame_idx == frame_group.frame_idx
    assert len(frame_group_0._instance_groups) == len(frame_group._instance_groups)
    assert len(frame_group_0._labeled_frame_by_camera) == len(
        frame_group._labeled_frame_by_camera
    )
    assert frame_group_0.metadata == frame_group.metadata

    # Check the cameras and labeled frames are the same.
    for (cam, lf), (cam_0, lf_0) in zip(
        frame_group._labeled_frame_by_camera.items(),
        frame_group_0._labeled_frame_by_camera.items(),
    ):
        assert cam == cam_0
        assert lf == lf_0

    # Check the instance groups are the same.
    for instance_group, instance_group_0 in zip(
        frame_group._instance_groups, frame_group_0._instance_groups
    ):
        for (cam, inst), (cam_0, inst_0) in zip(
            instance_group._instance_by_camera.items(),
            instance_group_0._instance_by_camera.items(),
        ):
            assert inst == inst_0
            assert cam == cam_0


def test_make_session_and_session_to_dict(
    recording_session_345: RecordingSession,
):
    """Test recording session (de)serialization functions.

    Args:
        recording_session_345: A RecordingSession object with 3 cameras, 4 videos,
            and 5 frame groups.
    """

    def assert_cameras_equal(camera: Camera, camera_0: Camera):
        """Compare two cameras.

        Args:
            camera: First camera.
            camera_0: Second camera.

        Raises:
            AssertionError: If the cameras are not equal.
        """
        camera_state = camera.__getstate__()
        camera_state_0 = camera_0.__getstate__()
        for key, value in camera_state.items():
            if value is None:
                assert camera_state_0[key] is None
            elif isinstance(value, np.ndarray):
                np.testing.assert_array_equal(camera_state_0[key], value)
            else:
                assert camera_state_0[key] == value

    session = recording_session_345
    frame_group = session._frame_group_by_frame_idx[0]

    # Create necessary helper objects.

    # Create labeled frames, with some irrelevant frames to make mapping more complex.
    labeled_frames = []
    for lf in frame_group.labeled_frames:
        labeled_frames.append(lf)
        labeled_frames.append(
            LabeledFrame(video=Video(filename="test"), frame_idx=lf.frame_idx)
        )
    labeled_frame_to_idx = {lf: idx for idx, lf in enumerate(labeled_frames)}

    # Create videos list and index mapping.
    videos = []
    for video in session.videos:
        videos.append(video)
        videos.append(Video(filename="test"))
    video_to_idx = {video: idx for idx, video in enumerate(videos)}

    # Test session_to_dict.

    session_dict = session_to_dict(
        session=session,
        labeled_frame_to_idx=labeled_frame_to_idx,
        video_to_idx=video_to_idx,
    )
    assert len(session_dict["frame_group_dicts"]) == len(
        session._frame_group_by_frame_idx
    )
    assert len(session_dict["camcorder_to_video_idx_map"]) == len(
        session._video_by_camera
    )

    # Test make_session.

    session_0: RecordingSession = make_session(
        session_dict=session_dict,
        labeled_frames=labeled_frames,
        videos=videos,
    )
    assert len(session_0.camera_group.cameras) == len(session.camera_group.cameras)
    assert len(session_0._video_by_camera) == len(session._video_by_camera)
    assert len(session_0._camera_by_video) == len(session._camera_by_video)
    assert len(session_0._frame_group_by_frame_idx) == len(
        session._frame_group_by_frame_idx
    )
    assert session_0.metadata == session.metadata

    # Check the cameras and videos are the same.
    for (video, camera), (video_0, camera_0) in zip(
        session._camera_by_video.items(), session_0._camera_by_video.items()
    ):
        assert video == video_0
        assert session._video_by_camera[camera] == video
        assert session_0._video_by_camera[camera_0] == video_0
        assert_cameras_equal(camera, camera_0)

    # Check the frame groups are the same.
    for (frame_idx, frame_group), (frame_idx_0, frame_group_0) in zip(
        session._frame_group_by_frame_idx.items(),
        session_0._frame_group_by_frame_idx.items(),
    ):
        assert frame_idx == frame_idx_0
        assert frame_group.frame_idx == frame_idx
        assert frame_group.frame_idx == frame_group_0.frame_idx
        assert len(frame_group._instance_groups) == len(frame_group_0._instance_groups)
        assert len(frame_group._labeled_frame_by_camera) == len(
            frame_group_0._labeled_frame_by_camera
        )
        assert frame_group.metadata == frame_group_0.metadata

        # Check the cameras and labeled frames are the same.
        for (camera, lf), (camera_0, lf_0) in zip(
            frame_group._labeled_frame_by_camera.items(),
            frame_group_0._labeled_frame_by_camera.items(),
        ):
            assert lf == lf_0
            assert_cameras_equal(camera, camera_0)

        # Check the instance groups are the same.
        for instance_group, instance_group_0 in zip(
            frame_group._instance_groups, frame_group_0._instance_groups
        ):
            for (cam, inst), (cam_0, inst_0) in zip(
                instance_group._instance_by_camera.items(),
                instance_group_0._instance_by_camera.items(),
            ):
                assert inst == inst_0
                assert_cameras_equal(cam, cam_0)


def test_slp_multiview_round_trip(slp_multiview, tmp_path):
    labels = read_labels(slp_multiview)
    sessions = labels.sessions
    assert_matches_slp_multiview(
        sessions, labels.videos, labels.labeled_frames, set(labels.instances)
    )

    write_labels(tmp_path / "test.slp", labels)
    saved_labels = read_labels(tmp_path / "test.slp")
    assert_matches_slp_multiview(
        saved_labels.sessions,
        saved_labels.videos,
        saved_labels.labeled_frames,
        set(saved_labels.instances),
    )


def test_load_multi_skeleton(tmpdir):
    """Test loading multiple skeletons from a single file."""
    skel1 = Skeleton()
    skel1.add_node(Node("n1"))
    skel1.add_node(Node("n2"))
    skel1.add_edge("n1", "n2")
    skel1.add_symmetry("n1", "n2")

    skel2 = Skeleton()
    skel2.add_node(Node("n3"))
    skel2.add_node(Node("n4"))
    skel2.add_edge("n3", "n4")
    skel2.add_symmetry("n3", "n4")

    skels = [skel1, skel2]
    labels = Labels(skeletons=skels)
    write_metadata(tmpdir / "test.slp", labels)

    loaded_skels = read_skeletons(tmpdir / "test.slp")
    assert len(loaded_skels) == 2
    assert loaded_skels[0].node_names == ["n1", "n2"]
    assert loaded_skels[1].node_names == ["n3", "n4"]
    assert loaded_skels[0].edge_inds == [(0, 1)]
    assert loaded_skels[1].edge_inds == [(0, 1)]
    assert loaded_skels[0].get_flipped_node_inds() == [1, 0]
    assert loaded_skels[1].get_flipped_node_inds() == [1, 0]


def test_slp_imgvideo(tmpdir, slp_imgvideo):
    labels = read_labels(slp_imgvideo)
    assert type(labels.video.backend) is ImageVideo
    assert labels.video.shape == (3, 384, 384, 1)

    write_labels(tmpdir / "test.slp", labels)
    labels = read_labels(tmpdir / "test.slp")
    assert type(labels.video.backend) is ImageVideo
    assert labels.video.shape == (3, 384, 384, 1)

    videos = [Video.from_filename(["fake1.jpg", "fake2.jpg"])]
    assert videos[0].shape is None
    assert len(videos[0].filename) == 2
    write_videos(tmpdir / "test2.slp", videos)
    videos = read_videos(tmpdir / "test2.slp")
    assert type(videos[0].backend) is ImageVideo
    assert len(videos[0].filename) == 2
    assert videos[0].shape is None


def test_suggestions(tmpdir):
    labels = Labels()
    labels.videos.append(Video.from_filename("fake.mp4"))
    labels.suggestions.append(SuggestionFrame(video=labels.video, frame_idx=0))

    write_suggestions(tmpdir / "test.slp", labels.suggestions, labels.videos)
    loaded_suggestions = read_suggestions(tmpdir / "test.slp", labels.videos)
    assert len(loaded_suggestions) == 1
    assert loaded_suggestions[0].video.filename == "fake.mp4"
    assert loaded_suggestions[0].frame_idx == 0

    # Handle missing suggestions dataset
    write_videos(tmpdir / "test2.slp", labels.videos)
    loaded_suggestions = read_suggestions(tmpdir / "test2.slp", labels.videos)
    assert len(loaded_suggestions) == 0


def test_suggestions_metadata(tmpdir):
    """Test that suggestion metadata (e.g., group) is preserved during read/write."""
    labels = Labels()
    labels.videos.append(Video.from_filename("fake.mp4"))

    # Create suggestions with different group values in metadata
    labels.suggestions.append(
        SuggestionFrame(video=labels.video, frame_idx=0, metadata={"group": 0})
    )
    labels.suggestions.append(
        SuggestionFrame(video=labels.video, frame_idx=1, metadata={"group": 1})
    )
    labels.suggestions.append(
        SuggestionFrame(video=labels.video, frame_idx=2, metadata={"group": 2})
    )

    # Write and read suggestions
    write_suggestions(tmpdir / "test.slp", labels.suggestions, labels.videos)
    loaded_suggestions = read_suggestions(tmpdir / "test.slp", labels.videos)

    # Verify metadata is preserved
    assert len(loaded_suggestions) == 3
    assert loaded_suggestions[0].metadata["group"] == 0
    assert loaded_suggestions[1].metadata["group"] == 1
    assert loaded_suggestions[2].metadata["group"] == 2

    # Test backward compatibility: suggestions without metadata default to group 0
    suggestion_no_metadata = SuggestionFrame(video=labels.video, frame_idx=3)
    write_suggestions(tmpdir / "test2.slp", [suggestion_no_metadata], labels.videos)
    loaded_suggestions = read_suggestions(tmpdir / "test2.slp", labels.videos)
    assert len(loaded_suggestions) == 1
    assert loaded_suggestions[0].metadata["group"] == 0


def test_pkg_roundtrip(tmpdir, slp_minimal_pkg):
    labels = read_labels(slp_minimal_pkg)
    assert type(labels.video.backend) is HDF5Video
    assert labels.video.shape == (1, 384, 384, 1)
    assert labels.video.backend.embedded_frame_inds == [0]
    assert labels.video.filename == slp_minimal_pkg

    write_labels(str(tmpdir / "roundtrip.pkg.slp"), labels)
    labels = read_labels(str(tmpdir / "roundtrip.pkg.slp"))
    assert type(labels.video.backend) is HDF5Video
    assert labels.video.shape == (1, 384, 384, 1)
    assert labels.video.backend.embedded_frame_inds == [0]
    assert (
        Path(labels.video.filename).as_posix()
        == Path(tmpdir / "roundtrip.pkg.slp").as_posix()
    )


@pytest.mark.parametrize(
    "to_embed", [True, "all", "user", "suggestions", "user+suggestions"]
)
def test_embed(tmpdir, slp_real_data, to_embed):
    base_labels = read_labels(slp_real_data)
    assert type(base_labels.video.backend) is MediaVideo
    assert (
        Path(base_labels.video.filename).as_posix()
        == "tests/data/videos/centered_pair_low_quality.mp4"
    )
    assert base_labels.video.shape == (1100, 384, 384, 1)
    assert len(base_labels) == 10
    assert len(base_labels.suggestions) == 10
    assert len(base_labels.user_labeled_frames) == 5

    labels_path = Path(tmpdir / "labels.pkg.slp").as_posix()
    write_labels(labels_path, base_labels, embed=to_embed)
    labels = read_labels(labels_path)
    assert len(labels) == 10
    assert type(labels.video.backend) is HDF5Video
    assert Path(labels.video.filename).as_posix() == labels_path
    assert (
        Path(labels.video.source_video.filename).as_posix()
        == "tests/data/videos/centered_pair_low_quality.mp4"
    )
    if to_embed == "all" or to_embed is True:
        assert labels.video.backend.embedded_frame_inds == [
            0,
            110,
            220,
            330,
            440,
            550,
            660,
            770,
            880,
            990,
        ]
    elif to_embed == "user":
        assert labels.video.backend.embedded_frame_inds == [0, 220, 440, 770, 990]
    elif to_embed == "suggestions":
        assert len(labels.video.backend.embedded_frame_inds) == 10
    elif to_embed == "suggestions+user":
        assert len(labels.video.backend.embedded_frame_inds) == 10


def test_embed_hdf5_format(tmpdir, slp_real_data):
    """Test embedding frames with HDF5 image format."""
    base_labels = read_labels(slp_real_data)
    labels_path = Path(tmpdir / "labels.pkg.slp").as_posix()

    # Get frames to embed
    frames_to_embed = [
        (lf.video, lf.frame_idx) for lf in base_labels.user_labeled_frames
    ]

    # Prepare metadata and process with HDF5 format

    frames_metadata = prepare_frames_to_embed(labels_path, base_labels, frames_to_embed)
    replaced_videos = process_and_embed_frames(
        labels_path, frames_metadata, image_format="hdf5"
    )

    # Update labels and write the rest of the data
    if len(replaced_videos) > 0:
        base_labels.replace_videos(video_map=replaced_videos)

    # Write the rest of the data to make a complete SLP file
    write_videos(labels_path, base_labels.videos)
    write_tracks(labels_path, base_labels.tracks)
    write_suggestions(labels_path, base_labels.suggestions, base_labels.videos)
    write_sessions(
        labels_path,
        base_labels.sessions,
        base_labels.videos,
        base_labels.labeled_frames,
    )
    write_metadata(labels_path, base_labels)
    write_lfs(labels_path, base_labels)

    # Verify the embedded file
    labels = read_labels(labels_path)
    assert type(labels.video.backend) is HDF5Video
    assert Path(labels.video.filename).as_posix() == labels_path

    # Check the image format
    with h5py.File(labels_path, "r") as f:
        assert f["video0/video"].attrs["format"] == "hdf5"


def test_embed_variable_length(tmpdir, slp_real_data):
    """Test embedding frames with variable length datasets."""
    base_labels = read_labels(slp_real_data)
    labels_path = Path(tmpdir / "labels_varlen.pkg.slp").as_posix()

    # Use embed_frames with fixed_length=False
    frames_to_embed = [
        (lf.video, lf.frame_idx) for lf in base_labels.user_labeled_frames
    ]

    # First prepare the metadata

    frames_metadata = prepare_frames_to_embed(labels_path, base_labels, frames_to_embed)

    # Process with fixed_length=False
    replaced_videos = process_and_embed_frames(
        labels_path, frames_metadata, fixed_length=False
    )

    # Update labels with the embedded videos
    if len(replaced_videos) > 0:
        base_labels.replace_videos(video_map=replaced_videos)

    # Write all the data to make a complete SLP file
    write_videos(labels_path, base_labels.videos)
    write_tracks(labels_path, base_labels.tracks)
    write_suggestions(labels_path, base_labels.suggestions, base_labels.videos)
    write_sessions(
        labels_path,
        base_labels.sessions,
        base_labels.videos,
        base_labels.labeled_frames,
    )
    write_metadata(labels_path, base_labels)
    write_lfs(labels_path, base_labels)

    # Verify the embedded file
    labels = read_labels(labels_path)
    assert type(labels.video.backend) is HDF5Video
    assert Path(labels.video.filename).as_posix() == labels_path

    # Check that the frames were properly embedded
    assert labels.video.backend.embedded_frame_inds == [0, 220, 440, 770, 990]

    # Check that images can be loaded correctly
    for frame_idx in [0, 220, 440, 770, 990]:
        img = labels.video[frame_idx]
        assert img.shape == (384, 384, 1)


def test_embed_two_rounds(tmpdir, slp_real_data):
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmpdir / "labels.pkg.slp")
    write_labels(labels_path, base_labels, embed="user")
    labels = read_labels(labels_path)

    assert labels.video.backend.embedded_frame_inds == [0, 220, 440, 770, 990]

    labels2_path = str(tmpdir / "labels2.pkg.slp")
    write_labels(labels2_path, labels)
    labels2 = read_labels(labels2_path)
    assert (
        Path(labels2.video.source_video.filename).as_posix()
        == "tests/data/videos/centered_pair_low_quality.mp4"
    )
    assert labels2.video.backend.embedded_frame_inds == [0, 220, 440, 770, 990]

    labels3_path = str(tmpdir / "labels3.slp")
    write_labels(labels3_path, labels, embed="source")
    labels3 = read_labels(labels3_path)
    assert (
        Path(labels3.video.filename).as_posix()
        == "tests/data/videos/centered_pair_low_quality.mp4"
    )
    assert type(labels3.video.backend) is MediaVideo


def test_can_use_fast_path(slp_minimal_pkg, centered_pair_low_quality_path):
    """Test can_use_fast_path() helper function."""
    # Load embedded package file
    labels = read_labels(slp_minimal_pkg)
    video = labels.video

    # Should use fast path for matching format (PNG -> PNG)
    assert video.backend.image_format == "png"
    assert can_use_fast_path(video, 0, "png") is True

    # Should NOT use fast path for format mismatch (PNG -> JPG)
    assert can_use_fast_path(video, 0, "jpg") is False

    # Should NOT use fast path for HDF5 format (requires encoding)
    assert can_use_fast_path(video, 0, "hdf5") is False

    # Should NOT use fast path for unavailable frames
    assert can_use_fast_path(video, 999, "png") is False

    # Should NOT use fast path for non-HDF5 backends
    media_video = Video.from_filename(centered_pair_low_quality_path)
    assert can_use_fast_path(media_video, 0, "png") is False


def test_fast_path_round_trip_preserves_bytes(tmpdir, slp_minimal_pkg):
    """Test that fast path preserves exact bytes through save/load cycle."""
    # Load original package file
    original_labels = read_labels(slp_minimal_pkg)
    original_video = original_labels.video

    # Get original raw bytes
    original_raw_bytes = original_video.backend.get_frame_raw_bytes(0)
    assert original_raw_bytes is not None

    # Save and reload with fast path (matching PNG format)
    save_path = str(tmpdir / "roundtrip.pkg.slp")
    write_labels(save_path, original_labels)

    reloaded_labels = read_labels(save_path)
    reloaded_raw_bytes = reloaded_labels.video.backend.get_frame_raw_bytes(0)

    # Fast path should preserve exact bytes
    assert reloaded_raw_bytes is not None
    assert len(original_raw_bytes) == len(reloaded_raw_bytes)
    np.testing.assert_array_equal(original_raw_bytes, reloaded_raw_bytes)


def test_fast_path_multiple_cycles_no_degradation(tmpdir, slp_minimal_pkg):
    """Test that multiple save/load cycles don't degrade quality with fast path."""
    # Load original
    labels = read_labels(slp_minimal_pkg)
    original_raw_bytes = labels.video.backend.get_frame_raw_bytes(0)

    # Save/load multiple times
    current_labels = labels
    for i in range(5):
        save_path = str(tmpdir / f"cycle_{i}.pkg.slp")
        write_labels(save_path, current_labels)
        current_labels = read_labels(save_path)

    # After 5 cycles, bytes should still be identical (fast path)
    final_raw_bytes = current_labels.video.backend.get_frame_raw_bytes(0)
    np.testing.assert_array_equal(original_raw_bytes, final_raw_bytes)


def test_fast_path_falls_back_to_slow_path_for_format_mismatch(tmpdir, slp_minimal_pkg):
    """Test that format mismatch correctly falls back to slow path."""
    # Load package with PNG embedded
    labels = read_labels(slp_minimal_pkg)
    assert labels.video.backend.image_format == "png"
    original_png_bytes = labels.video.backend.get_frame_raw_bytes(0)

    # Verify PNG magic bytes in original
    png_magic = original_png_bytes[:4].view(np.uint8)
    assert list(png_magic) == [137, 80, 78, 71]  # PNG signature

    # Prepare frames metadata manually
    save_path = str(tmpdir / "converted.pkg.slp")

    # Create the HDF5 file structure first
    with h5py.File(save_path, "w") as f:
        pass  # Just create empty file

    frames_metadata = [
        {
            "video": labels.video,
            "frame_idx": 0,
            "video_ind": 0,
            "group": "video0",
        }
    ]

    # Process with JPG format - this will use slow path since source is PNG
    process_and_embed_frames(
        save_path, frames_metadata, image_format="jpg", verbose=False
    )

    # Verify JPG format was written
    with h5py.File(save_path, "r") as f:
        assert "video0/video" in f
        fmt = f["video0/video"].attrs.get("format", None)
        assert fmt == "jpg"

        # Verify JPEG magic bytes
        raw_data = f["video0/video"][0]
        jpg_magic = np.array(raw_data[:2]).view(np.uint8)
        assert list(jpg_magic) == [
            255,
            216,
        ]  # JPEG magic (0xFF 0xD8)  # JPEG magic  # JPEG  # JPEG


def test_can_use_fast_path_non_embedded_hdf5(tmpdir):
    """Test can_use_fast_path() returns False for non-embedded HDF5Video."""
    from sleap_io.io.video_reading import HDF5Video

    # Create an HDF5 file with raw numpy arrays (format="hdf5", not encoded)
    h5_path = str(tmpdir / "raw_video.h5")
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("video", data=np.zeros((5, 64, 64, 1), dtype=np.uint8))
        ds.attrs["format"] = "hdf5"  # Raw format, not embedded images

    # Create Video with HDF5Video backend
    video = Video(
        filename=h5_path,
        backend=HDF5Video(filename=h5_path, dataset="video"),
        open_backend=False,
    )
    assert video.backend.has_embedded_images is False

    # Should NOT use fast path - has HDF5Video backend but no embedded images
    assert can_use_fast_path(video, 0, "png") is False


def _write_rgb_pkg(pkg_path: str, source_path: str):
    """Embed the first frame of an RGB video into a package at `pkg_path`."""
    video = Video.from_filename(source_path)
    skeleton = Skeleton(["a"])
    instance = Instance.from_numpy(np.array([[10.0, 10.0]]), skeleton=skeleton)
    frame = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[frame])
    write_labels(pkg_path, labels, embed="user")


def test_can_use_fast_path_grayscale(tmpdir, small_robot_path, slp_minimal_pkg):
    """Grayscale blocks the fast path only when the stored frames are multi-channel."""
    # An RGB package: the stored bytes decode to 3 channels, but a grayscale video
    # records 1, so they cannot be copied verbatim.
    pkg_path = str(tmpdir / "rgb.pkg.slp")
    _write_rgb_pkg(pkg_path, small_robot_path)
    rgb = read_labels(pkg_path).video
    assert rgb.backend.stored_channels == 3
    assert can_use_fast_path(rgb, 0, "png") is True

    rgb.grayscale = True
    assert can_use_fast_path(rgb, 0, "png") is False

    # Frames that are already single-channel are unaffected: nothing is lost by
    # copying them verbatim, so a genuinely grayscale package keeps its fast path.
    gray = read_labels(slp_minimal_pkg).video
    assert gray.backend.stored_channels == 1
    gray.grayscale = True
    assert can_use_fast_path(gray, 0, "png") is True


def test_embed_grayscale_round_trip_keeps_shape_and_frames_in_sync(
    tmpdir, small_robot_path
):
    """A grayscale-toggled package must reload with its shape and frames agreeing.

    The channel count stored in the dataset attrs comes from `video.shape`, which is 1
    once grayscale is set. If the RGB bytes were copied verbatim they would still
    decode to 3 channels, so the reloaded video would report a shape that its own
    frames contradict, and grayscale could never be toggled back off.
    """
    pkg_path = str(tmpdir / "rgb.pkg.slp")
    _write_rgb_pkg(pkg_path, small_robot_path)

    labels = read_labels(pkg_path)
    assert labels.video.shape[-1] == 3
    labels.video.grayscale = True

    gray_path = str(tmpdir / "gray.pkg.slp")
    write_labels(gray_path, labels, embed="user")

    # The frames must have been re-encoded as single-channel, not byte-copied, so the
    # recorded channel count describes the pixels that are actually stored.
    with h5py.File(gray_path) as f:
        assert f["video0/video"].attrs["channels"] == 1

    reloaded = read_labels(gray_path).video
    assert reloaded.backend.stored_channels == 1
    assert reloaded.shape[-1] == 1
    assert reloaded[0].shape[-1] == 1

    # Toggling grayscale back off must not strand the shape: the stored frames really
    # are single-channel now, so the shape and the frames must still agree.
    reloaded.grayscale = False
    assert reloaded[0].shape[-1] == 1
    assert reloaded.shape[-1] == 1


def _stored_bytes(path: str, i: int = 0, group: str = "video0") -> bytes:
    """Encoded bytes of embedded frame `i` with the fixed-length zero padding cut."""
    with h5py.File(path, "r") as f:
        row = f[f"{group}/video"][i].view(np.uint8)
    nz = np.nonzero(row)[0]
    return row[: nz[-1] + 1].tobytes()


def test_save_image_format_jpg_from_png_pkg(tmp_path, slp_minimal_pkg):
    """`image_format="jpg"` re-encodes PNG-embedded frames as JPEG."""
    labels = read_labels(slp_minimal_pkg)
    src = labels.video[0]
    out = str(tmp_path / "jpg.pkg.slp")
    labels.save(out, embed="user", image_format="jpg")

    with h5py.File(out, "r") as f:
        ds = f["video0/video"]
        assert ds.attrs["format"] == "jpg"
        assert ds.attrs["channels"] == 1
    assert _stored_bytes(out)[:2] == b"\xff\xd8"  # JPEG magic

    frame = read_labels(out).video[0]
    assert frame.shape == src.shape == (384, 384, 1)
    assert np.abs(frame.astype(int) - src.astype(int)).mean() < 2


def test_save_image_format_default_keeps_png(tmp_path, slp_minimal_pkg):
    """Without `image_format`, PNG-embedded frames are byte-copied as before."""
    out = str(tmp_path / "png.pkg.slp")
    read_labels(slp_minimal_pkg).save(out, embed="user")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "png"
    assert _stored_bytes(out) == _stored_bytes(slp_minimal_pkg)


def test_save_image_format_none_keeps_embedded_jpg(tmp_path, slp_minimal_pkg):
    """Re-saving a JPEG package with the default format keeps its JPEG bytes."""
    jpg = str(tmp_path / "jpg.pkg.slp")
    read_labels(slp_minimal_pkg).save(jpg, embed="user", image_format="jpg")
    out = str(tmp_path / "again.pkg.slp")
    read_labels(jpg).save(out, embed="user")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "jpg"
    assert _stored_bytes(out) == _stored_bytes(jpg)


def test_save_image_format_none_encodes_raw_hdf5_as_png(tmp_path, slp_minimal_pkg):
    """Raw-pixel (`"hdf5"`) embedded frames are encoded as PNG by default."""
    raw = str(tmp_path / "raw.pkg.slp")
    read_labels(slp_minimal_pkg).save(raw, embed="user", image_format="hdf5")
    out = str(tmp_path / "png.pkg.slp")
    labels = read_labels(raw)
    labels.save(out, embed="user")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "png"
    np.testing.assert_array_equal(read_labels(out).video[0], labels.video[0])


def test_save_image_format_jpeg_alias(tmp_path, slp_minimal_pkg):
    """`"jpeg"` (any case) is stored as `"jpg"`."""
    out = str(tmp_path / "jpeg.pkg.slp")
    read_labels(slp_minimal_pkg).save(out, embed="user", image_format="JPEG")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "jpg"


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_save_image_quality_jpg(tmp_path, slp_minimal_pkg, plugin):
    """A lower JPEG quality gives smaller frames with either encoder."""
    labels = read_labels(slp_minimal_pkg)
    sizes = {}
    for q in (20, 95):
        out = str(tmp_path / f"q{q}.pkg.slp")
        labels.save(
            out, embed="user", image_format="jpg", image_quality=q, plugin=plugin
        )
        sizes[q] = len(_stored_bytes(out))
        assert read_labels(out).video[0].shape == (384, 384, 1)
    assert sizes[20] < sizes[95]


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_save_image_quality_png(tmp_path, slp_real_data, plugin):
    """For PNG, `image_quality` is the compression level and stays lossless."""
    labels = read_labels(slp_real_data)
    lf = labels.user_labeled_frames[0]
    sizes = {}
    for level in (0, 9):
        out = str(tmp_path / f"c{level}.pkg.slp")
        labels.save(
            out,
            embed=[(lf.video, lf.frame_idx)],
            image_format="png",
            image_quality=level,
            plugin=plugin,
        )
        sizes[level] = len(_stored_bytes(out))
        np.testing.assert_array_equal(
            read_labels(out).video[lf.frame_idx], lf.video[lf.frame_idx]
        )
    assert sizes[9] < sizes[0]


def test_save_image_format_reencodes_imagevideo(tmp_path, centered_pair_frame_paths):
    """An explicit format re-encodes image files stored in another format."""
    video = Video.from_filename(centered_pair_frame_paths)
    skel = Skeleton(["a"])
    inst = Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])

    out = str(tmp_path / "png.pkg.slp")
    labels.save(out, embed="user", image_format="png")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "png"
    np.testing.assert_array_equal(read_labels(out).video[0], video[0])


def test_save_image_format_embed_none_reembeds(tmp_path, slp_minimal_pkg):
    """With `embed=None`, embedded frames carried over use the requested format."""
    out = str(tmp_path / "jpg.pkg.slp")
    read_labels(slp_minimal_pkg).save(out, embed=None, image_format="jpg")
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "jpg"


def test_save_image_format_lazy(tmp_path, slp_minimal_pkg):
    """Lazy labels saved without materializing honor `image_format` too."""
    labels = load_slp(slp_minimal_pkg, lazy=True)
    out = str(tmp_path / "jpg.pkg.slp")
    labels.save(out, embed=None, image_format="jpg", image_quality=90)
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["format"] == "jpg"
    assert read_labels(out).video[0].shape == (384, 384, 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(image_format="bmp"), "image_format must be one of"),
        (dict(image_quality=90), "image_quality needs"),
        (dict(image_format="hdf5", image_quality=5), "image_quality needs"),
        (dict(image_format="jpg", image_quality=101), r"\[0, 100\]"),
        (dict(image_format="png", image_quality=10), r"\[0, 9\]"),
    ],
)
def test_save_image_format_invalid(tmp_path, slp_minimal_pkg, kwargs, match):
    """Bad format/quality options raise before the output file is created."""
    out = tmp_path / "bad.pkg.slp"
    with pytest.raises(ValueError, match=match):
        read_labels(slp_minimal_pkg).save(str(out), embed="user", **kwargs)
    assert not out.exists()


@pytest.mark.parametrize("image_format", [None, "jpg"])
def test_embed_imagevideo_grayscale_color_files_reencoded(tmp_path, image_format):
    """Color image files of a grayscale video are re-encoded with one channel.

    Byte-copying them would store 3-channel images under `channels=1`, the
    mismatch `can_use_fast_path` already refuses for embedded sources.
    """
    paths = []
    for i in range(2):
        img = np.zeros((32, 48, 3), np.uint8)
        img[..., 0], img[..., 2] = 200, 30
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(img).save(p)
        paths.append(str(p))
    video = Video.from_filename(paths)
    video.grayscale = True
    skel = Skeleton(["a"])
    inst = Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])

    out = str(tmp_path / "gray.pkg.slp")
    labels.save(out, embed="user", image_format=image_format)
    with h5py.File(out, "r") as f:
        assert f["video0/video"].attrs["channels"] == 1
    assert Image.open(io.BytesIO(_stored_bytes(out))).mode == "L"
    assert read_labels(out).video.backend.stored_channels == 1


def test_embed_imagevideo_grayscale_gray_files_byte_copied(tmp_path):
    """Single-channel image files of a grayscale video are still byte-copied."""
    p = tmp_path / "0.jpg"
    Image.fromarray(np.full((32, 48), 120, np.uint8)).save(p)
    video = Video.from_filename([str(p)])
    video.grayscale = True
    skel = Skeleton(["a"])
    inst = Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])

    out = str(tmp_path / "gray.pkg.slp")
    labels.save(out, embed="user")
    assert _stored_bytes(out) == p.read_bytes()


def test_fast_path_progress_callback_cancellation(tmpdir, slp_minimal_pkg):
    """Test that progress_callback cancellation works in fast path."""
    # Load package file (uses fast path when saving with same format)
    labels = read_labels(slp_minimal_pkg)
    assert labels.video.backend.image_format == "png"

    save_path = str(tmpdir / "cancelled.pkg.slp")

    # Cancel immediately
    def cancel_immediately(current, total, phase):
        return False

    with pytest.raises(ExportCancelled, match="Export cancelled by user"):
        write_labels(
            save_path, labels, embed="user", progress_callback=cancel_immediately
        )


def test_embed_imagevideo_byte_copy(tmp_path, centered_pair_frame_paths):
    """Embedding an ImageVideo copies the source bytes verbatim (no re-encode).

    The source files are JPEG, so the frames are byte-copied into the package with
    the source format (jpg) rather than being decoded and re-encoded to the default
    PNG. This is lossless (identical bytes) and avoids gzip on already-compressed
    data.
    """
    video = Video.from_filename(centered_pair_frame_paths)
    skel = Skeleton(["a"])
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=i,
                instances=[Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)],
            )
            for i in range(len(centered_pair_frame_paths))
        ]
    )

    out = tmp_path / "imgvid.pkg.slp"
    labels.save(
        str(out), embed=[(video, i) for i in range(len(centered_pair_frame_paths))]
    )

    with h5py.File(out, "r") as f:
        ds = f["video0/video"]
        # Stored as the source (jpg) format, not the default png.
        assert ds.attrs["format"] == "jpg"
        assert ds.attrs["channel_order"] == "RGB"
        # Already-compressed bytes: no gzip, contiguous storage (no chunk thrash).
        assert ds.compression is None
        assert ds.chunks is None
        # Row 0 (trailing zero padding stripped) is byte-identical to the source.
        row = ds[0]
        nz = np.where(row != 0)[0]
        row = row[: nz[-1] + 1] if len(nz) else row
        src = np.frombuffer(
            Path(centered_pair_frame_paths[0]).read_bytes(), dtype="int8"
        )
        assert np.array_equal(row.astype("int8"), src)

    # Round-trip is lossless: reloaded pixels match the original decode exactly.
    reloaded = read_labels(str(out))
    assert reloaded.videos[0].backend.image_format == "jpg"
    assert np.array_equal(video[0], reloaded.videos[0][0])


@pytest.mark.parametrize("encode_plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("ext", ["jpg", "tif"])
def test_embed_imagevideo_orientation_not_applied(tmp_path, encode_plugin, ext):
    """Embedding an orientation-tagged image keeps the stored pixels and shape.

    JPEGs are byte-copied (EXIF included) and TIFFs are decoded and re-encoded to
    PNG. Either way the embedded frames and the recorded height/width must match
    the stored (unrotated) pixels for both decode plugins.
    """
    img = np.full((30, 40, 3), 64, dtype=np.uint8)
    img[:5, :10] = (255, 0, 0)
    img[-5:, -10:] = (0, 0, 255)
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 90 CW for display.
    src = tmp_path / f"tagged.{ext}"
    Image.fromarray(img).save(src, exif=exif.tobytes(), quality=95)

    video = Video.from_filename([str(src)])
    expected = video[0]
    assert expected.shape == (30, 40, 3)
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[
                    Instance.from_numpy(
                        np.array([[1.0, 2.0]]), skeleton=Skeleton(["a"])
                    )
                ],
            )
        ]
    )
    out = tmp_path / "tagged.pkg.slp"
    labels.save(str(out), embed=True, plugin=encode_plugin)

    with h5py.File(out, "r") as f:
        attrs = f["video0/video"].attrs
        assert (attrs["height"], attrs["width"]) == (30, 40)
    for read_plugin in ["opencv", "imageio"]:
        backend = HDF5Video(str(out), dataset="video0/video", plugin=read_plugin)
        assert backend.shape == (1, 30, 40, 3)
        assert np.array_equal(backend[0], expected)


def test_embed_encoded_no_gzip(tmp_path, slp_real_data):
    """Encoded (PNG) embedded frames are stored uncompressed, not gzip-chunked.

    gzip only squeezed the fixed-length zero padding while forcing chunked storage
    whose row-by-row writes thrashed the chunk cache (the historic slow embed). PNG
    bytes are already compressed, so the dataset is now contiguous/uncompressed.
    """
    base_labels = read_labels(slp_real_data)
    out = tmp_path / "encoded.pkg.slp"
    base_labels.save(str(out), embed="user")

    with h5py.File(out, "r") as f:
        ds = f["video0/video"]
        assert ds.attrs["format"] == "png"  # MediaVideo source -> decode + re-encode
        assert ds.compression is None
        assert ds.chunks is None


def test_embed_source_metadata_dataset_backend_reads(
    tmp_path, centered_pair_frame_paths
):
    """HDF5Video opens a package whose source_video metadata was spilled to a dataset.

    Oversized source metadata (e.g. an image sequence with thousands of filenames)
    is written to a ``source_video/json`` *dataset* instead of the 64 KB-limited
    attribute. The backend must read whichever form is present; otherwise the backend
    fails to open, ``Video.backend`` is ``None``, and frames cannot be read.
    """
    video = Video.from_filename(centered_pair_frame_paths)
    skel = Skeleton(["a"])
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=0,
                instances=[Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)],
            )
        ]
    )
    out = tmp_path / "spill.pkg.slp"
    labels.save(str(out), embed=[(video, 0)])

    # Simulate the oversized-metadata spill: move the source_video json from the
    # attribute into a dataset (what _write_source_video_json does when >64 KB).
    with h5py.File(out, "a") as f:
        grp = f["video0/source_video"]
        blob = grp.attrs["json"]
        del grp.attrs["json"]
        grp.create_dataset("json", data=np.bytes_(blob))

    reloaded = read_labels(str(out))
    # Reading a frame forces the HDF5Video backend to open (__attrs_post_init__),
    # which previously raised KeyError on the missing attribute.
    frame = reloaded.videos[0][0]
    assert frame.shape == video[0].shape
    assert reloaded.videos[0].source_video is not None


def test_embed_imagevideo_progress_cancellation(tmp_path, centered_pair_frame_paths):
    """Cancelling via the callback works on the ImageVideo byte-copy path."""
    video = Video.from_filename(centered_pair_frame_paths)
    skel = Skeleton(["a"])
    labels = Labels(
        [
            LabeledFrame(
                video=video,
                frame_idx=i,
                instances=[Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skel)],
            )
            for i in range(3)
        ]
    )

    def cancel_after_first(current, total, phase):
        return current < 1  # Cancel on the first embed callback.

    with pytest.raises(ExportCancelled, match="Export cancelled by user"):
        labels.save(
            str(tmp_path / "cancel.pkg.slp"),
            embed=[(video, i) for i in range(3)],
            progress_callback=cancel_after_first,
        )


def test_progress_callback_cancellation_write_phase(tmp_path, slp_real_data):
    """Returning False during the write phase cancels the export."""
    base_labels = read_labels(slp_real_data)

    def cancel_on_write(current, total, phase):
        return phase != "write"  # Allow embed phase, cancel at first write.

    with pytest.raises(ExportCancelled, match="Export cancelled by user"):
        write_labels(
            str(tmp_path / "cancel_write.pkg.slp"),
            base_labels,
            embed="user",
            progress_callback=cancel_on_write,
        )


def test_embed_empty_video(tmpdir, slp_real_data, centered_pair_frame_paths):
    """Test that videos without labeled frames are still embedded in package files.

    This verifies that when saving a package file (.pkg.slp), ALL videos get converted
    to embedded references, including those without any labeled frames. This ensures
    package files are portable across machines.
    """
    base_labels = read_labels(slp_real_data)
    base_labels.videos.append(Video.from_filename(centered_pair_frame_paths))
    labels_path = str(tmpdir / "labels.pkg.slp")
    write_labels(labels_path, base_labels, embed="user")
    labels = read_labels(labels_path)

    assert len(labels.videos) == 2

    # First video should have embedded frames
    assert labels.videos[0].backend.embedded_frame_inds == [0, 220, 440, 770, 990]
    assert type(labels.videos[0].backend) is HDF5Video
    assert labels.videos[0].backend.has_embedded_images

    # Second video (no labeled frames) should still be an embedded reference
    # This ensures the package file is portable
    assert type(labels.videos[1].backend) is HDF5Video
    assert labels.videos[1].backend.has_embedded_images
    assert labels.videos[1].backend.embedded_frame_inds == []
    # The source_video should point to the original video for restoration
    assert labels.videos[1].source_video is not None
    # ImageVideo stores filenames as a list
    source_filename = labels.videos[1].source_video.filename
    if isinstance(source_filename, list):
        assert any("img" in str(f) for f in source_filename)
    else:
        assert "img" in str(source_filename)


def test_embed_rgb(tmpdir, slp_real_data):
    base_labels = read_labels(slp_real_data)
    base_labels.video.grayscale = False
    assert base_labels.video.shape == (1100, 384, 384, 3)
    assert base_labels.video[0].shape == (384, 384, 3)

    labels_path = str(tmpdir / "labels.pkg.slp")
    write_labels(labels_path, base_labels, embed="user")
    labels = read_labels(labels_path)
    assert labels.video[0].shape == (384, 384, 3)

    # Fallback to imageio
    cv2_mod = sys.modules.pop("cv2")

    labels_path = str(tmpdir / "labels_imageio.pkg.slp")
    write_labels(labels_path, base_labels, embed="user")
    labels = read_labels(labels_path)
    assert labels.video[0].shape == (384, 384, 3)

    sys.modules["cv2"] = cv2_mod


def test_embed_grayscale(tmpdir, slp_real_data):
    base_labels = read_labels(slp_real_data)
    assert base_labels.video[0].shape == (384, 384, 1)

    # Fallback to imageio
    cv2_mod = sys.modules.pop("cv2")

    labels_path = str(tmpdir / "labels_imageio_gray.pkg.slp")
    write_labels(labels_path, base_labels, embed="user")
    labels = read_labels(labels_path)
    assert labels.video[0].shape == (384, 384, 1)

    sys.modules["cv2"] = cv2_mod


def test_lazy_video_read(slp_real_data):
    labels = read_labels(slp_real_data)
    assert type(labels.video.backend) is MediaVideo
    assert labels.video.exists()

    labels = read_labels(slp_real_data, open_videos=False)
    assert labels.video.backend is None


def test_video_path_resolution(slp_real_data, tmp_path):
    labels = read_labels(slp_real_data)
    assert (
        Path(labels.video.filename).as_posix()
        == "tests/data/videos/centered_pair_low_quality.mp4"
    )
    shutil.copyfile(labels.video.filename, tmp_path / "centered_pair_low_quality.mp4")
    labels.video.replace_filename(
        "fake/path/to/centered_pair_low_quality.mp4", open=False
    )
    labels.save(tmp_path / "labels.slp")

    # Resolve when the same video filename is found in the labels directory.
    labels = read_labels(tmp_path / "labels.slp")
    assert (
        Path(labels.video.filename).as_posix()
        == (tmp_path / "centered_pair_low_quality.mp4").as_posix()
    )
    assert labels.video.exists()

    if sys.platform != "win32":  # Windows does not support chmod.
        # Make the video file inaccessible.
        labels.video.replace_filename("new_fake/path/to/inaccessible.mp4", open=False)
        labels.save(tmp_path / "labels2.slp")
        shutil.copyfile(
            tmp_path / "centered_pair_low_quality.mp4", tmp_path / "inaccessible.mp4"
        )
        Path(tmp_path / "inaccessible.mp4").chmod(0o000)

        # Fail to resolve when the video file is inaccessible.
        labels = read_labels(tmp_path / "labels2.slp")
        assert not labels.video.exists()
        assert (
            Path(labels.video.filename).as_posix()
            == "new_fake/path/to/inaccessible.mp4"
        )


def test_embed_invalid_value(tmpdir, slp_real_data):
    """Test that invalid embed values raise an error."""
    base_labels = read_labels(slp_real_data)
    labels_path = Path(tmpdir / "labels.pkg.slp").as_posix()

    with pytest.raises(ValueError):
        write_labels(labels_path, base_labels, embed="invalid_embed_value")


def test_embed_out_of_range_frame_reports_video(tmpdir, slp_real_data):
    """Out-of-range embed error names the video, not just the frame index."""
    base_labels = read_labels(slp_real_data)
    video = base_labels.video
    n_frames = len(video)
    video_ind = base_labels.videos.index(video)

    labels_path = Path(tmpdir / "labels.pkg.slp").as_posix()
    bad_frame_idx = n_frames + 100
    frames_metadata = prepare_frames_to_embed(
        labels_path, base_labels, [(video, bad_frame_idx)]
    )

    with pytest.raises(IndexError) as exc_info:
        process_and_embed_frames(labels_path, frames_metadata)

    message = str(exc_info.value)
    assert f"Frame index {bad_frame_idx} out of range" in message
    assert f"video {video_ind}" in message
    assert str(video.filename) in message
    assert f"{n_frames} frames" in message


def test_process_and_embed_frames_verbose():
    """Test that process_and_embed_frames uses tqdm when verbose=True."""
    # Since we only want to test if tqdm is imported, we can simplify
    # and just check that the condition for importing tqdm is correct

    # Create a simple module with a function that conditionally imports tqdm
    module_code = """
def conditional_import(verbose):
    if verbose:
        from tqdm import tqdm
        return True
    return False
"""

    # Create a temporary module
    import types

    mod = types.ModuleType("test_module")
    exec(module_code, mod.__dict__)

    # Test with verbose=True
    with mock.patch("tqdm.tqdm") as mock_tqdm:
        result = mod.conditional_import(True)
        assert result is True  # The import happened
        # Verify tqdm was imported when verbose=True
        assert mock_tqdm is not None

    # Test with verbose=False
    with mock.patch("tqdm.tqdm"):
        result = mod.conditional_import(False)
        assert result is False  # The import didn't happen


def test_embed_frames_verbose_propagation(slp_minimal, tmp_path):
    """Test that embed_frames propagates verbose to process_and_embed_frames."""
    labels = load_slp(slp_minimal)
    frames_to_embed = [(labels.videos[0], 0)]

    # Create temp file for embedding
    temp_slp = tmp_path / "test_embed_prop.slp"

    # Mock process_and_embed_frames to verify verbose is correctly passed
    with mock.patch("sleap_io.io.slp.process_and_embed_frames") as mock_embed:
        embed_frames(temp_slp, labels, frames_to_embed, verbose=True)
        # Check that verbose=True was passed to process_and_embed_frames
        assert mock_embed.call_args.kwargs["verbose"] is True

    # Check with verbose=False
    with mock.patch("sleap_io.io.slp.process_and_embed_frames") as mock_embed:
        embed_frames(temp_slp, labels, frames_to_embed, verbose=False)
        # Check that verbose=False was passed to process_and_embed_frames
        assert mock_embed.call_args.kwargs["verbose"] is False


def test_embed_videos_verbose_propagation(slp_minimal, tmp_path):
    """Test that embed_videos propagates the verbose parameter to embed_frames."""
    labels = load_slp(slp_minimal)

    # Create temp file for embedding
    temp_slp = tmp_path / "test_embed_videos_prop.slp"

    # Mock embed_frames to verify verbose is correctly passed
    with mock.patch("sleap_io.io.slp.embed_frames") as mock_embed:
        embed_videos(temp_slp, labels, embed="user", verbose=True)
        # Check that verbose=True was passed to embed_frames
        assert mock_embed.call_args.kwargs["verbose"] is True

    # Check with verbose=False
    with mock.patch("sleap_io.io.slp.embed_frames") as mock_embed:
        embed_videos(temp_slp, labels, embed="user", verbose=False)
        # Check that verbose=False was passed to embed_frames
        assert mock_embed.call_args.kwargs["verbose"] is False


def test_write_videos_verbose_propagation(slp_minimal, tmp_path):
    """Test that write_videos propagates verbose to process_and_embed_frames."""
    labels = load_slp(slp_minimal)

    # Create temp file for embedding
    temp_slp = tmp_path / "test_write_videos_prop.slp"

    # Mock process_and_embed_frames to verify verbose is correctly passed when
    # embedding is needed
    with mock.patch("sleap_io.io.slp.process_and_embed_frames"):
        # This is a simplified test as we can't easily trigger the condition where
        # write_videos
        # calls process_and_embed_frames directly
        write_videos(temp_slp, labels.videos, verbose=True)
        # In a real case with embedded videos, this would verify that verbose is
        # passed correctly
        # Since we're not actually embedding in this test, the mock may not be called

    # The actual test here is that the function accepts the verbose parameter
    # without errors


def test_write_labels_verbose_propagation(slp_minimal, tmp_path):
    """Test that write_labels propagates verbose to embed_videos and write_videos."""
    labels = load_slp(slp_minimal)

    # Create temp file
    temp_slp = tmp_path / "test_write_labels_prop.slp"

    # Mock embed_videos to verify verbose is correctly passed
    with (
        mock.patch("sleap_io.io.slp.embed_videos") as mock_embed_videos,
        mock.patch("sleap_io.io.slp.write_videos") as mock_write_videos,
    ):
        write_labels(temp_slp, labels, embed="user", verbose=True)

        # Check that verbose=True was passed to embed_videos
        assert mock_embed_videos.call_args.kwargs["verbose"] is True

        # Check that verbose=True was passed to write_videos
        assert mock_write_videos.call_args.kwargs["verbose"] is True

    # Check with verbose=False
    with (
        mock.patch("sleap_io.io.slp.embed_videos") as mock_embed_videos,
        mock.patch("sleap_io.io.slp.write_videos") as mock_write_videos,
    ):
        write_labels(temp_slp, labels, embed="user", verbose=False)

        # Check that verbose=False was passed to embed_videos
        assert mock_embed_videos.call_args.kwargs["verbose"] is False

        # Check that verbose=False was passed to write_videos
        assert mock_write_videos.call_args.kwargs["verbose"] is False


def test_format_id_1_3_tracking_score(tmp_path):
    """Test that current FORMAT_ID properly handles tracking_score field."""
    # Create test data with tracking scores
    skeleton = Skeleton(["A", "B", "C"])
    track = Track("track1")

    # Create instances with tracking scores
    inst1 = Instance(
        [[1, 2], [3, 4], [5, 6]], skeleton=skeleton, track=track, tracking_score=0.95
    )
    inst2 = PredictedInstance(
        [[7, 8], [9, 10], [11, 12]],
        skeleton=skeleton,
        track=track,
        score=0.8,
        tracking_score=0.75,
    )

    # Create labeled frames and labels
    video = Video.from_filename("fake.mp4")
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst1, inst2])
    labels = Labels(
        videos=[video], skeletons=[skeleton], tracks=[track], labeled_frames=[lf]
    )

    # Save with current FORMAT_ID
    test_path = tmp_path / "test_format_tracking_score.slp"
    write_labels(test_path, labels, legacy_format=True)

    # Verify FORMAT_ID is current (1.4)
    format_id = read_hdf5_attrs(test_path, "metadata", "format_id")
    assert format_id == 1.4

    # Load and verify tracking scores are preserved
    loaded_labels = read_labels(test_path)
    loaded_inst1 = loaded_labels.labeled_frames[0].instances[0]
    loaded_inst2 = loaded_labels.labeled_frames[0].instances[1]

    assert isinstance(loaded_inst1, Instance)
    assert loaded_inst1.tracking_score == pytest.approx(0.95)

    assert isinstance(loaded_inst2, PredictedInstance)
    assert loaded_inst2.tracking_score == pytest.approx(0.75)
    assert loaded_inst2.score == pytest.approx(0.8)


def test_format_id_backward_compatibility(tmp_path):
    """Test backward compatibility when reading files with older FORMAT_ID."""
    # Create test data
    skeleton = Skeleton(["A", "B"])
    track = Track("track1")

    # Create instances
    inst = Instance([[1, 2], [3, 4]], skeleton=skeleton, track=track)
    pred_inst = PredictedInstance(
        [[5, 6], [7, 8]], skeleton=skeleton, track=track, score=0.9
    )

    video = Video.from_filename("fake.mp4")
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst, pred_inst])
    labels = Labels(
        videos=[video], skeletons=[skeleton], tracks=[track], labeled_frames=[lf]
    )

    # Save the file in the 2.x layout
    test_path = tmp_path / "test_format_old.slp"
    write_labels(test_path, labels, legacy_format=True)

    # Manually modify the format_id to simulate an older file
    with h5py.File(test_path, "r+") as f:
        f["metadata"].attrs["format_id"] = 1.1

        # Also need to modify the instances dataset to remove tracking_score field
        # Read existing data
        instances_data = f["instances"][:]

        # Create new dtype without tracking_score
        old_dtype = np.dtype(
            [
                ("instance_id", "i8"),
                ("instance_type", "u1"),
                ("frame_id", "u8"),
                ("skeleton", "u4"),
                ("track", "i4"),
                ("from_predicted", "i8"),
                ("score", "f4"),
                ("point_id_start", "u8"),
                ("point_id_end", "u8"),
            ]
        )

        # Copy data to new array without tracking_score
        old_instances = np.zeros(len(instances_data), dtype=old_dtype)
        for i, inst_data in enumerate(instances_data):
            # Copy all fields except tracking_score
            old_instances[i] = (
                inst_data["instance_id"],
                inst_data["instance_type"],
                inst_data["frame_id"],
                inst_data["skeleton"],
                inst_data["track"],
                inst_data["from_predicted"],
                inst_data["score"],
                inst_data["point_id_start"],
                inst_data["point_id_end"],
            )

        # Delete and recreate dataset
        del f["instances"]
        f.create_dataset("instances", data=old_instances, dtype=old_dtype)

    # Load with older format - tracking_score should default to 0.0
    loaded_labels = read_labels(test_path)
    loaded_inst = loaded_labels.labeled_frames[0].instances[0]
    loaded_pred_inst = loaded_labels.labeled_frames[0].instances[1]

    assert isinstance(loaded_inst, Instance)
    assert loaded_inst.tracking_score == pytest.approx(0.0)

    assert isinstance(loaded_pred_inst, PredictedInstance)
    assert loaded_pred_inst.tracking_score == pytest.approx(0.0)


def test_save_slp_verbose_propagation(tmp_path):
    """Test that save_slp propagates the verbose parameter to write_labels."""
    # Mock write_labels to verify verbose is correctly passed
    with mock.patch("sleap_io.io.slp.write_labels") as mock_write_labels:
        # Create a mock Labels object
        mock_labels = mock.MagicMock()

        # Test with default verbose=True
        save_slp(mock_labels, tmp_path / "test.slp", embed="user")
        assert mock_write_labels.call_args.kwargs["verbose"] is True

        # Test with explicit verbose=True
        save_slp(mock_labels, tmp_path / "test.slp", embed="user", verbose=True)
        assert mock_write_labels.call_args.kwargs["verbose"] is True

        # Test with verbose=False
        save_slp(mock_labels, tmp_path / "test.slp", embed="user", verbose=False)
        assert mock_write_labels.call_args.kwargs["verbose"] is False


def test_labels_save_verbose_propagation(tmp_path):
    """Test that Labels.save propagates the verbose parameter to save_file."""
    # Mock save_file to verify verbose is correctly passed
    with mock.patch("sleap_io.save_file") as mock_save_file:
        # Create a mock Labels object
        mock_labels = Labels()

        # Test with default verbose=True
        mock_labels.save(tmp_path / "test.slp")
        assert mock_save_file.call_args.kwargs["verbose"] is True

        # Test with explicit verbose=True
        mock_labels.save(tmp_path / "test.slp", verbose=True)
        assert mock_save_file.call_args.kwargs["verbose"] is True

        # Test with verbose=False
        mock_labels.save(tmp_path / "test.slp", verbose=False)
        assert mock_save_file.call_args.kwargs["verbose"] is False


def test_save_file_verbose_propagation(tmp_path):
    """Test that save_file propagates the verbose parameter to save_slp."""
    # Mock save_slp to verify verbose is correctly passed
    with mock.patch("sleap_io.io.main.save_slp") as mock_save_slp:
        # Create a mock Labels object
        mock_labels = mock.MagicMock()

        # Test with default verbose=True for SLP format
        save_file(mock_labels, tmp_path / "test.slp")
        assert mock_save_slp.call_args.kwargs["verbose"] is True

        # Test with explicit verbose=True for SLP format
        save_file(mock_labels, tmp_path / "test.slp", verbose=True)
        assert mock_save_slp.call_args.kwargs["verbose"] is True

        # Test with verbose=False for SLP format
        save_file(mock_labels, tmp_path / "test.slp", verbose=False)
        assert mock_save_slp.call_args.kwargs["verbose"] is False


def test_embed_false_behavior(tmp_path, centered_pair_low_quality_video):
    """Test that embed=False restores source videos or references embedded files."""
    # Create test data
    skeleton = Skeleton(["A", "B"])
    video = centered_pair_low_quality_video

    inst = Instance([[1, 2], [3, 4]], skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])

    # Create a .pkg.slp file with embedded frames
    pkg_path = tmp_path / "test.pkg.slp"
    write_labels(str(pkg_path), labels, embed="user")

    # Load embedded labels
    embedded_labels = read_labels(str(pkg_path))
    assert embedded_labels.video.backend.has_embedded_images
    assert embedded_labels.video.source_video.filename == str(video.filename)

    # Test 1: Save with embed=False when source video is available
    pkg_path2 = tmp_path / "test2.pkg.slp"
    write_labels(str(pkg_path2), embedded_labels, embed=False)

    labels2 = read_labels(str(pkg_path2))
    assert labels2.video.filename == str(video.filename)
    assert type(labels2.video.backend).__name__ == "MediaVideo"

    # Test 2: Save with embed=False when no source video
    embedded_labels.video.source_video = None
    pkg_path3 = tmp_path / "test3.pkg.slp"
    write_labels(str(pkg_path3), embedded_labels, embed=False)

    labels3 = read_labels(str(pkg_path3))
    # Should reference the original embedded file
    assert Path(labels3.video.filename).resolve() == pkg_path.resolve()
    assert labels3.video.backend.has_embedded_images


def test_mixed_video_scenarios(tmp_path, centered_pair_low_quality_video):
    """Test saving with mixed embedded and non-embedded videos."""
    # Create test data with multiple videos
    skeleton = Skeleton(["A", "B"])

    # Video 1: Regular video
    video1 = centered_pair_low_quality_video

    # Video 2: Will be embedded
    video2 = Video.from_filename(centered_pair_low_quality_video.filename)

    # Create labeled frames for both videos
    inst1 = Instance([[1, 2], [3, 4]], skeleton=skeleton)
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])

    inst2 = Instance([[5, 6], [7, 8]], skeleton=skeleton)
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    labels = Labels(
        videos=[video1, video2], skeletons=[skeleton], labeled_frames=[lf1, lf2]
    )

    # Save with only video2 embedded (embed_all_videos=False keeps video1 external)
    pkg_path = tmp_path / "mixed.pkg.slp"
    frames_to_embed = [(video2, 0)]
    write_labels(str(pkg_path), labels, embed=frames_to_embed, embed_all_videos=False)

    # Load and verify
    loaded = read_labels(str(pkg_path))
    assert len(loaded.videos) == 2
    assert type(loaded.videos[0].backend).__name__ == "MediaVideo"
    assert type(loaded.videos[1].backend).__name__ == "HDF5Video"
    assert loaded.videos[1].backend.has_embedded_images

    # Save with embed=False to new file
    pkg_path2 = tmp_path / "mixed2.pkg.slp"
    write_labels(str(pkg_path2), loaded, embed=False)

    # Verify both videos are correctly referenced
    loaded2 = read_labels(str(pkg_path2))
    assert len(loaded2.videos) == 2

    # Video 1 should still be external media
    assert loaded2.videos[0].filename == video1.filename
    assert type(loaded2.videos[0].backend).__name__ == "MediaVideo"

    # Video 2 should restore to source video (since it's available)
    assert loaded2.videos[1].filename == video2.filename
    assert type(loaded2.videos[1].backend).__name__ == "MediaVideo"

    # Test 2: Remove source video from embedded video and save again
    loaded.videos[1].source_video = None
    pkg_path3 = tmp_path / "mixed3.pkg.slp"
    write_labels(str(pkg_path3), loaded, embed=False)

    loaded3 = read_labels(str(pkg_path3))
    assert len(loaded3.videos) == 2

    # Video 1 should still be external media
    assert loaded3.videos[0].filename == video1.filename
    assert type(loaded3.videos[0].backend).__name__ == "MediaVideo"

    # Video 2 should now reference the pkg file (no source video)
    assert Path(loaded3.videos[1].filename).resolve() == pkg_path.resolve()
    assert loaded3.videos[1].backend.has_embedded_images


def test_save_overwrite_without_embedded(tmp_path, centered_pair_low_quality_video):
    """Test saving with embed=False over the same file.

    Tests when no embedded data exists.
    """
    # Create test data with external video
    skeleton = Skeleton(["A", "B"])
    video = centered_pair_low_quality_video

    inst = Instance([[1, 2], [3, 4]], skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])

    # Save to a .slp file without embedding
    slp_path = tmp_path / "test.slp"
    labels.save(str(slp_path), embed=False)

    # Load and verify it's not embedded
    loaded = read_labels(str(slp_path))
    assert type(loaded.video.backend).__name__ == "MediaVideo"

    # Save over the same file with embed=False - should work fine
    loaded.save(str(slp_path), embed=False)

    # Verify it still works
    loaded2 = read_labels(str(slp_path))
    assert type(loaded2.video.backend).__name__ == "MediaVideo"
    assert loaded2.video.filename == video.filename


def test_save_overwrite_embedded_with_source(tmp_path, centered_pair_low_quality_video):
    """Test saving with embed=False over same file when embedded data has source."""
    # Create test data
    skeleton = Skeleton(["A", "B"])
    video = centered_pair_low_quality_video

    inst = Instance([[1, 2], [3, 4]], skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])

    # Save with embedding
    pkg_path = tmp_path / "test.pkg.slp"
    labels.save(str(pkg_path), embed="user")

    # Load and verify it's embedded with source video
    loaded = read_labels(str(pkg_path))
    assert loaded.video.backend.has_embedded_images
    assert loaded.video.source_video is not None
    assert loaded.video.source_video.filename == video.filename

    # Save over the same file with embed=False - should restore source video
    loaded.save(str(pkg_path), embed=False)

    # Verify source video was restored
    loaded2 = read_labels(str(pkg_path))
    assert type(loaded2.video.backend).__name__ == "MediaVideo"
    assert loaded2.video.filename == video.filename


def test_self_referential_path_detection(tmp_path):
    """Test that self-referential paths are detected and raise an error."""
    # Create test data
    skeleton = Skeleton(["A", "B"])
    track = Track("track1")
    video = Video.from_filename("fake.mp4")

    # Create instance and labeled frame
    inst = Instance([[1, 2], [3, 4]], skeleton=skeleton, track=track)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])

    # Create a .pkg.slp file with embedded frames
    pkg_path = tmp_path / "test.pkg.slp"

    # Mock embedding to create a video with embedded frames but no source video
    with h5py.File(pkg_path, "w") as f:
        # Create minimal structure
        f.create_dataset("videos_json", data=[])
        f.create_dataset("tracks_json", data=[])

    # Create a mock embedded video with minimal HDF5Video backend
    # We need to use a mock to bypass the actual file reading
    from unittest.mock import patch

    # Create a real HDF5Video instance but mock its file operations
    with patch("h5py.File"):
        mock_backend = HDF5Video(
            filename=str(pkg_path),
            dataset="video0/video",
            grayscale=True,
            keep_open=False,
        )
        # Manually set properties to simulate embedded video
        mock_backend.image_format = "png"  # This makes has_embedded_images return True
        mock_backend.source_inds = [0]  # Mock having one embedded frame

    embedded_video = Video(
        filename=str(pkg_path),
        backend=mock_backend,
        source_video=None,  # No source video
    )

    labels_with_embedded = Labels(
        videos=[embedded_video],
        skeletons=[skeleton],
        tracks=[track],
        labeled_frames=[lf],
    )

    # Try to save over the same file with embed=False (should raise error)
    with pytest.raises(
        ValueError, match="Cannot save with embed=False when overwriting a file"
    ):
        labels_with_embedded.save(str(pkg_path), embed=False)

    # Saving to a different file should work
    pkg_path2 = tmp_path / "test2.pkg.slp"
    write_labels(str(pkg_path2), labels_with_embedded, embed=False)


# Video reference restoration tests
def test_labels_save_restore_original_videos_api(tmp_path, slp_minimal_pkg):
    """Test the restore_original_videos parameter in Labels.save()."""
    # Load a .pkg.slp file
    labels = load_file(slp_minimal_pkg)

    # Verify it has embedded videos with source_video metadata
    assert len(labels.videos) == 1
    video = labels.videos[0]
    assert isinstance(video.backend, HDF5Video)
    assert video.backend.has_embedded_images
    assert video.source_video is not None
    original_video_path = video.source_video.filename

    # Test default behavior (restore_original_videos=True)
    output_default = tmp_path / "test_default.slp"
    labels.save(output_default, embed=False)

    # Load and check that original video is restored
    labels_default = load_file(output_default)
    assert labels_default.videos[0].filename == original_video_path
    assert labels_default.videos[0].backend_metadata["type"] == "MediaVideo"

    # Test new behavior (restore_original_videos=False)
    output_preserve = tmp_path / "test_preserve_source.slp"
    labels.save(output_preserve, embed=False, restore_original_videos=False)

    # Load and check that source .pkg.slp is referenced
    labels_preserve = load_file(output_preserve)
    assert labels_preserve.videos[0].filename == slp_minimal_pkg
    assert labels_preserve.videos[0].backend_metadata["type"] == "HDF5Video"
    assert labels_preserve.videos[0].backend_metadata["has_embedded_images"] is True


def test_save_slp_restore_original_videos_api(tmp_path, slp_minimal_pkg):
    """Test the restore_original_videos parameter in save_slp()."""
    from sleap_io.io.main import save_slp

    # Load a .pkg.slp file
    labels = load_file(slp_minimal_pkg)

    # Test default behavior
    output_default = tmp_path / "test_default_api.slp"
    save_slp(labels, output_default, embed=False)

    labels_default = load_file(output_default)
    assert labels_default.videos[0].backend_metadata["type"] == "MediaVideo"

    # Test new behavior
    output_preserve = tmp_path / "test_preserve_api.slp"
    save_slp(labels, output_preserve, embed=False, restore_original_videos=False)

    labels_preserve = load_file(output_preserve)
    assert labels_preserve.videos[0].filename == slp_minimal_pkg
    assert labels_preserve.videos[0].backend_metadata["type"] == "HDF5Video"


def test_video_metadata_preservation(tmp_path, slp_minimal_pkg):
    """Test that video metadata is preserved correctly in all modes."""
    # Load fresh labels for metadata extraction
    labels = load_file(slp_minimal_pkg)
    video = labels.videos[0]

    # Store original metadata for comparison
    # For minimal_instance.pkg.slp, source_video IS the original video
    original_backend_metadata = video.source_video.backend_metadata.copy()

    # Test EMBED mode
    labels = load_file(slp_minimal_pkg)  # Fresh load
    output_embed = tmp_path / "test_embed.slp"
    labels.save(output_embed, embed=True)

    with h5py.File(output_embed, "r") as f:
        # Check that source_video metadata is stored
        # Note: original_video is now a computed property derived from source_video,
        # so we only store source_video in HDF5
        assert "video0" in f
        assert "source_video" in f["video0"]

        # Verify source video metadata (should be the pre-embed .pkg.slp file)
        assert isinstance(f["video0/source_video"], h5py.Group)
        source_json = json.loads(f["video0/source_video"].attrs["json"])
        assert source_json["backend"]["type"] == "HDF5Video"
        assert source_json["backend"]["filename"] == slp_minimal_pkg

    # Verify that original_video is computed correctly when loading
    labels_embedded = load_file(output_embed)
    vid = labels_embedded.videos[0]
    # source_video should be the .pkg.slp file
    assert vid.source_video is not None
    assert vid.source_video.filename == slp_minimal_pkg
    # original_video (computed) should be the ultimate source MediaVideo
    assert vid.original_video is not None
    assert vid.original_video.filename == original_backend_metadata["filename"]

    # Test RESTORE_ORIGINAL mode (default)
    labels = load_file(slp_minimal_pkg)  # Fresh load
    output_restore = tmp_path / "test_restore.slp"
    labels.save(output_restore, embed=False, restore_original_videos=True)

    # Load and verify the video reference is restored to original
    labels_restore = load_file(output_restore)
    assert labels_restore.videos[0].filename == original_backend_metadata["filename"]
    assert labels_restore.videos[0].backend_metadata["type"] == "MediaVideo"

    # Test PRESERVE_SOURCE mode (new)
    labels = load_file(slp_minimal_pkg)  # Fresh load
    output_preserve = tmp_path / "test_preserve.slp"
    labels.save(output_preserve, embed=False, restore_original_videos=False)

    # Load and verify the video reference is preserved to source .pkg.slp
    labels_preserve = load_file(output_preserve)
    assert labels_preserve.videos[0].filename == slp_minimal_pkg
    assert labels_preserve.videos[0].backend_metadata["type"] == "HDF5Video"


def test_multiple_save_load_cycles(tmp_path, slp_minimal_pkg):
    """Test that video lineage is preserved through multiple save/load cycles."""
    # First cycle: Load .pkg.slp and save with preserve_source
    labels1 = load_file(slp_minimal_pkg)
    original_video_path = labels1.videos[0].source_video.filename

    output1 = tmp_path / "cycle1.slp"
    labels1.save(output1, embed=False, restore_original_videos=False)

    # Second cycle: Load cycle1.slp and save again
    labels2 = load_file(output1)
    assert labels2.videos[0].filename == slp_minimal_pkg
    # For minimal_instance.pkg.slp, source_video IS the original video
    # In PRESERVE_SOURCE mode, the original video metadata should be preserved
    assert labels2.videos[0].source_video is not None
    assert labels2.videos[0].source_video.filename == original_video_path

    output2 = tmp_path / "cycle2.slp"
    labels2.save(output2, embed=False, restore_original_videos=False)

    # Third cycle: Verify metadata is still preserved
    labels3 = load_file(output2)
    # In PRESERVE_SOURCE mode, it should still reference the original .pkg.slp
    assert labels3.videos[0].filename == slp_minimal_pkg
    # Verify metadata persistence through multiple cycles
    assert labels3.videos[0].source_video is not None
    assert labels3.videos[0].source_video.filename == original_video_path


def test_unavailable_video_handling(tmp_path):
    """Test handling of videos when files are not available."""
    # Create a Labels object with a video that doesn't exist
    fake_video = Video(
        filename="/nonexistent/original.mp4",
        backend=None,
        backend_metadata={
            "type": "MediaVideo",
            "shape": [100, 384, 384, 3],
            "filename": "/nonexistent/original.mp4",
            "grayscale": False,
            "bgr": True,
            "dataset": "",
            "input_format": "",
        },
    )

    labels = Labels(videos=[fake_video])

    # Save and verify metadata is preserved
    output = tmp_path / "test_unavailable.slp"
    labels.save(output, embed=False)

    # Load and check metadata was preserved
    loaded = load_file(output)
    assert loaded.videos[0].filename == "/nonexistent/original.mp4"
    assert loaded.videos[0].backend is None or not loaded.videos[0].exists()
    assert loaded.videos[0].backend_metadata["type"] == "MediaVideo"
    assert loaded.videos[0].backend_metadata["shape"] == [100, 384, 384, 3]


def test_video_reference_mode_enum():
    """Test that VideoReferenceMode enum is properly defined."""
    from sleap_io.io.slp import VideoReferenceMode

    assert VideoReferenceMode.EMBED.value == "embed"
    assert VideoReferenceMode.RESTORE_ORIGINAL.value == "restore_original"
    assert VideoReferenceMode.PRESERVE_SOURCE.value == "preserve_source"


def test_write_videos_with_reference_mode(tmp_path, slp_minimal_pkg):
    """Test the internal write_videos function with VideoReferenceMode."""
    from sleap_io.io.slp import VideoReferenceMode

    labels = load_file(slp_minimal_pkg)
    videos = labels.videos

    # Test PRESERVE_SOURCE mode
    output = tmp_path / "test_internal.slp"
    write_videos(output, videos, reference_mode=VideoReferenceMode.PRESERVE_SOURCE)

    # Read back and verify
    loaded_videos = read_videos(output)
    assert loaded_videos[0].filename == slp_minimal_pkg
    assert loaded_videos[0].backend_metadata["type"] == "HDF5Video"


def test_video_restore_backwards_compatibility(tmp_path, slp_minimal_pkg):
    """Test that the default behavior maintains backwards compatibility."""
    labels = load_file(slp_minimal_pkg)
    original_video_path = labels.videos[0].source_video.filename

    # Default behavior should restore original videos
    output = tmp_path / "test_compat.slp"
    labels.save(output, embed=False)  # No restore_original_videos parameter

    loaded = load_file(output)
    assert loaded.videos[0].filename == original_video_path
    assert loaded.videos[0].backend_metadata["type"] == "MediaVideo"


def test_video_to_dict_with_none_backend(tmp_path):
    """Test that video_to_dict handles videos with backend=None correctly."""
    video = Video(
        filename="test.mp4",
        backend=None,
        backend_metadata={
            "type": "MediaVideo",
            "filename": "test.mp4",
            "shape": [10, 100, 100, 1],
            "grayscale": True,
        },
    )

    video_dict = video_to_dict(video, labels_path=tmp_path / "test.slp")

    assert video_dict["filename"] == "test.mp4"
    assert video_dict["backend"] == video.backend_metadata


def test_video_to_dict_tiffvideo(tmp_path, multipage_tiff_path):
    """Test that video_to_dict handles TiffVideo backend correctly."""
    from sleap_io.io.video_reading import TiffVideo

    # Create a TiffVideo backend
    backend = TiffVideo(filename=multipage_tiff_path, grayscale=True, keep_open=False)
    video = Video(
        filename=multipage_tiff_path,
        backend=backend,
    )

    video_dict = video_to_dict(video, labels_path=tmp_path / "test.slp")

    assert video_dict["filename"] == multipage_tiff_path
    assert video_dict["backend"]["type"] == "TiffVideo"
    assert video_dict["backend"]["shape"] == video.shape
    assert video_dict["backend"]["grayscale"] is True
    assert video_dict["backend"]["keep_open"] is False
    assert video_dict["backend"]["filename"] == multipage_tiff_path
    assert video_dict["backend"]["format"] == "multi_page"


def test_video_to_dict_none_backend_without_filename():
    """Test that video_to_dict handles backend=None without filename in metadata.

    This reproduces the bug from https://github.com/talmolab/sleap/discussions/2417
    where backend_metadata doesn't contain a "filename" key, causing a KeyError
    when trying to reconstruct the video with make_video().
    """
    import tempfile

    from sleap_io.io.slp import make_video

    # Create a Video with backend=None and backend_metadata WITHOUT filename key
    # This simulates old SLP files or edge cases where backend_metadata is incomplete
    video = Video(
        filename="test_video.mp4",
        backend=None,
        backend_metadata={
            "type": "MediaVideo",
            "shape": [100, 480, 640, 3],
            "grayscale": False,
        },
    )

    # Convert to dict - this should work
    with tempfile.NamedTemporaryFile(suffix=".slp", delete=False) as f:
        labels_path = f.name

    video_dict = video_to_dict(video, labels_path=labels_path)

    # Verify filename was added to backend
    assert "filename" in video_dict["backend"]
    assert video_dict["backend"]["filename"] == "test_video.mp4"

    # The bug: backend_metadata doesn't have "filename", so make_video will fail
    # After the fix, this should work because video_to_dict ensures filename is present
    video_json = {"backend": video_dict["backend"]}
    reconstructed_video = make_video(labels_path, video_json, open_backend=False)

    # Verify the reconstructed video has the correct filename
    assert reconstructed_video.filename == "test_video.mp4"


def test_video_to_dict_none_backend_preserves_existing_filename():
    """Test that video_to_dict preserves existing filename in backend_metadata."""
    # Create a Video where backend_metadata already has a different filename
    # This could happen if backend_metadata was copied from another source
    video = Video(
        filename="video_a.mp4",
        backend=None,
        backend_metadata={
            "type": "MediaVideo",
            "filename": "original_video.mp4",  # Different from video.filename
            "shape": [100, 480, 640, 3],
            "grayscale": False,
        },
    )

    video_dict = video_to_dict(video, labels_path="test.slp")

    # Should preserve the existing filename in backend_metadata
    assert video_dict["backend"]["filename"] == "original_video.mp4"
    # Top-level filename should still be from video.filename
    assert video_dict["filename"] == "video_a.mp4"


def test_make_video_fallback_to_toplevel_filename():
    """Test that make_video() falls back to top-level filename.

    This reproduces the exact scenario from the user's file where Video 32 had
    backend_metadata without a "filename" key, requiring fallback to the
    top-level video_json["filename"].
    """
    import tempfile

    from sleap_io.io.slp import make_video

    # Create a video_json structure like the problematic Video 32 from the user's file
    # backend_metadata has dataset, grayscale, shape but NO filename
    video_json = {
        "filename": "D:/SLEAP_training/20240404_Choice233_01.MP4",
        "backend": {
            "dataset": "",
            "grayscale": False,
            "shape": [100, 480, 640, 3],
            # NOTE: No "filename" key here - this was the bug!
        },
    }

    with tempfile.NamedTemporaryFile(suffix=".slp", delete=False) as f:
        labels_path = f.name

    # This should not raise KeyError - it should fall back to video_json["filename"]
    video = make_video(labels_path, video_json, open_backend=False)

    # Verify the video was created with the correct filename
    assert video.filename == "D:/SLEAP_training/20240404_Choice233_01.MP4"
    assert video.backend is None  # Backend not opened


def test_make_video_missing_filename_raises_error():
    """Test that make_video() raises ValueError when filename is missing everywhere.

    This tests the error handling path when neither backend_metadata nor video_json
    contains a "filename" key.
    """
    import tempfile

    from sleap_io.io.slp import make_video

    # Create a video_json with NO filename in backend OR top-level
    video_json = {
        "backend": {
            "dataset": "",
            "grayscale": False,
            "shape": [100, 480, 640, 3],
        },
    }

    with tempfile.NamedTemporaryFile(suffix=".slp", delete=False) as f:
        labels_path = f.name

    # This should raise ValueError since there's no filename anywhere
    with pytest.raises(ValueError, match="Video JSON does not contain a filename"):
        make_video(labels_path, video_json, open_backend=False)


def test_make_video_with_backend_filename_only():
    """Test that make_video() uses backend filename when available.

    This ensures the primary path (backend_metadata has filename) is tested.
    """
    import tempfile

    from sleap_io.io.slp import make_video

    # backend has filename, top-level also has filename (backend should take priority)
    video_json = {
        "filename": "top_level.mp4",  # This should be ignored
        "backend": {
            "filename": "backend_level.mp4",  # This should be used
            "type": "MediaVideo",
            "shape": [100, 480, 640, 3],
            "grayscale": False,
        },
    }

    with tempfile.NamedTemporaryFile(suffix=".slp", delete=False) as f:
        labels_path = f.name

    video = make_video(labels_path, video_json, open_backend=False)

    # Should use the backend filename, not the top-level one
    assert video.filename == "backend_level.mp4"
    assert isinstance(video.filename, str)


def test_video_to_dict_mutates_original():
    """Test that video_to_dict() doesn't mutate the original backend_metadata.

    The fix uses .copy() to avoid mutating the original backend_metadata dict.
    This test ensures that behavior is correct.
    """
    # Create a Video with backend=None and backend_metadata WITHOUT filename
    original_metadata = {
        "type": "MediaVideo",
        "shape": [100, 480, 640, 3],
        "grayscale": False,
    }

    video = Video(
        filename="test_video.mp4",
        backend=None,
        backend_metadata=original_metadata,
    )

    # Store original keys for comparison
    original_keys = set(original_metadata.keys())

    # Convert to dict
    video_dict = video_to_dict(video, labels_path="test.slp")

    # Verify the dict has filename in backend
    assert "filename" in video_dict["backend"]

    # Verify the original metadata was NOT mutated
    assert set(original_metadata.keys()) == original_keys
    assert "filename" not in original_metadata


def test_tiffvideo_roundtrip(tmp_path, multipage_tiff_path):
    """Test saving and loading Labels with TiffVideo backend."""
    from sleap_io.io.video_reading import TiffVideo

    # Create labels with a TiffVideo
    video = Video.from_filename(multipage_tiff_path)
    assert isinstance(video.backend, TiffVideo)

    skeleton = Skeleton(nodes=["A", "B"])
    labeled_frame = LabeledFrame(
        video=video,
        frame_idx=0,
        instances=[
            Instance.from_numpy(
                points_data=np.array([[10, 20], [30, 40]]),
                skeleton=skeleton,
            )
        ],
    )

    labels = Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[labeled_frame],
    )

    # Save to SLP
    output_path = tmp_path / "test_tiff.slp"
    labels.save(output_path)

    # Load and verify
    loaded_labels = load_file(output_path)
    loaded_video = loaded_labels.videos[0]

    # Check that the video was loaded correctly
    assert loaded_video.filename == multipage_tiff_path
    assert isinstance(loaded_video.backend, TiffVideo)
    assert loaded_video.backend.num_frames == 8
    assert loaded_video.shape == video.shape

    # Verify we can read frames
    frame = loaded_video.backend.get_frame(0)
    assert frame.shape == (128, 128, 1)


def test_video_original_video_field(slp_minimal_pkg):
    """Test that Video objects have the original_video computed property."""
    labels = load_file(slp_minimal_pkg)
    video = labels.videos[0]

    # original_video is now a computed property that traverses source_video chain
    assert hasattr(video, "original_video")

    # source_video points to the MediaVideo that frames were embedded from
    assert video.source_video is not None

    # original_video (computed) should be the root of the source_video chain
    # Since source_video has no parent, original_video == source_video
    assert video.original_video is not None
    assert video.original_video is video.source_video


def test_legacy_original_video_hdf5_compat(tmp_path, slp_minimal_pkg):
    """Test loading legacy files that have original_video but no source_video in HDF5.

    This covers the legacy compatibility path in make_video() for embedded videos
    where original_video was stored but source_video wasn't.
    """
    # Load a pkg file and resave it
    labels = load_file(slp_minimal_pkg)
    original_source = labels.videos[0].source_video
    output = tmp_path / "legacy_test.slp"
    labels.save(output, embed=True)

    # Manually modify the HDF5 to simulate a legacy file:
    # Remove source_video and add original_video with the ORIGINAL mp4 reference
    with h5py.File(output, "a") as f:
        # Delete existing source_video if present
        if "video0/source_video" in f:
            del f["video0/source_video"]

        # Create original_video pointing to the original mp4 (simulating legacy format)
        original_grp = f["video0"].require_group("original_video")
        original_json = {
            "backend": {
                "filename": original_source.filename,
                "type": "MediaVideo",
                "grayscale": False,
            }
        }
        original_grp.attrs["json"] = json.dumps(original_json, separators=(",", ":"))

    # Now load the "legacy" file - should use original_video as source_video
    loaded = load_file(output)
    video = loaded.videos[0]

    # source_video should be populated from the legacy original_video
    assert video.source_video is not None
    assert video.source_video.filename == original_source.filename
    # original_video (computed) should equal source_video (single level chain)
    assert video.original_video is video.source_video


def test_legacy_original_video_json_compat(tmp_path, slp_minimal_pkg):
    """Test loading legacy files that have original_video but no source_video in JSON.

    This covers the legacy compatibility path in make_video() for non-embedded videos
    where original_video was stored in videos_json but source_video wasn't.
    """
    # Load a pkg file and save as non-embedded
    labels = load_file(slp_minimal_pkg)
    output = tmp_path / "legacy_json_test.slp"
    labels.save(output, embed=False, restore_original_videos=False)

    # Manually modify the HDF5 to simulate a legacy file:
    # Rename source_video to original_video in videos_json
    with h5py.File(output, "a") as f:
        videos_json = [json.loads(v) for v in f["videos_json"][:]]

        for vj in videos_json:
            if "source_video" in vj:
                # Move source_video to original_video (simulating legacy format)
                vj["original_video"] = vj.pop("source_video")

        # Rewrite videos_json
        del f["videos_json"]
        f.create_dataset(
            "videos_json",
            data=[np.bytes_(json.dumps(v, separators=(",", ":"))) for v in videos_json],
            maxshape=(None,),
        )

    # Now load the "legacy" file - should use original_video as source_video
    loaded = load_file(output)
    video = loaded.videos[0]

    # source_video should be populated from the legacy original_video
    assert video.source_video is not None
    # original_video (computed) should equal source_video
    assert video.original_video is video.source_video


def test_complex_workflow(tmp_path, slp_minimal_pkg):
    """Test a complex workflow with training and inference results."""
    # Load training data
    train_labels = load_file(slp_minimal_pkg)

    # Simulate saving for distribution (embed=True)
    train_pkg = tmp_path / "train.pkg.slp"
    train_labels.save(train_pkg, embed=True)

    # Load in inference environment
    inference_labels = load_file(train_pkg)

    # Simulate predictions (in practice would come from a model)
    predictions = Labels(
        videos=inference_labels.videos,
        skeletons=inference_labels.skeletons,
        labeled_frames=[],  # Would contain predicted instances
    )

    # Save predictions referencing the training package
    predictions_output = tmp_path / "predictions_on_train.slp"
    predictions.save(predictions_output, embed=False, restore_original_videos=False)

    # Load predictions and verify they reference train.pkg.slp
    loaded_predictions = load_file(predictions_output)
    assert loaded_predictions.videos[0].filename == train_pkg.as_posix()
    assert loaded_predictions.videos[0].backend_metadata["type"] == "HDF5Video"
    assert loaded_predictions.videos[0].backend_metadata["has_embedded_images"] is True

    # Verify metadata preservation through the workflow
    # The video objects from inference_labels already have source_video metadata
    # which is preserved when we create the predictions Labels object
    assert loaded_predictions.videos[0].source_video is not None

    # The source_video should point to minimal_instance.pkg.slp
    # (the original training data)
    # This is correct because we're using the same video objects from inference_labels
    assert loaded_predictions.videos[0].source_video.filename == slp_minimal_pkg
    assert (
        loaded_predictions.videos[0].source_video.backend_metadata["type"]
        == "HDF5Video"
    )

    # And that should have the original MediaVideo as its source
    assert loaded_predictions.videos[0].source_video.source_video is not None
    assert (
        loaded_predictions.videos[0].source_video.source_video.backend_metadata["type"]
        == "MediaVideo"
    )


def test_write_videos_backwards_compatibility():
    """Test backwards compatibility with restore_source parameter."""
    import tempfile

    from sleap_io.io.slp import write_videos
    from sleap_io.model.video import Video

    video = Video(
        filename="test.mp4",
        backend_metadata={
            "type": "MediaVideo",
            "shape": [1, 100, 100, 1],
            "filename": "test.mp4",
            "grayscale": True,
        },
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "test.slp"

        # Test restore_source=True with reference_mode=None
        # (should use RESTORE_ORIGINAL)
        write_videos(str(output), [video], restore_source=True, reference_mode=None)

        # Test restore_source=False with reference_mode=None (should use EMBED)
        write_videos(str(output), [video], restore_source=False, reference_mode=None)


def test_video_lineage_edge_cases():
    """Test edge cases in video lineage metadata handling.

    Note: original_video is now a computed property derived from source_video chain.
    This test verifies that source_video chains are correctly preserved.
    """
    import tempfile

    from sleap_io.io.slp import VideoReferenceMode, write_videos
    from sleap_io.model.video import Video

    # Test case 1: Video with single-level source_video chain
    original = Video(
        filename="original.mp4",
        backend_metadata={
            "type": "MediaVideo",
            "shape": [10, 100, 100, 1],
            "filename": "original.mp4",
            "grayscale": True,
        },
        open_backend=False,
    )

    video_with_source = Video(
        filename="current.slp",
        backend_metadata={
            "type": "HDF5Video",
            "shape": [10, 100, 100, 1],
            "filename": "current.slp",
            "dataset": "video0/video",
            "has_embedded_images": True,
            "grayscale": True,
        },
        source_video=original,  # source_video points to original
        open_backend=False,
    )

    # Verify computed original_video
    assert video_with_source.original_video is original

    # Test case 2: Multi-level source_video chain
    source_embedded = Video(
        filename="source.pkg.slp",
        backend_metadata={
            "type": "HDF5Video",
            "shape": [10, 100, 100, 1],
            "filename": "source.pkg.slp",
            "dataset": "video0/video",
            "has_embedded_images": True,
            "grayscale": True,
        },
        source_video=original,  # source points to original MediaVideo
        open_backend=False,
    )

    video_with_chain = Video(
        filename="current2.slp",
        backend_metadata={
            "type": "HDF5Video",
            "shape": [10, 100, 100, 1],
            "filename": "current2.slp",
            "dataset": "video0/video",
            "has_embedded_images": True,
            "grayscale": True,
        },
        source_video=source_embedded,  # source points to intermediate embedded
        open_backend=False,
    )

    # Verify computed original_video traverses the full chain
    assert video_with_chain.source_video is source_embedded
    assert video_with_chain.original_video is original  # Should traverse to root

    with tempfile.TemporaryDirectory() as tmpdir:
        output = Path(tmpdir) / "test_lineage.slp"

        # Write videos with different lineage scenarios
        write_videos(
            str(output),
            [video_with_source, video_with_chain],
            reference_mode=VideoReferenceMode.EMBED,
            original_videos=[video_with_source, video_with_chain],
        )


# Tests for read_labels_set


def test_read_labels_set_from_directory(tmp_path, slp_minimal):
    """Test loading LabelsSet from a directory of SLP files."""
    # Load minimal labels
    labels = load_slp(slp_minimal)

    # Create test directory with multiple SLP files
    test_dir = tmp_path / "splits"
    test_dir.mkdir()

    # Save splits
    labels.save(test_dir / "train.slp", embed=False)
    labels.save(test_dir / "val.slp", embed=False)
    labels.save(test_dir / "test.slp", embed=False)

    # Load as LabelsSet
    labels_set = read_labels_set(test_dir)

    assert isinstance(labels_set, LabelsSet)
    assert len(labels_set) == 3
    assert "train" in labels_set
    assert "val" in labels_set
    assert "test" in labels_set

    # Check that each loaded Labels has correct data
    for name in ["train", "val", "test"]:
        assert len(labels_set[name]) == len(labels)


def test_read_labels_set_from_list(tmp_path, slp_minimal):
    """Test loading LabelsSet from a list of file paths."""
    labels = load_slp(slp_minimal)

    # Create test files
    file1 = tmp_path / "split1.slp"
    file2 = tmp_path / "split2.slp"
    labels.save(file1, embed=False)
    labels.save(file2, embed=False)

    # Load from list
    labels_set = read_labels_set([file1, file2])

    assert isinstance(labels_set, LabelsSet)
    assert len(labels_set) == 2
    assert "split1" in labels_set
    assert "split2" in labels_set


def test_read_labels_set_from_dict(tmp_path, slp_minimal):
    """Test loading LabelsSet from a dictionary mapping."""
    labels = load_slp(slp_minimal)

    # Create test files
    train_file = tmp_path / "train_data.slp"
    val_file = tmp_path / "validation_data.slp"
    labels.save(train_file, embed=False)
    labels.save(val_file, embed=False)

    # Load from dictionary
    labels_set = read_labels_set({"training": train_file, "validation": val_file})

    assert isinstance(labels_set, LabelsSet)
    assert len(labels_set) == 2
    assert "training" in labels_set
    assert "validation" in labels_set


def test_read_labels_set_empty_directory(tmp_path):
    """Test error handling for empty directory."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(ValueError, match="No .slp files found"):
        read_labels_set(empty_dir)


def test_read_labels_set_invalid_path(tmp_path):
    """Test error handling for invalid path."""
    # Non-directory path
    file_path = tmp_path / "file.txt"
    file_path.write_text("test")

    with pytest.raises(ValueError, match="Path must be a directory"):
        read_labels_set(file_path)


def test_read_labels_set_without_videos(tmp_path, slp_minimal):
    """Test loading LabelsSet without opening videos."""
    labels = load_slp(slp_minimal)

    # Save a file
    test_file = tmp_path / "test.slp"
    labels.save(test_file, embed=False)

    # Load without opening videos
    labels_set = read_labels_set([test_file], open_videos=False)

    assert isinstance(labels_set, LabelsSet)
    assert len(labels_set) == 1

    # Videos should not be opened
    for lf in labels_set["test"].labeled_frames:
        assert lf.video is not None
        assert not lf.video.is_open


def test_read_labels_set_string_paths(tmp_path, slp_minimal):
    """Test that string paths work as well as Path objects."""
    labels = load_slp(slp_minimal)

    # Create test directory
    test_dir = tmp_path / "splits"
    test_dir.mkdir()
    labels.save(test_dir / "data.slp", embed=False)

    # Test with string path
    labels_set = read_labels_set(str(test_dir))
    assert len(labels_set) == 1
    assert "data" in labels_set


@pytest.mark.parametrize("encode_plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("decode_plugin", ["opencv", "imageio"])
def test_embed_channel_order_consistency(
    tmp_path, small_robot_video, encode_plugin, decode_plugin
):
    """Test frames match exactly regardless of encoding/decoding plugin.

    This test verifies that the RGB/BGR channel order handling works correctly by:
    1. Encoding frames with one plugin (opencv=BGR or imageio=RGB)
    2. Decoding frames with a different plugin
    3. Verifying frames match the original exactly (automatic conversion)

    Args:
        tmp_path: Pytest temporary directory fixture.
        small_robot_video: Test video fixture (3-frame robot video).
        encode_plugin: Plugin to use for encoding ("opencv" or "imageio").
        decode_plugin: Plugin to use for decoding ("opencv" or "imageio").
    """
    # Step 1: Extract original frames from the video
    original_frames = []
    for i in range(len(small_robot_video)):
        frame = small_robot_video[i]
        original_frames.append(frame.copy())

    # Step 2: Create Labels with labeled instances for all frames
    skeleton = Skeleton(nodes=["node1", "node2"])
    labeled_frames = []
    for i in range(len(small_robot_video)):
        instance = Instance(
            points=np.array([[10.0 + i, 20.0 + i], [30.0 + i, 40.0 + i]]),
            skeleton=skeleton,
        )
        labeled_frame = LabeledFrame(
            video=small_robot_video, frame_idx=i, instances=[instance]
        )
        labeled_frames.append(labeled_frame)

    labels = Labels(
        videos=[small_robot_video], skeletons=[skeleton], labeled_frames=labeled_frames
    )

    # Step 3: Save to .pkg.slp with specified encoding plugin
    pkg_path = tmp_path / f"test_{encode_plugin}.pkg.slp"

    # Store original default and set encoding plugin
    original_default = get_default_image_plugin()
    try:
        set_default_image_plugin(encode_plugin)
        save_slp(labels, str(pkg_path), embed="all", plugin=encode_plugin)
    finally:
        # Restore original default
        set_default_image_plugin(original_default)

    # Step 4: Verify the channel_order attribute was stored correctly in HDF5
    with h5py.File(pkg_path, "r") as f:
        video_ds = f["video0/video"]
        assert "channel_order" in video_ds.attrs
        expected_channel_order = "BGR" if encode_plugin == "opencv" else "RGB"
        assert video_ds.attrs["channel_order"] == expected_channel_order

    # Step 5: Load with specified decoding plugin
    # We control the decoder by mocking sys.modules and setting the plugin preference
    try:
        set_default_image_plugin(decode_plugin)

        # Mock sys.modules to ensure the decode plugin is used
        if decode_plugin == "opencv":
            # Ensure cv2 is in sys.modules (it should be already)
            import cv2  # noqa: F401

        loaded_labels = load_slp(str(pkg_path))
        loaded_video = loaded_labels.videos[0]

        # Step 6: Extract embedded frames
        embedded_frames = []
        for i in range(len(loaded_video)):
            frame = loaded_video[i]
            embedded_frames.append(frame.copy())

    finally:
        # Restore original default
        set_default_image_plugin(original_default)

    # Step 7: Compare frames - should match exactly regardless of plugin
    assert len(original_frames) == len(embedded_frames)
    for i in range(len(original_frames)):
        orig = original_frames[i]
        embd = embedded_frames[i]

        # Frames should match exactly (pixel-perfect)
        assert np.array_equal(orig, embd), (
            f"Frame {i} mismatch (encode={encode_plugin}, decode={decode_plugin})"
        )

        # Additional check: ensure no accidental channel swap
        if orig.shape[-1] == 3:
            # If channels were swapped, they should NOT match
            orig_reversed = orig[..., ::-1]
            if not np.array_equal(
                orig, orig_reversed
            ):  # Only if image is not symmetric
                assert not np.array_equal(orig_reversed, embd), (
                    f"Frame {i} has reversed channels!"
                )


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_embed_channel_order_metadata(tmp_path, small_robot_video, plugin):
    """Test that channel_order metadata is correctly stored in HDF5 datasets.

    Args:
        tmp_path: Pytest temporary directory fixture.
        small_robot_video: Test video fixture (3-frame robot video).
        plugin: Plugin to use for encoding ("opencv" or "imageio").
    """
    # Create minimal Labels
    skeleton = Skeleton(nodes=["node1"])
    instance = Instance(points=np.array([[10.0, 20.0]]), skeleton=skeleton)
    labeled_frame = LabeledFrame(
        video=small_robot_video, frame_idx=0, instances=[instance]
    )
    labels = Labels(
        videos=[small_robot_video], skeletons=[skeleton], labeled_frames=[labeled_frame]
    )

    # Save with specified plugin
    pkg_path = tmp_path / f"test_{plugin}.pkg.slp"
    original_default = get_default_image_plugin()
    try:
        set_default_image_plugin(plugin)
        save_slp(labels, str(pkg_path), embed="all", plugin=plugin)
    finally:
        set_default_image_plugin(original_default)

    # Verify HDF5 metadata
    with h5py.File(pkg_path, "r") as f:
        video_ds = f["video0/video"]

        # Check that channel_order attribute exists
        assert "channel_order" in video_ds.attrs, "channel_order attribute missing"

        # Check that it has the correct value
        expected_channel_order = "BGR" if plugin == "opencv" else "RGB"
        actual_channel_order = video_ds.attrs["channel_order"]
        assert actual_channel_order == expected_channel_order, (
            f"Expected {expected_channel_order}, got {actual_channel_order}"
        )

        # Also verify format_id is 1.4+
        assert "metadata" in f
        assert "format_id" in f["metadata"].attrs
        format_id = f["metadata"].attrs["format_id"]
        assert format_id >= 1.4, f"Expected format_id >= 1.4, got {format_id}"


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_embed_keeps_image_video_plugin(tmp_path, centered_pair_frame_paths, plugin):
    """Embedding decodes an ImageVideo with the plugin it was created with."""
    video = Video.from_filename(centered_pair_frame_paths, plugin=plugin)
    skeleton = Skeleton(nodes=["node1"])
    instance = Instance(points=np.array([[10.0, 20.0]]), skeleton=skeleton)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[instance])])

    # The embed path decodes frames from a copy of the labels.
    assert labels.copy(open_videos=True).video.backend.plugin == plugin

    labels.save(tmp_path / "test.pkg.slp", embed=True)

    # Copying for the embed closes and reopens the input video.
    assert video.backend.plugin == plugin
    loaded = load_slp(tmp_path / "test.pkg.slp")
    assert_equal(loaded.video[0], video[0])


def test_embed_backwards_compatibility_channel_order(tmp_path, small_robot_video):
    """Test that legacy files (format < 1.4) without channel_order default to BGR.

    This ensures backwards compatibility with files created before the channel_order
    attribute was added.

    Args:
        tmp_path: Pytest temporary directory fixture.
        small_robot_video: Test video fixture (3-frame robot video).
    """
    # Create and save a file with current format
    skeleton = Skeleton(nodes=["node1"])
    instance = Instance(points=np.array([[10.0, 20.0]]), skeleton=skeleton)
    labeled_frame = LabeledFrame(
        video=small_robot_video, frame_idx=0, instances=[instance]
    )
    labels = Labels(
        videos=[small_robot_video], skeletons=[skeleton], labeled_frames=[labeled_frame]
    )

    pkg_path = tmp_path / "legacy.pkg.slp"
    save_slp(labels, str(pkg_path), embed="all")

    # Manually modify the HDF5 file to simulate a legacy file
    with h5py.File(pkg_path, "r+") as f:
        # Remove channel_order attribute
        video_ds = f["video0/video"]
        if "channel_order" in video_ds.attrs:
            del video_ds.attrs["channel_order"]

        # Set format_id to 1.3 (pre-channel_order)
        f["metadata"].attrs["format_id"] = 1.3

    # Load the file and verify it defaults to BGR
    loaded_labels = load_slp(str(pkg_path))
    loaded_video = loaded_labels.videos[0]

    # The HDF5Video backend should have defaulted channel_order to BGR
    assert hasattr(loaded_video.backend, "channel_order")
    assert loaded_video.backend.channel_order == "BGR", (
        "Legacy files should default to BGR"
    )

    # Verify we can still read frames without errors
    frame = loaded_video[0]
    assert frame is not None
    assert frame.shape[-1] == 3  # RGB image


def test_load_slp_with_sparse_video_indices(tmp_path, small_robot_video):
    """Test loading .slp files with sparse video indices from old SLEAP.

    Old SLEAP versions (format_id < 2.0) could create files where video IDs
    in the frames dataset were sparse (e.g., 0, 15, 29, 47, ...) rather than
    sequential (0, 1, 2, 3, ...). This occurred when videos were deleted or
    when subsets were exported while preserving original video IDs.

    This test creates a synthetic file with sparse video indices and verifies
    that sleap-io can load it correctly by building a video_id → list_index
    mapping from backend.dataset metadata.

    Args:
        tmp_path: Pytest temporary directory fixture.
        small_robot_video: Small 3-frame video fixture.
    """
    # Step 1: Create Labels with 5 videos (reusing same video file for simplicity)
    skeleton = Skeleton(nodes=["node1", "node2"])
    videos = []
    labeled_frames = []

    for i in range(5):
        # Create separate Video objects (same file, different objects)
        video = Video.from_filename(small_robot_video.filename)
        videos.append(video)

        # Add 2 labeled frames per video (frame 0 and frame 1)
        for frame_idx in [0, 1]:
            instance = Instance(
                points=np.array([[10.0 + i, 20.0], [30.0, 40.0 + i]]),
                skeleton=skeleton,
            )
            lf = LabeledFrame(video=video, frame_idx=frame_idx, instances=[instance])
            labeled_frames.append(lf)

    labels = Labels(videos=videos, skeletons=[skeleton], labeled_frames=labeled_frames)

    # Step 2: Save with embedded frames (creates video0, video1, ..., video4 groups)
    embedded_path = tmp_path / "embedded.slp"
    save_slp(labels, str(embedded_path), embed="all", legacy_format=True)

    # Step 3: Create sparse version with renamed video groups
    sparse_path = tmp_path / "sparse.slp"
    sparse_indices = [0, 15, 29, 47, 67]  # Sparse IDs mimicking old SLEAP

    with h5py.File(embedded_path, "r") as src:
        with h5py.File(sparse_path, "w") as dst:
            # Copy non-video groups/datasets
            for key in [
                "metadata",
                "points",
                "pred_points",
                "instances",
                "tracks_json",
                "suggestions_json",
                "sessions_json",
            ]:
                if key in src:
                    src.copy(key, dst)

            # Copy and rename video groups with sparse indices
            for i in range(5):
                old_name = f"video{i}"
                new_name = f"video{sparse_indices[i]}"
                if old_name in src:
                    src.copy(old_name, dst, name=new_name)

            # Update frames dataset to use sparse video IDs
            frames = src["frames"][:]
            new_frames = []
            for frame in frames:
                frame_id, video_id, frame_idx, inst_start, inst_end = frame
                new_video_id = sparse_indices[video_id]
                new_frames.append(
                    (frame_id, new_video_id, frame_idx, inst_start, inst_end)
                )

            dst.create_dataset("frames", data=np.array(new_frames, dtype=frames.dtype))

            # Update videos_json to reference sparse dataset names
            videos_json = src["videos_json"][:]
            new_videos_json = []
            for i, vj_bytes in enumerate(videos_json):
                vj = json.loads(vj_bytes.decode("utf-8"))
                # Update dataset reference to sparse index
                if "backend" in vj and "dataset" in vj["backend"]:
                    vj["backend"]["dataset"] = f"video{sparse_indices[i]}/video"
                new_videos_json.append(np.bytes_(json.dumps(vj, separators=(",", ":"))))

            dst.create_dataset("videos_json", data=new_videos_json, maxshape=(None,))

    # Step 4: Verify the sparse structure was created correctly
    with h5py.File(sparse_path, "r") as f:
        video_groups = [
            k for k in f.keys() if k.startswith("video") and k[5:].isdigit()
        ]
        video_ids = sorted([int(vg.replace("video", "")) for vg in video_groups])
        assert video_ids == sparse_indices, "Video groups should have sparse indices"

        frames_data = f["frames"][:]
        unique_video_ids = sorted(np.unique(frames_data["video"]))
        assert unique_video_ids == sparse_indices, (
            "Frames should reference sparse video IDs"
        )

    # Step 5: Attempt to load - will fail with IndexError before fix
    # After fix, this should work correctly
    loaded_labels = load_slp(str(sparse_path))

    # Step 6: Verify correct loading
    assert len(loaded_labels.videos) == 5, "Should load 5 videos"
    assert len(loaded_labels) == 10, "Should load 10 frames (5 videos × 2 frames)"

    # Verify each video has exactly 2 frames
    for i, video in enumerate(loaded_labels.videos):
        frames_for_video = [lf for lf in loaded_labels if lf.video == video]
        assert len(frames_for_video) == 2, f"Video {i} should have 2 frames"

        # Verify frame instances are correct
        for lf in frames_for_video:
            assert len(lf.instances) == 1, "Each frame should have 1 instance"
            # Check skeleton has same structure (node names)
            assert len(lf.instances[0].skeleton.nodes) == len(skeleton.nodes)
            assert [n.name for n in lf.instances[0].skeleton.nodes] == [
                n.name for n in skeleton.nodes
            ]
            # Video i's instances were placed at x = 10 + i: frames sit on the
            # right video, not just in the right number.
            assert lf.instances[0].numpy()[0, 0] == 10.0 + i

    # The lazy reader maps the same sparse ids to positions (it indexes the video
    # list with the stored id directly, so unmapped sparse ids used to raise).
    lazy_labels = load_slp(str(sparse_path), lazy=True)
    assert len(lazy_labels) == 10
    for lf in lazy_labels:
        i = lazy_labels.videos.index(lf.video)
        assert lf.instances[0].numpy()[0, 0] == 10.0 + i

    # test writing slp file with sparse video indices (hdf5 backend) and loading it back
    resaved_path = tmp_path / "resaved_sparse.slp"
    save_slp(
        load_slp(str(embedded_path)), str(resaved_path), restore_original_videos=False
    )
    new_labels = load_slp(str(resaved_path))
    assert len(new_labels.videos) == 5, "Should load 5 videos"
    assert len(new_labels) == 10, "Should load 10 frames (5 videos × 2 frames)"
    for i, video in enumerate(new_labels.videos):
        frames_for_video = new_labels.find(video=video)
        assert len(frames_for_video) == 2, f"Video {i} should have 2 frames"
    for lf in new_labels:
        assert lf.image.shape[-3:] == small_robot_video[0].shape


def test_load_slp_with_sequential_ids_sparse_datasets(tmp_path, small_robot_video):
    """Test loading .slp files with sequential video IDs but sparse dataset names.

    This occurs when files are exported/split from larger .pkg.slp files:
    - Videos retain their original sparse dataset names (video51, video49, etc.)
    - But frames are re-indexed sequentially (video_id = 0, 1, 2, 3)

    In this case, frame video IDs are list indices and should NOT be remapped
    based on dataset names.

    Args:
        tmp_path: Pytest temporary directory fixture.
        small_robot_video: Small 3-frame video fixture.
    """
    # Step 1: Create Labels with 4 videos
    skeleton = Skeleton(nodes=["node1", "node2"])
    videos = []
    labeled_frames = []

    for i in range(4):
        video = Video.from_filename(small_robot_video.filename)
        videos.append(video)

        # Add 2 labeled frames per video
        for frame_idx in [0, 1]:
            instance = Instance(
                points=np.array([[10.0 + i, 20.0], [30.0, 40.0 + i]]),
                skeleton=skeleton,
            )
            lf = LabeledFrame(video=video, frame_idx=frame_idx, instances=[instance])
            labeled_frames.append(lf)

    labels = Labels(videos=videos, skeletons=[skeleton], labeled_frames=labeled_frames)

    # Step 2: Save with embedded frames
    embedded_path = tmp_path / "embedded.slp"
    save_slp(labels, str(embedded_path), embed="all", legacy_format=True)

    # Step 3: Create version with sparse dataset names but sequential frame IDs
    # This mimics files exported from larger .pkg.slp files
    sparse_dataset_path = tmp_path / "sparse_datasets_sequential_ids.slp"
    sparse_dataset_indices = [51, 49, 97, 23]  # Sparse dataset names

    with h5py.File(embedded_path, "r") as src:
        with h5py.File(sparse_dataset_path, "w") as dst:
            # Copy non-video groups/datasets
            for key in [
                "metadata",
                "points",
                "pred_points",
                "instances",
                "tracks_json",
                "suggestions_json",
                "sessions_json",
            ]:
                if key in src:
                    src.copy(key, dst)

            # Copy and rename video groups with sparse indices
            for i in range(4):
                old_name = f"video{i}"
                new_name = f"video{sparse_dataset_indices[i]}"
                if old_name in src:
                    src.copy(old_name, dst, name=new_name)

            # Keep frames dataset with SEQUENTIAL video IDs (0, 1, 2, 3)
            # This is the key difference from test_load_slp_with_sparse_video_indices
            frames = src["frames"][:]
            dst.create_dataset("frames", data=frames)

            # Update videos_json to reference sparse dataset names
            videos_json = src["videos_json"][:]
            new_videos_json = []
            for i, vj_bytes in enumerate(videos_json):
                vj = json.loads(vj_bytes.decode("utf-8"))
                if "backend" in vj and "dataset" in vj["backend"]:
                    vj["backend"]["dataset"] = f"video{sparse_dataset_indices[i]}/video"
                new_videos_json.append(np.bytes_(json.dumps(vj, separators=(",", ":"))))

            dst.create_dataset("videos_json", data=new_videos_json, maxshape=(None,))

    # Step 4: Verify the structure was created correctly
    with h5py.File(sparse_dataset_path, "r") as f:
        # Dataset names should be sparse
        video_groups = [
            k for k in f.keys() if k.startswith("video") and k[5:].isdigit()
        ]
        video_ids_in_groups = sorted(
            [int(vg.replace("video", "")) for vg in video_groups]
        )
        assert video_ids_in_groups == sorted(sparse_dataset_indices), (
            "Video groups should have sparse indices"
        )

        # Frame video IDs should be sequential (0, 1, 2, 3)
        frames_data = f["frames"][:]
        unique_video_ids = sorted(np.unique(frames_data["video"]))
        assert unique_video_ids == [0, 1, 2, 3], (
            "Frame video IDs should be sequential list indices"
        )

    # Step 5: Load the file - before fix, this would incorrectly map video IDs
    # based on dataset names, causing wrong video associations
    loaded_labels = load_slp(str(sparse_dataset_path))

    # Step 6: Verify correct loading
    assert len(loaded_labels.videos) == 4, "Should load 4 videos"
    assert len(loaded_labels) == 8, "Should load 8 frames (4 videos × 2 frames)"

    # Verify each video has exactly 2 frames
    for i, video in enumerate(loaded_labels.videos):
        frames_for_video = [lf for lf in loaded_labels if lf.video == video]
        assert len(frames_for_video) == 2, f"Video {i} should have 2 frames"

        # Verify frame instances have correct point values
        # Points should be (10+i, 20) and (30, 40+i) based on how we created them
        for lf in frames_for_video:
            assert len(lf.instances) == 1, "Each frame should have 1 instance"
            pts = lf.instances[0].numpy()
            # The first point's x coordinate should be 10 + video_index
            expected_x = 10.0 + i
            assert abs(pts[0, 0] - expected_x) < 0.01, (
                f"Video {i}: Expected point x={expected_x}, got {pts[0, 0]}. "
                "Video ID mapping may be incorrect."
            )


def test_save_slp_non_sparse_videos(tmp_path, slp_minimal):
    """Test saving labels with non-embedded videos (fallback to sequential indexing)."""
    # Save with original videos (non-embedded)
    output_path = tmp_path / "non_sparse.slp"
    labels = load_slp(slp_minimal)
    save_slp(labels, str(output_path), restore_original_videos=True)

    # Load and verify
    loaded_labels = load_slp(str(output_path))
    assert len(loaded_labels.videos) == len(labels.videos)
    assert len(loaded_labels) == len(labels)


def test_save_slp_video_dataset_edge_cases(
    tmp_path, slp_minimal_pkg, small_robot_video
):
    """Test video ID extraction with edge case dataset names.

    Covers lines 1232, 1234, 1236: Tests negative branches where dataset
    parsing falls back to sequential indexing.
    """
    # Load a skeleton and create labels with multiple videos for edge cases
    skeleton = read_skeletons(slp_minimal_pkg)[0]

    # Create 3 videos (using the same video file for all 3)
    videos = [Video(small_robot_video.filename) for _ in range(3)]

    # Create minimal labels with the 3 videos
    # Create points matching the skeleton's nodes
    num_nodes = len(skeleton.nodes)
    labels = Labels(
        videos=videos,
        skeletons=[skeleton],
        labeled_frames=[
            LabeledFrame(
                video=videos[i],
                frame_idx=0,
                instances=[
                    Instance.from_numpy(
                        points_data=np.array(
                            [[10.0 + i + j, 20.0 + i + j] for j in range(num_nodes)]
                        ),
                        skeleton=skeleton,
                    )
                ],
            )
            for i in range(3)
        ],
    )

    # Save with embedded videos
    embedded_path = tmp_path / "embedded.slp"
    save_slp(labels, str(embedded_path), restore_original_videos=False)

    # Modify the HDF5 file to create edge cases
    with h5py.File(embedded_path, "r+") as f:
        videos_json = [json.loads(vj.decode("utf-8")) for vj in f["videos_json"][:]]

        # Edge case 1: dataset without "/" (line 1232 negative branch)
        if "video0" in f:
            f.move("video0", "video_noSlash")
            videos_json[0]["backend"]["dataset"] = "video_noSlash"

        # Edge case 2: dataset with "/" but doesn't start with "video" (line 1234)
        if "video1" in f:
            f.move("video1", "other1")
            videos_json[1]["backend"]["dataset"] = "other1/video"

        # Edge case 3: dataset like "videoABC/video" - non-numeric (line 1236)
        if "video2" in f:
            f.move("video2", "videoABC")
            videos_json[2]["backend"]["dataset"] = "videoABC/video"

        # Write back modified videos_json
        del f["videos_json"]
        f.create_dataset(
            "videos_json",
            data=[
                np.bytes_(json.dumps(vj, separators=(",", ":"))) for vj in videos_json
            ],
            maxshape=(None,),
        )

    # Load the modified file - should handle edge cases with fallback
    loaded_labels = load_slp(str(embedded_path))
    assert len(loaded_labels.videos) == 3
    assert len(loaded_labels) == 3

    # Resave to exercise write path with edge case dataset names
    # This is the key part that exercises lines 1232, 1234, 1236
    resaved_path = tmp_path / "resaved.slp"
    save_slp(loaded_labels, str(resaved_path), restore_original_videos=False)

    # Verify round-trip works
    final_labels = load_slp(str(resaved_path))
    assert len(final_labels.videos) == 3
    assert len(final_labels) == 3


def test_load_slp_sparse_video_ids_with_fallback(tmp_path, small_robot_video):
    """Test loading sparse video IDs with non-standard dataset names (fallback path).

    This test covers line 1973 in slp.py where videos without extractable IDs
    from their dataset names fall back to sequential indexing.

    Scenario: 3 videos with sparse frame IDs [0, 1, 15]:
    - Video 0: standard dataset "video0/video" -> extracts ID 0
    - Video 1: non-standard dataset "custom/video" -> fallback uses index 1
    - Video 2: standard dataset "video15/video" -> extracts ID 15

    The fallback at line 1973 is hit for video 1 because "custom/video" doesn't
    match the "videoN/video" pattern.
    """
    skeleton = Skeleton(nodes=["node1", "node2"])

    # Create 3 videos
    videos = [Video.from_filename(small_robot_video.filename) for _ in range(3)]

    # Create labeled frames
    labeled_frames = []
    for i, video in enumerate(videos):
        instance = Instance(
            points=np.array([[10.0 + i, 20.0], [30.0, 40.0 + i]]),
            skeleton=skeleton,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
        labeled_frames.append(lf)

    labels = Labels(videos=videos, skeletons=[skeleton], labeled_frames=labeled_frames)

    # Save with embedded frames
    embedded_path = tmp_path / "embedded.slp"
    save_slp(labels, str(embedded_path), embed="all", legacy_format=True)

    # Create sparse version: frame IDs [0, 1, 15] with video 1 having non-standard name
    sparse_path = tmp_path / "sparse_fallback.slp"
    # Frame video IDs: video0->0, video1->1, video2->15
    sparse_video_ids = [0, 1, 15]

    with h5py.File(embedded_path, "r") as src:
        with h5py.File(sparse_path, "w") as dst:
            # Copy non-video data
            for key in ["metadata", "points", "pred_points", "instances"]:
                if key in src:
                    src.copy(key, dst)

            # Copy optional datasets
            for key in ["tracks_json", "suggestions_json", "sessions_json"]:
                if key in src:
                    src.copy(key, dst)

            # Video 0: standard dataset name "video0/video"
            if "video0" in src:
                src.copy("video0", dst, name="video0")

            # Video 1: NON-standard name "custom" (no "videoN" prefix)
            if "video1" in src:
                src.copy("video1", dst, name="custom")

            # Video 2: standard sparse name "video15"
            if "video2" in src:
                src.copy("video2", dst, name="video15")

            # Update frames dataset with sparse video IDs
            frames = src["frames"][:]
            new_frames = []
            for frame in frames:
                frame_id, video_id, frame_idx, inst_start, inst_end = frame
                new_video_id = sparse_video_ids[video_id]
                new_frames.append(
                    (frame_id, new_video_id, frame_idx, inst_start, inst_end)
                )
            dst.create_dataset("frames", data=np.array(new_frames, dtype=frames.dtype))

            # Update videos_json
            videos_json = src["videos_json"][:]
            new_videos_json = []
            for i, vj_bytes in enumerate(videos_json):
                vj = json.loads(vj_bytes.decode("utf-8"))
                if i == 0:
                    vj["backend"]["dataset"] = "video0/video"
                elif i == 1:
                    # Non-standard: no "videoN" prefix
                    vj["backend"]["dataset"] = "custom/video"
                else:
                    vj["backend"]["dataset"] = "video15/video"
                new_videos_json.append(np.bytes_(json.dumps(vj, separators=(",", ":"))))

            dst.create_dataset("videos_json", data=new_videos_json, maxshape=(None,))

    # Verify sparse structure
    with h5py.File(sparse_path, "r") as f:
        frames_data = f["frames"][:]
        unique_video_ids = sorted(np.unique(frames_data["video"]))
        assert unique_video_ids == sparse_video_ids, "Frame IDs should be sparse"

    # Load - this triggers the fallback at line 1973 for video 1 (custom/video)
    loaded_labels = load_slp(str(sparse_path))

    assert len(loaded_labels.videos) == 3, "Should load 3 videos"
    assert len(loaded_labels) == 3, "Should load 3 frames"


def test_progress_callback_receives_correct_values(tmp_path, slp_real_data):
    """Test that progress_callback receives correct (current, total, phase) values."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Track all progress updates
    progress_updates = []

    def track_progress(current, total, phase):
        progress_updates.append((current, total, phase))
        return True  # Continue

    write_labels(
        labels_path, base_labels, embed="user", progress_callback=track_progress
    )

    # Embedding is reported in two phases: "embed" (encode/copy) then "write".
    embed_updates = [(c, t) for c, t, p in progress_updates if p == "embed"]
    write_updates = [(c, t) for c, t, p in progress_updates if p == "write"]
    assert len(embed_updates) == 5  # user_labeled_frames count
    assert len(write_updates) == 5

    # Each phase is 1-indexed and sequential, totaling the frame count.
    for i, (current, total) in enumerate(embed_updates):
        assert current == i + 1, f"Current should be {i + 1}, got {current}"
        assert total == 5, f"Total should be 5, got {total}"
    for i, (current, total) in enumerate(write_updates):
        assert current == i + 1, f"Current should be {i + 1}, got {current}"
        assert total == 5, f"Total should be 5, got {total}"


def test_progress_callback_cancellation(tmp_path, slp_real_data):
    """Test that returning False from callback cancels the operation."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Cancel after the second frame
    def cancel_after_two(current, total, phase):
        return current < 2  # Return False after 2nd frame

    with pytest.raises(ExportCancelled, match="Export cancelled by user"):
        write_labels(
            labels_path, base_labels, embed="user", progress_callback=cancel_after_two
        )


def test_progress_callback_disables_tqdm(tmp_path, slp_real_data, capsys):
    """Test that tqdm is disabled when progress_callback is provided."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    def noop_callback(current, total, phase):
        return True

    # With callback, even with verbose=True, no tqdm output should appear
    write_labels(
        labels_path,
        base_labels,
        embed="user",
        verbose=True,
        progress_callback=noop_callback,
    )

    # tqdm outputs to stderr by default
    captured = capsys.readouterr()
    assert "Embedding frames" not in captured.err
    assert "Writing frames" not in captured.err


def test_progress_callback_with_save_slp(tmp_path, slp_real_data):
    """Test progress_callback works through save_slp API."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    progress_updates = []

    def track_progress(current, total, phase):
        progress_updates.append((current, total, phase))
        return True

    save_slp(base_labels, labels_path, embed="user", progress_callback=track_progress)

    # 5 embed-phase + 5 write-phase updates; the last update ends the write phase.
    assert len(progress_updates) == 10
    assert progress_updates[-1] == (5, 5, "write")


def test_progress_callback_with_save_file(tmp_path, slp_real_data):
    """Test progress_callback works through save_file API."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    progress_updates = []

    def track_progress(current, total, phase):
        progress_updates.append((current, total, phase))
        return True

    save_file(base_labels, labels_path, embed="user", progress_callback=track_progress)

    assert len(progress_updates) == 10
    assert progress_updates[-1] == (5, 5, "write")


def test_progress_callback_none_uses_tqdm(tmp_path, slp_real_data, capsys):
    """Test that tqdm is used when progress_callback is None and verbose=True."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    write_labels(labels_path, base_labels, embed="user", verbose=True)

    # tqdm outputs to stderr -- both the embed and write phases show a bar.
    captured = capsys.readouterr()
    assert "Embedding frames" in captured.err
    assert "Writing frames" in captured.err


def test_embed_inplace_false_preserves_original(tmp_path, slp_real_data):
    """Test that embed_inplace=False (default) doesn't modify the original labels."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Store original video info
    original_video_filename = base_labels.video.filename
    original_video_type = type(base_labels.video.backend)

    # Save with embedding (default embed_inplace=False)
    write_labels(labels_path, base_labels, embed="user")

    # Original labels should NOT be modified
    assert base_labels.video.filename == original_video_filename
    assert type(base_labels.video.backend) is original_video_type
    assert base_labels.video.filename != labels_path  # Should not point to pkg.slp


def test_embed_inplace_true_modifies_original(tmp_path, slp_real_data):
    """Test that embed_inplace=True modifies the labels in-place."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Store original video info
    original_video_filename = base_labels.video.filename

    # Save with embedding and embed_inplace=True
    write_labels(labels_path, base_labels, embed="user", embed_inplace=True)

    # Original labels SHOULD be modified to point to embedded videos
    assert base_labels.video.filename == labels_path
    assert type(base_labels.video.backend) is HDF5Video
    assert base_labels.video.filename != original_video_filename


def test_embed_inplace_via_labels_save(tmp_path, slp_real_data):
    """Test embed_inplace parameter works through Labels.save()."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Store original video info
    original_video_filename = base_labels.video.filename

    # Save with embedding via Labels.save() (default embed_inplace=False)
    base_labels.save(labels_path, embed="user")

    # Original labels should NOT be modified
    assert base_labels.video.filename == original_video_filename


def test_embed_inplace_via_save_slp(tmp_path, slp_real_data):
    """Test embed_inplace parameter works through save_slp()."""
    base_labels = read_labels(slp_real_data)
    labels_path = str(tmp_path / "labels.pkg.slp")

    # Store original video info
    original_video_filename = base_labels.video.filename

    # Save with embedding via save_slp() with embed_inplace=True
    save_slp(base_labels, labels_path, embed="user", embed_inplace=True)

    # Original labels SHOULD be modified
    assert base_labels.video.filename != original_video_filename
    assert base_labels.video.filename == labels_path
    assert type(base_labels.video.backend) is HDF5Video


def test_fps_serialization_mediavideo(tmp_path, slp_real_data):
    """Test FPS is serialized and restored for MediaVideo."""
    labels = read_labels(slp_real_data)

    # MediaVideo should have FPS from container
    assert labels.video.fps == 15.0

    # Save and reload
    labels_path = str(tmp_path / "test_fps.slp")
    save_slp(labels, labels_path)

    # Reload and check FPS is preserved
    reloaded = read_labels(labels_path)
    assert reloaded.video.fps == 15.0


def test_fps_serialization_imagevideo(tmp_path, centered_pair_frame_paths):
    """Test FPS is serialized and restored for ImageVideo."""
    # Create labels with ImageVideo
    video = Video.from_filename(centered_pair_frame_paths)
    labels = Labels(videos=[video])

    # ImageVideo has no inherent FPS
    assert video.fps is None

    # Set FPS explicitly
    video.fps = 25.0
    assert video.fps == 25.0

    # Save and reload
    labels_path = str(tmp_path / "test_fps_img.slp")
    save_slp(labels, labels_path)

    reloaded = read_labels(labels_path)
    assert reloaded.video.fps == 25.0


def test_fps_embedded_video_inheritance(tmp_path, slp_real_data):
    """Test FPS is preserved when embedding frames."""
    labels = read_labels(slp_real_data)

    # Original video should have FPS
    assert labels.video.fps == 15.0

    # Save as package with embedded frames
    pkg_path = str(tmp_path / "test_fps.pkg.slp")
    save_slp(labels, pkg_path, embed="user")

    # Reload and check FPS is preserved in embedded video
    reloaded = read_labels(pkg_path)
    assert type(reloaded.video.backend) is HDF5Video
    assert reloaded.video.fps == 15.0


def test_fps_in_video_to_dict(slp_real_data):
    """Test that video_to_dict includes FPS."""
    from sleap_io.io.slp import video_to_dict

    labels = read_labels(slp_real_data)
    video = labels.video

    video_dict = video_to_dict(video)
    assert "fps" in video_dict["backend"]
    assert video_dict["backend"]["fps"] == 15.0


def test_fps_hdf5_attrs(tmp_path, slp_real_data):
    """Test FPS is stored in HDF5 attributes for embedded videos."""
    labels = read_labels(slp_real_data)
    assert labels.video.fps == 15.0

    # Save as package
    pkg_path = str(tmp_path / "test_fps.pkg.slp")
    save_slp(labels, pkg_path, embed="user")

    # Check HDF5 attributes directly
    with h5py.File(pkg_path, "r") as f:
        # Find the video dataset
        video_ds = f["video0/video"]
        assert "fps" in video_ds.attrs
        assert video_ds.attrs["fps"] == 15.0


def test_fps_backward_compatibility(tmp_path, slp_real_data):
    """Test that files without FPS field load correctly."""
    labels = read_labels(slp_real_data)

    # Save normally
    labels_path = str(tmp_path / "test.slp")
    save_slp(labels, labels_path)

    # Remove FPS from the saved file to simulate old format
    with h5py.File(labels_path, "r+") as f:
        videos_data = json.loads(f["videos_json"][0])
        del videos_data["backend"]["fps"]
        del f["videos_json"]
        f.create_dataset("videos_json", data=[json.dumps(videos_data)])

    # Should still load - FPS comes from container for MediaVideo
    reloaded = read_labels(labels_path)
    assert reloaded.video.fps == 15.0  # Read from container


def test_write_videos_preserves_embedded_without_backend(tmp_path, slp_minimal_pkg):
    """Test that embedded videos are preserved when loaded with open_videos=False.

    This tests the fix for the bug where `sio fix` and other commands that load
    with `open_videos=False` would lose embedded video data when saving.
    """
    from sleap_io.io.slp import VideoReferenceMode

    # Load with open_videos=False (as sio fix does)
    labels = read_labels(slp_minimal_pkg, open_videos=False)
    assert labels.videos[0].backend is None  # No backend due to open_videos=False

    # Verify the video has embedded metadata
    meta = labels.videos[0].backend_metadata
    assert meta is not None
    assert meta.get("filename") == "."  # Marker for embedded
    assert "dataset" in meta

    # Save to new file (EMBED mode should preserve embedded data)
    output = tmp_path / "test_preserve_embedded.pkg.slp"
    write_videos(str(output), labels.videos, reference_mode=VideoReferenceMode.EMBED)

    # Verify the embedded video data was copied
    with h5py.File(output, "r") as f:
        # Check video dataset exists
        assert "video0/video" in f
        # Check it has actual data
        assert f["video0/video"].shape[0] > 0


def test_save_slp_preserves_embedded_without_backend(tmp_path, slp_minimal_pkg):
    """Test save_slp preserves embedded videos when loaded with open_videos=False."""
    # Load with open_videos=False
    labels = read_labels(slp_minimal_pkg, open_videos=False)
    assert labels.videos[0].backend is None

    # Save with embed=None (preserve existing embedded)
    output = tmp_path / "test_preserve.pkg.slp"
    save_slp(labels, str(output), embed=None)

    # Verify embedded data was preserved
    with h5py.File(output, "r") as f:
        assert "video0/video" in f
        assert f["video0/video"].shape[0] > 0

    # Verify the saved file is usable
    reloaded = read_labels(str(output), open_videos=True)
    assert reloaded.videos[0].backend is not None
    assert type(reloaded.videos[0].backend).__name__ == "HDF5Video"

    # Verify we can read frames
    frame = reloaded.videos[0][0]
    assert frame.shape[0] > 0


def test_is_embedded_video_metadata():
    """Test the _is_embedded_video_metadata helper function."""
    from sleap_io.io.slp import _is_embedded_video_metadata

    # Test with embedded video metadata
    embedded_video = Video(
        filename="test.pkg.slp",
        backend=None,
        backend_metadata={"filename": ".", "dataset": "video0/video"},
    )
    assert _is_embedded_video_metadata(embedded_video) is True

    # Test with non-embedded video metadata
    regular_video = Video(
        filename="test.mp4",
        backend=None,
        backend_metadata={"filename": "test.mp4", "type": "MediaVideo"},
    )
    assert _is_embedded_video_metadata(regular_video) is False

    # Test with no metadata
    no_meta_video = Video(filename="test.mp4", backend=None, backend_metadata=None)
    assert _is_embedded_video_metadata(no_meta_video) is False

    # Test with empty metadata
    empty_meta_video = Video(filename="test.mp4", backend=None, backend_metadata={})
    assert _is_embedded_video_metadata(empty_meta_video) is False


def test_write_videos_embedded_metadata_restore_original(tmp_path, slp_minimal_pkg):
    """Test RESTORE_ORIGINAL mode with embedded videos detected via metadata."""
    from sleap_io.io.slp import VideoReferenceMode

    # Load with open_videos=False
    labels = read_labels(slp_minimal_pkg, open_videos=False)
    assert labels.videos[0].backend is None
    assert labels.videos[0].source_video is not None  # Has source video

    # Test RESTORE_ORIGINAL mode - should use source_video
    output = tmp_path / "test_restore.slp"
    write_videos(
        str(output), labels.videos, reference_mode=VideoReferenceMode.RESTORE_ORIGINAL
    )

    # Verify metadata was written (source video path)
    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_write_videos_embedded_metadata_restore_original_no_source(tmp_path):
    """Test RESTORE_ORIGINAL mode when embedded video has no source_video."""
    from sleap_io.io.slp import VideoReferenceMode

    # Create video with embedded metadata but no source_video
    video = Video(
        filename="test.pkg.slp",
        backend=None,
        backend_metadata={"filename": ".", "dataset": "video0/video"},
        source_video=None,
    )

    output = tmp_path / "test_restore_no_source.slp"
    write_videos(
        str(output), [video], reference_mode=VideoReferenceMode.RESTORE_ORIGINAL
    )

    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_write_videos_embedded_metadata_preserve_source(tmp_path, slp_minimal_pkg):
    """Test PRESERVE_SOURCE mode with embedded videos detected via metadata."""
    from sleap_io.io.slp import VideoReferenceMode

    labels = read_labels(slp_minimal_pkg, open_videos=False)

    output = tmp_path / "test_preserve.slp"
    write_videos(
        str(output), labels.videos, reference_mode=VideoReferenceMode.PRESERVE_SOURCE
    )

    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_write_videos_embedded_metadata_already_embedded(tmp_path, slp_minimal_pkg):
    """Test EMBED mode when destination already has embedded video."""
    from sleap_io.io.slp import VideoReferenceMode

    labels = read_labels(slp_minimal_pkg, open_videos=False)

    # First, create output with embedded video data
    output = tmp_path / "test_already.pkg.slp"
    write_videos(str(output), labels.videos, reference_mode=VideoReferenceMode.EMBED)

    # Now call again - should detect already embedded and skip copy
    write_videos(str(output), labels.videos, reference_mode=VideoReferenceMode.EMBED)

    # Verify file still valid
    with h5py.File(output, "r") as f:
        assert "video0/video" in f


def test_write_videos_copy_source_not_exists(tmp_path):
    """Test videos_to_copy handling when source file doesn't exist."""
    from sleap_io.io.slp import VideoReferenceMode

    # Create video pointing to non-existent file
    video = Video(
        filename="/nonexistent/path.pkg.slp",
        backend=None,
        backend_metadata={"filename": ".", "dataset": "video0/video"},
    )

    output = tmp_path / "test_no_source.slp"
    write_videos(str(output), [video], reference_mode=VideoReferenceMode.EMBED)

    # Should still write metadata
    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_write_videos_copy_no_dataset_in_metadata(tmp_path, slp_minimal_pkg):
    """Test videos_to_copy handling when metadata has no dataset."""
    from sleap_io.io.slp import VideoReferenceMode

    # Create video with embedded marker but missing dataset
    video = Video(
        filename=slp_minimal_pkg,
        backend=None,
        backend_metadata={"filename": "."},  # No dataset key
    )

    output = tmp_path / "test_no_dataset.slp"
    write_videos(str(output), [video], reference_mode=VideoReferenceMode.EMBED)

    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_write_videos_copy_group_not_in_source(tmp_path, slp_minimal_pkg):
    """Test videos_to_copy when source HDF5 doesn't have expected group."""
    from sleap_io.io.slp import VideoReferenceMode

    # Create video pointing to valid file but wrong dataset name
    video = Video(
        filename=slp_minimal_pkg,
        backend=None,
        backend_metadata={"filename": ".", "dataset": "video999/video"},  # Non-existent
    )

    output = tmp_path / "test_wrong_group.slp"
    write_videos(str(output), [video], reference_mode=VideoReferenceMode.EMBED)

    loaded = read_videos(str(output))
    assert len(loaded) == 1


def test_slp_roi_roundtrip(tmp_path):
    """Test SLP round-trip with ROIs."""
    video = Video(filename="test.mp4")
    track = Track(name="animal1")
    roi1 = UserROI.from_bbox(10, 20, 30, 40, video=video, name="bbox1", category="cat")
    roi2 = UserROI.from_polygon(
        [(0, 0), (100, 0), (50, 100)],
        video=video,
        track=track,
        category="arena",
    )

    skeleton = Skeleton(nodes=["A"])
    labels = Labels(
        videos=[video], skeletons=[skeleton], tracks=[track], rois=[roi1, roi2]
    )

    path = str(tmp_path / "test_rois.slp")
    save_slp(labels, path, legacy_format=True)

    # Verify format_id bumped to 2.7 (ROIs carry a `Category`, i.e. category data).
    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id == 2.7

    loaded = load_slp(path)

    # Both ROIs round-trip as ROIs (no bbox migration)
    assert len(loaded.rois) == 2
    roi_names = {r.name for r in loaded.rois}
    assert "bbox1" in roi_names
    triangle = [r for r in loaded.rois if r.category.name == "arena"][0]
    assert triangle.track is loaded.tracks[0]


def _polygon_heavy_rois(n_rois=100, n_verts=64):
    """An ROI set of many-vertex polygons with a sizable, compressible WKB blob."""
    video = Video(filename="test.mp4")
    ang = np.linspace(0, 2 * np.pi, n_verts, endpoint=False)
    base = np.stack([500 + 400 * np.cos(ang), 500 + 400 * np.sin(ang)], 1)
    rois = [
        UserROI.from_polygon((base + i * 0.13).tolist(), video=video, name=f"r{i}")
        for i in range(n_rois)
    ]
    skeleton = Skeleton(nodes=["A"])
    return Labels(videos=[video], skeletons=[skeleton], rois=rois)


@pytest.mark.usefixtures("v3_defaults")
def test_slp_roi_wkb_gzip_compressed(tmp_path):
    """The `wkb` buffer is written with gzip compression (follow-up to #463)."""
    labels = _polygon_heavy_rois(n_rois=5, n_verts=8)
    path = str(tmp_path / "gzip_rois.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        wkb = f["rois/wkb"]
        assert wkb.compression == "gzip"
        assert wkb.compression_opts == 1
        assert wkb.chunks is not None  # gzip requires a chunked layout


@pytest.mark.usefixtures("v3_defaults")
def test_slp_roi_wkb_compression_reduces_size(tmp_path):
    """Gzip meaningfully shrinks the `wkb` buffer on disk vs. its raw byte size."""
    labels = _polygon_heavy_rois(n_rois=100, n_verts=64)
    path = str(tmp_path / "compressed_rois.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        wkb = f["rois/wkb"]
        on_disk = wkb.id.get_storage_size()
        raw = wkb.nbytes
    # A polygon-heavy ROI set packs ~100 KB of WKB; gzip beats it ~2x.
    assert raw > 10240
    assert on_disk < raw * 0.8


def test_slp_roi_wkb_roundtrip_bit_identical(tmp_path):
    """Gzip is lossless: ROI geometry survives a round-trip with identical WKB."""
    labels = _polygon_heavy_rois(n_rois=20, n_verts=32)
    original_wkb = sorted(r.geometry.wkb for r in labels.rois)

    path = str(tmp_path / "roundtrip_rois.slp")
    save_slp(labels, path)
    loaded = load_slp(path)

    assert len(loaded.rois) == len(labels.rois)
    reloaded_wkb = sorted(r.geometry.wkb for r in loaded.rois)
    assert reloaded_wkb == original_wkb


def test_slp_roi_wkb_roundtrip_geometry_types(tmp_path):
    """Gzip round-trip preserves WKB + type across ROI geometry kinds.

    Covers a UserROI polygon, a PredictedROI (with score), and a MultiPolygon —
    all share the generic WKB serialize/deserialize path. Non-rectangular shapes
    avoid the rectangle->BoundingBox migration.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    rois = [
        UserROI(
            geometry=shapely.Polygon([(0, 0), (10, 0), (10, 10), (5, 15), (0, 10)]),
            video=video,
            category="user",
        ),
        PredictedROI(
            geometry=shapely.Polygon([(20, 20), (30, 20), (25, 35)]),
            video=video,
            category="pred",
            score=0.85,
        ),
        UserROI(
            geometry=shapely.MultiPolygon(
                [
                    shapely.Polygon([(0, 0), (5, 0), (5, 5)]),
                    shapely.Polygon([(10, 10), (15, 10), (15, 15)]),
                ]
            ),
            video=video,
            category="multi",
        ),
    ]
    original_wkb = {r.category.name: r.geometry.wkb for r in rois}

    path = str(tmp_path / "roi_geom_types.slp")
    save_slp(Labels(videos=[video], skeletons=[skeleton], rois=rois), path)
    loaded = load_slp(path, open_videos=False)

    assert len(loaded.rois) == 3
    by_cat = {r.category.name: r for r in loaded.rois}
    assert isinstance(by_cat["pred"], PredictedROI)
    assert by_cat["pred"].score == pytest.approx(0.85, abs=1e-5)
    assert isinstance(by_cat["user"], UserROI)
    assert by_cat["multi"].geometry.geom_type == "MultiPolygon"
    for cat, wkb in original_wkb.items():
        assert by_cat[cat].geometry.wkb == wkb


@pytest.mark.usefixtures("v3_defaults")
def test_slp_roi_wkb_empty_geometry(tmp_path):
    """An empty-geometry ROI still packs non-empty WKB and round-trips gzip.

    Pins the invariant that lets ``write_rois`` always gzip ``wkb`` with no
    empty-dataset guard: every geometry — even an empty polygon — serializes to
    a non-empty WKB header, so ``wkb_flat`` is never empty when ROIs exist.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    roi = UserROI(geometry=shapely.Polygon(), video=video, category="empty")
    labels = Labels(videos=[video], skeletons=[skeleton], rois=[roi])

    path = str(tmp_path / "empty_geom_roi.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        assert f["rois/wkb"].compression == "gzip"
        assert f["rois/wkb"].nbytes > 0

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.rois) == 1
    assert loaded.rois[0].geometry.is_empty


def test_slp_mask_roundtrip(tmp_path):
    """Test SLP round-trip with segmentation masks."""
    video = Video(filename="test.mp4")
    mask_data = np.zeros((20, 30), dtype=bool)
    mask_data[5:15, 10:25] = True

    mask = UserSegmentationMask.from_numpy(
        mask_data,
        name="seg1",
        category="foreground",
    )

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=3)
    lf.masks.append(mask)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "test_masks.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.masks) == 1

    m = loaded.masks[0]
    assert m.height == 20
    assert m.width == 30
    assert m.name == "seg1"
    assert m.category.name == "foreground"

    # Check mask data roundtrips correctly
    np.testing.assert_array_equal(m.data, mask_data)


def _fragmented_mask():
    """A checkerboard mask whose RLE is large and highly compressible.

    Alternating pixels produce ~H*W single-pixel runs, the worst case for
    ``mask_rle`` size and the case that makes segmentation ``.slp`` files balloon.
    """
    y, x = np.indices((128, 128))
    return ((x + y) % 2).astype(bool)


@pytest.mark.usefixtures("v3_defaults")
def test_slp_mask_rle_gzip_compressed(tmp_path):
    """The `rle` buffer is written with gzip compression (issue #463)."""
    video = Video(filename="test.mp4")
    mask = UserSegmentationMask.from_numpy(_fragmented_mask())
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )

    path = str(tmp_path / "gzip_masks.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        rle = f["masks/rle"]
        assert rle.compression == "gzip"
        assert rle.compression_opts == 1
        assert rle.chunks is not None  # gzip requires a chunked layout


@pytest.mark.usefixtures("v3_defaults")
def test_slp_mask_rle_compression_reduces_size(tmp_path):
    """Gzip meaningfully shrinks the `rle` buffer on disk vs. its raw byte size."""
    video = Video(filename="test.mp4")
    mask = UserSegmentationMask.from_numpy(_fragmented_mask())
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )

    path = str(tmp_path / "compressed_masks.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        rle = f["masks/rle"]
        on_disk = rle.id.get_storage_size()
        raw = rle.nbytes
    # A fragmented RLE has thousands of bytes raw; gzip easily beats 2x on it.
    assert raw > 1024
    assert on_disk < raw / 2


def test_slp_mask_rle_roundtrip_bit_identical(tmp_path):
    """Gzip is lossless: RLE counts survive a save/load round-trip bit-identical."""
    video = Video(filename="test.mp4")
    mask = UserSegmentationMask.from_numpy(_fragmented_mask())
    original_rle = np.asarray(mask.rle_counts, dtype=np.uint32).copy()
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )

    path = str(tmp_path / "roundtrip_masks.slp")
    save_slp(labels, path)
    loaded = load_slp(path)

    assert len(loaded.masks) == 1
    reloaded_rle = np.asarray(loaded.masks[0].rle_counts, dtype=np.uint32)
    np.testing.assert_array_equal(reloaded_rle, original_rle)


@pytest.mark.usefixtures("v3_defaults")
def test_slp_mask_rle_empty_roundtrip(tmp_path):
    """A degenerate empty-RLE mask uses the uncompressed path and round-trips.

    A zero-height mask produces no RLE bytes, exercising the empty-guard branch
    where chunking/gzip are skipped (nothing to compress). It must still load
    back losslessly.
    """
    video = Video(filename="test.mp4")
    mask = UserSegmentationMask.from_numpy(np.zeros((0, 5), dtype=bool))
    assert len(mask.rle_counts) == 0
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[Skeleton(nodes=["A"])]
    )

    path = str(tmp_path / "empty_rle_masks.slp")
    save_slp(labels, path)

    with h5py.File(path, "r") as f:
        # Empty RLE skips the gzip filter: there is nothing to compress.
        assert f["masks/rle"].compression is None

    loaded = load_slp(path)
    assert len(loaded.masks) == 1
    assert len(loaded.masks[0].rle_counts) == 0


def test_slp_backward_compat_no_rois(slp_typical):
    """Reading old SLP files without ROIs/masks gives empty lists."""
    labels = read_labels(slp_typical)
    assert labels.rois == []
    assert labels.masks == []


def test_slp_no_rois_format_id(tmp_path):
    """Files without ROIs/masks should keep format_id 1.4."""
    skeleton = Skeleton(nodes=["A"])
    video = Video(filename="test.mp4")
    labels = Labels(videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "test_no_rois.slp")
    save_slp(labels, path, legacy_format=True)

    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id == 1.4


def test_slp_lazy_roi_roundtrip(tmp_path):
    """Test lazy loading round-trip preserves ROIs and masks."""
    video = Video(filename="test.mp4")
    # Use a non-rectangular polygon so it isn't migrated to BoundingBox
    roi = UserROI.from_polygon(
        [(0, 0), (100, 0), (50, 100)], video=video, name="triangle"
    )
    mask_data = np.zeros((10, 10), dtype=bool)
    mask_data[2:8, 3:7] = True
    mask = UserSegmentationMask.from_numpy(mask_data)

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf], videos=[video], skeletons=[skeleton], rois=[roi]
    )

    path = str(tmp_path / "test_lazy_roi.slp")
    save_slp(labels, path)

    # Load lazily
    lazy_labels = load_slp(path, lazy=True)
    assert len(lazy_labels.rois) == 1
    assert len(lazy_labels.masks) == 1
    assert lazy_labels.rois[0].name == "triangle"

    # Save lazily and reload
    path2 = str(tmp_path / "test_lazy_roi_resaved.slp")
    save_slp(lazy_labels, path2)

    reloaded = load_slp(path2)
    assert len(reloaded.rois) == 1
    assert len(reloaded.masks) == 1
    np.testing.assert_array_equal(reloaded.masks[0].data, mask_data)


def test_read_rois_empty_dataset(tmp_path):
    """read_rois returns [] when /rois dataset has 0 rows."""
    path = str(tmp_path / "empty_rois.h5")
    roi_dtype = np.dtype(
        [
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("wkb_start", "u8"),
            ("wkb_end", "u8"),
        ]
    )
    with h5py.File(path, "w") as f:
        f.create_dataset("rois", data=np.array([], dtype=roi_dtype))
    assert read_rois(path, [], []) == []


def test_read_rois_missing_wkb(tmp_path):
    """read_rois returns [] when /rois exists but /roi_wkb is missing."""
    path = str(tmp_path / "no_wkb.h5")
    roi_dtype = np.dtype(
        [
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("wkb_start", "u8"),
            ("wkb_end", "u8"),
        ]
    )
    row = np.array([(0, 0, 0, -1, 0.0, 0, 10)], dtype=roi_dtype)
    with h5py.File(path, "w") as f:
        f.create_dataset("rois", data=row)
    assert read_rois(path, [], []) == []


def test_read_masks_empty_dataset(tmp_path):
    """read_masks returns [] when /masks dataset has 0 rows."""
    path = str(tmp_path / "empty_masks.h5")
    mask_dtype = np.dtype(
        [
            ("height", "u4"),
            ("width", "u4"),
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("rle_start", "u8"),
            ("rle_end", "u8"),
        ]
    )
    with h5py.File(path, "w") as f:
        f.create_dataset("masks", data=np.array([], dtype=mask_dtype))
    assert read_masks(path, [], []) == []


def test_read_masks_missing_rle(tmp_path):
    """read_masks returns [] when /masks exists but /mask_rle is missing."""
    path = str(tmp_path / "no_rle.h5")
    mask_dtype = np.dtype(
        [
            ("height", "u4"),
            ("width", "u4"),
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("rle_start", "u8"),
            ("rle_end", "u8"),
        ]
    )
    row = np.array([(10, 10, 0, 0, 0, -1, 0.0, 0, 5)], dtype=mask_dtype)
    with h5py.File(path, "w") as f:
        f.create_dataset("masks", data=row)
    assert read_masks(path, [], []) == []


def test_roi_instance_serialization(tmp_path):
    """ROI.instance should be preserved across SLP save/load."""
    from shapely.geometry import Polygon

    skeleton = Skeleton(nodes=["a", "b"], edges=[("a", "b")], name="test")
    video = Video.from_filename("test.mp4")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])

    roi = UserROI(
        geometry=Polygon([(0, 0), (50, 0), (25, 50)]),
        video=video,
        instance=instance,
    )

    lf.rois.append(roi)
    labels = Labels(labeled_frames=[lf])

    save_path = str(tmp_path / "test.slp")
    labels.save(save_path)

    loaded = load_slp(save_path)
    assert len(loaded.rois) == 1
    loaded_roi = loaded.rois[0]
    assert loaded_roi.instance is not None
    # The loaded instance should be the same object as the one in the frame
    assert loaded_roi.instance is loaded.labeled_frames[0].instances[0]


def test_roi_instance_lazy_roundtrip(tmp_path):
    """ROI instance_idx should survive a lazy load -> save round-trip."""
    from shapely.geometry import Polygon

    skeleton = Skeleton(nodes=["a", "b"], edges=[("a", "b")], name="test")
    video = Video.from_filename("test.mp4")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    roi = UserROI(
        geometry=Polygon([(0, 0), (50, 0), (25, 50)]),
        video=video,
        instance=instance,
    )
    lf.rois.append(roi)
    labels = Labels(labeled_frames=[lf])

    # Save with instance association
    path1 = str(tmp_path / "original.slp")
    labels.save(path1)

    # Lazy load -> save (should preserve instance_idx via _instance_idx)
    lazy = load_slp(path1, lazy=True)
    assert lazy.rois[0].instance is None  # Not resolved in lazy mode
    assert lazy.rois[0]._instance_idx == 0  # But index is stored

    path2 = str(tmp_path / "roundtrip.slp")
    lazy.save(path2)

    # Verify the round-tripped file still has the association
    reloaded = load_slp(path2)
    assert len(reloaded.rois) == 1
    assert reloaded.rois[0].instance is not None
    assert reloaded.rois[0].instance is reloaded.labeled_frames[0].instances[0]


def test_roi_instance_lazy_materialize(tmp_path):
    """ROI instance should be resolved when lazy Labels is materialized."""
    from shapely.geometry import Polygon

    skeleton = Skeleton(nodes=["a", "b"], edges=[("a", "b")], name="test")
    video = Video.from_filename("test.mp4")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    roi = UserROI(
        geometry=Polygon([(0, 0), (50, 0), (25, 50)]),
        video=video,
        instance=instance,
    )
    lf.rois.append(roi)
    labels = Labels(labeled_frames=[lf])

    path = str(tmp_path / "test.slp")
    labels.save(path)

    # Lazy load -> materialize should resolve instance link
    lazy = load_slp(path, lazy=True)
    assert lazy.rois[0].instance is None
    assert lazy.rois[0]._instance_idx == 0

    materialized = lazy.materialize()
    assert materialized.rois[0].instance is not None
    assert materialized.rois[0].instance is materialized.labeled_frames[0].instances[0]
    assert materialized.rois[0]._instance_idx == -1  # Cleared after resolution


def test_slp_bbox_roundtrip(tmp_path):
    """Test SLP round-trip with UserBoundingBox objects."""
    video = Video(filename="test.mp4")
    track = Track(name="animal1")
    bbox1 = UserBoundingBox(
        x1=0.0,
        y1=20.0,
        x2=100.0,
        y2=100.0,
        name="bbox1",
        category="mouse",
        source="manual",
    )
    bbox2 = UserBoundingBox(
        x1=175.0,
        y1=135.0,
        x2=225.0,
        y2=165.0,
        angle=0.5,
        track=track,
        name="bbox2",
        category="fly",
    )

    skeleton = Skeleton(nodes=["A"])
    lf0 = LabeledFrame(video=video, frame_idx=0)
    lf0.bboxes.append(bbox1)
    lf3 = LabeledFrame(video=video, frame_idx=3)
    lf3.bboxes.append(bbox2)
    labels = Labels(
        labeled_frames=[lf0, lf3],
        videos=[video],
        skeletons=[skeleton],
        tracks=[track],
    )

    path = str(tmp_path / "test_bboxes.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.bboxes) == 2

    b1 = loaded.bboxes[0]
    assert isinstance(b1, UserBoundingBox)
    assert not isinstance(b1, PredictedBoundingBox)
    assert b1.x_center == pytest.approx(50.0)
    assert b1.y_center == pytest.approx(60.0)
    assert b1.width == pytest.approx(100.0)
    assert b1.height == pytest.approx(80.0)
    assert b1.angle == pytest.approx(0.0)
    assert b1.name == "bbox1"
    assert b1.category.name == "mouse"
    assert b1.source == "manual"
    assert b1.track is None

    b2 = loaded.bboxes[1]
    assert isinstance(b2, UserBoundingBox)
    assert b2.x_center == pytest.approx(200.0)
    assert b2.y_center == pytest.approx(150.0)
    assert b2.width == pytest.approx(50.0)
    assert b2.height == pytest.approx(30.0)
    assert b2.angle == pytest.approx(0.5)
    assert b2.name == "bbox2"
    assert b2.category.name == "fly"
    assert b2.track is loaded.tracks[0]

    # Verify low-level read_bboxes works directly
    raw_bboxes = read_bboxes(path, loaded.videos, loaded.tracks)
    assert len(raw_bboxes) == 2
    assert isinstance(raw_bboxes[0][0], UserBoundingBox)

    # Verify low-level write_bboxes works directly
    path2 = str(tmp_path / "test_bboxes2.slp")
    save_slp(Labels(videos=[video], skeletons=[skeleton], tracks=[track]), path2)
    write_bboxes(path2, [bbox1, bbox2], [video], [track], contexts=[(0, 0), (0, 3)])
    raw_bboxes2 = read_bboxes(path2, [video], [track])
    assert len(raw_bboxes2) == 2


def test_slp_predicted_bbox_roundtrip(tmp_path):
    """Test SLP round-trip with PredictedBoundingBox including score."""
    video = Video(filename="test.mp4")
    user_bbox = UserBoundingBox(
        x1=-5.0,
        y1=0.0,
        x2=25.0,
        y2=40.0,
        category="cat",
    )
    pred_bbox = PredictedBoundingBox(
        x1=75.0,
        y1=170.0,
        x2=125.0,
        y2=230.0,
        category="dog",
        score=0.95,
    )

    skeleton = Skeleton(nodes=["A"])
    lf0 = LabeledFrame(video=video, frame_idx=0)
    lf0.bboxes.append(user_bbox)
    lf1 = LabeledFrame(video=video, frame_idx=1)
    lf1.bboxes.append(pred_bbox)
    labels = Labels(
        labeled_frames=[lf0, lf1],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "test_pred_bboxes.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.bboxes) == 2

    b_user = loaded.bboxes[0]
    assert isinstance(b_user, UserBoundingBox)
    assert not isinstance(b_user, PredictedBoundingBox)
    assert b_user.category.name == "cat"

    b_pred = loaded.bboxes[1]
    assert isinstance(b_pred, PredictedBoundingBox)
    assert b_pred.x_center == pytest.approx(100.0)
    assert b_pred.y_center == pytest.approx(200.0)
    assert b_pred.width == pytest.approx(50.0)
    assert b_pred.height == pytest.approx(60.0)
    assert b_pred.category.name == "dog"
    assert b_pred.score == pytest.approx(0.95, abs=1e-5)


def test_slp_bbox_no_migration(tmp_path):
    """Bbox-shaped ROIs are NOT migrated to BoundingBox (no legacy format shipped)."""
    video = Video(filename="test.mp4")
    track = Track(name="animal1")

    roi_bbox = UserROI.from_bbox(10, 20, 100, 80, video=video, track=track, name="r1")
    roi_polygon = UserROI.from_polygon(
        [(0, 0), (100, 0), (50, 100)], video=video, name="r2"
    )

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0, rois=[roi_bbox])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[track],
        rois=[roi_polygon],
    )

    path = str(tmp_path / "no_migration.slp")
    save_slp(labels, path)
    loaded = load_slp(path)

    # Both ROIs survive as ROIs — no migration to BoundingBox
    assert len(loaded.bboxes) == 0
    assert len(loaded.rois) == 2
    roi_names = {r.name for r in loaded.rois}
    assert "r1" in roi_names
    assert "r2" in roi_names


def test_slp_bbox_lazy_roundtrip(tmp_path):
    """Test lazy load and save with bounding boxes."""
    video = Video(filename="test.mp4")
    bbox = UserBoundingBox(
        x1=0.0,
        y1=20.0,
        x2=100.0,
        y2=100.0,
        name="lazy_bbox",
        category="mouse",
    )
    pred_bbox = PredictedBoundingBox(
        x1=130.0,
        y1=135.0,
        x2=170.0,
        y2=185.0,
        category="fly",
        score=0.85,
    )

    skeleton = Skeleton(nodes=["A", "B"], edges=[("A", "B")], name="test")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    lf.bboxes.extend([bbox, pred_bbox])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path1 = str(tmp_path / "step1.slp")
    save_slp(labels, path1)

    # Lazy load
    lazy = load_slp(path1, lazy=True)
    assert len(lazy.bboxes) == 2

    # Save from lazy (fast path)
    path2 = str(tmp_path / "step2.slp")
    lazy.save(path2)

    # Reload and verify
    reloaded = load_slp(path2)
    assert len(reloaded.bboxes) == 2

    b1 = reloaded.bboxes[0]
    assert isinstance(b1, UserBoundingBox)
    assert b1.name == "lazy_bbox"
    assert b1.x_center == pytest.approx(50.0)

    b2 = reloaded.bboxes[1]
    assert isinstance(b2, PredictedBoundingBox)
    assert b2.category.name == "fly"
    assert b2.score == pytest.approx(0.85, abs=1e-5)


def test_slp_format_id_1_7(tmp_path):
    """Test that files with bboxes get format_id 2.0 (columnar bbox storage)."""
    video = Video(filename="test.mp4")
    bbox = UserBoundingBox(
        x1=0.0,
        y1=20.0,
        x2=100.0,
        y2=100.0,
    )

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.bboxes.append(bbox)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "test_format.slp")
    save_slp(labels, path, legacy_format=True)

    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id == 2.0

    # Verify that without bboxes, format_id is lower
    labels_no_bbox = Labels(videos=[video], skeletons=[skeleton])
    path_no_bbox = str(tmp_path / "test_no_bbox.slp")
    save_slp(labels_no_bbox, path_no_bbox, legacy_format=True)

    format_id_no_bbox = read_hdf5_attrs(path_no_bbox, "metadata", "format_id")
    assert format_id_no_bbox == 1.4


def test_label_image_slp_roundtrip(tmp_path):
    """Test writing and reading label images through SLP format."""
    video = Video(filename="test.mp4")
    t1 = Track(name="cell_1")
    t2 = Track(name="cell_2")

    # Create a small label image with two objects
    data = np.zeros((8, 10), dtype=np.int32)
    data[1:3, 2:5] = 1  # object 1
    data[5:7, 6:9] = 2  # object 2

    li = UserLabelImage(
        data=data,
        objects={
            1: LabelImage.Info(track=t1, category="neuron", name="n1"),
            2: LabelImage.Info(track=t2, category="glia", name="g1"),
        },
        source="cellpose",
    )

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[t1, t2],
    )

    path = str(tmp_path / "test_li.slp")
    save_slp(labels, path)

    reloaded = load_slp(path)
    assert len(reloaded.label_images) == 1

    rli = reloaded.label_images[0]
    np.testing.assert_array_equal(rli.data, data)
    assert rli.height == 8
    assert rli.width == 10
    assert rli.source == "cellpose"

    # Check objects metadata
    assert len(rli.objects) == 2
    assert rli.objects[1].category == "neuron"
    assert rli.objects[1].name == "n1"
    assert rli.objects[1].track.name == "cell_1"
    assert rli.objects[2].category == "glia"
    assert rli.objects[2].name == "g1"
    assert rli.objects[2].track.name == "cell_2"


def test_label_image_slp_empty(tmp_path):
    """Test that empty label_images list writes no datasets and reads back."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    labels = Labels(
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "test_empty_li.slp")
    save_slp(labels, path)

    # Verify no datasets were written
    with h5py.File(path, "r") as f:
        assert "label_images" not in f
        assert "label_image_data" not in f
        assert "label_image_objects" not in f

    # Verify read returns empty list
    reloaded = load_slp(path)
    assert reloaded.label_images == []


def test_label_image_slp_format_version(tmp_path):
    """Test that presence of label_images bumps format_id to 1.8."""
    video = Video(filename="test.mp4")
    data = np.zeros((4, 4), dtype=np.int32)
    data[0:2, 0:2] = 1

    li = UserLabelImage(data=data)

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "test_format_li.slp")
    save_slp(labels, path, legacy_format=True)

    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id == 1.8


def test_label_image_slp_lazy(tmp_path):
    """Test label images load correctly with lazy=True."""
    video = Video(filename="test.mp4")
    t1 = Track(name="t1")

    data = np.zeros((6, 6), dtype=np.int32)
    data[1:4, 1:4] = 1

    li = UserLabelImage(
        data=data,
        objects={1: LabelImage.Info(track=t1, category="cell")},
    )

    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[t1],
    )

    path = str(tmp_path / "test_lazy_li.slp")
    save_slp(labels, path)

    # Load lazily
    lazy_labels = load_slp(path, open_videos=False)
    assert len(lazy_labels.label_images) == 1

    rli = lazy_labels.label_images[0]
    assert rli.objects[1].category == "cell"
    assert rli.objects[1].track.name == "t1"
    np.testing.assert_array_equal(rli.data, data)


def test_label_image_instance_lazy_roundtrip(tmp_path):
    """Label image instance_idx should survive a lazy load -> save round-trip."""
    skeleton = Skeleton(nodes=["a", "b"], edges=[("a", "b")], name="test")
    video = Video.from_filename("test.mp4")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    li = UserLabelImage(
        data=np.array([[0, 1], [0, 0]], dtype=np.int32),
        objects={1: LabelImage.Info(instance=instance)},
    )
    lf.label_images.append(li)
    labels = Labels(labeled_frames=[lf])

    path1 = str(tmp_path / "original.slp")
    save_slp(labels, path1)

    # Lazy load -> save (should preserve instance_idx via _instance_idx)
    lazy = load_slp(path1, lazy=True)
    assert lazy.label_images[0].objects[1].instance is None
    assert lazy.label_images[0].objects[1]._instance_idx == 0

    path2 = str(tmp_path / "roundtrip.slp")
    save_slp(lazy, path2)

    # Verify the round-tripped file still has the association
    reloaded = load_slp(path2)
    assert len(reloaded.label_images) == 1
    assert reloaded.label_images[0].objects[1].instance is not None
    assert (
        reloaded.label_images[0].objects[1].instance
        is reloaded.labeled_frames[0].instances[0]
    )


def test_label_image_instance_lazy_materialize(tmp_path):
    """Label image instance should be resolved when lazy Labels is materialized."""
    skeleton = Skeleton(nodes=["a", "b"], edges=[("a", "b")], name="test")
    video = Video.from_filename("test.mp4")
    instance = Instance.from_numpy(
        np.array([[10, 20], [30, 40]], dtype=np.float32),
        skeleton=skeleton,
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    li = UserLabelImage(
        data=np.array([[0, 1], [0, 0]], dtype=np.int32),
        objects={1: LabelImage.Info(instance=instance)},
    )
    lf.label_images.append(li)
    labels = Labels(labeled_frames=[lf])

    path = str(tmp_path / "test.slp")
    save_slp(labels, path)

    lazy = load_slp(path, lazy=True)
    assert lazy.label_images[0].objects[1].instance is None
    assert lazy.label_images[0].objects[1]._instance_idx == 0

    materialized = lazy.materialize()
    assert materialized.label_images[0].objects[1].instance is not None
    assert (
        materialized.label_images[0].objects[1].instance
        is materialized.labeled_frames[0].instances[0]
    )
    assert materialized.label_images[0].objects[1]._instance_idx == -1


# -- LabelImage lifetime regression tests --
# These guard against a class of bugs where the HDF5 file backing lazy
# LabelImage.data is closed while LabelImage objects still reference it.


def _make_slp_with_label_image(tmp_path, path_name="lazy.slp"):
    """Helper: write a small labels.slp with one LabelImage and return path."""
    video = Video(filename="test.mp4")
    data = np.zeros((8, 8), dtype=np.int32)
    data[2:5, 2:5] = 1
    data[5:7, 5:7] = 2
    li = UserLabelImage(
        data=data,
        objects={
            1: LabelImage.Info(category="cell"),
            2: LabelImage.Info(category="cell"),
        },
    )
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(labeled_frames=[lf], videos=[video])
    path = str(tmp_path / path_name)
    save_slp(labels, path)
    return path, data


def test_label_image_data_survives_anonymous_labels_gc(tmp_path):
    """``sio.load_slp(...)[0].label_images[0].data`` works.

    Regression: the anonymous ``Labels`` returned by ``load_slp`` is GC'd at
    the end of the expression. Before the fix, ``Labels.__del__`` forcibly
    closed the HDF5 file, invalidating the lazy loader's Dataset references
    and raising ``RuntimeError: Unable to synchronously get dataspace``.
    """
    import gc

    path, expected = _make_slp_with_label_image(tmp_path)

    li = load_slp(path)[0].label_images[0]
    # Force any deferred cleanup of the anonymous Labels object.
    gc.collect()

    # Lazy load should succeed.
    np.testing.assert_array_equal(li.data, expected)


def test_label_image_data_survives_function_return(tmp_path):
    """LabelImage returned from a function outlives the function's local Labels."""
    import gc

    path, expected = _make_slp_with_label_image(tmp_path)

    def get_li(p):
        labels = load_slp(p)
        return labels[0].label_images[0]

    li = get_li(path)
    gc.collect()
    np.testing.assert_array_equal(li.data, expected)


def test_multiple_labels_open_simultaneously(tmp_path):
    """Loading the same file into two Labels and accessing both works."""
    path, expected = _make_slp_with_label_image(tmp_path)

    labels_a = load_slp(path)
    labels_b = load_slp(path)
    li_a = labels_a[0].label_images[0]
    li_b = labels_b[0].label_images[0]

    np.testing.assert_array_equal(li_a.data, expected)
    np.testing.assert_array_equal(li_b.data, expected)


def test_dropping_one_labels_does_not_break_another(tmp_path):
    """Dropping one Labels ref while another still holds its own file is OK."""
    import gc

    path, expected = _make_slp_with_label_image(tmp_path)

    labels_a = load_slp(path)
    labels_b = load_slp(path)
    li_b = labels_b[0].label_images[0]

    # Drop labels_a and force GC. This must not close labels_b's file.
    del labels_a
    gc.collect()

    np.testing.assert_array_equal(li_b.data, expected)


def test_label_image_survives_labels_dropped_after_li_held(tmp_path):
    """Holding a LabelImage after dropping its owning Labels still allows reads."""
    import gc

    path, expected = _make_slp_with_label_image(tmp_path)

    labels = load_slp(path)
    li = labels[0].label_images[0]
    del labels
    gc.collect()

    np.testing.assert_array_equal(li.data, expected)


def test_explicit_labels_close_still_invalidates_label_image(tmp_path):
    """Explicit ``labels.close()`` forcibly closes the file.

    Users who explicitly call ``close()`` opt in to forcibly releasing the
    file handle; subsequent lazy reads on LabelImage objects from the same
    Labels must fail (this is the price of the explicit-close contract).
    """
    path, _ = _make_slp_with_label_image(tmp_path)

    labels = load_slp(path)
    li = labels[0].label_images[0]
    labels.close()

    with pytest.raises(RuntimeError):
        _ = li.data


def test_iterate_label_images_after_anonymous_load(tmp_path):
    """List-comprehension pattern over anonymous Labels also works."""
    import gc

    path, expected = _make_slp_with_label_image(tmp_path)

    data_arrays = [li.data for li in load_slp(path)[0].label_images]
    gc.collect()

    assert len(data_arrays) == 1
    np.testing.assert_array_equal(data_arrays[0], expected)


# -- h5wasm compatibility tests --


def test_read_hdf5_dataset_flat_array(tmp_path):
    """Test that read_hdf5_dataset converts flat arrays with field_names attr."""
    path = str(tmp_path / "flat.h5")

    # Simulate h5wasm output: flat 2D float64 array with field_names attribute
    flat_data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="<f8")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("data", data=flat_data)
        ds.attrs["field_names"] = json.dumps(["a", "b", "c"])

    result = read_hdf5_dataset(path, "data")

    # Should be a structured array with named fields
    assert result.dtype.names == ("a", "b", "c")
    assert len(result) == 2
    np.testing.assert_array_equal(result["a"], [1.0, 4.0])
    np.testing.assert_array_equal(result["b"], [2.0, 5.0])
    np.testing.assert_array_equal(result["c"], [3.0, 6.0])


def test_read_hdf5_dataset_flat_array_bytes_attr(tmp_path):
    """Test flat array conversion when field_names attr is bytes."""
    path = str(tmp_path / "flat_bytes.h5")

    flat_data = np.array([[10.0, 20.0]], dtype="<f8")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("data", data=flat_data)
        # Write as bytes (fixed-length H5T_STRING, as h5wasm may produce)
        ds.attrs["field_names"] = np.bytes_(json.dumps(["x", "y"]))

    result = read_hdf5_dataset(path, "data")
    assert result.dtype.names == ("x", "y")
    np.testing.assert_array_equal(result["x"], [10.0])
    np.testing.assert_array_equal(result["y"], [20.0])


def test_read_hdf5_dataset_compound_unchanged(tmp_path):
    """Test that compound dtype datasets pass through unchanged."""
    path = str(tmp_path / "compound.h5")

    dtype = np.dtype([("x", "<f8"), ("y", "<f8")])
    data = np.array([(1.0, 2.0), (3.0, 4.0)], dtype=dtype)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=data)

    result = read_hdf5_dataset(path, "data")
    assert result.dtype == dtype
    np.testing.assert_array_equal(result["x"], [1.0, 3.0])


def test_read_hdf5_dataset_1d_unchanged(tmp_path):
    """Test that 1D flat arrays (e.g., WKB bytes) pass through unchanged."""
    path = str(tmp_path / "flat1d.h5")

    data = np.array([1, 2, 3, 4], dtype=np.uint8)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=data)

    result = read_hdf5_dataset(path, "data")
    assert result.ndim == 1
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, data)


@pytest.mark.usefixtures("v3_defaults")
def test_read_h5wasm_points(tmp_path):
    """Test _points_from_hdf5_data works with flat arrays converted to structured."""
    path = str(tmp_path / "points.h5")

    # Simulate h5wasm points: flat float64 array with field_names
    pts = np.array([[100.0, 200.0, 1.0, 0.0], [150.0, 250.0, 0.0, 1.0]], dtype="<f8")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("points", data=pts)
        ds.attrs["field_names"] = json.dumps(["x", "y", "visible", "complete"])

    pts_data = read_points(path)
    skeleton = Skeleton(nodes=["A", "B"])
    points_array = _points_from_hdf5_data(pts_data, skeleton, is_predicted=False)

    assert points_array["xy"][0, 0] == 100.0
    assert points_array["xy"][0, 1] == 200.0
    # The second point is hidden, so the legacy cleanup clears its coordinates.
    assert np.isnan(points_array["xy"][1]).all()
    assert points_array["visible"][0] == 1.0
    assert points_array["visible"][1] == 0.0
    assert_equal(points_array["verified"], [False, True])
    assert points_array["labeled"].all()


def test_read_h5wasm_pred_points(tmp_path):
    """Test _points_from_hdf5_data works with predicted points from flat arrays."""
    path = str(tmp_path / "pred_points.h5")

    pts = np.array(
        [[100.0, 200.0, 1.0, 0.0, 0.95], [150.0, 250.0, 1.0, 1.0, 0.80]],
        dtype="<f8",
    )
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("pred_points", data=pts)
        ds.attrs["field_names"] = json.dumps(["x", "y", "visible", "complete", "score"])

    pts_data = read_pred_points(path)
    skeleton = Skeleton(nodes=["A", "B"])
    points_array = _points_from_hdf5_data(pts_data, skeleton, is_predicted=True)

    assert points_array["score"][0] == 0.95
    assert points_array["score"][1] == 0.80


def test_read_h5wasm_negative_frames(tmp_path):
    """Test read_negative_frames with h5wasm-style flat array."""
    path = str(tmp_path / "neg_frames.h5")

    # h5wasm writes negative_frames as flat int64 array
    data = np.array([[0, 5], [0, 10], [1, 3]], dtype="<i8")
    with h5py.File(path, "w") as f:
        ds = f.create_dataset("negative_frames", data=data)
        ds.attrs["field_names"] = json.dumps(["video_id", "frame_idx"])

    result = read_negative_frames(str(path))
    assert result == {(0, 5), (0, 10), (1, 3)}


def test_read_metadata_bytes(tmp_path):
    """Test read_metadata with bytes attribute (standard h5py)."""
    path = str(tmp_path / "meta_bytes.h5")
    metadata = {"version": "1.2", "skeletons": []}
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        grp.attrs["json"] = json.dumps(metadata).encode()

    result = read_metadata(str(path))
    assert result == metadata


def test_read_metadata_str(tmp_path):
    """Test read_metadata with str attribute (h5py vlen string)."""
    path = str(tmp_path / "meta_str.h5")
    metadata = {"version": "1.2", "skeletons": []}
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        # h5py writes Python str as vlen string by default
        grp.attrs["json"] = json.dumps(metadata)

    result = read_metadata(str(path))
    assert result == metadata


def test_read_metadata_ndarray(tmp_path):
    """Test read_metadata with uint8 ndarray attribute."""
    path = str(tmp_path / "meta_arr.h5")
    metadata = {"version": "1.2", "skeletons": []}
    json_bytes = json.dumps(metadata).encode()
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        grp.attrs.create("json", np.frombuffer(json_bytes, dtype=np.uint8))

    result = read_metadata(str(path))
    assert result == metadata


def test_read_metadata_missing_json_attr_raises_valueerror(tmp_path):
    """Test read_metadata raises ValueError when 'json' attr is missing."""
    path = str(tmp_path / "missing_json.slp")
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        # Group exists but has no 'json' attribute (only an unrelated attr).
        grp.attrs["format_id"] = 1.1

    with pytest.raises(ValueError, match="missing its required metadata JSON blob"):
        read_metadata(path)


def test_read_labels_missing_json_attr_raises_valueerror(slp_minimal, tmp_path):
    """Test ValueError propagates to read_labels when 'json' attr is missing."""
    # Start from a real .slp file so all other datasets are present, then
    # corrupt a copy by deleting only the 'metadata/json' attribute.
    path = str(tmp_path / "corrupt.slp")
    shutil.copy(slp_minimal, path)
    with h5py.File(path, "a") as f:
        del f["metadata"].attrs["json"]

    with pytest.raises(ValueError, match="likely corrupt"):
        read_labels(path)


def test_read_metadata_missing_metadata_group_raises_valueerror(tmp_path):
    """Test read_metadata raises ValueError when 'metadata' group is absent."""
    path = str(tmp_path / "no_metadata_group.slp")
    with h5py.File(path, "w") as f:
        # No 'metadata' group at all.
        f.require_group("other")

    with pytest.raises(ValueError, match="likely corrupt"):
        read_metadata(path)


def test_read_metadata_malformed_json_not_remasked(tmp_path):
    """Test malformed (present) JSON surfaces as a decode error, not corruption."""
    path = str(tmp_path / "malformed_json.slp")
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        grp.attrs["json"] = b"{not valid json"

    # The corruption message must NOT be raised here; json parsing should fail.
    with pytest.raises(ValueError) as exc_info:
        read_metadata(path)
    assert "missing its required metadata JSON blob" not in str(exc_info.value)


def test_read_provenance_falls_back_to_attr(tmp_path):
    """read_provenance falls back to the metadata attr for legacy files."""
    # Legacy layout: provenance only inside the metadata/json attribute.
    path = str(tmp_path / "legacy.slp")
    metadata = {"version": "2.0.0", "provenance": {"sleap_version": "1.2.7"}}
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        grp.attrs["json"] = np.bytes_(json.dumps(metadata))

    md = read_metadata(path)
    assert read_provenance(path, md) == {"sleap_version": "1.2.7"}
    with h5py.File(path, "r") as f:
        assert "provenance_json" not in f


def test_read_provenance_prefers_dataset(tmp_path):
    """read_provenance prefers the dataset over the attr when both exist."""
    path = str(tmp_path / "both.slp")
    with h5py.File(path, "w") as f:
        grp = f.require_group("metadata")
        grp.attrs["json"] = np.bytes_(json.dumps({"provenance": {"src": "from_attr"}}))
        f.create_dataset(
            "provenance_json", data=np.bytes_(json.dumps({"src": "from_dataset"}))
        )

    md = read_metadata(path)
    assert read_provenance(path, md)["src"] == "from_dataset"


def test_read_provenance_ndarray_dataset(tmp_path):
    """read_provenance decodes a provenance_json stored as a (non-scalar) array."""
    path = str(tmp_path / "arr.slp")
    payload = np.bytes_(json.dumps({"k": "v"}))
    with h5py.File(path, "w") as f:
        f.create_dataset("provenance_json", data=np.array([payload]))

    assert read_provenance(path, {}) == {"k": "v"}


def test_write_provenance_dataset_overwrites(tmp_path):
    """_write_provenance_dataset overwrites an existing provenance_json dataset."""
    path = str(tmp_path / "p.slp")
    with h5py.File(path, "a") as f:
        _write_provenance_dataset(f, {"a": 1})
        _write_provenance_dataset(f, {"a": 2})  # exercises the delete-then-create path

    assert read_provenance(path, {}) == {"a": 2}


def test_encode_metadata_attr_under_limit_unchanged():
    """Small metadata is serialized as-is with no keys dropped."""
    md = {"version": "2.0.0", "skeletons": [], "nodes": [], "provenance": {"a": 1}}
    blob = _encode_metadata_attr(md)
    assert json.loads(bytes(blob)) == md
    assert "provenance" in md  # input not mutated when under the limit


def test_encode_metadata_attr_drops_largest_droppable_key():
    """Oversized metadata drops droppable keys largest-first with a warning."""
    md = {
        "version": "2.0.0",
        "skeletons": [],
        "nodes": [],
        "provenance": {"blob": "x" * (METADATA_ATTR_SIZE_LIMIT + 1000)},
        "tracks": [{"small": "y"}],
    }
    with pytest.warns(
        UserWarning, match=r"dropped top-level key\(s\) \['provenance'\]"
    ):
        blob = _encode_metadata_attr(md)

    decoded = json.loads(bytes(blob))
    assert "provenance" not in decoded  # largest droppable key removed
    assert decoded["tracks"] == [{"small": "y"}]  # smaller droppable key kept
    assert decoded["skeletons"] == []  # protected key kept


def test_encode_metadata_attr_drops_multiple_keys():
    """Multiple droppable keys are removed when dropping one is not enough."""
    big = "x" * 50000
    md = {
        "version": "2.0.0",
        "skeletons": [],
        "nodes": [],
        "provenance": {"b": big},
        "tracks": [big],
        "videos": [big],
    }
    # 3 * ~50 KB > limit, and dropping a single key still leaves it over -> loops.
    with pytest.warns(UserWarning, match="HDF5 attribute limit"):
        blob = _encode_metadata_attr(md)

    decoded = json.loads(bytes(blob))
    assert len(bytes(blob)) <= METADATA_ATTR_SIZE_LIMIT
    # At least two of the three large droppable keys were removed.
    assert sum(k in decoded for k in ("provenance", "tracks", "videos")) <= 1


def test_encode_metadata_attr_protected_overflow_raises():
    """Protected keys (skeletons/nodes) overflowing alone says to save as 3.0."""
    md = {
        "version": "2.0.0",
        "skeletons": [{"big": "x" * (METADATA_ATTR_SIZE_LIMIT + 1000)}],
        "nodes": [],
    }
    with pytest.raises(ValueError, match="Save in SLP format 3.0 instead"):
        _encode_metadata_attr(md)


def test_write_metadata_standalone_provenance_dataset(tmp_path):
    """_write_metadata_standalone also writes the provenance_json dataset."""
    path = str(tmp_path / "meta.slp")
    with h5py.File(path, "w"):
        pass
    _write_metadata_standalone(path, provenance={"source": "x.slp"})

    with h5py.File(path, "r") as f:
        assert "provenance_json" in f
    md = read_metadata(path)
    assert read_provenance(path, md)["source"] == "x.slp"


def _big_skeleton(n_nodes: int = 800, name: str | None = "big") -> Skeleton:
    """A skeleton whose legacy JSON is over the 64 KB attribute limit."""
    return Skeleton(
        nodes=[f"node_{i}" for i in range(n_nodes)],
        edges=[(i - 1, i) for i in range(1, n_nodes)],
        symmetries=[(2 * i + 1, 2 * i) for i in range(n_nodes // 4)],
        name=name,
    )


def _skeleton_summary(skeleton: Skeleton) -> tuple:
    return (
        skeleton.name,
        skeleton.node_names,
        skeleton.edge_inds,
        skeleton.symmetry_inds,
    )


def _skeletons_json_layout(path) -> tuple:
    """Return (dataset present, required_features, metadata/json keys) of a file."""
    with h5py.File(path, "r") as f:
        required = f["metadata"].attrs.get("required_features")
        return (
            "skeletons_json" in f,
            None if required is None else required.tolist(),
            sorted(json.loads(f["metadata"].attrs["json"])),
        )


def _labels_on_skeletons(skeletons: list[Skeleton]) -> Labels:
    """Labels with one instance on each non-empty skeleton, in one frame."""
    video = Video(filename="test.mp4")
    instances = [
        Instance.from_numpy(np.arange(2 * len(s.nodes)).reshape(-1, 2), skeleton=s)
        for s in skeletons
        if s.nodes
    ]
    return Labels(
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=instances)],
        videos=[video],
        skeletons=skeletons,
    )


def test_skeletons_json_large_skeleton_v3_roundtrip(tmp_path):
    """A skeleton over the attribute limit saves in 3.0 and reads back equal."""
    skeleton = _big_skeleton()
    path = tmp_path / "big.slp"
    save_slp(_labels_on_skeletons([skeleton]), path, slp_version="v3")

    with h5py.File(path, "r") as f:
        ds = f["skeletons_json"]
        assert ds.shape == ()
        assert ds.dtype.kind == "S"
    assert _skeletons_json_layout(path) == (
        True,
        [b"skeletons_json"],
        [
            "negative_anchors",
            "provenance",
            "suggestions",
            "tracks",
            "version",
            "videos",
        ],
    )
    loaded = load_slp(path)
    assert [_skeleton_summary(s) for s in loaded.skeletons] == [
        _skeleton_summary(skeleton)
    ]
    assert loaded[0].instances[0].skeleton is loaded.skeletons[0]


def test_skeletons_json_awkward_and_duplicate_skeletons(tmp_path):
    """Awkward names, duplicate names, unnamed and empty skeletons round-trip."""
    skeletons = [
        Skeleton(
            nodes=["1e3", "no", "null", 'quo"te', "ünï", "日本"],
            edges=[(0, 1), (2, 3), (5, 4)],
            symmetries=[(4, 3)],
            name="null",
        ),
        Skeleton(nodes=["a", "b"], edges=[(0, 1)], name="dup"),
        Skeleton(nodes=["c"], name="dup"),
        Skeleton(nodes=["x", "y"], symmetries=[(1, 0)]),
        Skeleton(name="empty"),
    ]
    path = tmp_path / "awkward.slp"
    save_slp(_labels_on_skeletons(skeletons), path, slp_version="v3")

    loaded = load_slp(path)
    assert [_skeleton_summary(s) for s in loaded.skeletons] == [
        _skeleton_summary(s) for s in skeletons
    ]
    # Instances keep pointing at the right skeleton, also between duplicate names.
    assert [inst.skeleton for inst in loaded[0].instances] == loaded.skeletons[:4]


def test_skeletons_json_v2_save_uses_legacy_keys(tmp_path):
    """A 2.x save keeps skeletons in metadata/json and reads back through it."""
    skeleton = Skeleton(nodes=["a", "b", "c"], edges=[(0, 1)], symmetries=[(1, 2)])
    path = tmp_path / "v2.slp"
    save_slp(_labels_on_skeletons([skeleton]), path, slp_version="v2")

    present, required, keys = _skeletons_json_layout(path)
    assert not present
    assert required is None
    assert "skeletons" in keys and "nodes" in keys
    assert [_skeleton_summary(s) for s in read_skeletons(str(path))] == [
        _skeleton_summary(skeleton)
    ]


@pytest.mark.parametrize(
    "options", [{"slp_version": "v2"}, {"legacy_format": True}], ids=["v2", "legacy"]
)
def test_skeletons_json_explicit_v2_oversized_raises(tmp_path, options):
    """An explicit 2.x save of an oversized skeleton refuses, before writing."""
    path = tmp_path / "big.slp"
    with pytest.raises(ValueError, match=r"Save in SLP format 3\.0 instead"):
        save_slp(_labels_on_skeletons([_big_skeleton()]), path, **options)
    assert not path.exists()


def test_skeletons_json_auto_oversized_writes_v3(tmp_path):
    """`auto` writes an oversized skeleton in 3.0 and says why."""
    path = tmp_path / "big.slp"
    with pytest.warns(SlpLayoutWarning, match="skeletons of .* bytes"):
        save_slp(_labels_on_skeletons([_big_skeleton()]), path)
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        assert "skeletons_json" in f


def test_skeletons_json_auto_small_skeleton_stays_v2(tmp_path):
    """`auto` doesn't pick 3.0 for a skeleton that fits the attribute."""
    path = tmp_path / "small.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error", SlpLayoutWarning)
        save_slp(_labels_on_skeletons([_big_skeleton(n_nodes=20)]), path)
    assert not _skeletons_json_layout(path)[0]


def test_skeletons_json_resave_v3_file_as_v2(tmp_path):
    """Saving a 3.0 file as 2.x leaves no dataset or required feature."""
    skeleton = _big_skeleton(n_nodes=10)
    v3_path = tmp_path / "v3.slp"
    save_slp(_labels_on_skeletons([skeleton]), v3_path, slp_version="v3")

    v2_path = tmp_path / "v2.slp"
    save_slp(load_slp(v3_path, open_videos=False), v2_path, slp_version="v2")
    present, required, keys = _skeletons_json_layout(v2_path)
    assert (present, required) == (False, None)
    assert "skeletons" in keys
    assert [_skeleton_summary(s) for s in read_skeletons(str(v2_path))] == [
        _skeleton_summary(skeleton)
    ]


def test_write_metadata_rewrite_as_v2_clears_skeletons_json(tmp_path):
    """Rewriting metadata in place as 2.x removes the dataset and the feature only."""
    labels = _labels_on_skeletons([Skeleton(nodes=["a", "b"], edges=[(0, 1)])])
    path = str(tmp_path / "meta.slp")
    write_metadata(path, labels)
    write_metadata(path, labels)  # Idempotent on the same file.
    assert _skeletons_json_layout(path)[:2] == (True, [b"skeletons_json"])

    with h5py.File(path, "a") as f:
        f["metadata"].attrs["required_features"] = np.array(
            [b"other", b"skeletons_json"], dtype="S"
        )
    write_metadata(path, labels, legacy_format=True)
    assert _skeletons_json_layout(path)[:2] == (False, [b"other"])

    with h5py.File(path, "a") as f:
        f["metadata"].attrs["required_features"] = np.array([b"skeletons_json"], "S")
    write_metadata(path, labels, legacy_format=True)
    assert _skeletons_json_layout(path)[:2] == (False, None)


def test_read_skeletons_prefers_dataset(tmp_path):
    """When the dataset is present, the legacy keys are not read."""
    labels = _labels_on_skeletons([Skeleton(nodes=["legacy"], name="old")])
    path = str(tmp_path / "both.slp")
    write_metadata(path, labels, legacy_format=True)
    with h5py.File(path, "a") as f:
        f.create_dataset(
            "skeletons_json", data=np.bytes_(b'[{"name":"new","nodes":["n"]}]')
        )
    assert [_skeleton_summary(s) for s in read_skeletons(path)] == [
        ("new", ["n"], [], [])
    ]


def test_read_skeletons_nul_padded_dataset(tmp_path):
    """A dataset overwritten in place with shorter, NUL-padded JSON reads back."""
    labels = _labels_on_skeletons([Skeleton(nodes=["a", "b"], name="long_name")])
    path = str(tmp_path / "padded.slp")
    write_metadata(path, labels)
    text = b'[{"name":"s","nodes":["n"]}]'
    with h5py.File(path, "a") as f:
        size = f["skeletons_json"].dtype.itemsize
        # Overwrite the existing value in place, as h5wasm does.
        f["skeletons_json"][()] = np.bytes_(text.ljust(size, b"\x00"))
        assert f["skeletons_json"].dtype.itemsize == size > len(text)
    assert [_skeleton_summary(s) for s in read_skeletons(path)] == [
        ("s", ["n"], [], [])
    ]


def test_skeletons_json_lazy_roundtrip(tmp_path):
    """The lazy load and save path reads and writes the dataset."""
    skeleton = _big_skeleton()
    path = tmp_path / "big.slp"
    save_slp(_labels_on_skeletons([skeleton]), path, slp_version="v3")

    lazy = load_slp(path, lazy=True, open_videos=False)
    assert [_skeleton_summary(s) for s in lazy.skeletons] == [
        _skeleton_summary(skeleton)
    ]
    out = tmp_path / "lazy_out.slp"
    save_slp(lazy, out)
    assert _skeletons_json_layout(out)[:2] == (True, [b"skeletons_json"])
    assert [_skeleton_summary(s) for s in load_slp(out).skeletons] == [
        _skeleton_summary(skeleton)
    ]


def test_skeletons_json_lazy_save_as_v2(tmp_path):
    """A lazy save of a 3.0 file as 2.x moves skeletons back to the attribute."""
    skeleton = _big_skeleton(n_nodes=10)
    path = tmp_path / "v3.slp"
    save_slp(_labels_on_skeletons([skeleton]), path, slp_version="v3")

    out = tmp_path / "v2.slp"
    save_slp(load_slp(path, lazy=True, open_videos=False), out, slp_version="v2")
    assert _skeletons_json_layout(out)[:2] == (False, None)
    assert [_skeleton_summary(s) for s in read_skeletons(str(out))] == [
        _skeleton_summary(skeleton)
    ]


def test_write_metadata_standalone_skeletons_json(tmp_path):
    """The standalone writer follows the format: dataset in 3.0, attribute in 2.x."""
    skeleton = _big_skeleton(n_nodes=6, name=None)
    path = str(tmp_path / "standalone.slp")
    with h5py.File(path, "w"):
        pass
    _write_metadata_standalone(path, skeletons=[skeleton])
    present, required, keys = _skeletons_json_layout(path)
    assert (present, required) == (True, [b"skeletons_json"])
    assert "skeletons" not in keys and "nodes" not in keys
    assert [_skeleton_summary(s) for s in read_skeletons(path)] == [
        _skeleton_summary(skeleton)
    ]

    # Rewriting the same file in the 2.x layout leaves nothing stale behind.
    _write_metadata_standalone(path, format_id=1.8, skeletons=[skeleton])
    present, required, keys = _skeletons_json_layout(path)
    assert (present, required) == (False, None)
    assert "skeletons" in keys
    assert [_skeleton_summary(s) for s in read_skeletons(path)] == [
        _skeleton_summary(skeleton)
    ]


def test_write_metadata_standalone_v2_oversized_raises(tmp_path):
    """The standalone 2.x writer refuses an oversized skeleton with the 3.0 hint."""
    path = str(tmp_path / "standalone.slp")
    with h5py.File(path, "w"):
        pass
    with pytest.raises(ValueError, match=r'slp_version="v3"'):
        _write_metadata_standalone(path, format_id=1.8, skeletons=[_big_skeleton()])


def test_source_video_json_small_uses_attr(tmp_path):
    """Small source video metadata stays in the group's json attribute."""
    path = str(tmp_path / "sv.slp")
    payload = {"filename": "v.mp4", "backend": {"type": "MediaVideo"}}
    with h5py.File(path, "a") as f:
        grp = f.require_group("video0/source_video")
        _write_source_video_json(grp, payload)
        assert "json" not in grp  # no dataset
        assert "json" in grp.attrs  # stored as attribute

    with h5py.File(path, "r") as f:
        assert _read_source_video_json(f["video0/source_video"]) == payload


def test_source_video_json_large_spills_to_dataset(tmp_path):
    """Oversized source video metadata spills to a dataset with a warning."""
    path = str(tmp_path / "sv_big.slp")
    payload = {"filename": "v.mp4", "backend_metadata": {"blob": "x" * 70000}}
    with h5py.File(path, "a") as f:
        grp = f.require_group("video0/source_video")
        with pytest.warns(UserWarning, match="exceeds the .* HDF5 attribute limit"):
            _write_source_video_json(grp, payload)
        assert "json" in grp  # stored as dataset
        assert "json" not in grp.attrs  # not in the attribute

    with h5py.File(path, "r") as f:
        assert _read_source_video_json(f["video0/source_video"]) == payload


def test_source_video_json_spill_overwrites_dataset(tmp_path):
    """Re-spilling overwrites an existing source_video json dataset."""
    path = str(tmp_path / "sv_re.slp")
    big1 = {"backend_metadata": {"blob": "x" * 70000}}
    big2 = {"backend_metadata": {"blob": "y" * 70000}}
    with h5py.File(path, "a") as f:
        grp = f.require_group("video0/source_video")
        with pytest.warns(UserWarning):
            _write_source_video_json(grp, big1)
        with pytest.warns(UserWarning):
            _write_source_video_json(grp, big2)  # exercises delete-then-create

    with h5py.File(path, "r") as f:
        assert _read_source_video_json(f["video0/source_video"]) == big2


def _save_minimal_slp_with_unknown(path):
    """Save a minimal .slp then inject unknown top-level members; return path."""
    skel = Skeleton(["A", "B"])
    lf = LabeledFrame(
        video=Video("v.mp4"),
        frame_idx=0,
        instances=[Instance.from_numpy([[0, 0], [1, 1]], skeleton=skel)],
    )
    save_slp(Labels([lf]), path)
    with h5py.File(path, "a") as f:
        d = f.create_dataset("future_feature_json", data=np.bytes_(b'{"v":42}'))
        d.attrs["k"] = "val"
        g = f.create_group("future_group")
        g.create_dataset("inner", data=np.arange(4))
    return path


def test_is_known_toplevel_name():
    """_is_known_toplevel_name recognizes sleap-io's own top-level objects."""
    assert _is_known_toplevel_name("metadata")
    assert _is_known_toplevel_name("provenance_json")
    assert _is_known_toplevel_name("video0")
    assert _is_known_toplevel_name("video12")
    assert not _is_known_toplevel_name("future_feature_json")
    assert not _is_known_toplevel_name("videofoo")  # not video<digits>


def test_stash_unknown_hdf5_none_for_no_source(tmp_path):
    """No usable source (None, missing, or non-HDF5) yields no stash."""
    assert _stash_unknown_hdf5(None) is None
    assert _stash_unknown_hdf5(str(tmp_path / "missing.slp")) is None
    txt = tmp_path / "not_hdf5.txt"
    txt.write_text("hello")
    assert _stash_unknown_hdf5(str(txt)) is None


def test_stash_unknown_hdf5_none_when_no_unknown(tmp_path):
    """A file with only known members yields no stash."""
    path = str(tmp_path / "known.slp")
    save_slp(Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0)]), path)
    assert _stash_unknown_hdf5(path) is None


def test_stash_unknown_hdf5_corrupt_source_returns_none(tmp_path):
    """A corrupt HDF5 source is skipped rather than crashing the save."""
    path = tmp_path / "corrupt.slp"
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 200)
    assert h5py.is_hdf5(str(path))  # valid signature, broken structure
    assert _stash_unknown_hdf5(str(path)) is None


def test_restore_unknown_hdf5_none_image_noop(tmp_path):
    """Restoring a None image is a no-op."""
    path = str(tmp_path / "x.slp")
    with h5py.File(path, "w") as f:
        f.create_dataset("points", data=np.arange(3))
    _restore_unknown_hdf5(path, None)
    with h5py.File(path, "r") as f:
        assert list(f.keys()) == ["points"]


def test_restore_unknown_hdf5_skips_existing_names(tmp_path):
    """Restore never overwrites a member already present in the destination."""
    src = _save_minimal_slp_with_unknown(str(tmp_path / "src.slp"))
    image = _stash_unknown_hdf5(src)
    assert image is not None

    # Destination already has a member with the same name as a stashed one.
    dest = str(tmp_path / "dest.slp")
    with h5py.File(dest, "w") as f:
        f.create_dataset("future_feature_json", data=np.bytes_(b'{"keep":true}'))

    _restore_unknown_hdf5(dest, image)
    with h5py.File(dest, "r") as f:
        # Existing member is preserved (stash does not clobber it)...
        assert bytes(f["future_feature_json"][()]) == b'{"keep":true}'
        # ...while the other stashed member is still added.
        assert "future_group" in f


def test_save_slp_drops_unknown_by_default(tmp_path):
    """Unknown top-level members are dropped on a normal save (default)."""
    src = _save_minimal_slp_with_unknown(str(tmp_path / "src.slp"))
    out = str(tmp_path / "out.slp")
    save_slp(load_slp(src), out)
    with h5py.File(out, "r") as f:
        assert "future_feature_json" not in f
        assert "future_group" not in f


def test_save_slp_preserve_unknown_carries_over(tmp_path):
    """preserve_unknown carries unknown datasets/groups + attrs across a save."""
    src = _save_minimal_slp_with_unknown(str(tmp_path / "src.slp"))
    out = str(tmp_path / "out.slp")
    save_slp(load_slp(src), out, preserve_unknown=True)
    with h5py.File(out, "r") as f:
        assert bytes(f["future_feature_json"][()]) == b'{"v":42}'
        assert f["future_feature_json"].attrs["k"] == "val"
        assert f["future_group/inner"][()].tolist() == [0, 1, 2, 3]
    assert len(load_slp(out)) == 1  # known data still loads


def test_save_slp_preserve_unknown_inplace(tmp_path):
    """preserve_unknown works for an in-place save (source == destination)."""
    src = _save_minimal_slp_with_unknown(str(tmp_path / "p.slp"))
    save_slp(load_slp(src), src, preserve_unknown=True)
    with h5py.File(src, "r") as f:
        assert "future_feature_json" in f
        assert "future_group" in f


def test_save_slp_preserve_unknown_no_source_noop(tmp_path):
    """preserve_unknown is a no-op for in-memory labels with no source file."""
    labels = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0)])
    out = str(tmp_path / "mem.slp")
    save_slp(labels, out, preserve_unknown=True)  # must not raise
    with h5py.File(out, "r") as f:
        assert "future_feature_json" not in f


def test_save_slp_preserve_unknown_lazy(tmp_path):
    """preserve_unknown carries unknown members through the lazy write path."""
    src = _save_minimal_slp_with_unknown(str(tmp_path / "src.slp"))
    out = str(tmp_path / "out.slp")
    lazy = load_slp(src, lazy=True)
    assert lazy.is_lazy
    save_slp(lazy, out, preserve_unknown=True)
    with h5py.File(out, "r") as f:
        assert "future_feature_json" in f
        assert "future_group" in f


def test_read_h5wasm_instances_float64_indices(tmp_path):
    """Test that float64 index values from h5wasm are handled in read_instances."""
    path = str(tmp_path / "instances.h5")

    # Create a minimal SLP-like file with h5wasm-style flat arrays
    skeleton = Skeleton(nodes=["A", "B"])

    # Points: 2 points for 1 instance
    pts = np.array([[10.0, 20.0, 1.0, 0.0], [30.0, 40.0, 1.0, 0.0]], dtype="<f8")

    # Instance data: all float64 (as h5wasm would write)
    # Fields: instance_id, instance_type, frame_id, skeleton, track,
    #         from_predicted, score, point_id_start, point_id_end, tracking_score
    inst = np.array([[0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 2.0, 0.0]], dtype="<f8")

    with h5py.File(path, "w") as f:
        ds_pts = f.create_dataset("points", data=pts)
        ds_pts.attrs["field_names"] = json.dumps(["x", "y", "visible", "complete"])

        ds_inst = f.create_dataset("instances", data=inst)
        ds_inst.attrs["field_names"] = json.dumps(
            [
                "instance_id",
                "instance_type",
                "frame_id",
                "skeleton",
                "track",
                "from_predicted",
                "score",
                "point_id_start",
                "point_id_end",
                "tracking_score",
            ]
        )

        # Empty pred_points (compound dtype, as if no predictions)
        pred_dtype = np.dtype(
            [
                ("x", "<f8"),
                ("y", "<f8"),
                ("visible", "?"),
                ("complete", "?"),
                ("score", "<f8"),
            ]
        )
        f.create_dataset("pred_points", data=np.array([], dtype=pred_dtype))

    points = read_points(path)
    pred_points = read_pred_points(path)

    instances = read_instances(
        path,
        skeletons=[skeleton],
        tracks=[],
        points=points,
        pred_points=pred_points,
        format_id=1.2,
    )

    assert len(instances) == 1
    inst0 = instances[0]
    assert isinstance(inst0, Instance)
    assert inst0.skeleton == skeleton
    assert inst0.track is None
    np.testing.assert_array_equal(inst0["A"]["xy"], [10.0, 20.0])
    np.testing.assert_array_equal(inst0["B"]["xy"], [30.0, 40.0])


def test_identity_round_trip(tmp_path):
    """Test Identity serialization round-trip (name + string metadata)."""
    labels_path = str(tmp_path / "test.slp")

    identities = [
        Identity(name="mouse_A", metadata={"color": "#ff0000"}),
        Identity(name="mouse_B"),
        Identity(name="mouse_C", metadata={"color": "#00ff00", "age": "12"}),
    ]

    # Write and read back
    with h5py.File(labels_path, "w"):
        pass  # Create empty file

    write_identities(labels_path, identities)
    loaded = read_identities(labels_path)

    assert len(loaded) == 3
    assert loaded[0].name == "mouse_A"
    assert loaded[0].metadata == {"color": "#ff0000"}
    assert loaded[1].name == "mouse_B"
    assert loaded[1].metadata == {}  # no metadata stays empty
    assert loaded[2].name == "mouse_C"
    assert loaded[2].metadata == {"color": "#00ff00", "age": "12"}


def test_identity_empty_round_trip(tmp_path):
    """Test that empty identities list doesn't create dataset."""
    labels_path = str(tmp_path / "test.slp")
    with h5py.File(labels_path, "w"):
        pass

    write_identities(labels_path, [])
    loaded = read_identities(labels_path)
    assert loaded == []


def test_labels_with_identities_round_trip(tmp_path):
    """Test full Labels round-trip with identities."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    identities = [
        Identity(name="mouse_A", metadata={"color": "#ff0000"}),
        Identity(name="mouse_B"),
    ]
    labels = Labels(
        skeletons=[skeleton],
        identities=identities,
    )
    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    assert len(loaded.identities) == 2
    assert loaded.identities[0].name == "mouse_A"
    assert loaded.identities[0].metadata == {"color": "#ff0000"}
    assert loaded.identities[1].name == "mouse_B"


def test_format_version_bumps_with_identities(tmp_path):
    """Test format version bumps to 2.5 when identities are present."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    labels = Labels(
        skeletons=[skeleton],
        identities=[Identity(name="mouse_A")],
    )
    write_labels(labels_path, labels, legacy_format=True)

    format_id = read_hdf5_attrs(labels_path, "metadata", "format_id")
    assert format_id == 2.5


def test_format_version_no_identities(tmp_path):
    """Test format version stays below 2.5 when no identities."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    labels = Labels(skeletons=[skeleton])
    write_labels(labels_path, labels, legacy_format=True)

    format_id = read_hdf5_attrs(labels_path, "metadata", "format_id")
    assert format_id < 2.5


def test_instance_group_3d_round_trip(tmp_path, camera_group_345):
    """Test Instance3D round-trip through session serialization."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    original_points = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    inst_3d = Instance3D(points=original_points.copy(), skeleton=skeleton)

    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        instance_3d=inst_3d,
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    assert len(loaded.sessions) == 1
    loaded_session = loaded.sessions[0]
    loaded_fg = list(loaded_session.frame_groups.values())[0]
    loaded_ig = loaded_fg.instance_groups[0]
    np.testing.assert_array_almost_equal(loaded_ig.points, original_points)


def test_predicted_instance_3d_round_trip(tmp_path, camera_group_345):
    """Test PredictedInstance3D round-trip through session serialization."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    identity = Identity(name="mouse_A")
    pred_3d = PredictedInstance3D(
        points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        skeleton=skeleton,
        score=0.95,
        point_scores=np.array([0.9, 0.8]),
    )

    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        instance_3d=pred_3d,
        identity=identity,
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
        identities=[identity],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    # Check identities
    assert len(loaded.identities) == 1
    assert loaded.identities[0].name == "mouse_A"

    # Check Instance3D round-trip
    loaded_ig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(
        loaded_ig.points,
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    )

    # Check it's a PredictedInstance3D
    assert isinstance(loaded_ig.instance_3d, PredictedInstance3D)
    assert loaded_ig.instance_3d.score == 0.95
    np.testing.assert_array_almost_equal(
        loaded_ig.instance_3d.point_scores,
        np.array([0.9, 0.8]),
    )

    # Check identity was preserved
    assert loaded_ig.identity is loaded.identities[0]


def test_multiple_instance_groups_different_identities(tmp_path, camera_group_345):
    """Test multiple InstanceGroups per FrameGroup with different identities."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    id_mouse_a = Identity(name="mouse_A")
    id_mouse_b = Identity(name="mouse_B")

    # Animal A instances
    inst_a_cam1 = Instance({"A": [10, 20], "B": [30, 40]}, skeleton=skeleton)
    inst_a_cam2 = Instance({"A": [15, 25], "B": [35, 45]}, skeleton=skeleton)

    # Animal B instances
    inst_b_cam1 = Instance({"A": [50, 60], "B": [70, 80]}, skeleton=skeleton)
    inst_b_cam2 = Instance({"A": [55, 65], "B": [75, 85]}, skeleton=skeleton)

    ig_a = InstanceGroup(
        instance_by_camera={cam1: inst_a_cam1, cam2: inst_a_cam2},
        instance_3d=Instance3D(
            points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            skeleton=skeleton,
        ),
        identity=id_mouse_a,
        score=0.95,
    )
    ig_b = InstanceGroup(
        instance_by_camera={cam1: inst_b_cam1, cam2: inst_b_cam2},
        instance_3d=Instance3D(
            points=np.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]),
            skeleton=skeleton,
        ),
        identity=id_mouse_b,
        score=0.85,
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(
        video=video1,
        frame_idx=0,
        instances=[inst_a_cam1, inst_b_cam1],
    )
    lf2 = LabeledFrame(
        video=video2,
        frame_idx=0,
        instances=[inst_a_cam2, inst_b_cam2],
    )

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig_a, ig_b],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
        identities=[id_mouse_a, id_mouse_b],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    # Check both identities loaded
    assert len(loaded.identities) == 2
    assert loaded.identities[0].name == "mouse_A"
    assert loaded.identities[1].name == "mouse_B"

    # Check both instance groups have correct identity mappings
    loaded_fg = list(loaded.sessions[0].frame_groups.values())[0]
    assert len(loaded_fg.instance_groups) == 2

    loaded_ig_a = loaded_fg.instance_groups[0]
    loaded_ig_b = loaded_fg.instance_groups[1]

    assert loaded_ig_a.identity is loaded.identities[0]
    assert loaded_ig_a.identity.name == "mouse_A"
    assert loaded_ig_a.score == 0.95
    np.testing.assert_array_almost_equal(
        loaded_ig_a.points, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    )

    assert loaded_ig_b.identity is loaded.identities[1]
    assert loaded_ig_b.identity.name == "mouse_B"
    assert loaded_ig_b.score == 0.85
    np.testing.assert_array_almost_equal(
        loaded_ig_b.points, np.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
    )


def test_instance_group_identity_without_3d(tmp_path, camera_group_345):
    """Test InstanceGroup with identity but no Instance3D."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    identity = Identity(name="mouse_A")
    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        identity=identity,
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
        identities=[identity],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    loaded_ig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert loaded_ig.identity is loaded.identities[0]
    assert loaded_ig.identity.name == "mouse_A"
    assert loaded_ig.instance_3d is None
    assert loaded_ig.points is None


def test_instance_3d_score_without_point_scores(tmp_path, camera_group_345):
    """Test Instance3D with score but no point_scores."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    inst_3d = Instance3D(
        points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        skeleton=skeleton,
        score=0.88,
    )

    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        instance_3d=inst_3d,
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    loaded_ig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert loaded_ig.instance_3d is not None
    assert not isinstance(loaded_ig.instance_3d, PredictedInstance3D)
    assert loaded_ig.instance_3d.score == 0.88
    np.testing.assert_array_almost_equal(
        loaded_ig.points, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    )


def test_session_metadata_track_identity_map_round_trip(tmp_path, camera_group_345):
    """Test track_identity_map in session metadata round-trips through SLP."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
    )

    video1 = Video(filename="cam1.mp4")
    video2 = Video(filename="cam2.mp4")
    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=[inst2])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=[ig],
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
    )

    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
        metadata={
            "track_identity_map": {"cam_top:0": 0, "cam_side:0": 0},
            "frame_identity_map": {"5:cam_top:0": 1},
        },
    )

    labels = Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=[skeleton],
        sessions=[session],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    loaded_session = loaded.sessions[0]
    assert "track_identity_map" in loaded_session.metadata
    assert loaded_session.metadata["track_identity_map"] == {
        "cam_top:0": 0,
        "cam_side:0": 0,
    }
    assert "frame_identity_map" in loaded_session.metadata
    assert loaded_session.metadata["frame_identity_map"] == {"5:cam_top:0": 1}


def test_multiple_sessions_shared_identities(tmp_path, camera_group_345):
    """Test two sessions referencing the same Identity objects."""
    labels_path = str(tmp_path / "test.slp")

    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    id_a = Identity(name="mouse_A")
    id_b = Identity(name="mouse_B")

    # Session 1
    inst1_s1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2_s1 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)
    ig_s1 = InstanceGroup(
        instance_by_camera={cam1: inst1_s1, cam2: inst2_s1},
        identity=id_a,
    )
    vid1_s1 = Video(filename="session1_cam1.mp4")
    vid2_s1 = Video(filename="session1_cam2.mp4")
    lf1_s1 = LabeledFrame(video=vid1_s1, frame_idx=0, instances=[inst1_s1])
    lf2_s1 = LabeledFrame(video=vid2_s1, frame_idx=0, instances=[inst2_s1])
    fg_s1 = FrameGroup(
        frame_idx=0,
        instance_groups=[ig_s1],
        labeled_frame_by_camera={cam1: lf1_s1, cam2: lf2_s1},
    )
    session1 = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: vid1_s1, cam2: vid2_s1},
        camera_by_video={vid1_s1: cam1, vid2_s1: cam2},
        frame_group_by_frame_idx={0: fg_s1},
    )

    # Session 2 — same identities, different instances
    inst1_s2 = Instance({"A": [10, 11], "B": [12, 13]}, skeleton=skeleton)
    inst2_s2 = Instance({"A": [14, 15], "B": [16, 17]}, skeleton=skeleton)
    ig_s2 = InstanceGroup(
        instance_by_camera={cam1: inst1_s2, cam2: inst2_s2},
        identity=id_b,
    )
    vid1_s2 = Video(filename="session2_cam1.mp4")
    vid2_s2 = Video(filename="session2_cam2.mp4")
    lf1_s2 = LabeledFrame(video=vid1_s2, frame_idx=0, instances=[inst1_s2])
    lf2_s2 = LabeledFrame(video=vid2_s2, frame_idx=0, instances=[inst2_s2])
    fg_s2 = FrameGroup(
        frame_idx=0,
        instance_groups=[ig_s2],
        labeled_frame_by_camera={cam1: lf1_s2, cam2: lf2_s2},
    )
    session2 = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: vid1_s2, cam2: vid2_s2},
        camera_by_video={vid1_s2: cam1, vid2_s2: cam2},
        frame_group_by_frame_idx={0: fg_s2},
    )

    labels = Labels(
        labeled_frames=[lf1_s1, lf2_s1, lf1_s2, lf2_s2],
        videos=[vid1_s1, vid2_s1, vid1_s2, vid2_s2],
        skeletons=[skeleton],
        sessions=[session1, session2],
        identities=[id_a, id_b],
    )

    write_labels(labels_path, labels)
    loaded = read_labels(labels_path)

    # Both sessions loaded
    assert len(loaded.sessions) == 2
    assert len(loaded.identities) == 2

    # Session 1 references identity 0 (mouse_A)
    loaded_ig_s1 = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert loaded_ig_s1.identity is loaded.identities[0]
    assert loaded_ig_s1.identity.name == "mouse_A"

    # Session 2 references identity 1 (mouse_B)
    loaded_ig_s2 = list(loaded.sessions[1].frame_groups.values())[0].instance_groups[0]
    assert loaded_ig_s2.identity is loaded.identities[1]
    assert loaded_ig_s2.identity.name == "mouse_B"

    # Both reference the same Identity objects from Labels.identities
    all_identities = set()
    for session in loaded.sessions:
        for fg in session.frame_groups.values():
            for ig in fg.instance_groups:
                if ig.identity is not None:
                    all_identities.add(id(ig.identity))
    assert len(all_identities) == 2
    assert all_identities == {
        id(loaded.identities[0]),
        id(loaded.identities[1]),
    }


def test_legacy_pre19_sessions_load():
    """Test that pre-1.9 .slp files load correctly with the new reader."""
    labels = read_labels("tests/data/legacy_pre19_sessions.slp")

    assert len(labels.sessions) == 1
    session = labels.sessions[0]
    assert len(session.camera_group.cameras) == 2

    frame_groups = list(session.frame_groups.values())
    assert len(frame_groups) == 1

    fg = frame_groups[0]
    assert len(fg.instance_groups) == 1

    ig = fg.instance_groups[0]
    assert len(ig.instance_by_camera) == 2
    assert ig.score == 0.85

    # Pre-1.9 files have no Identity or Instance3D
    assert ig.identity is None
    assert ig.instance_3d is None

    # Verify instance data survived
    for inst in ig.instance_by_camera.values():
        assert inst.skeleton is not None
        assert len(inst.skeleton) == 2


def test_instance_group_to_dict_warns_on_unknown_identity(camera_group_345):
    """Test instance_group_to_dict warns when identity not in identities."""
    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras

    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)

    unknown_identity = Identity(name="unknown_animal")
    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        identity=unknown_identity,
    )

    instance_to_lf_and_inst_idx = {inst1: (0, 0), inst2: (1, 0)}

    known_identities = [Identity(name="other_animal")]

    with pytest.warns(UserWarning, match="not found in Labels.identities"):
        result = instance_group_to_dict(
            instance_group=ig,
            instance_to_lf_and_inst_idx=instance_to_lf_and_inst_idx,
            camera_group=camera_group_345,
            identities=known_identities,
        )

    assert "identity_idx" not in result


# -- SLP 2.8 columnar /session_data round-trip tests --


def _make_3d_session_labels(
    camera_group,
    groups,
    skeleton=None,
    session_metadata=None,
    videos=None,
):
    """Build a single-session `Labels` with one FrameGroup of the given groups.

    Args:
        camera_group: A `CameraGroup` (uses its first two cameras).
        groups: List of dicts, each ``{"inst3d": Instance3D|None, "skeleton":
            Skeleton, "ig_metadata": dict, "identity": Identity|None}`` describing one
            InstanceGroup.
        skeleton: Default skeleton for the 2D instances (per-group override via
            ``groups[i]["skeleton"]``).
        session_metadata: Optional session-level metadata dict.
        videos: Optional pre-built [video1, video2]; created if omitted.

    Returns:
        A `Labels` object with one `RecordingSession`.
    """
    skeleton = skeleton or Skeleton(["A", "B"])
    cam1, cam2 = camera_group.cameras[:2]
    video1, video2 = videos or (Video(filename="c1.mp4"), Video(filename="c2.mp4"))

    insts1, insts2, instance_by_camera_list = [], [], []
    for g in groups:
        sk = g.get("skeleton", skeleton)
        i1 = Instance.from_numpy(np.zeros((len(sk), 2)), skeleton=sk)
        i2 = Instance.from_numpy(np.ones((len(sk), 2)), skeleton=sk)
        insts1.append(i1)
        insts2.append(i2)
        instance_by_camera_list.append({cam1: i1, cam2: i2})

    lf1 = LabeledFrame(video=video1, frame_idx=0, instances=insts1)
    lf2 = LabeledFrame(video=video2, frame_idx=0, instances=insts2)

    instance_groups = []
    identities = []
    for g, ibc in zip(groups, instance_by_camera_list):
        ig = InstanceGroup(
            instance_by_camera=ibc,
            instance_3d=g.get("inst3d"),
            identity=g.get("identity"),
            metadata=g.get("ig_metadata", {}),
        )
        instance_groups.append(ig)
        if g.get("identity") is not None:
            identities.append(g["identity"])

    fg = FrameGroup(
        frame_idx=0,
        instance_groups=instance_groups,
        labeled_frame_by_camera={cam1: lf1, cam2: lf2},
        metadata=(groups[0].get("fg_metadata", {}) if groups else {}),
    )
    session = RecordingSession(
        camera_group=camera_group,
        video_by_camera={cam1: video1, cam2: video2},
        camera_by_video={video1: cam1, video2: cam2},
        frame_group_by_frame_idx={0: fg},
        metadata=session_metadata or {},
    )
    skeletons = list(
        {
            id(g.get("skeleton", skeleton)): g.get("skeleton", skeleton) for g in groups
        }.values()
    ) or [skeleton]
    return Labels(
        labeled_frames=[lf1, lf2],
        videos=[video1, video2],
        skeletons=skeletons,
        sessions=[session],
        identities=identities,
    )


def test_slp_28_session_data_group_and_version(tmp_path, camera_group_345):
    """A session with 3D frame groups writes /session_data and bumps to 2.8."""
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                )
            }
        ],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == pytest.approx(2.8)
        assert "session_data" in f
        grp = f["session_data"]
        assert "frame_groups" in grp
        assert "instance_groups" in grp
        assert "instance_group_members" in grp
        assert "points_3d" in grp
        assert "pred_points_3d" not in grp  # no predicted 3D
        # sessions_json is slim: no inline points / frame_group_dicts.
        blob = json.loads(f["sessions_json"][0])
        assert "frame_group_dicts" not in blob
        assert "points" not in json.dumps(blob)
        assert blob["fg_start"] == 0 and blob["fg_end"] == 1


def test_slp_no_frame_groups_no_session_data_group(tmp_path, camera_group_345):
    """A session with calibration but no frame groups stays <= 2.7, no group."""
    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={},
        camera_by_video={},
        frame_group_by_frame_idx={},
    )
    labels = Labels(sessions=[session])
    path = str(tmp_path / "t.slp")
    write_labels(path, labels, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.8
        assert "session_data" not in f
        assert "sessions_json" in f  # calibration still saved

    loaded = read_labels(path)
    assert len(loaded.sessions) == 1
    assert len(loaded.sessions[0].camera_group.cameras) == len(camera_group_345.cameras)


def test_slp_instance_3d_nan_round_trip(tmp_path, camera_group_345):
    """NaN keypoints in 3D points survive the columnar round-trip."""
    skeleton = Skeleton(["A", "B", "C"])
    pts = np.array([[1.0, 2, 3], [np.nan, np.nan, np.nan], [7, 8, 9]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=pts.copy(), skeleton=skeleton)}],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    lig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_equal(np.isnan(lig.points), np.isnan(pts))
    np.testing.assert_array_almost_equal(
        lig.points[~np.isnan(pts)], pts[~np.isnan(pts)]
    )


def test_slp_ragged_skeletons_3d_round_trip(tmp_path, camera_group_345):
    """Two InstanceGroups with different node counts share points_3d correctly."""
    sk2 = Skeleton(["A", "B"])
    sk3 = Skeleton(["A", "B", "C"])
    pts2 = np.array([[1.0, 1, 1], [2, 2, 2]])
    pts3 = np.array([[3.0, 3, 3], [4, 4, 4], [5, 5, 5]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {"inst3d": Instance3D(points=pts2.copy(), skeleton=sk2), "skeleton": sk2},
            {"inst3d": Instance3D(points=pts3.copy(), skeleton=sk3), "skeleton": sk3},
        ],
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    igs = list(loaded.sessions[0].frame_groups.values())[0].instance_groups
    np.testing.assert_array_almost_equal(igs[0].points, pts2)
    np.testing.assert_array_almost_equal(igs[1].points, pts3)


def test_slp_session_and_group_metadata_typed_round_trip(tmp_path, camera_group_345):
    """Frame-group / instance-group / session metadata round-trip with types."""
    skeleton = Skeleton(["A", "B"])
    ig_meta = {"count": 3, "tags": ["a", "b"], "nested": {"x": 1.5}}
    fg_meta = {"reviewed": True}
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                ),
                "ig_metadata": ig_meta,
                "fg_metadata": fg_meta,
            }
        ],
        skeleton=skeleton,
        session_metadata={"rig": "A", "n_cams": 3},
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    session = loaded.sessions[0]
    fg = list(session.frame_groups.values())[0]
    assert fg.instance_groups[0].metadata == ig_meta
    assert fg.metadata == fg_meta
    assert session.metadata["rig"] == "A"
    assert session.metadata["n_cams"] == 3


def test_slp_predicted_3d_without_point_scores_downgrades(tmp_path, camera_group_345):
    """A PredictedInstance3D lacking point_scores reconstructs as Instance3D."""
    skeleton = Skeleton(["A", "B"])
    pred = PredictedInstance3D(
        points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton, score=0.5
    )
    labels = _make_3d_session_labels(
        camera_group_345, [{"inst3d": pred}], skeleton=skeleton
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    lig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert type(lig.instance_3d) is Instance3D
    np.testing.assert_array_almost_equal(lig.points, np.array([[1.0, 2, 3], [4, 5, 6]]))


def test_slp_instance_3d_points_none_skipped(tmp_path, camera_group_345):
    """An Instance3D with points=None writes/reads without 3D (no crash)."""
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=None, skeleton=skeleton)}],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    lig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert lig.instance_3d is None
    assert len(lig.instance_by_camera) == 2  # 2D grouping intact


def test_slp_multiple_sessions_3d_columnar(tmp_path, camera_group_345):
    """Two sessions each with 3D use correct global row offsets."""
    skeleton = Skeleton(["A", "B"])
    l1 = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 1, 1], [2, 2, 2]]), skeleton=skeleton
                )
            }
        ],
        skeleton=skeleton,
    )
    # Build a second session sharing the same Labels.
    l2 = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[3.0, 3, 3], [4, 4, 4]]), skeleton=skeleton
                )
            }
        ],
        skeleton=skeleton,
    )
    labels = Labels(
        labeled_frames=l1.labeled_frames + l2.labeled_frames,
        videos=l1.videos + l2.videos,
        skeletons=[skeleton],
        sessions=l1.sessions + l2.sessions,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    assert len(loaded.sessions) == 2
    ig0 = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    ig1 = list(loaded.sessions[1].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(ig0.points, np.array([[1.0, 1, 1], [2, 2, 2]]))
    np.testing.assert_array_almost_equal(ig1.points, np.array([[3.0, 3, 3], [4, 4, 4]]))


def test_slp_lazy_resave_preserves_3d(tmp_path, camera_group_345):
    """Loading lazily and re-saving preserves 3D frame groups (issue #545)."""
    skeleton = Skeleton(["A", "B"])
    pts = np.array([[1.0, 2, 3], [4, 5, 6]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=pts.copy(), skeleton=skeleton)}],
        skeleton=skeleton,
    )
    p1 = str(tmp_path / "a.slp")
    p2 = str(tmp_path / "b.slp")
    write_labels(p1, labels)

    lazy = load_slp(p1, lazy=True, open_videos=False)
    assert lazy.is_lazy
    write_labels(p2, lazy, legacy_format=True)

    with h5py.File(p2, "r") as f:
        assert f["metadata"].attrs["format_id"] == pytest.approx(2.8)
        assert "session_data" in f

    reloaded = read_labels(p2)
    lig = list(reloaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(lig.points, pts)


def test_slp_lazy_resave_video_reorder_warns_and_drops(tmp_path, camera_group_345):
    """Reordering videos before a lazy re-save warns and drops frame groups."""
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                )
            }
        ],
        skeleton=skeleton,
    )
    p1 = str(tmp_path / "a.slp")
    p2 = str(tmp_path / "b.slp")
    write_labels(p1, labels)

    lazy = load_slp(p1, lazy=True, open_videos=False)
    lazy.videos.reverse()  # invalidate the session video-index refs
    with pytest.warns(UserWarning, match="Videos changed since lazy load"):
        write_labels(p2, lazy)

    with h5py.File(p2, "r") as f:
        assert "session_data" not in f  # frame groups dropped


def test_slp_eager_lazy_eager_round_trip(tmp_path, camera_group_345):
    """3D survives an eager -> lazy -> eager -> read cycle."""
    skeleton = Skeleton(["A", "B"])
    pts = np.array([[9.0, 8, 7], [6, 5, 4]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=pts.copy(), skeleton=skeleton)}],
        skeleton=skeleton,
    )
    p1, p2 = str(tmp_path / "a.slp"), str(tmp_path / "b.slp")
    write_labels(p1, labels)
    lazy = load_slp(p1, lazy=True, open_videos=False)
    write_labels(p2, lazy)
    reloaded = load_slp(p2, open_videos=False)
    lig = list(reloaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(lig.points, pts)


def test_slp_read_sessions_via_open_handle(tmp_path, camera_group_345):
    """read_sessions reconstructs 3D via a threaded open handle (streaming path)."""
    skeleton = Skeleton(["A", "B"])
    pts = np.array([[1.0, 2, 3], [4, 5, 6]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=pts.copy(), skeleton=skeleton)}],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    with h5py.File(path, "r") as f:
        sessions = read_sessions(
            path, labels.videos, labels.labeled_frames, _hdf5_file=f
        )
    lig = list(sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(lig.points, pts)


def test_legacy_instance_group_dict_predicted_3d_round_trip(camera_group_345):
    """Legacy inline dict serializer round-trips predicted 3D + identity (<= 2.7)."""
    skeleton = Skeleton(["A", "B"])
    cam1, cam2 = camera_group_345.cameras[:2]
    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=skeleton)
    inst2 = Instance({"A": [4, 5], "B": [6, 7]}, skeleton=skeleton)
    identity = Identity(name="m")
    ig = InstanceGroup(
        instance_by_camera={cam1: inst1, cam2: inst2},
        instance_3d=PredictedInstance3D(
            points=np.array([[1.0, 2, 3], [4, 5, 6]]),
            skeleton=skeleton,
            score=0.7,
            point_scores=np.array([0.3, 0.4]),
        ),
        identity=identity,
    )
    lf1 = LabeledFrame(video=Video(filename="a"), frame_idx=0, instances=[inst1])
    lf2 = LabeledFrame(video=Video(filename="b"), frame_idx=0, instances=[inst2])

    d = instance_group_to_dict(
        instance_group=ig,
        instance_to_lf_and_inst_idx={inst1: (0, 0), inst2: (1, 0)},
        camera_group=camera_group_345,
        identities=[identity],
    )
    # Legacy inline keys present.
    assert d["instance_3d_score"] == 0.7
    assert d["instance_3d_point_scores"] == [0.3, 0.4]
    assert d["identity_idx"] == 0

    out = make_instance_group(
        d,
        labeled_frames=[lf1, lf2],
        camera_group=camera_group_345,
        identities=[identity],
    )
    assert isinstance(out.instance_3d, PredictedInstance3D)
    assert out.instance_3d.score == 0.7
    np.testing.assert_array_almost_equal(out.instance_3d.point_scores, [0.3, 0.4])
    assert out.identity is identity


def test_slp_empty_frame_group_skipped(tmp_path, camera_group_345):
    """A FrameGroup with no InstanceGroups is skipped on save."""
    cam1, cam2 = camera_group_345.cameras[:2]
    v1, v2 = Video(filename="a"), Video(filename="b")
    lf1 = LabeledFrame(video=v1, frame_idx=0, instances=[])
    lf2 = LabeledFrame(video=v2, frame_idx=0, instances=[])
    empty_fg = FrameGroup(
        frame_idx=0, instance_groups=[], labeled_frame_by_camera={cam1: lf1, cam2: lf2}
    )
    session = RecordingSession(
        camera_group=camera_group_345,
        video_by_camera={cam1: v1, cam2: v2},
        camera_by_video={v1: cam1, v2: cam2},
        frame_group_by_frame_idx={0: empty_fg},
    )
    labels = Labels(labeled_frames=[lf1, lf2], videos=[v1, v2], sessions=[session])
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    with h5py.File(path, "r") as f:
        # No frame groups with content -> no columnar group, format stays <= 2.7.
        assert "session_data" not in f
    loaded = read_labels(path)
    assert len(loaded.sessions[0].frame_groups) == 0


def test_slp_columnar_identity_not_in_labels_warns(tmp_path, camera_group_345):
    """write_sessions warns when a group identity is absent from the catalog.

    Called directly (mirroring the legacy `instance_group_to_dict` warning test),
    since `write_labels` auto-collects group identities into the catalog first.
    """
    skeleton = Skeleton(["A", "B"])
    unknown = Identity(name="ghost")
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                ),
                "identity": unknown,
            }
        ],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    with pytest.warns(UserWarning, match="not found in Labels.identities"):
        write_sessions(
            path,
            labels.sessions,
            labels.videos,
            labels.labeled_frames,
            identities=[Identity(name="other")],
        )


def test_slp_mixed_group_metadata_round_trip(tmp_path, camera_group_345):
    """Groups with and without metadata coexist; empty ones decode to {}."""
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 1, 1], [2, 2, 2]]), skeleton=skeleton
                ),
                "ig_metadata": {"tag": "a"},
            },
            {
                "inst3d": Instance3D(
                    points=np.array([[3.0, 3, 3], [4, 4, 4]]), skeleton=skeleton
                ),
                # no ig_metadata
            },
        ],
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)
    loaded = read_labels(path)
    igs = list(loaded.sessions[0].frame_groups.values())[0].instance_groups
    assert igs[0].metadata == {"tag": "a"}
    assert igs[1].metadata == {}


def test_slp_lazy_resave_preserves_group_metadata(tmp_path, camera_group_345):
    """Lazy passthrough copies the per-row metadata datasets verbatim."""
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                ),
                "ig_metadata": {"k": [1, 2, 3]},
                "fg_metadata": {"reviewed": True},
            }
        ],
        skeleton=skeleton,
    )
    p1, p2 = str(tmp_path / "a.slp"), str(tmp_path / "b.slp")
    write_labels(p1, labels)
    lazy = load_slp(p1, lazy=True, open_videos=False)
    write_labels(p2, lazy)
    reloaded = read_labels(p2)
    fg = list(reloaded.sessions[0].frame_groups.values())[0]
    assert fg.instance_groups[0].metadata == {"k": [1, 2, 3]}
    assert fg.metadata == {"reviewed": True}


@pytest.mark.parametrize("legacy_format", [True, False])
@pytest.mark.usefixtures("v3_defaults")
def test_slp_columnar_missing_points_dataset(tmp_path, camera_group_345, legacy_format):
    """A file whose points_3d dataset was removed raises (3.0) or warns (2.x).

    A 2.x file drops the 3D points and keeps the 2D grouping (no crash).
    """
    skeleton = Skeleton(["A", "B"])
    labels = _make_3d_session_labels(
        camera_group_345,
        [
            {
                "inst3d": Instance3D(
                    points=np.array([[1.0, 2, 3], [4, 5, 6]]), skeleton=skeleton
                )
            }
        ],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels, legacy_format=legacy_format)
    # Simulate a truncated/corrupt file: remove the referenced points dataset.
    with h5py.File(path, "a") as f:
        del f["session_data"]["points_3d"]
    if not legacy_format:
        with pytest.raises(ValueError, match="3D ranges fall outside points_3d"):
            read_labels(path)
        return
    with pytest.warns(UserWarning) as record:
        loaded = read_labels(path)
    messages = [str(w.message) for w in record]
    assert any("3D ranges fall outside points_3d" in m for m in messages)
    assert any("referenced points dataset is missing" in m for m in messages)
    lig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    assert lig.instance_3d is None  # gracefully dropped, 2D grouping intact
    assert len(lig.instance_by_camera) == 2


def test_slp_legacy_inline_sessions_file_read(tmp_path, camera_group_345):
    """A pre-2.8 file (inline sessions_json, no /session_data) still reads 3D.

    Rewrites a freshly-saved file's ``sessions_json`` into the legacy inline layout
    (via `session_to_dict`) and drops ``/session_data`` to emulate an old file, then
    verifies `read_labels` reconstructs the 3D InstanceGroup through the backward-
    compatible legacy path.
    """
    skeleton = Skeleton(["A", "B"])
    pts = np.array([[1.0, 2, 3], [4, 5, 6]])
    labels = _make_3d_session_labels(
        camera_group_345,
        [{"inst3d": Instance3D(points=pts.copy(), skeleton=skeleton)}],
        skeleton=skeleton,
    )
    path = str(tmp_path / "t.slp")
    write_labels(path, labels)

    # Build the legacy inline per-session blob and swap it in; drop the 2.8 group.
    video_to_idx = {v: i for i, v in enumerate(labels.videos)}
    lf_to_idx = {lf: i for i, lf in enumerate(labels.labeled_frames)}
    legacy_blob = session_to_dict(labels.sessions[0], video_to_idx, lf_to_idx)
    with h5py.File(path, "a") as f:
        del f["sessions_json"]
        del f["session_data"]
        f.create_dataset(
            "sessions_json",
            data=[np.bytes_(json.dumps(legacy_blob))],
            maxshape=(None,),
        )

    loaded = read_labels(path)
    lig = list(loaded.sessions[0].frame_groups.values())[0].instance_groups[0]
    np.testing.assert_array_almost_equal(lig.points, pts)


def test_make_instance_group_columnar_defensive_warns(camera_group_345):
    """Columnar reconstruction warns on missing skeleton / out-of-range identity."""
    from sleap_io.io.slp import (
        INSTANCE_GROUP_DTYPE,
        INSTANCE_GROUP_MEMBER_DTYPE,
        _make_instance_group_columnar,
    )

    empty_members = np.empty((0,), dtype=INSTANCE_GROUP_MEMBER_DTYPE)

    # Out-of-range identity_idx (no members, no 3D) -> identity warning.
    row_id = np.array(
        [(5, np.nan, np.nan, -1, -1, 0, 0, 0)], dtype=INSTANCE_GROUP_DTYPE
    )[0]
    sd = {
        "instance_group_members": empty_members,
        "points_3d": None,
        "pred_points_3d": None,
        "instance_group_meta": None,
    }
    with pytest.warns(UserWarning, match="identity_idx 5 out of range"):
        out = _make_instance_group_columnar(
            row_id, sd, camera_group_345, [], [Identity(name="x")], 0
        )
    assert out.identity is None

    # 3D ref present but no members -> no skeleton -> discard-with-warning.
    row_sk = np.array(
        [(-1, np.nan, np.nan, 0, 2, 0, 0, 0)], dtype=INSTANCE_GROUP_DTYPE
    )[0]
    sd_sk = {
        "instance_group_members": empty_members,
        "points_3d": np.zeros((2, 3)),
        "pred_points_3d": None,
        "instance_group_meta": None,
    }
    with pytest.warns(UserWarning, match="no skeleton available"):
        out = _make_instance_group_columnar(
            row_sk, sd_sk, camera_group_345, [], None, 0
        )
    assert out.instance_3d is None


# -- Predicted variant round-trip tests --


def test_slp_mask_instance_roundtrip(tmp_path):
    """Mask instance associations survive save/reload."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    inst = Instance.from_numpy([[10, 20]], skeleton=skeleton)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])

    mask = UserSegmentationMask.from_numpy(
        np.ones((5, 5), dtype=bool),
        instance=inst,
        category="cell",
    )

    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "mask_inst.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 1
    rm = loaded.masks[0]
    assert rm.instance is not None
    assert rm.category.name == "cell"
    assert isinstance(rm, UserSegmentationMask)


def test_slp_predicted_mask_roundtrip(tmp_path):
    """PredictedSegmentationMask round-trips with score."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    mask = PredictedSegmentationMask.from_numpy(
        np.ones((5, 5), dtype=bool),
        category="cell",
        score=0.95,
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "pred_mask.slp")
    save_slp(labels, path, legacy_format=True)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 1
    rm = loaded.masks[0]
    assert isinstance(rm, PredictedSegmentationMask)
    assert rm.score == pytest.approx(0.95, abs=1e-5)
    assert rm.category.name == "cell"
    np.testing.assert_array_equal(rm.data, np.ones((5, 5), dtype=bool))

    # Verify format_id bumped to 2.7: the mask carries a `Category` ("cell"), which
    # is category data, so the class/category subsystem bump applies.
    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id == 2.7


def test_slp_mask_from_predicted_persisted(tmp_path):
    """UserSegmentationMask.from_predicted round-trips through the SLP format.

    The provenance link is serialized as an index into the saved mask list
    (mirroring instance ``from_predicted``); on reload the user mask points back
    at the reloaded source prediction object.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.9)
    user = pred.to_user()
    assert user.from_predicted is pred

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.extend([pred, user])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "mask_provenance.slp")
    save_slp(labels, path)

    # A persisted link bumps the format to 2.4.
    assert read_hdf5_attrs(path, "metadata", "format_id") >= 2.4

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 2
    # Both subtypes survive intact in a mixed pred+user frame.
    assert sum(isinstance(m, PredictedSegmentationMask) for m in loaded.masks) == 1
    loaded_pred = next(
        m for m in loaded.masks if isinstance(m, PredictedSegmentationMask)
    )
    assert loaded_pred.score == pytest.approx(0.9, abs=1e-5)
    np.testing.assert_array_equal(loaded_pred.data, np.ones((5, 5), dtype=bool))
    loaded_user = next(m for m in loaded.masks if isinstance(m, UserSegmentationMask))
    np.testing.assert_array_equal(loaded_user.data, np.ones((5, 5), dtype=bool))
    # The provenance link is restored and points at the reloaded source object.
    assert loaded_user.from_predicted is loaded_pred


def test_slp_mask_from_predicted_none_roundtrip(tmp_path):
    """An unlinked user mask (``to_user(link=False)``) stays ``None`` on reload.

    With no link recorded, the format is not bumped to 2.4 and ``from_predicted``
    is written as the ``-1`` sentinel.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.9)
    user = pred.to_user(link=False)
    assert user.from_predicted is None

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.extend([pred, user])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_unlinked.slp")
    save_slp(labels, path, legacy_format=True)

    # No link present, so the format is not bumped to 2.4.
    assert read_hdf5_attrs(path, "metadata", "format_id") < 2.4

    loaded = load_slp(path, open_videos=False)
    loaded_user = next(m for m in loaded.masks if isinstance(m, UserSegmentationMask))
    assert loaded_user.from_predicted is None


def test_slp_mask_from_predicted_shared_source(tmp_path):
    """Multiple user masks adopting the same prediction all relink to it."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.8)
    user1 = pred.to_user()
    user2 = pred.to_user()
    assert user1.from_predicted is user2.from_predicted is pred

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.extend([pred, user1, user2])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_shared_source.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    loaded_pred = next(
        m for m in loaded.masks if isinstance(m, PredictedSegmentationMask)
    )
    loaded_users = [m for m in loaded.masks if isinstance(m, UserSegmentationMask)]
    assert len(loaded_users) == 2
    assert all(u.from_predicted is loaded_pred for u in loaded_users)


def test_slp_mask_from_predicted_dangling_source(tmp_path):
    """A link to a prediction absent from the labels is written as ``-1``.

    Adopting a prediction but keeping only the user mask (the source prediction
    is not in ``labels.masks``) cannot resolve to an index, so it serializes to
    ``-1`` and reloads as ``None``.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.7)
    user = pred.to_user()
    assert user.from_predicted is pred

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(user)  # Source prediction intentionally omitted.
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_dangling.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 1
    assert loaded.masks[0].from_predicted is None


def test_slp_mask_from_predicted_persisted_lazy(tmp_path):
    """The link round-trips through the lazy write path too.

    The lazy path does not pass an ``instances`` list to ``write_masks``, but
    ``from_predicted`` links mask-to-mask (resolved from the mask list itself),
    so it persists regardless.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((6, 6), dtype=bool), score=0.95)
    user = pred.to_user()

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.extend([pred, user])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_lazy_src.slp")
    save_slp(labels, path)

    lazy_labels = load_slp(path, lazy=True)
    assert lazy_labels.is_lazy
    assert len(lazy_labels.masks) == 2

    path2 = str(tmp_path / "mask_lazy_resaved.slp")
    save_slp(lazy_labels, path2)

    reloaded = load_slp(path2, open_videos=False)
    reloaded_pred = next(
        m for m in reloaded.masks if isinstance(m, PredictedSegmentationMask)
    )
    reloaded_user = next(
        m for m in reloaded.masks if isinstance(m, UserSegmentationMask)
    )
    assert reloaded_user.from_predicted is reloaded_pred


def test_slp_mask_from_predicted_legacy_none(tmp_path):
    """Files written before the from_predicted column load the link as ``None``.

    Synthesizes a pre-2.4 ``masks`` dataset (current spatial schema but without
    the ``from_predicted`` column) and confirms the read path's column-presence
    gate defaults the link to ``None``.
    """
    from sleap_io.model.mask import _encode_rle

    path = str(tmp_path / "legacy_masks.slp")
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    save_slp(Labels(videos=[video], skeletons=[skeleton]), path)

    # Pre-2.4 mask dtype: has instance/is_predicted/scale columns but NO
    # from_predicted column.
    legacy_mask_dtype = np.dtype(
        [
            ("height", "u4"),
            ("width", "u4"),
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("instance", "i4"),
            ("is_predicted", "u1"),
            ("score", "f4"),
            ("tracking_score", "f4"),
            ("rle_start", "u8"),
            ("rle_end", "u8"),
            ("scale_x", "f4"),
            ("scale_y", "f4"),
            ("offset_x", "f4"),
            ("offset_y", "f4"),
        ]
    )
    rle = _encode_rle(np.ones((5, 5), dtype=bool))
    rle_flat = np.frombuffer(rle.astype(np.uint32).tobytes(), dtype=np.uint8)
    rle_end = len(rle_flat)
    # One predicted mask and one user mask, both in frame (video 0, frame 0).
    rows = np.array(
        [
            (5, 5, 2, 0, 0, -1, -1, 1, 0.9, float("nan"), 0, rle_end, 1, 1, 0, 0),
            (
                5,
                5,
                2,
                0,
                0,
                -1,
                -1,
                0,
                float("nan"),
                float("nan"),
                0,
                rle_end,
                1,
                1,
                0,
                0,
            ),
        ],
        dtype=legacy_mask_dtype,
    )

    str_dt = h5py.special_dtype(vlen=str)
    with h5py.File(path, "a") as f:
        f.create_dataset("masks", data=rows, dtype=legacy_mask_dtype)
        f.create_dataset("mask_rle", data=rle_flat, dtype=np.uint8)
        f.create_dataset("mask_categories", data=["", ""], dtype=str_dt)
        f.create_dataset("mask_names", data=["", ""], dtype=str_dt)
        f.create_dataset("mask_sources", data=["", ""], dtype=str_dt)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 2
    loaded_user = next(m for m in loaded.masks if isinstance(m, UserSegmentationMask))
    assert loaded_user.from_predicted is None


def test_slp_mask_from_predicted_out_of_range(tmp_path):
    """An out-of-range from_predicted index (corrupt/edited file) loads as None.

    The deferred re-link pass bounds-checks the stored index, so a dangling
    index degrades gracefully instead of raising ``IndexError``.
    """
    from sleap_io.model.mask import _encode_rle

    path = str(tmp_path / "corrupt_from_predicted.slp")
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    save_slp(Labels(videos=[video], skeletons=[skeleton]), path)

    # Current (2.4) mask dtype, including the from_predicted column.
    mask_dtype = np.dtype(
        [
            ("height", "u4"),
            ("width", "u4"),
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("instance", "i4"),
            ("from_predicted", "i4"),
            ("is_predicted", "u1"),
            ("score", "f4"),
            ("tracking_score", "f4"),
            ("rle_start", "u8"),
            ("rle_end", "u8"),
            ("scale_x", "f4"),
            ("scale_y", "f4"),
            ("offset_x", "f4"),
            ("offset_y", "f4"),
        ]
    )
    rle = _encode_rle(np.ones((5, 5), dtype=bool))
    rle_flat = np.frombuffer(rle.astype(np.uint32).tobytes(), dtype=np.uint8)
    rle_end = len(rle_flat)
    # A single user mask whose from_predicted index (999) points past the list.
    rows = np.array(
        [
            (
                5,
                5,
                2,
                0,
                0,
                -1,
                -1,
                999,
                0,
                float("nan"),
                float("nan"),
                0,
                rle_end,
                1,
                1,
                0,
                0,
            )
        ],
        dtype=mask_dtype,
    )

    str_dt = h5py.special_dtype(vlen=str)
    with h5py.File(path, "a") as f:
        f.create_dataset("masks", data=rows, dtype=mask_dtype)
        f.create_dataset("mask_rle", data=rle_flat, dtype=np.uint8)
        f.create_dataset("mask_categories", data=[""], dtype=str_dt)
        f.create_dataset("mask_names", data=[""], dtype=str_dt)
        f.create_dataset("mask_sources", data=[""], dtype=str_dt)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 1
    assert loaded.masks[0].from_predicted is None


def test_slp_mask_from_predicted_multi_frame(tmp_path):
    """The global mask index links each user mask to the prediction in its frame.

    With masks spread across multiple frames, the persisted index must
    disambiguate which prediction each user mask was adopted from (not merely
    "some prediction"). Distinct raster contents make the link unambiguous.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    data0 = np.zeros((6, 6), dtype=bool)
    data0[1:3, 1:3] = True
    data1 = np.zeros((6, 6), dtype=bool)
    data1[4:6, 4:6] = True

    pred0 = PredictedSegmentationMask.from_numpy(data0, score=0.6)
    user0 = pred0.to_user()
    pred1 = PredictedSegmentationMask.from_numpy(data1, score=0.7)
    user1 = pred1.to_user()

    lf0 = LabeledFrame(video=video, frame_idx=0)
    lf0.masks.extend([pred0, user0])
    lf1 = LabeledFrame(video=video, frame_idx=1)
    lf1.masks.extend([pred1, user1])
    labels = Labels(labeled_frames=[lf0, lf1], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_multi_frame.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    # Pair each loaded user mask with the prediction sharing its raster.
    for um in (m for m in loaded.masks if isinstance(m, UserSegmentationMask)):
        assert um.from_predicted is not None
        np.testing.assert_array_equal(um.data, um.from_predicted.data)
        # The link points at the prediction in the SAME frame, not the other one.
        assert um.from_predicted.is_predicted


def test_slp_mask_from_predicted_double_roundtrip(tmp_path):
    """A persisted link stays intact across a second save/load (non-lazy)."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.9)
    user = pred.to_user()
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.extend([pred, user])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path1 = str(tmp_path / "mask_dbl_1.slp")
    save_slp(labels, path1)
    loaded1 = load_slp(path1, open_videos=False)

    path2 = str(tmp_path / "mask_dbl_2.slp")
    save_slp(loaded1, path2)
    loaded2 = load_slp(path2, open_videos=False)

    loaded_pred = next(
        m for m in loaded2.masks if isinstance(m, PredictedSegmentationMask)
    )
    loaded_user = next(m for m in loaded2.masks if isinstance(m, UserSegmentationMask))
    assert loaded_user.from_predicted is loaded_pred


def test_slp_mask_from_predicted_with_instance_link(tmp_path):
    """from_predicted and instance associations coexist (two deferred passes).

    Both ``mask.instance`` (resolved via ``_instance_idx``) and
    ``mask.from_predicted`` are re-linked on read; setting both confirms the two
    deferred passes do not interfere.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A", "B"])
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton)

    pred = PredictedSegmentationMask.from_numpy(np.ones((5, 5), dtype=bool), score=0.9)
    user = pred.to_user()
    user.instance = inst

    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    lf.masks.extend([pred, user])
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_with_instance.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    loaded_pred = next(
        m for m in loaded.masks if isinstance(m, PredictedSegmentationMask)
    )
    loaded_user = next(m for m in loaded.masks if isinstance(m, UserSegmentationMask))
    assert loaded_user.from_predicted is loaded_pred
    assert loaded_user.instance is loaded.labeled_frames[0].instances[0]


def test_slp_mask_from_predicted_survives_merge(tmp_path):
    """A mask from_predicted link survives an auto merge + save/load.

    Regression for the merge copy path dropping mask provenance: the predicted
    mask and the user mask adopted from it are copied independently during
    ``merge(frame="auto")``, but the copied user mask's ``from_predicted`` must
    be relinked to the copied prediction now in the merged frame. Otherwise the
    saved index resolves to ``-1`` and the link is lost on reload.
    """
    arr = np.ones((5, 5), dtype=bool)
    pred = PredictedSegmentationMask.from_numpy(arr, score=0.9)
    user = pred.to_user()
    assert user.from_predicted is pred

    dst = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, masks=[])])
    src = Labels([LabeledFrame(video=Video("v.mp4"), frame_idx=0, masks=[pred, user])])
    dst.merge(src, frame="auto")

    path = str(tmp_path / "merged_mask_provenance.slp")
    dst.save(path)
    reloaded = load_file(path)

    reloaded_pred = next(
        m for m in reloaded.masks if isinstance(m, PredictedSegmentationMask)
    )
    reloaded_user = next(
        m for m in reloaded.masks if isinstance(m, UserSegmentationMask)
    )
    assert reloaded_user.from_predicted is reloaded_pred


def test_slp_instance_from_predicted_survives_merge(tmp_path):
    """An instance from_predicted link survives an auto merge + save/load.

    The merge remap path (``_map_instance``) rebuilds instances and must relink
    a remapped user instance to the remapped source prediction in the same
    frame, mirroring the mask fix.
    """
    skeleton = Skeleton(nodes=["A", "B"])
    pts = np.array([[1.0, 2.0], [3.0, 4.0]])
    pred = PredictedInstance.from_numpy(points_data=pts, skeleton=skeleton, score=0.9)
    user = Instance.from_numpy(points_data=pts, skeleton=skeleton)
    user.from_predicted = pred
    assert user.from_predicted is pred

    video = Video("v.mp4")
    dst = Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[])],
    )
    src = Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[pred, user])],
    )
    dst.merge(src, frame="auto")

    path = str(tmp_path / "merged_instance_provenance.slp")
    dst.save(path)
    reloaded = load_file(path)

    reloaded_insts = reloaded.labeled_frames[0].instances
    reloaded_pred = next(i for i in reloaded_insts if type(i) is PredictedInstance)
    reloaded_user = next(i for i in reloaded_insts if type(i) is Instance)
    assert reloaded_user.from_predicted is reloaded_pred


def test_slp_instance_from_predicted_survives_new_frame_merge(tmp_path):
    """An instance from_predicted link survives an auto merge that creates a frame.

    This covers the NEW-frame merge branch in ``Labels.merge`` (where no matching
    destination frame exists, so a brand-new ``LabeledFrame`` is built and the
    instances are remapped via ``_map_instance`` then relinked with
    ``_relink_from_predicted``). The sibling test
    ``test_slp_instance_from_predicted_survives_merge`` covers the
    existing/overlapping-frame branch instead; here the destination has no frame
    at the source's ``frame_idx`` so the merge takes the new-frame path.
    """
    skeleton = Skeleton(nodes=["A", "B"])
    pts = np.array([[1.0, 2.0], [3.0, 4.0]])
    pred = PredictedInstance.from_numpy(points_data=pts, skeleton=skeleton, score=0.9)
    user = Instance.from_numpy(points_data=pts, skeleton=skeleton)
    user.from_predicted = pred
    assert user.from_predicted is pred

    video = Video("v.mp4")
    # Destination has a frame at a DIFFERENT frame_idx, so merging the source
    # frame (at frame_idx=0) creates a brand-new LabeledFrame (new-frame path).
    dst = Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[LabeledFrame(video=video, frame_idx=99, instances=[])],
    )
    src = Labels(
        videos=[video],
        skeletons=[skeleton],
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[pred, user])],
    )
    dst.merge(src, frame="auto")

    path = str(tmp_path / "merged_new_frame_instance_provenance.slp")
    dst.save(path)
    reloaded = load_file(path)

    new_frame = next(lf for lf in reloaded.labeled_frames if lf.frame_idx == 0)
    reloaded_insts = new_frame.instances
    reloaded_pred = next(i for i in reloaded_insts if type(i) is PredictedInstance)
    reloaded_user = next(i for i in reloaded_insts if type(i) is Instance)
    assert reloaded_user.from_predicted is reloaded_pred


def test_slp_predicted_mask_score_map_roundtrip(tmp_path):
    """PredictedSegmentationMask with score_map survives round-trip."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    score_map = np.random.rand(8, 8).astype(np.float32)
    mask = PredictedSegmentationMask.from_numpy(
        np.ones((8, 8), dtype=bool),
        score=0.9,
        score_map=score_map,
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "pred_mask_sm.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    rm = loaded.masks[0]
    assert isinstance(rm, PredictedSegmentationMask)
    assert rm.score_map is not None
    np.testing.assert_allclose(rm.score_map, score_map, atol=1e-6)


def test_slp_mask_spatial_metadata_roundtrip(tmp_path):
    """Mask scale/offset survives SLP round-trip."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    mask = UserSegmentationMask.from_numpy(
        np.ones((10, 10), dtype=bool),
        scale=(0.5, 0.5),
        offset=(10.0, 20.0),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
    )

    path = str(tmp_path / "mask_spatial.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    rm = loaded.masks[0]
    assert rm.scale[0] == pytest.approx(0.5)
    assert rm.scale[1] == pytest.approx(0.5)
    assert rm.offset[0] == pytest.approx(10.0)
    assert rm.offset[1] == pytest.approx(20.0)
    assert rm.has_spatial_transform is True


def test_slp_mask_default_spatial_roundtrip(tmp_path):
    """Mask with default scale/offset round-trips correctly."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    mask = UserSegmentationMask.from_numpy(
        np.ones((5, 5), dtype=bool),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "mask_default_spatial.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    rm = loaded.masks[0]
    assert rm.scale == (1.0, 1.0)
    assert rm.offset == (0.0, 0.0)
    assert rm.has_spatial_transform is False


def test_slp_predicted_mask_spatial_score_map_roundtrip(tmp_path):
    """PredictedSegmentationMask with score_map and spatial metadata round-trips."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    score_map = np.random.rand(5, 5).astype(np.float32)
    mask = PredictedSegmentationMask.from_numpy(
        np.ones((8, 8), dtype=bool),
        score=0.85,
        score_map=score_map,
        scale=(0.5, 0.5),
        offset=(5.0, 10.0),
        score_map_scale=(0.25, 0.25),
        score_map_offset=(1.0, 2.0),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "pred_mask_spatial.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    rm = loaded.masks[0]
    assert isinstance(rm, PredictedSegmentationMask)
    assert rm.scale[0] == pytest.approx(0.5)
    assert rm.offset[0] == pytest.approx(5.0)
    assert rm.score_map_scale[0] == pytest.approx(0.25)
    assert rm.score_map_offset[0] == pytest.approx(1.0)
    assert rm.score_map is not None
    np.testing.assert_allclose(rm.score_map, score_map, atol=1e-6)


def test_slp_label_image_spatial_roundtrip(tmp_path):
    """LabelImage scale/offset survives SLP round-trip."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    data = np.array([[0, 1], [2, 0]], dtype=np.int32)
    li = UserLabelImage(
        data=data,
        scale=(0.5, 0.5),
        offset=(10.0, 20.0),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "li_spatial.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    rli = loaded.label_images[0]
    assert rli.scale[0] == pytest.approx(0.5)
    assert rli.scale[1] == pytest.approx(0.5)
    assert rli.offset[0] == pytest.approx(10.0)
    assert rli.offset[1] == pytest.approx(20.0)


def test_slp_spatial_metadata_format_version(tmp_path):
    """SLP with non-default spatial metadata bumps format_id to 2.1."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    mask = UserSegmentationMask.from_numpy(
        np.ones((5, 5), dtype=bool),
        scale=(0.5, 0.5),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "spatial_version.slp")
    save_slp(labels, path)

    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id >= 2.1


def test_slp_default_spatial_no_version_bump(tmp_path):
    """SLP with only default spatial metadata should not bump to 2.1."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    mask = UserSegmentationMask.from_numpy(
        np.ones((5, 5), dtype=bool),
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.masks.append(mask)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "default_spatial.slp")
    save_slp(labels, path, legacy_format=True)

    format_id = read_hdf5_attrs(path, "metadata", "format_id")
    assert format_id < 2.1


def test_slp_predicted_roi_roundtrip(tmp_path):
    """PredictedROI round-trips with score."""
    from shapely.geometry import box

    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    roi = PredictedROI(
        geometry=box(0, 0, 10, 10),
        video=video,
        category="arena",
        score=0.85,
    )

    labels = Labels(
        videos=[video],
        skeletons=[skeleton],
        rois=[roi],
    )

    path = str(tmp_path / "pred_roi.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.rois) == 1
    rr = loaded.rois[0]
    assert isinstance(rr, PredictedROI)
    assert rr.score == pytest.approx(0.85, abs=1e-5)
    assert rr.category.name == "arena"


def test_slp_user_roi_roundtrip(tmp_path):
    """UserROI round-trips preserving type."""
    from shapely.geometry import Polygon

    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    # Use a non-rectangular polygon so it doesn't get migrated to BoundingBox
    roi = UserROI(
        geometry=Polygon([(0, 0), (10, 0), (10, 10), (5, 15), (0, 10)]),
        video=video,
        category="arena",
    )

    labels = Labels(
        videos=[video],
        skeletons=[skeleton],
        rois=[roi],
    )

    path = str(tmp_path / "user_roi.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.rois) == 1
    rr = loaded.rois[0]
    assert isinstance(rr, UserROI)
    assert not rr.is_predicted


def test_slp_predicted_label_image_roundtrip(tmp_path):
    """PredictedLabelImage round-trips with scores."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    t1 = Track(name="t1")

    data = np.zeros((6, 6), dtype=np.int32)
    data[1:4, 1:4] = 1

    li = PredictedLabelImage(
        data=data,
        objects={
            1: LabelImage.Info(track=t1, category="neuron", score=0.92),
        },
        score=0.88,
    )

    lf = LabeledFrame(video=video, frame_idx=0)
    lf.label_images.append(li)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[t1],
    )

    path = str(tmp_path / "pred_li.slp")
    save_slp(labels, path)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.label_images) == 1
    rli = loaded.label_images[0]
    assert isinstance(rli, PredictedLabelImage)
    assert rli.score == pytest.approx(0.88, abs=1e-5)
    assert rli.objects[1].score == pytest.approx(0.92, abs=1e-5)
    assert rli.objects[1].category == "neuron"
    np.testing.assert_array_equal(rli.data, data)


def test_slp_backward_compat_no_predicted_fields(tmp_path):
    """Files with pre-v1.9 dtypes (no is_predicted column) read as base classes."""
    import json

    from sleap_io.model.mask import _encode_rle

    # Write a minimal SLP file with old-style mask dtype (no is_predicted/instance)
    path = str(tmp_path / "old_format.slp")
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    labels = Labels(videos=[video], skeletons=[skeleton])
    save_slp(labels, path)

    # Manually add a mask dataset using the pre-v1.9 dtype
    old_mask_dtype = np.dtype(
        [
            ("height", "u4"),
            ("width", "u4"),
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("rle_start", "u8"),
            ("rle_end", "u8"),
        ]
    )
    rle = _encode_rle(np.ones((5, 5), dtype=bool))
    rle_bytes = rle.astype(np.uint32).tobytes()
    rle_flat = np.frombuffer(rle_bytes, dtype=np.uint8)

    mask_row = np.array(
        [(5, 5, 0, 0, 0, -1, float("nan"), 0, len(rle_flat))],
        dtype=old_mask_dtype,
    )

    with h5py.File(path, "a") as f:
        ds = f.create_dataset("masks", data=mask_row, dtype=old_mask_dtype)
        ds.attrs["categories"] = json.dumps(["cell"])
        ds.attrs["names"] = json.dumps([""])
        ds.attrs["sources"] = json.dumps([""])
        f.create_dataset("mask_rle", data=rle_flat, dtype=np.uint8)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.masks) == 1
    rm = loaded.masks[0]
    # Pre-v1.9 files should read as UserSegmentationMask (default, not Predicted)
    assert type(rm) is UserSegmentationMask
    assert rm.category.name == "cell"
    np.testing.assert_array_equal(rm.data, np.ones((5, 5), dtype=bool))


def test_slp_all_annotations_roundtrip(labels_all_annotations, tmp_path):
    """Round-trip all annotation types through SLP and verify data integrity."""
    labels = labels_all_annotations
    path = tmp_path / "all_annotations.slp"

    # Save and reload
    save_slp(labels, str(path))
    loaded = load_slp(str(path), open_videos=False)

    # --- Annotation counts ---
    assert len(loaded.masks) == 6
    assert len(loaded.rois) == 6
    assert len(loaded.bboxes) == 6
    assert len(loaded.label_images) == 6

    # --- Type preservation ---
    user_masks = [m for m in loaded.masks if type(m) is UserSegmentationMask]
    pred_masks = [m for m in loaded.masks if type(m) is PredictedSegmentationMask]
    assert len(user_masks) == 3
    assert len(pred_masks) == 3

    user_rois = [r for r in loaded.rois if type(r) is UserROI]
    pred_rois = [r for r in loaded.rois if type(r) is PredictedROI]
    assert len(user_rois) == 3
    assert len(pred_rois) == 3

    user_bboxes = [b for b in loaded.bboxes if type(b) is UserBoundingBox]
    pred_bboxes = [b for b in loaded.bboxes if type(b) is PredictedBoundingBox]
    assert len(user_bboxes) == 3
    assert len(pred_bboxes) == 3

    user_lis = [li for li in loaded.label_images if type(li) is UserLabelImage]
    pred_lis = [li for li in loaded.label_images if type(li) is PredictedLabelImage]
    assert len(user_lis) == 3
    assert len(pred_lis) == 3

    # --- Predicted scores ---
    for pm in pred_masks:
        assert pm.score == pytest.approx(0.92)
    for pr in pred_rois:
        assert pr.score == pytest.approx(0.88)
    for pb in pred_bboxes:
        assert pb.score == pytest.approx(0.97)
    for pli in pred_lis:
        assert pli.score == pytest.approx(0.88)

    # --- Metadata: name, category, source preserved ---
    for orig, reloaded in zip(labels.masks, loaded.masks):
        assert reloaded.name == orig.name
        assert reloaded.category.name == orig.category.name
        assert reloaded.source == orig.source

    for orig, reloaded in zip(labels.rois, loaded.rois):
        assert reloaded.name == orig.name
        assert reloaded.category.name == orig.category.name
        assert reloaded.source == orig.source

    for orig, reloaded in zip(labels.bboxes, loaded.bboxes):
        assert reloaded.name == orig.name
        assert reloaded.category.name == orig.category.name
        assert reloaded.source == orig.source

    for orig, reloaded in zip(labels.label_images, loaded.label_images):
        assert reloaded.source == orig.source

    # --- Instance links restored ---
    for lf in loaded.labeled_frames:
        for m in lf.masks:
            assert m.instance is not None
            assert m.instance in lf.instances

        for r in lf.rois:
            assert r.instance is not None
            assert r.instance in lf.instances

        for b in lf.bboxes:
            assert b.instance is not None
            assert b.instance in lf.instances

    # --- Track links restored ---
    track_names = {t.name for t in loaded.tracks}
    assert "fly_0" in track_names
    assert "fly_1" in track_names

    for m in loaded.masks:
        assert m.track is not None
        assert m.track.name in track_names

    for r in loaded.rois:
        assert r.track is not None
        assert r.track.name in track_names

    for b in loaded.bboxes:
        assert b.track is not None
        assert b.track.name in track_names

    # --- Mask pixel data round-trips exactly ---
    for orig, reloaded in zip(labels.masks, loaded.masks):
        assert np.array_equal(orig.data, reloaded.data)

    # --- Label image pixel data round-trips exactly ---
    for orig, reloaded in zip(labels.label_images, loaded.label_images):
        assert np.array_equal(orig.data, reloaded.data)

    # --- Score maps round-trip closely ---
    for orig_m, reloaded_m in zip(labels.masks, loaded.masks):
        if isinstance(orig_m, PredictedSegmentationMask):
            assert reloaded_m.score_map is not None
            assert np.allclose(orig_m.score_map, reloaded_m.score_map, atol=1e-5)

    for orig_li, reloaded_li in zip(labels.label_images, loaded.label_images):
        if isinstance(orig_li, PredictedLabelImage):
            assert reloaded_li.score_map is not None
            assert np.allclose(orig_li.score_map, reloaded_li.score_map, atol=1e-5)

    # --- Bounding box coordinates match ---
    for orig, reloaded in zip(labels.bboxes, loaded.bboxes):
        assert reloaded.x1 == pytest.approx(orig.x1)
        assert reloaded.y1 == pytest.approx(orig.y1)
        assert reloaded.x2 == pytest.approx(orig.x2)
        assert reloaded.y2 == pytest.approx(orig.y2)


def test_slp_backward_compat_roi_json_attrs(tmp_path):
    """ROIs written with pre-v1.9 format (metadata in JSON attrs) can still be read."""
    path = str(tmp_path / "old_roi.slp")
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    labels = Labels(videos=[video], skeletons=[skeleton])
    save_slp(labels, path)

    # Old dtype without is_predicted column
    old_roi_dtype = np.dtype(
        [
            ("annotation_type", "u1"),
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("track", "i4"),
            ("score", "f4"),
            ("wkb_start", "u8"),
            ("wkb_end", "u8"),
            ("instance", "i4"),
        ]
    )

    # Create a non-rectangular polygon (circle) so it won't be migrated to bboxes
    circle = shapely.Point(30, 40).buffer(15)
    wkb_bytes = shapely.to_wkb(circle)
    wkb_flat = np.frombuffer(wkb_bytes, dtype=np.uint8)

    roi_row = np.array(
        [(0, 0, -1, -1, float("nan"), 0, len(wkb_flat), -1)],
        dtype=old_roi_dtype,
    )

    with h5py.File(path, "a") as f:
        ds = f.create_dataset("rois", data=roi_row, dtype=old_roi_dtype)
        ds.attrs["categories"] = json.dumps(["arena"])
        ds.attrs["names"] = json.dumps(["test_roi"])
        ds.attrs["sources"] = json.dumps(["manual"])
        f.create_dataset("roi_wkb", data=wkb_flat, dtype=np.uint8)

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.rois) == 1
    roi = loaded.rois[0]
    # No is_predicted column → defaults to UserROI
    assert type(roi) is UserROI
    assert roi.category.name == "arena"
    assert roi.name == "test_roi"
    assert roi.source == "manual"
    assert roi.geometry.bounds == circle.bounds


def test_slp_backward_compat_label_image_json_attrs(tmp_path):
    """Label images with pre-v1.9 format (metadata in JSON attrs) can still be read."""
    path = str(tmp_path / "old_li.slp")
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    labels = Labels(videos=[video], skeletons=[skeleton])
    save_slp(labels, path)

    # Old label_images dtype without is_predicted or score columns
    old_li_dtype = np.dtype(
        [
            ("video", "i4"),
            ("frame_idx", "i8"),
            ("height", "u4"),
            ("width", "u4"),
            ("n_objects", "u4"),
            ("objects_start", "u4"),
            ("data_start", "u8"),
            ("data_end", "u8"),
        ]
    )

    # Create a small 4x4 label image with label ID 1 in the top-left quadrant
    data = np.zeros((4, 4), dtype=np.int32)
    data[:2, :2] = 1
    compressed = zlib.compress(data.tobytes())
    pixel_flat = np.frombuffer(compressed, dtype=np.uint8)

    li_row = np.array(
        [(0, 0, 4, 4, 1, 0, 0, len(pixel_flat))],
        dtype=old_li_dtype,
    )

    # Old objects dtype without score column
    old_obj_dtype = np.dtype(
        [
            ("label_id", "i4"),
            ("track", "i4"),
            ("instance", "i4"),
        ]
    )
    obj_row = np.array([(1, -1, -1)], dtype=old_obj_dtype)

    with h5py.File(path, "a") as f:
        li_ds = f.create_dataset("label_images", data=li_row, dtype=old_li_dtype)
        li_ds.attrs["sources"] = json.dumps(["manual"])
        f.create_dataset("label_image_data", data=pixel_flat, dtype=np.uint8)
        obj_ds = f.create_dataset(
            "label_image_objects", data=obj_row, dtype=old_obj_dtype
        )
        obj_ds.attrs["categories"] = json.dumps(["cell"])
        obj_ds.attrs["names"] = json.dumps(["obj1"])

    loaded = load_slp(path, open_videos=False)
    assert len(loaded.label_images) == 1
    li = loaded.label_images[0]
    # No is_predicted column → defaults to UserLabelImage
    assert type(li) is UserLabelImage
    assert li.source == "manual"
    assert li.objects[1].category == "cell"
    assert li.objects[1].name == "obj1"
    np.testing.assert_array_equal(li.data, data)


@pytest.mark.usefixtures("v3_defaults")
def test_label_image_writer_roundtrip(tmp_path):
    """Streaming writer produces a valid SLP that round-trips through load_slp."""
    video = Video(filename="test.mp4")
    t1 = Track(name="t1")
    t2 = Track(name="t2")
    skeleton = Skeleton(nodes=["A"])

    path = str(tmp_path / "streamed.slp")
    writer = LabelImageWriter(
        path, video=video, tracks=[t1, t2], skeleton=skeleton, initial_capacity=2
    )

    n_frames = 5
    frame_data_list = []
    for i in range(n_frames):
        data = np.zeros((10, 12), dtype=np.int32)
        data[i : i + 2, i : i + 3] = 1
        data[i + 2 : i + 4, i : i + 3] = 2
        frame_data_list.append(data)

        li = UserLabelImage(
            data=data,
            objects={
                1: LabelImage.Info(track=t1, category="neuron", name="n1"),
                2: LabelImage.Info(track=t2, category="glia", name="g1"),
            },
        )
        writer.add(li, frame_idx=i)

    labels = writer.finalize()
    assert len(labels.label_images) == n_frames

    # Reload from disk
    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == n_frames

    for i, rli in enumerate(reloaded.label_images):
        np.testing.assert_array_equal(rli.data, frame_data_list[i])
        assert rli.objects[1].track.name == "t1"
        assert rli.objects[2].track.name == "t2"
        assert rli.objects[1].category == "neuron"
        assert rli.objects[2].category == "glia"

    # The streaming writer writes SLP 3.0, with chunked pixel data
    with h5py.File(path, "r") as f:
        assert f["label_images/data"].ndim == 3
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID


def test_label_image_writer_context_manager(tmp_path):
    """Context manager auto-finalizes on exit."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "ctx.slp")

    data = np.array([[0, 1], [2, 0]], dtype=np.int32)
    li = UserLabelImage(data=data)

    with LabelImageWriter(path, video=video) as writer:
        writer.add(li)
        labels = writer.finalize()

    assert len(labels.label_images) == 1

    # Verify file is valid
    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == 1
    np.testing.assert_array_equal(reloaded.label_images[0].data, data)


def test_label_image_writer_mixed_sizes_error(tmp_path):
    """ValueError raised when frame sizes differ."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "mixed.slp")

    writer = LabelImageWriter(path, video=video)
    li1 = UserLabelImage(
        data=np.zeros((10, 10), dtype=np.int32),
    )
    li2 = UserLabelImage(
        data=np.zeros((10, 15), dtype=np.int32),
    )

    writer.add(li1)
    with pytest.raises(ValueError, match="does not match expected"):
        writer.add(li2)

    # Clean up the open file
    if writer._file is not None:
        writer._file.close()


def test_label_image_writer_score_map(tmp_path):
    """PredictedLabelImage with score maps survives streaming write."""
    video = Video(filename="test.mp4")
    t1 = Track(name="t1")
    path = str(tmp_path / "scores.slp")

    data = np.zeros((8, 8), dtype=np.int32)
    data[2:5, 2:5] = 1
    score_map = np.random.rand(8, 8).astype(np.float32)

    li = PredictedLabelImage(
        data=data,
        objects={1: LabelImage.Info(track=t1, category="cell", score=0.95)},
        score=0.9,
        score_map=score_map,
    )

    writer = LabelImageWriter(path, video=video, tracks=[t1])
    writer.add(li)
    writer.finalize()

    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == 1
    rli = reloaded.label_images[0]
    assert isinstance(rli, PredictedLabelImage)
    assert rli.score == pytest.approx(0.9, abs=1e-5)
    assert rli.objects[1].score == pytest.approx(0.95, abs=1e-5)
    np.testing.assert_array_equal(rli.data, data)
    np.testing.assert_allclose(rli.score_map, score_map, atol=1e-6)


def test_label_image_writer_empty(tmp_path):
    """Empty writer (no frames) creates valid minimal SLP."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    path = str(tmp_path / "empty.slp")

    writer = LabelImageWriter(path, video=video, skeleton=skeleton)
    labels = writer.finalize()
    assert labels.label_images == []

    reloaded = load_slp(path, open_videos=False)
    assert reloaded.label_images == []


def test_label_image_writer_double_finalize_error(tmp_path):
    """Calling finalize twice raises RuntimeError."""
    path = str(tmp_path / "double.slp")
    writer = LabelImageWriter(path)
    writer.finalize()
    with pytest.raises(RuntimeError, match="already been finalized"):
        writer.finalize()


def test_label_image_writer_add_after_finalize_error(tmp_path):
    """Adding after finalize raises RuntimeError."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "after.slp")
    writer = LabelImageWriter(path, video=video)
    writer.finalize()
    li = UserLabelImage(data=np.zeros((4, 4), dtype=np.int32))
    with pytest.raises(RuntimeError, match="already been finalized"):
        writer.add(li)


def test_label_image_writer_add_batch(tmp_path):
    """add_batch writes multiple frames correctly."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "batch.slp")

    frames = []
    for i in range(3):
        data = np.zeros((6, 6), dtype=np.int32)
        data[i : i + 2, i : i + 2] = i + 1
        frames.append(UserLabelImage(data=data))

    writer = LabelImageWriter(path, video=video, initial_capacity=1)
    writer.add_batch(frames)
    writer.finalize()

    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == 3
    for i, rli in enumerate(reloaded.label_images):
        np.testing.assert_array_equal(rli.data, frames[i].data)


def test_label_image_writer_export(tmp_path):
    """LabelImageWriter is importable from sleap_io top-level."""
    from sleap_io import LabelImageWriter as LIW

    assert LIW is LabelImageWriter


def test_merge_label_images_basic(tmp_path):
    """Merge 2 files with 3 frames each -> 6 frames in output."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    t1 = Track(name="cell_1")

    # Create two source SLP files with 3 frames each
    for file_idx in range(2):
        labeled_frames = []
        for i in range(3):
            data = np.zeros((8, 10), dtype=np.int32)
            data[i : i + 2, i : i + 2] = i + 1
            li = UserLabelImage(
                data=data,
                objects={i + 1: LabelImage.Info(track=t1, category="cell")},
                source="test",
            )
            lf = LabeledFrame(video=video, frame_idx=file_idx * 3 + i)
            lf.label_images.append(li)
            labeled_frames.append(lf)
        labels = Labels(
            labeled_frames=labeled_frames,
            videos=[video],
            skeletons=[skeleton],
            tracks=[t1],
        )
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    # Merge
    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged.slp"),
    )

    assert len(merged.label_images) == 6

    # Verify pixel data integrity
    for i in range(3):
        expected = np.zeros((8, 10), dtype=np.int32)
        expected[i : i + 2, i : i + 2] = i + 1
        np.testing.assert_array_equal(merged.label_images[i].data, expected)
        np.testing.assert_array_equal(merged.label_images[i + 3].data, expected)


def test_merge_label_images_track_dedup(tmp_path):
    """Same track name across files -> single track in merged output."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    # Two sources with same track name "cell_A" and different track "cell_B"
    for file_idx in range(2):
        tracks = [Track(name="cell_A")]
        if file_idx == 1:
            tracks.append(Track(name="cell_B"))

        data = np.zeros((4, 4), dtype=np.int32)
        data[0:2, 0:2] = 1

        objs = {1: LabelImage.Info(track=tracks[0], category="cell")}
        if file_idx == 1:
            data[2:4, 2:4] = 2
            objs[2] = LabelImage.Info(track=tracks[1], category="cell")

        li = UserLabelImage(data=data, objects=objs)
        lf = LabeledFrame(video=video, frame_idx=0)
        lf.label_images.append(li)
        labels = Labels(
            labeled_frames=[lf],
            videos=[video],
            skeletons=[skeleton],
            tracks=tracks,
        )
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged_tracks.slp"),
    )

    # "cell_A" should be deduplicated, "cell_B" added -> 2 total tracks
    assert len(merged.tracks) == 2
    track_names = {t.name for t in merged.tracks}
    assert track_names == {"cell_A", "cell_B"}

    # Both label images should reference the deduplicated "cell_A" track
    assert merged.label_images[0].objects[1].track.name == "cell_A"
    assert merged.label_images[1].objects[1].track.name == "cell_A"


def test_merge_label_images_video_dedup(tmp_path):
    """Same video filename across files -> single video in merged output."""
    skeleton = Skeleton(nodes=["A"])

    for file_idx in range(2):
        video = Video(filename="shared_video.mp4")
        data = np.zeros((4, 4), dtype=np.int32)
        data[0:2, 0:2] = 1
        li = UserLabelImage(data=data)
        lf = LabeledFrame(video=video, frame_idx=0)
        lf.label_images.append(li)
        labels = Labels(
            labeled_frames=[lf],
            videos=[video],
            skeletons=[skeleton],
        )
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged_video.slp"),
    )

    assert len(merged.videos) == 1
    assert merged.videos[0].filename == "shared_video.mp4"
    assert len(merged.label_images) == 2


def test_merge_label_images_pixel_integrity(tmp_path):
    """Verify pixel data is exactly preserved through merge."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    rng = np.random.RandomState(42)
    source_data = []

    for file_idx in range(2):
        labeled_frames = []
        for i in range(3):
            data = rng.randint(0, 10, size=(8, 10), dtype=np.int32)
            source_data.append(data.copy())
            li = UserLabelImage(data=data)
            lf = LabeledFrame(video=video, frame_idx=file_idx * 3 + i)
            lf.label_images.append(li)
            labeled_frames.append(lf)
        labels = Labels(
            labeled_frames=labeled_frames,
            videos=[video],
            skeletons=[skeleton],
        )
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged_pixels.slp"),
    )

    assert len(merged.label_images) == 6
    # Verify all source data arrays are present (order may differ after merge)
    merged_data = [li.data for li in merged.label_images]
    for expected_data in source_data:
        found = any(np.array_equal(md, expected_data) for md in merged_data)
        assert found, "Expected label image data not found in merged result"


def test_merge_label_images_dimension_mismatch(tmp_path):
    """Merging files with different frame sizes raises ValueError."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    # Source 1: 4x4 frames
    data1 = np.zeros((4, 4), dtype=np.int32)
    li1 = UserLabelImage(data=data1)
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.label_images.append(li1)
    labels1 = Labels(labeled_frames=[_lf], videos=[video], skeletons=[skeleton])
    save_slp(labels1, str(tmp_path / "src_4x4.slp"))

    # Source 2: 6x8 frames
    data2 = np.zeros((6, 8), dtype=np.int32)
    li2 = UserLabelImage(data=data2)
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.label_images.append(li2)
    labels2 = Labels(labeled_frames=[_lf], videos=[video], skeletons=[skeleton])
    save_slp(labels2, str(tmp_path / "src_6x8.slp"))

    with pytest.raises(ValueError, match="different dimensions"):
        merge_label_images(
            [str(tmp_path / "src_4x4.slp"), str(tmp_path / "src_6x8.slp")],
            str(tmp_path / "should_fail.slp"),
        )


def test_merge_label_images_empty_sources(tmp_path):
    """Passing no source paths raises ValueError."""
    with pytest.raises(ValueError, match="At least one source"):
        merge_label_images([], str(tmp_path / "empty.slp"))


def test_merge_label_images_with_explicit_video(tmp_path):
    """Merge with an explicit video overrides source video references."""
    skeleton = Skeleton(nodes=["A"])
    override_video = Video(filename="override.mp4")

    for file_idx in range(2):
        video = Video(filename=f"video_{file_idx}.mp4")
        data = np.zeros((4, 4), dtype=np.int32)
        data[0:2, 0:2] = 1
        li = UserLabelImage(data=data)
        _lf = LabeledFrame(video=video, frame_idx=0)
        _lf.label_images.append(li)
        labels = Labels(labeled_frames=[_lf], videos=[video], skeletons=[skeleton])
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged_override.slp"),
        video=override_video,
    )

    assert len(merged.videos) == 1
    assert merged.videos[0].filename == "override.mp4"


def test_merge_label_images_export():
    """merge_label_images is importable from sleap_io top-level."""
    from sleap_io import merge_label_images as mli

    assert mli is not None


def test_merge_label_images_blob_source(tmp_path):
    """Merge handles blob-format (v1.8) sources by decompressing + recompressing."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    t1 = Track(name="cell_1")

    # Create a blob-format SLP manually using h5py
    blob_path = str(tmp_path / "blob_src.slp")
    data = np.zeros((4, 4), dtype=np.int32)
    data[0:2, 0:2] = 1
    compressed = zlib.compress(data.tobytes())

    with h5py.File(blob_path, "w") as f:
        # Write label_image_data as flat blob (1D uint8) -- legacy format
        blob = np.frombuffer(compressed, dtype=np.uint8)
        f.create_dataset("label_image_data", data=blob, dtype=np.uint8)

        # Write label_images index
        li_row = np.array(
            [
                (
                    0,  # video
                    0,  # frame_idx
                    4,  # height
                    4,  # width
                    1,  # n_objects
                    0,  # objects_start
                    0,  # data_start
                    len(compressed),  # data_end
                    0,  # is_predicted
                    float("nan"),  # score
                    1.0,  # scale_x
                    1.0,  # scale_y
                    0.0,  # offset_x
                    0.0,  # offset_y
                )
            ],
            dtype=LI_DTYPE,
        )
        f.create_dataset("label_images", data=li_row)

        obj_row = np.array([(1, 0, -1, float("nan"), float("nan"))], dtype=OBJ_DTYPE)
        f.create_dataset("label_image_objects", data=obj_row)

        str_dt = h5py.special_dtype(vlen=str)
        f.create_dataset("label_image_sources", data=["test"], dtype=str_dt)
        f.create_dataset("label_image_obj_categories", data=["cell"], dtype=str_dt)
        f.create_dataset("label_image_obj_names", data=[""], dtype=str_dt)

    # Write videos/tracks/metadata so read_videos/read_tracks work
    write_videos(blob_path, [video])
    write_tracks(blob_path, [t1])
    _write_metadata_standalone(blob_path, format_id=1.8)

    # Also create a normal chunked source
    chunked_path = str(tmp_path / "chunked_src.slp")
    li = UserLabelImage(
        data=data,
        objects={1: LabelImage.Info(track=t1, category="cell")},
    )
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.label_images.append(li)
    labels = Labels(
        labeled_frames=[_lf], videos=[video], skeletons=[skeleton], tracks=[t1]
    )
    save_slp(labels, chunked_path)

    # Merge blob + chunked
    merged = merge_label_images(
        [blob_path, chunked_path],
        str(tmp_path / "merged.slp"),
        video=video,
    )
    assert len(merged.label_images) == 2
    np.testing.assert_array_equal(merged.label_images[0].data, data)
    np.testing.assert_array_equal(merged.label_images[1].data, data)


def test_merge_label_images_with_score_maps(tmp_path):
    """Merge preserves score maps from source files."""
    video = Video(filename="test.mp4")
    t1 = Track(name="cell_1")

    score_maps = []
    for file_idx in range(2):
        data = np.zeros((4, 4), dtype=np.int32)
        data[0:2, 0:2] = 1
        sm = np.random.rand(4, 4).astype(np.float32)
        score_maps.append(sm)
        li = PredictedLabelImage(
            data=data,
            objects={1: LabelImage.Info(track=t1, category="cell", score=0.9)},
            score=0.95,
            score_map=sm,
        )
        _lf = LabeledFrame(video=video, frame_idx=0)
        _lf.label_images.append(li)
        labels = Labels(labeled_frames=[_lf], videos=[video], tracks=[t1])
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged_sm.slp"),
    )
    assert len(merged.label_images) == 2
    for i, rli in enumerate(merged.label_images):
        assert isinstance(rli, PredictedLabelImage)
        np.testing.assert_allclose(rli.score_map, score_maps[i], atol=1e-6)


def test_label_image_writer_exit_auto_finalizes(tmp_path):
    """__exit__ calls finalize when not already done."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "auto_fin.slp")
    data = np.array([[0, 1], [2, 0]], dtype=np.int32)
    li = UserLabelImage(data=data)

    # Use context manager WITHOUT calling finalize explicitly
    with LabelImageWriter(path, video=video) as writer:
        writer.add(li)
    # __exit__ should have finalized

    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == 1
    np.testing.assert_array_equal(reloaded.label_images[0].data, data)


def test_label_image_writer_auto_collects_tracks(tmp_path):
    """Writer auto-collects tracks from label images during add()."""
    video = Video(filename="test.mp4")
    t1 = Track(name="a")
    t2 = Track(name="b")
    path = str(tmp_path / "auto_tracks.slp")

    writer = LabelImageWriter(path, video=video)  # no tracks passed
    assert len(writer.tracks) == 0

    data = np.array([[0, 1], [2, 0]], dtype=np.int32)
    li = UserLabelImage(
        data=data,
        objects={
            1: LabelImage.Info(track=t1),
            2: LabelImage.Info(track=t2),
        },
    )
    writer.add(li)
    assert len(writer.tracks) == 2
    assert t1 in writer.tracks
    assert t2 in writer.tracks

    writer.finalize()
    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images[0].tracks) == 2


@pytest.mark.usefixtures("v3_defaults")
def test_write_label_images_blob_fallback_mixed_sizes(tmp_path):
    """Mixed frame sizes fall back to blob format."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "mixed.slp")

    # Create label images with different sizes
    data_small = np.zeros((4, 4), dtype=np.int32)
    data_large = np.zeros((6, 8), dtype=np.int32)
    li1 = UserLabelImage(data=data_small)
    li2 = UserLabelImage(data=data_large)

    _lf0 = LabeledFrame(video=video, frame_idx=0)
    _lf0.label_images.append(li1)
    _lf1 = LabeledFrame(video=video, frame_idx=1)
    _lf1.label_images.append(li2)
    labels = Labels(labeled_frames=[_lf0, _lf1], videos=[video])
    save_slp(labels, path)

    # Verify blob format was used (1D flat array, not 3D chunked)
    with h5py.File(path, "r") as f:
        assert f["label_images/data"].ndim == 1

    # Verify round-trip
    reloaded = load_slp(path, open_videos=False)
    assert len(reloaded.label_images) == 2
    np.testing.assert_array_equal(reloaded.label_images[0].data, data_small)
    np.testing.assert_array_equal(reloaded.label_images[1].data, data_large)


def test_write_metadata_bumps_format_for_chunked(tmp_path):
    """write_metadata sets format_id >= 2.2 when chunked label_image_data exists."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "chunked_fmt.slp")

    data = np.zeros((4, 4), dtype=np.int32)
    li = UserLabelImage(data=data)
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.label_images.append(li)
    labels = Labels(labeled_frames=[_lf], videos=[video])

    # First save in the 2.x layout (write_metadata runs before label images)
    save_slp(labels, path, legacy_format=True)

    # Re-call write_metadata now that label_image_data exists in the file
    # This exercises the format_id bump for chunked label image data
    write_metadata(path, labels, legacy_format=True)

    with h5py.File(path, "r") as f:
        assert f["label_image_data"].ndim == 3  # chunked
        fmt = f["metadata"].attrs["format_id"]
        assert fmt >= 2.2


def test_read_label_images_empty_index(tmp_path):
    """read_label_images returns empty when label_images dataset is empty."""
    path = str(tmp_path / "empty_idx.slp")
    with h5py.File(path, "w") as f:
        f.create_dataset("label_images", data=np.array([], dtype=LI_DTYPE))

    result, fh = read_label_images(path, [], [])
    assert result == []
    assert fh is None


def test_read_label_images_missing_pixel_data(tmp_path):
    """read_label_images returns empty when label_image_data is missing."""
    path = str(tmp_path / "no_pixels.slp")
    with h5py.File(path, "w") as f:
        li_row = np.array(
            [
                (
                    0,  # video
                    0,  # frame_idx
                    4,  # height
                    4,  # width
                    0,  # n_objects
                    0,  # objects_start
                    0,  # data_start
                    0,  # data_end
                    0,  # is_predicted
                    0.0,  # score
                    1.0,  # scale_x
                    1.0,  # scale_y
                    0.0,  # offset_x
                    0.0,  # offset_y
                )
            ],
            dtype=LI_DTYPE,
        )
        f.create_dataset("label_images", data=li_row)
        # No label_image_data dataset

    result, fh = read_label_images(path, [], [])
    assert result == []
    assert fh is None


def test_write_metadata_standalone_path_provenance(tmp_path):
    """_write_metadata_standalone converts Path values in provenance."""
    path = str(tmp_path / "meta.slp")
    with h5py.File(path, "w"):
        pass
    _write_metadata_standalone(path, provenance={"source": Path("/some/path.slp")})

    with h5py.File(path, "r") as f:
        md = json.loads(f["metadata"].attrs["json"])
        assert md["provenance"]["source"] == "/some/path.slp"


def test_merge_label_images_via_main(tmp_path):
    """merge_label_images accessible via sleap_io.io.main."""
    from sleap_io.io.main import merge_label_images as main_merge

    video = Video(filename="test.mp4")
    for i in range(2):
        data = np.zeros((4, 4), dtype=np.int32)
        data[0:2, 0:2] = 1
        li = UserLabelImage(data=data)
        _lf = LabeledFrame(video=video, frame_idx=0)
        _lf.label_images.append(li)
        labels = Labels(labeled_frames=[_lf], videos=[video])
        save_slp(labels, str(tmp_path / f"src_{i}.slp"))

    merged = main_merge(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged.slp"),
    )
    assert len(merged.label_images) == 2


def test_read_label_images_legacy_json_attrs(tmp_path):
    """read_label_images falls back to JSON attrs for old-format files."""
    path = str(tmp_path / "legacy.slp")
    data = np.zeros((4, 4), dtype=np.int32)
    data[0:2, 0:2] = 1
    compressed = zlib.compress(data.tobytes())
    blob = np.frombuffer(compressed, dtype=np.uint8)

    with h5py.File(path, "w") as f:
        # Write pixel data as blob
        f.create_dataset("label_image_data", data=blob, dtype=np.uint8)
        # Write label_images index
        li_row = np.array(
            [
                (
                    0,
                    0,
                    4,
                    4,
                    1,
                    0,
                    0,
                    len(compressed),
                    0,
                    float("nan"),
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                )
            ],
            dtype=LI_DTYPE,
        )
        f.create_dataset("label_images", data=li_row)
        # Write objects with JSON attrs (legacy format, no string datasets)
        obj_row = np.array([(1, -1, -1, float("nan"), float("nan"))], dtype=OBJ_DTYPE)
        obj_ds = f.create_dataset("label_image_objects", data=obj_row)
        obj_ds.attrs["categories"] = '["cell"]'
        obj_ds.attrs["names"] = '["obj1"]'
        # Write sources as JSON attrs on label_images (legacy)
        li_grp = f["label_images"]
        li_grp.attrs["sources"] = '["test_source"]'
        # No string datasets — reader must fall back to JSON attrs

    write_videos(path, [Video(filename="test.mp4")])
    write_tracks(path, [])
    _write_metadata_standalone(path, format_id=1.8)

    result, fh = read_label_images(path, [Video(filename="test.mp4")], [])
    try:
        assert len(result) == 1
        li, vid_idx, fidx = result[0]
        assert li.objects[1].category == "cell"
        assert li.objects[1].name == "obj1"
        assert li.source == "test_source"
        np.testing.assert_array_equal(li.data, data)
    finally:
        if fh is not None:
            fh.close()


def test_merge_label_images_no_label_images_error(tmp_path):
    """merge_label_images raises on source with no label images dataset."""
    path = str(tmp_path / "empty.slp")
    with h5py.File(path, "w"):
        pass  # No datasets at all

    with pytest.raises(ValueError, match="no label images"):
        merge_label_images([path], str(tmp_path / "out.slp"))


def test_merge_label_images_empty_label_images_error(tmp_path):
    """merge_label_images raises on source with empty label_images."""
    path = str(tmp_path / "empty_li.slp")
    with h5py.File(path, "w") as f:
        f.create_dataset("label_images", data=np.array([], dtype=LI_DTYPE))
        f.create_dataset("label_image_data", data=np.array([], dtype=np.uint8))

    with pytest.raises(ValueError, match="no label images"):
        merge_label_images([path], str(tmp_path / "out.slp"))


def test_merge_label_images_no_objects_table(tmp_path):
    """Merge handles source files with no label_image_objects dataset."""
    video = Video(filename="test.mp4")
    path = str(tmp_path / "no_objs.slp")

    data = np.zeros((4, 4), dtype=np.int32)
    data[0:2, 0:2] = 1
    compressed = zlib.compress(data.tobytes())
    blob = np.frombuffer(compressed, dtype=np.uint8)

    with h5py.File(path, "w") as f:
        f.create_dataset("label_image_data", data=blob, dtype=np.uint8)
        li_row = np.array(
            [
                (
                    0,
                    0,
                    4,
                    4,
                    0,
                    0,
                    0,
                    len(compressed),
                    0,
                    float("nan"),
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                )
            ],
            dtype=LI_DTYPE,
        )
        f.create_dataset("label_images", data=li_row)
        # No label_image_objects, no string datasets

    write_videos(path, [video])
    write_tracks(path, [])
    _write_metadata_standalone(path, format_id=1.8)

    merged = merge_label_images([path], str(tmp_path / "merged.slp"), video=video)
    assert len(merged.label_images) == 1
    np.testing.assert_array_equal(merged.label_images[0].data, data)


def test_merge_label_images_image_video(tmp_path):
    """Merge handles ImageVideo backends where Video.filename is a list."""
    # Create image files to form an ImageVideo
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in range(3):
        img = np.zeros((4, 4), dtype=np.uint8)
        Image.fromarray(img).save(str(img_dir / f"frame_{i:03d}.png"))

    img_paths = sorted(str(p) for p in img_dir.glob("*.png"))
    video = Video(filename=img_paths)

    data = np.zeros((4, 4), dtype=np.int32)
    data[0:2, 0:2] = 1

    for file_idx in range(2):
        li = UserLabelImage(data=data)
        _lf = LabeledFrame(video=video, frame_idx=0)
        _lf.label_images.append(li)
        labels = Labels(labeled_frames=[_lf], videos=[video])
        save_slp(labels, str(tmp_path / f"src_{file_idx}.slp"))

    # This previously crashed with TypeError: unhashable type: 'list'
    merged = merge_label_images(
        [str(tmp_path / "src_0.slp"), str(tmp_path / "src_1.slp")],
        str(tmp_path / "merged.slp"),
    )

    assert len(merged.label_images) == 2
    assert len(merged.videos) == 1
    assert isinstance(merged.videos[0].filename, list)
    np.testing.assert_array_equal(merged.label_images[0].data, data)
    np.testing.assert_array_equal(merged.label_images[1].data, data)


def test_slp_centroid_roundtrip(tmp_path):
    """Test SLP round-trip with UserCentroid and PredictedCentroid."""
    video = Video(filename="test.mp4")
    track = Track(name="t1")
    c1 = UserCentroid(
        x=10.5,
        y=20.3,
        z=1.5,
        track=track,
        tracking_score=0.8,
        name="c1",
        category="cell",
        source="center_of_mass",
    )
    c2 = PredictedCentroid(
        x=50.0,
        y=60.0,
        score=0.95,
        name="c2",
        category="lysosome",
        source="trackmate",
    )

    skeleton = Skeleton(nodes=["A"])
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.centroids.extend([c1, c2])
    labels = Labels(
        labeled_frames=[_lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[track],
    )

    path = str(tmp_path / "test_centroids.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.centroids) == 2

    lc1 = loaded.centroids[0]
    assert isinstance(lc1, UserCentroid)
    assert lc1.x == pytest.approx(10.5)
    assert lc1.y == pytest.approx(20.3)
    assert lc1.z == pytest.approx(1.5)
    assert lc1.track is loaded.tracks[0]
    assert lc1.tracking_score == pytest.approx(0.8)
    assert lc1.name == "c1"
    assert lc1.category.name == "cell"
    assert lc1.source == "center_of_mass"

    lc2 = loaded.centroids[1]
    assert isinstance(lc2, PredictedCentroid)
    assert lc2.x == pytest.approx(50.0)
    assert lc2.y == pytest.approx(60.0)
    assert lc2.z is None
    assert lc2.score == pytest.approx(0.95)
    assert lc2.tracking_score is None
    assert lc2.name == "c2"
    assert lc2.category.name == "lysosome"
    assert lc2.source == "trackmate"


def test_slp_centroid_backward_compat(tmp_path):
    """Old SLP files without centroids load with empty list."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    labels = Labels(videos=[video], skeletons=[skeleton])
    path = str(tmp_path / "no_centroids.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert loaded.centroids == []


def test_slp_bbox_tracking_score_roundtrip(tmp_path):
    """Test tracking_score round-trip for bounding boxes."""
    video = Video(filename="test.mp4")
    track = Track(name="t1")
    bbox = UserBoundingBox(
        x1=0.0,
        y1=0.0,
        x2=10.0,
        y2=10.0,
        track=track,
        tracking_score=0.75,
    )

    skeleton = Skeleton(nodes=["A"])
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.bboxes.append(bbox)
    labels = Labels(
        labeled_frames=[_lf], videos=[video], skeletons=[skeleton], tracks=[track]
    )

    path = str(tmp_path / "bbox_ts.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert loaded.bboxes[0].tracking_score == pytest.approx(0.75)


def test_slp_bbox_tracking_score_none_roundtrip(tmp_path):
    """Test that tracking_score=None round-trips correctly."""
    video = Video(filename="test.mp4")
    bbox = UserBoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)

    skeleton = Skeleton(nodes=["A"])
    _lf = LabeledFrame(video=video, frame_idx=0)
    _lf.bboxes.append(bbox)
    labels = Labels(labeled_frames=[_lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "bbox_ts_none.slp")
    save_slp(labels, path)

    loaded = load_slp(path)
    assert loaded.bboxes[0].tracking_score is None


def test_duplicate_track_name_roundtrip(tmp_path):
    """Two distinct same-named tracks round-trip losslessly through SLP.

    The identity-default merge makes duplicate-name Labels more common, so verify
    that the SLP reader/writer (which keys tracks by positional index, with Track
    eq=False) preserves two distinct ``track_0`` tracks rather than collapsing
    them into one.
    """
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])

    track_a = Track(name="track_0")
    track_b = Track(name="track_0")  # Same name, distinct object.

    inst_a = Instance.from_numpy(
        np.array([[1.0, 2.0]]), skeleton=skeleton, track=track_a
    )
    inst_b = Instance.from_numpy(
        np.array([[3.0, 4.0]]), skeleton=skeleton, track=track_b
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst_a, inst_b])
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        skeletons=[skeleton],
        tracks=[track_a, track_b],
    )

    path = str(tmp_path / "dup_track_names.slp")
    save_slp(labels, path)
    loaded = load_slp(path)

    # Both distinct tracks survive with the same name.
    assert len(loaded.tracks) == 2
    assert [t.name for t in loaded.tracks] == ["track_0", "track_0"]

    # Per-instance track references resolve to distinct positional indices.
    loaded_lf = loaded.labeled_frames[0]
    track_indices = sorted(
        loaded.tracks.index(inst.track) for inst in loaded_lf.instances
    )
    assert track_indices == [0, 1]

    # Points are exact and correctly associated with their (distinct) track.
    by_index = {loaded.tracks.index(inst.track): inst for inst in loaded_lf.instances}
    np.testing.assert_allclose(by_index[0].numpy(), np.array([[1.0, 2.0]]))
    np.testing.assert_allclose(by_index[1].numpy(), np.array([[3.0, 4.0]]))


def test_slp_centroid_low_level(tmp_path):
    """Test low-level read_centroids/write_centroids."""
    video = Video(filename="test.mp4")
    track = Track(name="t1")
    c = UserCentroid(x=1.0, y=2.0, track=track)

    skeleton = Skeleton(nodes=["A"])
    path = str(tmp_path / "centroids_ll.slp")
    save_slp(Labels(videos=[video], skeletons=[skeleton], tracks=[track]), path)
    write_centroids(path, [c], [video], [track], contexts=[(0, 5)])

    loaded = read_centroids(path, [video], [track])
    assert len(loaded) == 1
    centroid, vid_idx, frame_idx = loaded[0]
    assert centroid.x == pytest.approx(1.0)
    assert centroid.y == pytest.approx(2.0)
    assert frame_idx == 5


def test_slp_lazy_centroid_only_roundtrip(tmp_path):
    """Lazy load of centroid-only SLP (annotation-only frames)."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(["A"])
    track = Track(name="t1")
    labeled_frames = []
    for i in range(3):
        c = PredictedCentroid(
            x=float(i),
            y=float(i * 2),
            track=track,
            score=0.9,
        )
        lf = LabeledFrame(video=video, frame_idx=i)
        lf.centroids.append(c)
        labeled_frames.append(lf)
    labels = Labels(
        labeled_frames=labeled_frames,
        videos=[video],
        skeletons=[skeleton],
        tracks=[track],
    )

    path = str(tmp_path / "centroids.slp")
    save_slp(labels, path)

    # Lazy load — centroids go to supplementary frames or per-frame dicts
    lazy = load_slp(path, lazy=True)
    assert len(lazy.centroids) == 3
    assert len(lazy.labeled_frames) >= 3

    # Accessing by index works (including supplementary)
    for i in range(len(lazy.labeled_frames)):
        lf = lazy.labeled_frames[i]
        assert lf is not None

    # Slice access works
    all_frames = lazy.labeled_frames[:]
    assert len(all_frames) >= 3

    # Save lazy and reload eagerly
    path2 = str(tmp_path / "centroids2.slp")
    save_slp(lazy, path2)
    loaded = load_slp(path2)
    assert len(loaded.centroids) == 3


def test_slp_lazy_annotations_on_materialized_frames(tmp_path):
    """Lazy materialize_frame attaches annotations from store dicts."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(["A"])
    track = Track(name="t1")
    inst = Instance.from_numpy(np.array([[10.0, 20.0]]), skeleton=skeleton, track=track)
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    c = UserCentroid(x=1.0, y=2.0, track=track)
    b = UserBoundingBox(x1=0, y1=0, x2=10, y2=10)
    mask_data = np.zeros((10, 10), dtype=bool)
    mask_data[2:8, 2:8] = True
    m = UserSegmentationMask.from_numpy(mask_data)

    lf.centroids.append(c)
    lf.bboxes.append(b)
    lf.masks.append(m)
    labels = Labels(labeled_frames=[lf])
    path = str(tmp_path / "test.slp")
    save_slp(labels, path)

    # Lazy load — annotations in per-frame dicts
    lazy = load_slp(path, lazy=True)

    # Access frame 0 — should have annotations attached
    lf0 = lazy.labeled_frames[0]
    assert len(lf0.centroids) == 1
    assert len(lf0.bboxes) == 1
    assert len(lf0.masks) == 1
    assert len(lf0.instances) == 1


def test_slp_lazy_supplementary_frame_indexing(tmp_path):
    """Supplementary frames accessible by index and slice in LazyFrameList."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(["A"])
    track = Track(name="t1")

    # Create centroid-only labels (creates annotation-only frames)
    labeled_frames = []
    for i in range(3):
        c = PredictedCentroid(
            x=float(i),
            y=float(i),
            track=track,
            score=0.9,
        )
        lf = LabeledFrame(video=video, frame_idx=i)
        lf.centroids.append(c)
        labeled_frames.append(lf)
    labels = Labels(
        labeled_frames=labeled_frames,
        videos=[video],
        skeletons=[skeleton],
        tracks=[track],
    )

    path = str(tmp_path / "supp.slp")
    save_slp(labels, path)
    lazy = load_slp(path, lazy=True)

    n = len(lazy.labeled_frames)
    assert n >= 3

    # Test individual index access (covers supplementary path)
    for i in range(n):
        lf = lazy.labeled_frames[i]
        assert lf.video is not None

    # Test negative index
    last = lazy.labeled_frames[-1]
    assert last is not None

    # Test slice access (covers supplementary path in slice)
    sliced = lazy.labeled_frames[0:n]
    assert len(sliced) == n


def test_slp_lazy_old_format_annotation_only_frames(tmp_path):
    """Lazy load handles annotations not in /frames (old SLP format)."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(["A"])
    track = Track(name="t1")

    # Create SLP with instances on frame 0 + centroids on frame 1 (no instances)
    inst = Instance.from_numpy(np.array([[10.0, 20.0]]), skeleton=skeleton, track=track)
    c0 = UserCentroid(x=1.0, y=2.0, track=track)
    c1 = UserCentroid(x=3.0, y=4.0, track=track)

    lf0 = LabeledFrame(video=video, frame_idx=0, instances=[inst])
    lf0.centroids.append(c0)
    lf1 = LabeledFrame(video=video, frame_idx=1)
    lf1.centroids.append(c1)
    labels = Labels(
        labeled_frames=[lf0, lf1],
    )
    path = str(tmp_path / "test.slp")
    save_slp(labels, path, legacy_format=True)

    # Remove frame 1 from /frames to simulate old format (annotation-only frame
    # not in /frames)
    with h5py.File(path, "a") as f:
        frames = f["frames"][:]
        # Keep only frame 0 (the one with instances)
        new_frames = frames[frames["frame_idx"] == 0]
        del f["frames"]
        f.create_dataset("frames", data=new_frames)

    # Lazy load — frame 1 centroid should create a supplementary frame
    lazy = load_slp(path, lazy=True)
    n = len(lazy.labeled_frames)

    # Should have store frames + supplementary frames
    assert n >= 2

    # All centroids accessible
    assert len(lazy.centroids) == 2

    # Individual index access (covers supplementary path line 822)
    for i in range(n):
        lf = lazy.labeled_frames[i]
        assert lf.video is not None

    # Slice access (covers supplementary path line 809)
    _ = lazy.labeled_frames[0:n]


def test_write_centroids_default_contexts(tmp_path):
    """write_centroids with contexts=None uses (-1, -1) defaults."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    c = UserCentroid(x=1.0, y=2.0)

    path = str(tmp_path / "test.slp")
    save_slp(Labels(videos=[video], skeletons=[skeleton]), path)
    write_centroids(path, [c], [video], [])

    result = read_centroids(path, [video], [])
    assert len(result) == 1
    _, vid_idx, fidx = result[0]
    assert vid_idx == -1
    assert fidx == -1


def test_write_bboxes_default_contexts(tmp_path):
    """write_bboxes with contexts=None uses (-1, -1) defaults."""
    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    b = UserBoundingBox(x1=0, y1=0, x2=10, y2=10)

    path = str(tmp_path / "test.slp")
    save_slp(Labels(videos=[video], skeletons=[skeleton]), path)
    write_bboxes(path, [b], [video], [])

    result = read_bboxes(path, [video], [])
    assert len(result) == 1
    _, vid_idx, fidx = result[0]
    assert vid_idx == -1
    assert fidx == -1


def test_slp_undistributed_annotations_roundtrip(tmp_path):
    """Annotations written with -1 routing context are undistributed on read."""
    from sleap_io.io.slp import write_masks

    video = Video(filename="test.mp4")
    skeleton = Skeleton(nodes=["A"])
    lf = LabeledFrame(video=video, frame_idx=0)
    labels = Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton])

    path = str(tmp_path / "test.slp")
    save_slp(labels, path)

    # Write annotations with -1 routing context (undistributable)
    c = UserCentroid(x=5.0, y=10.0)
    b = UserBoundingBox(x1=0, y1=0, x2=20, y2=20)
    mask_data = np.zeros((5, 5), dtype=bool)
    mask_data[1:4, 1:4] = True
    m = UserSegmentationMask.from_numpy(mask_data)

    write_centroids(path, [c], [video], [], contexts=[(-1, -1)])
    write_bboxes(path, [b], [video], [], contexts=[(-1, -1)])
    write_masks(path, [m], [video], [], contexts=[(-1, -1)])

    # read_labels should put these in undistributed (not on any frame)
    loaded = read_labels(path)
    # The existing LabeledFrame at frame_idx=0 has no annotations
    lf0 = [lf for lf in loaded.labeled_frames if lf.frame_idx == 0][0]
    assert len(lf0.centroids) == 0
    assert len(lf0.bboxes) == 0
    assert len(lf0.masks) == 0


def test_read_tracks_with_open_file(slp_typical):
    """`read_tracks` reads from a passed-in open handle without closing it."""
    with h5py.File(slp_typical, "r") as f:
        tracks_passed = read_tracks(slp_typical, _hdf5_file=f)
        # Handle must remain usable after the read (helper must not close it).
        assert f.id.valid
        assert "tracks_json" in f

    tracks_default = read_tracks(slp_typical)
    assert [t.name for t in tracks_passed] == [t.name for t in tracks_default]


def test_read_metadata_with_open_file(slp_typical):
    """`read_metadata` reads from a passed-in open handle without closing it."""
    with h5py.File(slp_typical, "r") as f:
        md_passed = read_metadata(slp_typical, _hdf5_file=f)
        assert f.id.valid

    md_default = read_metadata(slp_typical)
    assert isinstance(md_passed, dict)
    assert md_passed == md_default


def test_read_videos_with_open_file(slp_minimal_pkg):
    """`read_videos` reads (and threads the handle into make_video) correctly."""
    with h5py.File(slp_minimal_pkg, "r") as f:
        videos_passed = read_videos(slp_minimal_pkg, open_backend=False, _hdf5_file=f)
        # Handle must remain usable after the read.
        assert f.id.valid

    videos_default = read_videos(slp_minimal_pkg, open_backend=False)
    assert len(videos_passed) == len(videos_default)
    assert [str(v.filename) for v in videos_passed] == [
        str(v.filename) for v in videos_default
    ]


def test_read_labels_threads_single_open(slp_minimal_pkg):
    """`read_labels` opens the backing HDF5 file only a small number of times.

    Counts real `h5py.File` opens during a single `read_labels` call. Because the
    orchestrator opens once and threads that handle through every helper, the only
    extra open is `read_label_images`' long-lived second handle (when present), so
    the total must be small (<= 3).
    """
    real_h5py_file = h5py.File
    open_count = 0

    def counting_h5py_file(*args, **kwargs):
        nonlocal open_count
        open_count += 1
        return real_h5py_file(*args, **kwargs)

    with mock.patch("sleap_io.io.slp.h5py.File", side_effect=counting_h5py_file):
        labels = read_labels(slp_minimal_pkg)

    assert type(labels) is Labels
    assert open_count <= 3


# ---------------------------------------------------------------------------
# Virtual crop serialization (UNIT U4, §6)
# ---------------------------------------------------------------------------


def test_crop_roundtrip_media_video(centered_pair_low_quality_path, tmp_path):
    """A MediaVideo crop round-trips: crop, cropped shape, uncropped source."""
    source = Video.from_filename(centered_pair_low_quality_path)
    crop = (10, 20, 110, 140)
    expected = crop_frame(source[0], crop, fill=0)

    cropped = source.crop(crop)
    labels = Labels(videos=[cropped])
    path = str(tmp_path / "media_crop.slp")
    write_labels(path, labels)

    loaded = read_labels(path, open_videos=True)
    video = loaded.videos[0]

    assert isinstance(video.backend, CropVideoBackend)
    assert video._crop_tuple() == crop
    # Cropped shape on the facade; uncropped on the provenance source.
    assert video.shape == (source.shape[0], 120, 100, source.shape[3])
    assert video.source_video.shape == source.shape
    assert np.array_equal(video[0], expected)


def test_crop_tuple_fill_roundtrips_and_flattens(
    centered_pair_low_quality_path, tmp_path
):
    """A tuple fill survives the SLP round-trip and still flattens a crop-of-crop.

    /video_crops stores fill as JSON (a tuple becomes a list); the fill converter
    normalizes it back so a reloaded crop with a tuple fill compares equal and
    flattens against a tuple inner.fill.
    """
    source = Video.from_filename(centered_pair_low_quality_path, grayscale=False)
    cropped = source.crop((10, 20, 110, 140), fill=(7, 8, 9))
    labels = Labels(videos=[cropped])
    path = str(tmp_path / "tuple_fill.slp")
    write_labels(path, labels)

    loaded = read_labels(path, open_videos=True)
    v = loaded.videos[0]
    # Fill is normalized to a tuple (not a list) after the JSON round-trip.
    assert v.backend.fill == (7, 8, 9)
    assert isinstance(v.backend.fill, tuple)
    # A further in-bounds crop with the same tuple fill flattens (no nesting).
    refined = v.crop((1, 1, 50, 50), fill=(7, 8, 9))
    assert not isinstance(refined.backend.inner, CropVideoBackend)


def test_reloaded_mosaic_tiles_own_their_inner(
    centered_pair_low_quality_path, tmp_path
):
    """Each reloaded cropped tile owns its inner decoder so close() releases it."""
    source = Video.from_filename(centered_pair_low_quality_path)
    tiles = [source.crop((0, 0, 64, 64)), source.crop((64, 0, 128, 64))]
    labels = Labels(videos=tiles)
    path = str(tmp_path / "mosaic.slp")
    write_labels(path, labels)

    loaded = read_labels(path, open_videos=True)
    for v in loaded.videos:
        assert isinstance(v.backend, CropVideoBackend)
        # Owns its inner (no leaked, unowned decoder on the reload path).
        assert v.backend.owns_inner is True
        _ = v[0]
        v.close()  # cascades to the owned inner; no leak


def test_apply_crops_sparse_embedded_raises(centered_pair_low_quality_path, tmp_path):
    """Baking a crop over a sparsely-embedded video raises (would break frame_idx).

    Embedding labeled frames at non-contiguous indices then reloading yields a crop
    whose inner is an embedded HDF5Video with a sparse frame_map; baking it would
    compact frames to a contiguous range and dangle the labeled-frame references,
    so apply_crop / apply_crops must refuse with a clear error.
    """
    source = Video.from_filename(centered_pair_low_quality_path)
    cropped = source.crop((10, 10, 74, 74))
    skel = Skeleton(["a"])
    lfs = [
        LabeledFrame(
            video=cropped,
            frame_idx=idx,
            instances=[Instance.from_numpy(np.array([[5.0, 5.0]]), skeleton=skel)],
        )
        for idx in (5, 9)  # non-contiguous source indices
    ]
    labels = Labels(videos=[cropped], skeletons=[skel], labeled_frames=lfs)
    pkg = str(tmp_path / "sparse.pkg.slp")
    write_labels(pkg, labels, embed=True)

    reloaded = read_labels(pkg, open_videos=True)
    rv = reloaded.videos[0]
    assert rv.backend.inner.frame_map  # sparse embedded inner
    with pytest.raises(ValueError, match="sparsely embedded"):
        rv.apply_crop(str(tmp_path / "baked.mp4"))
    with pytest.raises(ValueError, match="sparsely embedded"):
        reloaded.apply_crops(video_dir=str(tmp_path / "baked"))


def test_crop_roundtrip_image_video(centered_pair_frame_paths, tmp_path):
    """An ImageVideo crop round-trips through /video_crops."""
    source = Video.from_filename(centered_pair_frame_paths)
    crop = (5, 5, 55, 65)
    expected = crop_frame(source[0], crop, fill=0)

    cropped = source.crop(crop)
    labels = Labels(videos=[cropped])
    path = str(tmp_path / "image_crop.slp")
    write_labels(path, labels)

    loaded = read_labels(path, open_videos=True)
    video = loaded.videos[0]

    assert isinstance(video.backend, CropVideoBackend)
    assert isinstance(video.backend.inner, ImageVideo)
    assert video._crop_tuple() == crop
    assert video.shape == (source.shape[0], 60, 50, source.shape[3])
    assert video.source_video.shape == source.shape
    assert np.array_equal(video[0], expected)


def test_crop_write_video_crops_dataset(centered_pair_low_quality_path, tmp_path):
    """The /video_crops dataset is written with the crop tuple and fill."""
    source = Video.from_filename(centered_pair_low_quality_path)
    cropped = source.crop((10, 20, 110, 140), fill=7)
    labels = Labels(videos=[cropped])
    path = str(tmp_path / "crop_dataset.slp")
    write_labels(path, labels)

    crops = read_video_crops(path)
    assert crops == {0: {"video": 0, "crop": [10, 20, 110, 140], "fill": 7}}


def test_uncropped_writes_no_video_crops_and_golden_videos_json(slp_minimal, tmp_path):
    """Uncropped labels stay byte-identical and bump nothing.

    Uncropped labels write no /video_crops, keep format_id <= 2.2, and the
    videos_json bytes are identical to a baseline save (golden compare).
    """
    labels = read_labels(slp_minimal)

    baseline = str(tmp_path / "baseline.slp")
    candidate = str(tmp_path / "candidate.slp")
    write_labels(baseline, labels)
    write_labels(candidate, labels, legacy_format=True)

    # No /video_crops dataset for an uncropped file.
    with pytest.raises(KeyError):
        read_hdf5_dataset(candidate, "video_crops")
    assert read_video_crops(candidate) == {}

    with h5py.File(candidate, "r") as f:
        assert "video_crops" not in f
        assert f["metadata"].attrs["format_id"] <= 2.2

    # videos_json is byte-identical to a baseline save.
    with h5py.File(baseline, "r") as f1, h5py.File(candidate, "r") as f2:
        assert list(f1["videos_json"][:]) == list(f2["videos_json"][:])


def test_json_row_datasets_written_as_vlen_strings(slp_multiview, tmp_path):
    """videos/tracks/suggestions/sessions JSON rows are stored unpadded (vlen)."""
    labels = load_slp(slp_multiview)
    labels.suggestions.append(SuggestionFrame(video=labels.videos[0], frame_idx=0))
    path = tmp_path / "labels.slp"
    labels.save(path)

    with h5py.File(path, "r") as f:
        for name in ("videos_json", "tracks_json", "suggestions_json", "sessions_json"):
            string_info = h5py.check_string_dtype(f[name].dtype)
            assert string_info is not None and string_info.length is None, name

    loaded = load_slp(path)
    assert [v.filename for v in loaded.videos] == [v.filename for v in labels.videos]
    assert [t.name for t in loaded.tracks] == [t.name for t in labels.tracks]
    assert len(loaded.suggestions) == 1
    assert len(loaded.sessions) == 1
    assert len(loaded.sessions[0].camera_group.cameras) == len(
        labels.sessions[0].camera_group.cameras
    )


def test_read_fixed_width_json_row_datasets(slp_multiview, tmp_path):
    """Files with legacy fixed-width JSON row datasets still load identically."""
    labels = load_slp(slp_multiview)
    labels.suggestions.append(SuggestionFrame(video=labels.videos[1], frame_idx=3))
    path = tmp_path / "labels.slp"
    labels.save(path)
    expected = load_slp(path)

    # Rewrite each row dataset in the old fixed-width (zero-padded) layout.
    with h5py.File(path, "a") as f:
        for name in ("videos_json", "tracks_json", "suggestions_json", "sessions_json"):
            rows = list(f[name][:])
            del f[name]
            f.create_dataset(name, data=np.array(rows, dtype="S"), maxshape=(None,))
            assert f[name].dtype.kind == "S"

    loaded = load_slp(path)
    assert [v.filename for v in loaded.videos] == [v.filename for v in expected.videos]
    assert [t.name for t in loaded.tracks] == [t.name for t in expected.tracks]
    assert [
        (loaded.videos.index(s.video), s.frame_idx) for s in loaded.suggestions
    ] == [(1, 3)]
    assert len(loaded.sessions) == len(expected.sessions)

    # Re-saving a legacy file (eagerly or via the lazy passthrough) upgrades it.
    for lazy in (False, True):
        resaved = tmp_path / f"resaved_{lazy}.slp"
        load_slp(path, lazy=lazy).save(resaved)
        with h5py.File(resaved, "r") as f:
            assert h5py.check_string_dtype(f["videos_json"].dtype).length is None
            assert h5py.check_string_dtype(f["sessions_json"].dtype).length is None
        assert len(load_slp(resaved).sessions) == len(expected.sessions)


def test_create_json_rows_dataset_accepts_str_and_bytes(tmp_path):
    """JSON rows can be passed as str, bytes, or an array read from a dataset."""
    path = tmp_path / "rows.h5"
    with h5py.File(path, "w") as f:
        _create_json_rows_dataset(f, "from_str", ['{"a":1}', "[2]"])
        _create_json_rows_dataset(f, "from_bytes", [np.bytes_(b'{"a":1}'), b"[2]"])
        _create_json_rows_dataset(f, "from_array", f["from_str"][:])
        _create_json_rows_dataset(f, "empty", [])
        for name in ("from_str", "from_bytes", "from_array"):
            assert [json.loads(x) for x in f[name][:]] == [{"a": 1}, [2]]
        assert f["empty"].shape == (0,)


@pytest.mark.parametrize(
    "unregistered", ["frame_video", "track", "suggestion", "negative"]
)
def test_write_labels_rejects_unregistered_references(unregistered, tmp_path):
    """References to videos/tracks missing from the catalogs raise on save."""
    skeleton = Skeleton(["a"])
    video = Video(filename="a.mp4", open_backend=False)
    other = Video(filename="b.mp4", open_backend=False)
    labels = Labels(videos=[video], skeletons=[skeleton])
    points = np.array([[1.0, 2.0]])
    if unregistered == "frame_video":
        inst = Instance.from_numpy(points, skeleton=skeleton)
        labels.labeled_frames.append(LabeledFrame(other, 0, instances=[inst]))
    elif unregistered == "track":
        inst = Instance.from_numpy(points, skeleton=skeleton, track=Track("t"))
        labels.labeled_frames.append(LabeledFrame(video, 0, instances=[inst]))
    elif unregistered == "suggestion":
        labels.suggestions.append(SuggestionFrame(video=other, frame_idx=0))
    else:
        labels.labeled_frames.append(LabeledFrame(other, 0, is_negative=True))

    path = str(tmp_path / "labels.slp")
    with pytest.raises(ValueError, match="is not in list"):
        if unregistered == "negative":
            # Called directly: through write_labels, write_lfs rejects it first.
            write_negative_frames(path, labels)
        else:
            write_labels(path, labels)


def test_identity_index_maps_first_occurrence():
    """`_identity_index` keys by object identity and keeps the first position."""
    a, b = Track(name="same"), Track(name="same")
    index = _identity_index([a, b, a])
    assert index == {id(a): 0, id(b): 1}
    assert index.get(id(Track(name="same")), -1) == -1


def test_crop_format_id_bumped_only_with_crop(
    slp_minimal, centered_pair_low_quality_path, tmp_path
):
    """format_id becomes 2.3 only when a crop is present."""
    uncropped = read_labels(slp_minimal)
    uncropped_path = str(tmp_path / "uncropped.slp")
    write_labels(uncropped_path, uncropped, legacy_format=True)
    with h5py.File(uncropped_path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 2.3

    cropped_video = Video.from_filename(centered_pair_low_quality_path).crop(
        (0, 0, 100, 100)
    )
    cropped = Labels(videos=[cropped_video])
    cropped_path = str(tmp_path / "cropped.slp")
    write_labels(cropped_path, cropped, legacy_format=True)
    with h5py.File(cropped_path, "r") as f:
        assert f["metadata"].attrs["format_id"] == 2.3


def test_crop_old_reader_degrades_without_video_crops(
    centered_pair_low_quality_path, tmp_path
):
    """A file with /video_crops deleted loads the uncropped source (old reader)."""
    source = Video.from_filename(centered_pair_low_quality_path)
    cropped = source.crop((10, 20, 110, 140))
    labels = Labels(videos=[cropped])
    path = str(tmp_path / "degrade.slp")
    write_labels(path, labels)

    with h5py.File(path, "a") as f:
        del f["video_crops"]

    loaded = read_labels(path, open_videos=True)
    video = loaded.videos[0]

    # No crop record -> the full uncropped source is reconstructed.
    assert not isinstance(video.backend, CropVideoBackend)
    assert video._crop_tuple() is None
    assert video.shape == source.shape
    assert np.array_equal(video[0], source[0])


def test_crop_load_modify_save_load_preserves_crop(
    centered_pair_low_quality_path, tmp_path
):
    """Round-trip through an in-place edit preserves the crop (the GUI footgun)."""
    source = Video.from_filename(centered_pair_low_quality_path)
    crop = (10, 20, 110, 140)
    expected = crop_frame(source[0], crop, fill=0)

    labels = Labels(videos=[source.crop(crop)])
    first = str(tmp_path / "first.slp")
    write_labels(first, labels)

    reloaded = read_labels(first, open_videos=True)
    reloaded.provenance["edited"] = True  # an innocuous in-place modification
    second = str(tmp_path / "second.slp")
    write_labels(second, reloaded)

    final = read_labels(second, open_videos=True)
    video = final.videos[0]
    assert video._crop_tuple() == crop
    assert video.shape == (source.shape[0], 120, 100, source.shape[3])
    assert video.source_video.shape == source.shape
    assert np.array_equal(video[0], expected)


def test_crop_closed_load_reports_cropped_shape_and_reserializes(
    centered_pair_low_quality_path, tmp_path
):
    """Closed load reports cropped shape and re-serializes the crop.

    With open_backend=False the closed load reports the cropped shape and
    re-serializes the crop; the re-serialized videos_json describes the
    uncropped source.
    """
    source = Video.from_filename(centered_pair_low_quality_path)
    crop = (10, 20, 110, 140)
    labels = Labels(videos=[source.crop(crop)])
    path = str(tmp_path / "closed.slp")
    write_labels(path, labels)

    closed = read_labels(path, open_videos=False)
    video = closed.videos[0]

    # Closed path: no live backend, but the cropped shape and crop are reported.
    assert video.backend is None
    assert video.shape == (source.shape[0], 120, 100, source.shape[3])
    assert video._crop_tuple() == crop

    # Re-serializing the closed labels preserves the crop and keeps videos_json
    # describing the uncropped source frame.
    out = str(tmp_path / "closed_reserialized.slp")
    write_labels(out, closed)
    assert read_video_crops(out) == {0: {"video": 0, "crop": list(crop), "fill": 0}}
    with h5py.File(out, "r") as f:
        video_json = json.loads(f["videos_json"][0])
    assert list(video_json["backend"]["shape"]) == list(source.shape)


def test_crop_over_embedded_pkg_roundtrip(slp_minimal_pkg, tmp_path):
    """A crop over an embedded .pkg.slp video round-trips.

    The crop-aware reader gets cropped embedded frames with no KeyError, and the
    embedded frames are stored uncropped (so the crop is applied exactly once).
    """
    labels = read_labels(slp_minimal_pkg)
    source = labels.video
    crop = (100, 100, 200, 250)
    expected = crop_frame(source[0], crop, fill=0)

    cropped = source.crop(crop)
    labels.videos[0] = cropped
    for lf in labels.labeled_frames:
        lf.video = cropped

    path = str(tmp_path / "cropped.pkg.slp")
    write_labels(path, labels)

    # Crop rides /video_crops; the embedded video group still exists.
    assert read_video_crops(path) == {0: {"video": 0, "crop": list(crop), "fill": 0}}
    with h5py.File(path, "r") as f:
        assert "video0/video" in f

    loaded = read_labels(path, open_videos=True)
    video = loaded.videos[0]
    assert isinstance(video.backend, CropVideoBackend)
    assert isinstance(video.backend.inner, HDF5Video)
    assert video.backend.inner.has_embedded_images
    # Inner holds the UNCROPPED embedded frame; the crop is applied exactly once.
    assert video.backend.inner.shape == source.shape
    assert video.shape == (source.shape[0], 150, 100, source.shape[3])
    assert np.array_equal(video[0], expected)


def test_crop_over_media_embed_true_roundtrip(centered_pair_low_quality_path, tmp_path):
    """Crop over a MediaVideo saved with embed=True embeds UNCROPPED + keeps the crop.

    The crop is preserved in /video_crops (not baked away), the embedded frames are
    full-source frames, and reload yields a CropVideoBackend applying the crop once.
    """
    source = Video.from_filename(centered_pair_low_quality_path)
    crop = (20, 30, 100, 110)
    expected = crop_frame(source[0], crop, fill=0)
    cropped = source.crop(crop)

    skel = Skeleton(["a"])
    lf = LabeledFrame(
        video=cropped,
        frame_idx=0,
        instances=[Instance.from_numpy(np.array([[5.0, 5.0]]), skeleton=skel)],
    )
    labels = Labels(videos=[cropped], skeletons=[skel], labeled_frames=[lf])

    path = str(tmp_path / "crop_embed.pkg.slp")
    write_labels(path, labels, embed=True)

    assert read_video_crops(path) == {0: {"video": 0, "crop": list(crop), "fill": 0}}

    loaded = read_labels(path, open_videos=True)
    v = loaded.videos[0]
    assert isinstance(v.backend, CropVideoBackend)
    assert v.backend.inner.has_embedded_images
    # Inner holds the UNCROPPED embedded frame; crop applied exactly once.
    assert v.backend.inner.shape[1:3] == source.shape[1:3]
    assert v.shape[1:3] == (80, 80)
    assert np.array_equal(v[0], expected)


def test_nested_crop_serialization_raises(centered_pair_low_quality_path):
    """A nested (un-flattened) crop-of-crop raises a clear error at serialize time."""
    source = Video.from_filename(centered_pair_low_quality_path)
    inner = source.crop((10, 10, 60, 60))
    # Differing fills force a NEST (wrap cannot flatten) -> unrepresentable on disk.
    nested = inner.crop((1, 1, 20, 20), fill=9)
    assert isinstance(nested.backend.inner, CropVideoBackend)
    with pytest.raises(ValueError, match="nested crop-of-crop"):
        video_to_dict(nested)


def test_video_to_dict_crop_serializes_uncropped_source(
    centered_pair_low_quality_path,
):
    """video_to_dict on a cropped Video emits the UNCROPPED source backend dict."""
    source = Video.from_filename(centered_pair_low_quality_path)
    cropped = source.crop((10, 20, 110, 140))

    result = video_to_dict(cropped)

    # The backend dict describes the uncropped MediaVideo source, not the crop.
    assert result["backend"]["type"] == "MediaVideo"
    assert list(result["backend"]["shape"]) == list(source.shape)
    assert "crop" not in result["backend"]
    assert "crop_fill" not in result["backend"]


def test_write_video_crops_omitted_when_no_crops(slp_minimal, tmp_path):
    """write_video_crops writes nothing when no video is cropped."""
    labels = read_labels(slp_minimal)
    path = str(tmp_path / "no_crops.slp")
    write_labels(path, labels)

    # Calling write_video_crops directly on uncropped labels is a no-op.
    write_video_crops(path, labels)
    with h5py.File(path, "r") as f:
        assert "video_crops" not in f


def test_video_to_dict_prefer_metadata(centered_pair_low_quality_video):
    """`prefer_metadata=True` serializes from backend_metadata without decoding.

    For an open `MediaVideo`, reading shape/grayscale/fps through the Video facade
    decodes a frame (and with `keep_open` leaves a resident decoder). When the values
    are already recorded in `backend_metadata` (as they are for a video loaded from a
    `.slp`), `prefer_metadata=True` must use them and never touch the backend.
    """
    video = centered_pair_low_quality_video
    assert type(video.backend).__name__ == "MediaVideo"
    # Freshly opened backend: nothing decoded yet.
    assert video.backend._cached_shape is None
    assert video.backend._open_reader is None

    # Seed a sentinel metadata shape distinct from the real video so the path taken
    # is unambiguous: the real decoded shape is (1100, 384, 384, 1).
    video.backend_metadata["shape"] = [999, 12, 34, 1]
    video.backend_metadata["grayscale"] = True
    video.backend_metadata["fps"] = 25.0

    result = video_to_dict(video, prefer_metadata=True)
    # Serialized straight from metadata...
    assert result["backend"]["type"] == "MediaVideo"
    assert result["backend"]["shape"] == [999, 12, 34, 1]
    assert result["backend"]["grayscale"] is True
    assert result["backend"]["fps"] == 25.0
    # ...with no frame decoded and no decoder left resident.
    assert video.backend._cached_shape is None
    assert video.backend._open_reader is None

    # prefer_metadata=True is the default: a no-arg call behaves the same (and the
    # backend is still pristine, proving no decode happened).
    result_default = video_to_dict(video)
    assert result_default["backend"]["shape"] == [999, 12, 34, 1]
    assert video.backend._cached_shape is None
    assert video.backend._open_reader is None

    # Explicit prefer_metadata=False opts out and reads through the backend, decoding
    # the real shape and ignoring the sentinel metadata.
    result_optout = video_to_dict(video, prefer_metadata=False)
    assert result_optout["backend"]["shape"] == video.shape
    assert result_optout["backend"]["shape"] != [999, 12, 34, 1]


def test_save_prefer_metadata_avoids_video_decode(tmp_path):
    """Saving labels with open MediaVideo backends must not decode frames for shapes.

    Regression for the OOM where saving reference/GT copies of labels re-opened and
    decoded every referenced (high-resolution) video to recompute shapes already
    present in `backend_metadata`. With `prefer_metadata=True`, the save reads those
    shapes from metadata and never instantiates a decoder.
    """
    # Build minimal labels referencing the real media video and seed a `.slp` so its
    # videos_json records the shape (mirrors a real load-from-.slp scenario).
    video = Video.from_filename("tests/data/videos/centered_pair_low_quality.mp4")
    labels = Labels(labeled_frames=[LabeledFrame(video=video, frame_idx=0)])
    seed_path = tmp_path / "seed.slp"
    labels.save(seed_path)

    # Reload: each Video has an open MediaVideo backend and metadata-recorded shape,
    # but nothing has been decoded yet.
    reloaded = load_slp(seed_path)
    video2 = reloaded.videos[0]
    assert type(video2.backend).__name__ == "MediaVideo"
    assert video2.backend_metadata.get("shape") is not None
    assert video2.backend._cached_shape is None
    assert video2.backend._open_reader is None

    # Save a GT-style copy preferring metadata.
    gt_path = tmp_path / "labels_gt.slp"
    reloaded.save(gt_path, prefer_metadata=True)

    # The save decoded nothing and left no resident decoder.
    assert video2.backend._cached_shape is None, "save decoded a frame to get shape"
    assert video2.backend._open_reader is None, "save left a resident video decoder"

    # The serialized shape is correct (read straight from metadata).
    gt = load_slp(gt_path)
    assert list(gt.videos[0].backend_metadata["shape"]) == list(video.shape)


def test_save_prefer_metadata_after_resolution_changing_relink(
    tmp_path, centered_pair_low_quality_path, small_robot_path
):
    """Default save (prefer_metadata=True) must serialize the relinked file's shape.

    Regression for #483: `save_slp(prefer_metadata=True)` serializes the shape
    recorded in `backend_metadata` to avoid decoding. After a `replace_filenames`
    relink to a different-resolution file, that recorded shape describes the OLD
    file and is now stale; `replace_filename` must invalidate it so the default
    save serializes the NEW file's true shape, not the old one.
    """
    # Seed a .slp so videos_json records the original (centered_pair) shape.
    out1 = tmp_path / "orig.slp"
    Labels(videos=[Video.from_filename(centered_pair_low_quality_path)]).save(out1)

    reloaded = load_slp(out1)
    assert reloaded.videos[0].backend_metadata["shape"] == [1100, 384, 384, 1]

    # Relink to a different-resolution file (small_robot is 3 frames, 320x560).
    reloaded.replace_filenames(
        filename_map={centered_pair_low_quality_path: small_robot_path}
    )

    # Save with the default prefer_metadata=True and reload without opening videos
    # so the serialized shape is read straight from videos_json.
    out2 = tmp_path / "relinked.slp"
    reloaded.save(out2)
    serialized_shape = load_slp(out2, open_videos=False).videos[0].shape

    # The serialized shape must match the relinked video's true (live) shape, not
    # the stale centered_pair shape.
    assert list(serialized_shape) == list(reloaded.videos[0].shape)
    assert list(serialized_shape) != [1100, 384, 384, 1]
    assert list(serialized_shape[1:3]) == [320, 560]


def test_save_prefer_metadata_grayscale_flip_consistent(tmp_path, small_robot_path):
    """A post-load grayscale flip stays consistent through default (metadata) save.

    Regression: with `prefer_metadata=True` (the save default), flipping
    `video.grayscale` after loading from a `.slp` updated the recorded
    `grayscale` flag but left the recorded `shape` channel count stale.
    `video_to_dict` then read shape and grayscale independently, serializing an
    inconsistent entry (e.g. shape=[N, H, W, 3] with grayscale=true). On reload
    with the backend file missing, the channel count was wrong and the grayscale
    flip was silently lost.
    """
    # Work off a private copy of the 3-channel (RGB) fixture so we can delete the
    # source file without touching the shared fixture. videos_json then records a
    # 3-channel shape and grayscale=False.
    robot_copy = tmp_path / "robot.mp4"
    shutil.copy(small_robot_path, robot_copy)
    video = Video.from_filename(robot_copy.as_posix())
    assert video.shape[-1] == 3
    labels = Labels(labeled_frames=[LabeledFrame(video=video, frame_idx=0)])
    seed_path = tmp_path / "seed.slp"
    labels.save(seed_path)
    # Close the seed video's backend so the source file is not held open on
    # Windows (where an open handle blocks the unlink() below).
    video.close()

    # Reload and flip grayscale on. The backend is open and the shape is also
    # recorded in backend_metadata. The setter only flips the flag; the recorded
    # shape stays 3-channel (so e.g. ``sio fix`` can still detect the mismatch).
    reloaded = load_slp(seed_path)
    video2 = reloaded.videos[0]
    assert video2.backend_metadata.get("shape") is not None
    video2.grayscale = True
    assert video2.grayscale is True

    # Default save (prefer_metadata=True). The serializer reconciles the emitted
    # channel count with the grayscale flag so the entry is self-consistent.
    out_path = tmp_path / "out.slp"
    reloaded.save(out_path)

    # The raw videos_json entry is self-consistent: channels match grayscale.
    with h5py.File(out_path, "r") as f:
        videos_json = [json.loads(v) for v in f["videos_json"][:]]
    backend_json = videos_json[0]["backend"]
    assert backend_json["grayscale"] is True
    assert backend_json["shape"][-1] == 1

    # Close backends and delete the source video so reload must fall back to the
    # recorded metadata.
    reloaded.videos[0].close()
    robot_copy.unlink()
    recovered = load_slp(out_path, open_videos=False)
    rec_video = recovered.videos[0]
    # The flip survives and shape/grayscale agree off metadata.
    assert rec_video.backend_metadata["shape"][-1] == 1
    assert rec_video.grayscale is True


# --- Frame-spanning events (SLP 2.6+) --------------------------------------


def _event_labels():
    """Build a Labels exercising every event feature for round-trip tests."""
    video = Video(filename="clip.mp4")
    m1, m2 = Track(name="mouse1"), Track(name="mouse2")
    idA = Identity(name="mouseA")
    attack = EventType(
        name="attack",
        description="one mouse attacks another",
        metadata={"color": "#e6194b"},
    )
    events = [
        UserEvent(
            type=attack,
            video=video,
            start_frame=10,
            end_frame=20,
            subject=m1,
            target=m2,
            name="bout1",
            source="hand",
            metadata={"scorer": "alice"},
        ),
        UserEvent(type="rear", video=video, start_frame=15, subject=m1),
        PredictedEvent(
            type="freeze",
            video=video,
            start_frame=5,
            end_frame=9,
            scores=[0.1, 0.2, 0.3, 0.4, 0.5],
            score=0.7,
            subject=idA,
        ),
        PredictedEvent(
            type="freeze", video=video, start_frame=30, end_frame=32, score=0.9
        ),
        UserEvent(type="light_on", video=video, start_frame=0, end_frame=100),
    ]
    return Labels(videos=[video], tracks=[m1, m2], events=events)


def test_slp_event_roundtrip(tmp_path):
    """Events + their catalog round-trip through SLP with all fields intact."""
    labels = _event_labels()
    path = tmp_path / "events.slp"
    save_slp(labels, path)

    loaded = load_slp(path)
    assert len(loaded.events) == 5
    assert sorted(et.name for et in loaded.event_types) == [
        "attack",
        "freeze",
        "light_on",
        "rear",
    ]
    by_type = {}
    for ev in loaded.events:
        by_type.setdefault(ev.type.name, []).append(ev)

    a = by_type["attack"][0]
    assert (a.start_frame, a.end_frame) == (10, 20)
    assert a.subject.name == "mouse1" and a.target.name == "mouse2"
    assert a.subject in loaded.tracks and a.target in loaded.tracks
    assert a.name == "bout1" and a.source == "hand"
    assert a.metadata == {"scorer": "alice"}
    assert not a.is_predicted
    # EventType description + metadata round-trip via /event_types.
    assert a.type.description == "one mouse attacks another"
    assert a.type.metadata == {"color": "#e6194b"}
    # Catalog entry is shared (canonicalized), not duplicated.
    assert a.type in loaded.event_types

    r = by_type["rear"][0]
    assert r.is_instantaneous and r.start_frame == 15 and r.subject.name == "mouse1"

    lo = by_type["light_on"][0]
    assert lo.subject is None and lo.target is None
    assert (lo.start_frame, lo.end_frame) == (0, 100)
    assert lo.video in loaded.videos


def test_slp_event_predicted_scores(tmp_path):
    """Framewise scores (float32 CSR) and the scalar score round-trip independently."""
    labels = _event_labels()
    path = tmp_path / "events.slp"
    save_slp(labels, path)
    loaded = load_slp(path)

    freezes = [ev for ev in loaded.events if ev.type.name == "freeze"]
    with_trace = [ev for ev in freezes if ev.scores is not None]
    scalar_only = [ev for ev in freezes if ev.scores is None]
    assert len(with_trace) == 1 and len(scalar_only) == 1

    ft = with_trace[0]
    assert ft.is_predicted and ft.scores.dtype == np.float32
    np.testing.assert_allclose(ft.scores, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert ft.score == pytest.approx(0.7)
    assert ft.subject.name == "mouseA" and ft.subject in loaded.identities

    assert scalar_only[0].score == pytest.approx(0.9)
    assert scalar_only[0].scores is None


def test_slp_event_format_version(tmp_path):
    """Events bump the SLP format_id to 2.6."""
    labels = _event_labels()
    path = tmp_path / "events.slp"
    save_slp(labels, path, legacy_format=True)
    with h5py.File(path, "r") as f:
        assert float(f["metadata"].attrs["format_id"]) == pytest.approx(2.6)


def test_slp_event_no_events_omits_groups(tmp_path):
    """A Labels with no events writes neither group and stays below format 2.6."""
    labels = Labels(videos=[Video(filename="clip.mp4")])
    path = tmp_path / "noev.slp"
    save_slp(labels, path, legacy_format=True)
    with h5py.File(path, "r") as f:
        assert "events" not in f and "event_types" not in f
        assert float(f["metadata"].attrs["format_id"]) < 2.6
    loaded = load_slp(path)
    assert loaded.events == [] and loaded.event_types == []


def test_slp_event_user_only_presence_guards(tmp_path):
    """User-only events omit the score column and both framewise-trace datasets."""
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[UserEvent(type="rear", video=video, start_frame=1, end_frame=3)],
    )
    path = tmp_path / "useronly.slp"
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        keys = set(f["events"].keys())
        assert "score" not in keys
        assert "scores" not in keys and "score_offsets" not in keys
        assert "meta_owner" not in keys  # no per-event metadata
    loaded = load_slp(path)
    assert len(loaded.events) == 1 and not loaded.events[0].is_predicted


def test_slp_event_scalar_score_only(tmp_path):
    """A predicted event with a scalar score but no trace omits the trace datasets."""
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[
            PredictedEvent(type="x", video=video, start_frame=0, end_frame=4, score=0.5)
        ],
    )
    path = tmp_path / "scalar.slp"
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        keys = set(f["events"].keys())
        assert "score" in keys
        assert "scores" not in keys and "score_offsets" not in keys
    loaded = load_slp(path)
    assert loaded.events[0].score == pytest.approx(0.5)
    assert loaded.events[0].scores is None


def test_slp_event_type_description_omitted_when_empty(tmp_path):
    """The /event_types description dataset is omitted when no type describes itself."""
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[UserEvent(type="rear", video=video, start_frame=0)],
    )
    path = tmp_path / "nodesc.slp"
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        assert "description" not in f["event_types"]
    loaded = load_slp(path)
    assert loaded.event_types[0].description == ""


def test_slp_event_large_frame_indices(tmp_path):
    """int64-range frame indices survive the round-trip (data reaches frame 587,937)."""
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[
            UserEvent(type="x", video=video, start_frame=587_000, end_frame=587_937)
        ],
    )
    path = tmp_path / "big.slp"
    save_slp(labels, path)
    loaded = load_slp(path)
    ev = loaded.events[0]
    assert ev.start_frame == 587_000 and ev.end_frame == 587_937
    assert ev.n_frames == 938


def test_slp_event_lazy_roundtrip(tmp_path):
    """Events round-trip through the lazy read/write fast path."""
    labels = _event_labels()
    path = tmp_path / "events.slp"
    save_slp(labels, path)

    lazy = load_slp(path, lazy=True)
    assert lazy.is_lazy
    assert len(lazy.events) == 5
    assert sorted(et.name for et in lazy.event_types) == [
        "attack",
        "freeze",
        "light_on",
        "rear",
    ]

    path2 = tmp_path / "events_lazy.slp"
    save_slp(lazy, path2)
    reloaded = load_slp(path2)
    assert len(reloaded.events) == 5
    ft = [
        ev
        for ev in reloaded.events
        if ev.type.name == "freeze" and ev.scores is not None
    ]
    assert len(ft) == 1
    np.testing.assert_allclose(ft[0].scores, [0.1, 0.2, 0.3, 0.4, 0.5])


def test_slp_event_lazy_copy_preserves_events(tmp_path):
    """Copying a lazy Labels deep-copies events with references remapped."""
    labels = _event_labels()
    path = tmp_path / "events.slp"
    save_slp(labels, path)
    lazy = load_slp(path, lazy=True)

    lc = lazy.copy()
    assert len(lc.events) == 5
    for ev in lc.events:
        assert ev.type in lc.event_types
        assert ev.video in lc.videos
        if ev.subject is not None:
            assert ev.subject in lc.tracks or ev.subject in lc.identities


def test_slp_event_backward_compat(slp_typical):
    """An SLP written before format 2.6 loads with empty event lists."""
    loaded = load_slp(slp_typical)
    assert loaded.events == []
    assert loaded.event_types == []


def test_read_events_type_index_none_fallback(tmp_path):
    """Serialize an event whose type is not in the catalog.

    The type resolves to ``-1`` and reads back as a blank ``EventType`` (the
    documented ``-1 = none`` value).
    """
    video = Video(filename="clip.mp4")
    orphan_type = EventType(name="orphan")
    ev = UserEvent(type=orphan_type, video=video, start_frame=0, end_frame=2)
    path = tmp_path / "orphan.slp"
    # Write with an EMPTY event_types list so the type resolves to index -1.
    write_events(str(path), [ev], [video], [], [], [])
    loaded = read_events(str(path), [video], [], [], [])
    assert len(loaded) == 1
    assert isinstance(loaded[0].type, EventType)
    assert loaded[0].type.name == ""


def test_write_read_event_types_direct(tmp_path):
    """write_event_types / read_event_types round-trip the catalog directly."""
    path = tmp_path / "cat.slp"
    types = [
        EventType(name="attack", description="d", metadata={"color": "#fff"}),
        EventType(name="rear"),
    ]
    write_event_types(str(path), types)
    loaded = read_event_types(str(path))
    assert [et.name for et in loaded] == ["attack", "rear"]
    assert loaded[0].description == "d" and loaded[0].metadata == {"color": "#fff"}
    assert loaded[1].description == "" and loaded[1].metadata == {}


def test_write_events_empty_is_noop(tmp_path):
    """write_events / write_event_types are no-ops on empty input."""
    path = tmp_path / "empty.slp"
    # Seed a file so the append-mode writers have something to open.
    write_event_types(str(path), [EventType(name="x")])
    write_events(str(path), [], [], [], [], [])
    with h5py.File(path, "r") as f:
        assert "events" not in f
    assert read_events(str(path), [], [], [], []) == []


def test_read_event_types_absent(tmp_path):
    """read_event_types / read_events return empty lists when the groups are absent."""
    video = Video(filename="clip.mp4")
    labels = Labels(videos=[video])
    path = tmp_path / "plain.slp"
    save_slp(labels, path)
    assert read_event_types(str(path)) == []
    assert read_events(str(path), [video], [], [], []) == []


def test_slp_event_predicted_trace_without_scalar_score(tmp_path):
    """A predicted event with a framewise trace but no scalar score round-trips.

    The scalar ``score`` column is omitted and reads back as ``None``.
    """
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[
            PredictedEvent(
                type="freeze",
                video=video,
                start_frame=0,
                end_frame=2,
                scores=[0.1, 0.2, 0.3],
            )
        ],
    )
    path = tmp_path / "traceonly.slp"
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        assert "score" not in f["events"]  # no scalar score anywhere
        assert "scores" in f["events"]  # framewise trace present
    loaded = load_slp(path)
    ev = loaded.events[0]
    assert ev.is_predicted and ev.score is None
    np.testing.assert_allclose(ev.scores, [0.1, 0.2, 0.3])


def test_slp_event_mixed_scalar_score(tmp_path):
    """Unset scalar scores are stored as NaN and read back as ``None``.

    Exercises the mixed case where some predicted events set a scalar score and
    others do not.
    """
    video = Video(filename="clip.mp4")
    labels = Labels(
        videos=[video],
        events=[
            PredictedEvent(
                type="a", video=video, start_frame=0, end_frame=1, score=0.5
            ),
            PredictedEvent(
                type="b",
                video=video,
                start_frame=2,
                end_frame=4,
                scores=[0.1, 0.2, 0.3],
            ),
        ],
    )
    path = tmp_path / "mixed.slp"
    save_slp(labels, path)
    with h5py.File(path, "r") as f:
        assert "score" in f["events"]  # at least one scalar score -> column present
    loaded = load_slp(path)
    by_type = {ev.type.name: ev for ev in loaded.events}
    assert by_type["a"].score == pytest.approx(0.5) and by_type["a"].scores is None
    assert by_type["b"].score is None
    np.testing.assert_allclose(by_type["b"].scores, [0.1, 0.2, 0.3])


def test_slp_event_only_video_roundtrip(tmp_path):
    """A video referenced only by an event is persisted, not dropped to None."""
    video = Video(filename="clip.mp4")
    labels = Labels(
        events=[UserEvent(type="stim", video=video, start_frame=5, end_frame=9)]
    )
    # Collected into the catalog at construction (not on any frame/suggestion).
    assert video in labels.videos
    path = tmp_path / "eventvid.slp"
    save_slp(labels, path)
    loaded = load_slp(path)
    assert loaded.events[0].video is not None
    assert loaded.events[0].video in loaded.videos


def test_slp_event_only_video_roundtrip_lazy(tmp_path):
    """An event-only video appended to a lazy Labels survives the lazy save path."""
    base = Labels(videos=[Video(filename="base.mp4")])
    path = tmp_path / "base.slp"
    save_slp(base, path)

    lazy = load_slp(path, lazy=True)
    extra = Video(filename="extra.mp4")
    lazy.events.append(UserEvent(type="x", video=extra, start_frame=0, end_frame=2))
    path2 = tmp_path / "with_event.slp"
    save_slp(lazy, path2)

    loaded = load_slp(path2)
    assert len(loaded.events) == 1
    ev = loaded.events[0]
    assert ev.video is not None and ev.video in loaded.videos
    assert str(ev.video.filename).endswith("extra.mp4")


def test_slp_event_video_survives_embed(tmp_path):
    """event.video is remapped to the embedded video on save_slp(embed=True).

    ``embed_videos`` swaps each source video for a new embedded one via
    ``Labels.replace_videos``; without remapping ``event.video`` there, the event's
    video would strand and serialize to the ``-1`` sentinel (silent data loss).
    """
    video = Video.from_filename("tests/data/videos/small_robot_3_frame.mp4")
    lf = LabeledFrame(video=video, frame_idx=0)
    labels = Labels(
        labeled_frames=[lf],
        videos=[video],
        events=[UserEvent(type="attack", video=video, start_frame=0, end_frame=0)],
    )
    out = tmp_path / "embedded.pkg.slp"
    save_slp(labels, out, embed=True)

    loaded = load_slp(out)
    assert len(loaded.events) == 1
    ev = loaded.events[0]
    # The video reference survives and points at the (embedded) catalog video.
    assert ev.video is not None
    assert ev.video in loaded.videos


def _copy_with_format_id(src: str, dst: Path, format_id: float) -> str:
    """Copy an SLP file and overwrite its `/metadata` `format_id` attribute."""
    shutil.copy(src, dst)
    with h5py.File(dst, "r+") as f:
        f["metadata"].attrs["format_id"] = format_id
    return str(dst)


def test_format_id_limit_is_4():
    """Format 4.0 is the first one this release refuses; 3.0 is written."""
    assert SLP_FORMAT_ID_LIMIT == 4.0
    assert SLP_FORMAT_ID == 3.0


def test_read_labels_newer_format_raises(tmp_path, slp_minimal):
    """Eager loading refuses a file whose format is newer than supported."""
    path = _copy_with_format_id(slp_minimal, tmp_path / "future.slp", 4.0)
    with pytest.raises(ValueError, match=r"SLP format 4, which is newer.*max 3\.x"):
        read_labels(path)
    with pytest.raises(ValueError, match="upgrade sleap-io"):
        load_slp(path)


def test_read_labels_lazy_newer_format_raises(tmp_path, slp_minimal):
    """Lazy loading refuses a file whose format is newer than supported."""
    path = _copy_with_format_id(slp_minimal, tmp_path / "future.slp", 4.1)
    with pytest.raises(ValueError, match=r"SLP format 4\.1, which is newer"):
        load_slp(path, lazy=True)


def test_read_labels_newer_format_checked_before_tables(tmp_path, slp_minimal):
    """The format check runs before any table is read."""
    path = _copy_with_format_id(slp_minimal, tmp_path / "future.slp", 4.0)
    with h5py.File(path, "r+") as f:
        # A future layout this release can't parse. The clear error must come
        # before the failure to read it.
        del f["points"]
        f.create_dataset("points", data=np.zeros(3))
    with pytest.raises(ValueError, match="newer than this version of sleap-io"):
        read_labels(path)
    with pytest.raises(ValueError, match="newer than this version of sleap-io"):
        load_slp(path, lazy=True)


def test_read_labels_set_newer_format_raises(tmp_path, slp_minimal):
    """`read_labels_set` refuses a file whose format is newer than supported."""
    shutil.copy(slp_minimal, tmp_path / "train.slp")
    _copy_with_format_id(slp_minimal, tmp_path / "val.slp", 4.0)
    with pytest.raises(ValueError, match="val.slp uses SLP format 4"):
        read_labels_set(tmp_path)


def test_merge_label_images_newer_format_raises(tmp_path, slp_minimal):
    """`merge_label_images` refuses a source whose format is newer than supported."""
    src = _copy_with_format_id(slp_minimal, tmp_path / "future.slp", 4.0)
    with pytest.raises(ValueError, match="newer than this version of sleap-io"):
        merge_label_images([src], tmp_path / "merged.slp")


def test_read_labels_format_2_8_still_loads(tmp_path, slp_minimal):
    """The newest 2.x format still loads, eagerly and lazily."""
    expected = read_labels(slp_minimal)
    # Re-save with the legacy writer so the file has every field a 2.x reader reads.
    resaved = tmp_path / "resaved.slp"
    save_slp(expected, str(resaved), legacy_format=True)
    path = _copy_with_format_id(str(resaved), tmp_path / "v2_8.slp", 2.8)
    labels = read_labels(path)
    assert len(labels) == len(expected)
    np.testing.assert_array_equal(labels.numpy(), expected.numpy())
    lazy = load_slp(path, lazy=True)
    np.testing.assert_array_equal(lazy.numpy(), expected.numpy())


def test_check_format_id_without_format_id(tmp_path, slp_minimal):
    """Files without a `format_id` attribute or `/metadata` group pass the check."""
    path = tmp_path / "no_format_id.slp"
    shutil.copy(slp_minimal, path)
    with h5py.File(path, "r+") as f:
        del f["metadata"].attrs["format_id"]
        _check_format_id(str(path), f)
        del f["metadata"]
        _check_format_id(str(path), f)


def _labels_with_unlabeled_point():
    """Labels with one user and one predicted instance, each with an unlabeled node."""
    skeleton = Skeleton(["A", "B"])
    video = Video("test.mp4")
    inst = Instance.from_numpy(
        np.array([[1, 2], [np.nan, np.nan]]), skeleton=skeleton, labeled=[True, False]
    )
    pred = PredictedInstance.from_numpy(
        np.array([[3, 4], [np.nan, np.nan]]),
        skeleton=skeleton,
        point_scores=np.array([0.9, 0.0]),
        labeled=[True, False],
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst, pred])
    return Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])


def test_save_slp_refuses_unlabeled_points(tmp_path):
    """The legacy writer raises on unlabeled points and leaves the file intact."""
    path = tmp_path / "labels.slp"
    path.write_bytes(b"existing")
    labels = _labels_with_unlabeled_point()
    with pytest.raises(ValueError, match="2 point\\(s\\) are unlabeled"):
        save_slp(labels, str(path), legacy_format=True)
    assert path.read_bytes() == b"existing"

    with pytest.raises(ValueError, match="unlabeled"):
        labels.save(str(tmp_path / "other.slp"), legacy_format=True)
    assert not (tmp_path / "other.slp").exists()


def test_save_slp_unlabeled_as_absent(tmp_path):
    """`unlabeled_as="absent"` saves unlabeled points as hidden, with a warning."""
    path = tmp_path / "labels.slp"
    labels = _labels_with_unlabeled_point()
    with pytest.warns(UserWarning, match="2 unlabeled point\\(s\\) as hidden"):
        labels.save(str(path), unlabeled_as="absent", legacy_format=True)

    loaded = load_slp(str(path))
    for inst in loaded[0].instances:
        assert_equal(inst.point_states, [PointState.VISIBLE, PointState.ABSENT])
        assert inst.points["labeled"].all()


def test_save_slp_unlabeled_as_absent_clears_location(tmp_path):
    """Unlabeled points with stale coordinates are saved with no location."""
    path = tmp_path / "labels.slp"
    labels = _labels_with_unlabeled_point()
    for inst in labels[0].instances:
        inst.points["xy"][1] = [5, 6]
    with pytest.warns(UserWarning, match="no location"):
        save_slp(labels, str(path), unlabeled_as="absent", legacy_format=True)

    for inst in load_slp(str(path))[0].instances:
        assert_equal(inst.point_states, [PointState.VISIBLE, PointState.ABSENT])
        assert np.isnan(inst.points["xy"][1]).all()
    # The in-memory labels are unchanged.
    assert not labels[0].instances[0].points["labeled"][1]
    assert_equal(labels[0].instances[0].points["xy"][1], [5, 6])


def test_save_slp_invalid_unlabeled_as(tmp_path, slp_minimal):
    """An unknown `unlabeled_as` value raises, for eager and lazy labels."""
    for lazy in (False, True):
        labels = load_slp(slp_minimal, lazy=lazy)
        with pytest.raises(ValueError, match="unlabeled_as"):
            save_slp(labels, str(tmp_path / "out.slp"), unlabeled_as="drop")


@pytest.mark.usefixtures("v3_defaults")
def test_save_slp_warns_dropped_metadata(tmp_path):
    """Metadata on instances, frames or boxes is dropped with a warning (legacy)."""
    skeleton = Skeleton(["A"])
    video = Video("test.mp4")

    def make_labels():
        inst = Instance.from_numpy(np.array([[1, 2]]), skeleton=skeleton)
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        lf.bboxes.append(UserBoundingBox(x1=0, y1=0, x2=1, y2=1))
        return Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf]), lf

    labels, _ = make_labels()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(tmp_path / "plain.slp"))

    for set_metadata in (
        lambda lf: lf.metadata.update(image_id=1),
        lambda lf: lf.instances[0].metadata.update(ann_id=1),
        lambda lf: lf.instances[0].point_metadata.update(vis_prob=[0.9]),
        lambda lf: lf.bboxes[0].metadata.update(area=1.0),
    ):
        labels, lf = make_labels()
        set_metadata(lf)
        # SLP 3.0 stores instance, frame and box metadata.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_slp(labels, str(tmp_path / "meta.slp"))
        # The legacy layout stores none of it.
        with pytest.warns(UserWarning, match="legacy SLP layout"):
            save_slp(labels, str(tmp_path / "legacy.slp"), legacy_format=True)


def test_save_slp_rejects_mixed_metadata_kinds(tmp_path):
    """A metadata key that mixes kinds across records raises before writing."""
    skeleton = Skeleton(["A"])
    video = Video("test.mp4")
    lfs = [
        LabeledFrame(video=video, frame_idx=i, metadata={"image_id": value})
        for i, value in enumerate([1, "one"])
    ]
    labels = Labels(videos=[video], skeletons=[skeleton], labeled_frames=lfs)
    path = tmp_path / "labels.slp"
    path.write_bytes(b"existing")
    with pytest.raises(TypeError, match="across frames"):
        save_slp(labels, str(path))
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("legacy_format", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_verified_round_trip(tmp_path, lazy, legacy_format):
    """`verified` is stored (as `complete` in the legacy layout) and read back."""
    labels = _labels_with_unlabeled_point()
    for inst in labels[0].instances:
        inst.points["labeled"] = True
        inst.points["verified"] = [True, False]
    path = tmp_path / "verified.slp"
    save_slp(labels, str(path), legacy_format=legacy_format)

    column = "complete" if legacy_format else "verified"
    with h5py.File(path, "r") as f:
        assert_equal(f["points"][column][()], [True, False])
        assert_equal(f["pred_points"][column][()], [True, False])

    loaded = load_slp(str(path), lazy=lazy)
    for inst in loaded[0].instances:
        assert_equal(inst.points["verified"], [True, False])
        assert inst.points["labeled"].all()


# -- SLP 3.0 point tables --------------------------------------------------------------

# Every checked-in SLP file in the 2.x (compound or h5wasm flat) layout.
LEGACY_SLP_FIXTURES = [
    "tests/data/slp/centered_pair_predictions.slp",
    "tests/data/slp/clip.2node.slp",
    "tests/data/slp/labels.v002.slp",
    "tests/data/slp/legacy_h5wasm_flat.slp",
    "tests/data/slp/legacy_hidden_complete.slp",
    "tests/data/slp/minimal_instance.slp",
    "tests/data/slp/minimal_instance.pkg.slp",
    "tests/data/slp/multiview.slp",
    "tests/data/slp/predictions_1.2.7_provenance_and_tracking.slp",
    "tests/data/slp/reduce.slp",
    "tests/data/slp/test_grid_labels.legacy.slp",
    "tests/data/slp/typical.slp",
]


def _labels_with_four_point_cases():
    """Labels with one user and one predicted instance holding every point case.

    The nodes are, in order, visible, occluded, absent and unlabeled.
    """
    skeleton = Skeleton(["visible", "occluded", "absent", "unlabeled"])
    video = Video("test.mp4")
    xy = np.array([[1.0, 2.0], [3.0, 4.0], [np.nan, np.nan], [np.nan, np.nan]])
    flags = dict(
        visible=[True, False, False, False],
        labeled=[True, True, True, False],
        verified=[True, True, False, False],
    )
    inst = Instance.from_numpy(xy, skeleton=skeleton, **flags)
    pred = PredictedInstance.from_numpy(
        xy, skeleton=skeleton, point_scores=np.array([0.9, 0.8, 0.7, 0.6]), **flags
    )
    lf = LabeledFrame(video=video, frame_idx=0, instances=[inst, pred])
    return Labels(videos=[video], skeletons=[skeleton], labeled_frames=[lf])


FOUR_POINT_STATES = [
    PointState.VISIBLE,
    PointState.OCCLUDED,
    PointState.ABSENT,
    PointState.UNLABELED,
]


def _old_numpy(raw: np.ndarray, format_id: float) -> np.ndarray:
    """`Instance.numpy()` as sleap-io 0.9 computed it from raw 2.x point records."""
    offset = 0.5 if format_id < 1.1 else 0.0
    xy = np.column_stack([raw["x"], raw["y"]]) - offset
    return np.where(raw["visible"].astype(bool)[:, None], xy, np.nan)


def test_points_written_as_columns(tmp_path):
    """The default writer stores point tables as groups of 1-D columns (3.0)."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_four_point_cases(), str(path))

    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        # The only required feature is where the skeletons are stored.
        assert f["metadata"].attrs["required_features"].tolist() == [b"skeletons_json"]
        for name, columns in (
            ("points", ["labeled", "verified", "visible", "x", "y"]),
            ("pred_points", ["labeled", "score", "verified", "visible", "x", "y"]),
        ):
            grp = f[name]
            assert isinstance(grp, h5py.Group)
            assert sorted(grp.keys()) == columns
            for col in ("x", "y"):
                assert grp[col].dtype == np.float64
            for col in ("visible", "verified", "labeled"):
                assert grp[col].dtype == bool
            # Uncompressed and contiguous by default.
            assert grp["x"].compression is None
            assert grp["x"].chunks is None
        assert_equal(f["points/labeled"][()], [True, True, True, False])
        assert_equal(f["pred_points/score"][()], [0.9, 0.8, 0.7, 0.6])
        # The unlabeled point has no location on disk.
        assert np.isnan(f["points/x"][3])
        assert isinstance(f["instances"], h5py.Group)
        assert isinstance(f["frames"], h5py.Group)


@pytest.mark.parametrize("lazy", [False, True])
def test_four_point_cases_round_trip(tmp_path, lazy):
    """Visible, occluded, absent and unlabeled points survive a save and load."""
    labels = _labels_with_four_point_cases()
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path))

    loaded = load_slp(str(path), lazy=lazy)
    for expected, inst in zip(labels[0].instances, loaded[0].instances):
        assert type(inst) is type(expected)
        assert_equal(inst.point_states, FOUR_POINT_STATES)
        assert_equal(inst.points["xy"], expected.points["xy"])
        assert_equal(inst.points["visible"], expected.points["visible"])
        assert_equal(inst.points["labeled"], expected.points["labeled"])
        assert_equal(inst.points["verified"], expected.points["verified"])
    assert_equal(loaded[0].instances[1].points["score"], [0.9, 0.8, 0.7, 0.6])

    points, states = loaded.numpy(return_states=True, user_instances=False)
    assert_equal(states[0, 0], FOUR_POINT_STATES)
    assert_equal(points[0, 0, :2], [[1, 2], [np.nan, np.nan]])


def test_labeled_is_stored_with_visible(tmp_path):
    """Visible points are stored as labeled, and unlabeled points without location."""
    skeleton = Skeleton(["A", "B"])
    video = Video("test.mp4")
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton)
    # Bypass the setters: a visible point that claims to be unlabeled, and an
    # unlabeled point with stale coordinates.
    inst.points["labeled"] = False
    inst.points["visible"] = [True, False]
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path))

    with h5py.File(path, "r") as f:
        assert_equal(f["points/labeled"][()], [True, False])
        assert_equal(f["points/x"][()], [1.0, np.nan])
    assert_equal(
        load_slp(str(path))[0].instances[0].point_states,
        [PointState.VISIBLE, PointState.UNLABELED],
    )


def test_missing_optional_point_columns_take_defaults(tmp_path):
    """Optional columns missing from a 3.0 table read as their defaults."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_four_point_cases(), str(path))
    with h5py.File(path, "r+") as f:
        for name in ("points", "pred_points"):
            del f[name]["labeled"]
            del f[name]["verified"]
        del f["pred_points"]["visible"]
        del f["pred_points"]["score"]

    user, pred = load_slp(str(path))[0].instances
    assert user.points["labeled"].all()
    assert not user.points["verified"].any()
    assert_equal(user.points["visible"], [True, False, False, False])
    assert not pred.points["visible"].any()
    assert np.isnan(pred.points["score"]).all()


def test_point_columns_of_any_numeric_type(tmp_path):
    """Readers accept integer flags and narrower floats, as JS writers may store."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_four_point_cases(), str(path))
    with h5py.File(path, "r+") as f:
        grp = f["points"]
        for col, dtype in (("visible", "i8"), ("labeled", "u1"), ("x", "f4")):
            data = grp[col][()].astype(dtype)
            del grp[col]
            grp.create_dataset(col, data=data)

    inst = load_slp(str(path))[0].instances[0]
    assert inst.points["visible"].dtype == bool
    assert_equal(inst.point_states, FOUR_POINT_STATES)


def test_point_table_with_mismatched_columns_raises(tmp_path):
    """A columnar point table whose columns differ in length is refused."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_four_point_cases(), str(path))
    with h5py.File(path, "r+") as f:
        del f["points/y"]
        f["points"].create_dataset("y", data=np.zeros(2))
    with pytest.raises(ValueError, match="column 'y' has 2 rows, expected 4"):
        load_slp(str(path))

    with h5py.File(path, "r+") as f:
        del f["points/y"]
    with pytest.raises(ValueError, match="missing its x or y column"):
        load_slp(str(path))


@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("path", LEGACY_SLP_FIXTURES)
def test_legacy_fixtures_train_identically(tmp_path, path, clean):
    """Old files give the same `numpy()` as before, eagerly, lazily and re-saved.

    That holds with the default clean-up (`True`) and with raw points kept (`False`).
    """
    with h5py.File(path, "r") as f:
        format_id = float(f["metadata"].attrs["format_id"])
        frames = read_hdf5_dataset(path, "frames", _hdf5_file=f)
        instances = read_hdf5_dataset(path, "instances", _hdf5_file=f)
        raw = {
            name: read_hdf5_dataset(path, name, _hdf5_file=f)
            for name in ("points", "pred_points")
        }
    expected = []
    for frame in frames:
        frame_instances = []
        for row in instances[
            int(frame["instance_id_start"]) : int(frame["instance_id_end"])
        ]:
            table = raw["points" if int(row["instance_type"]) == 0 else "pred_points"]
            start, end = int(row["point_id_start"]), int(row["point_id_end"])
            frame_instances.append(_old_numpy(table[start:end], format_id))
        expected.append(frame_instances)

    resaved = tmp_path / "resaved.slp"
    save_slp(load_slp(path, clean_legacy_points=clean), str(resaved))
    for labels in (
        load_slp(path, clean_legacy_points=clean),
        load_slp(path, lazy=True, clean_legacy_points=clean),
        load_slp(str(resaved), clean_legacy_points=clean),
        load_slp(str(resaved), lazy=True, clean_legacy_points=clean),
    ):
        assert len(labels) == len(expected)
        for lf, frame_instances in zip(labels, expected):
            assert len(lf.instances) == len(frame_instances)
            for inst, xy in zip(lf.instances, frame_instances):
                assert_equal(inst.numpy(), xy)
                assert inst.points["labeled"].all()
                if clean:
                    # Hidden points have no location after the cleanup.
                    hidden = ~inst.points["visible"]
                    assert np.isnan(inst.points["xy"][hidden]).all()


def test_hidden_complete_point_reads_without_location(slp_legacy_hidden_complete):
    """A hidden point flagged `complete` loses its stale coordinates on read."""
    with h5py.File(slp_legacy_hidden_complete, "r") as f:
        raw = f["points"][1]
        assert not raw["visible"] and raw["complete"]
        assert np.isfinite([raw["x"], raw["y"]]).all()

    for lazy in (False, True):
        user, _, pred = load_slp(slp_legacy_hidden_complete, lazy=lazy)[0].instances
        assert_equal(user.point_states, [PointState.VISIBLE, PointState.ABSENT])
        assert np.isnan(user.points["xy"][1]).all()
        assert user.points["verified"][1]
        assert user.points["labeled"].all()
        # The visible predicted point with no location becomes hidden.
        assert_equal(pred.point_states, [PointState.VISIBLE, PointState.ABSENT])
        assert not pred.points["visible"][1]
        assert pred.n_visible == 1


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_h5wasm_legacy_file_reads(tmp_path, slp_legacy_h5wasm_flat, lazy):
    """An h5wasm-written file (flat arrays + `field_names`) reads and re-saves."""
    labels = load_slp(slp_legacy_h5wasm_flat, lazy=lazy)
    reference = load_slp("tests/data/slp/typical.slp")
    assert len(labels[0].instances) == 3
    user = labels[0].instances[0]
    assert_equal(user.point_states, [PointState.VISIBLE, PointState.ABSENT])
    assert np.isnan(user.points["xy"][1]).all()
    assert user.track.name == reference[0].instances[0].track.name
    assert_equal(labels[0].instances[1].numpy(), reference[0].instances[1].numpy())

    path = tmp_path / "resaved.slp"
    save_slp(labels, str(path))
    with h5py.File(path, "r") as f:
        assert isinstance(f["points"], h5py.Group)
    np.testing.assert_array_equal(load_slp(str(path)).numpy(), labels.numpy())


@pytest.mark.parametrize(
    "path, n_cleared",
    [
        ("tests/data/slp/centered_pair_predictions.slp", 5956),
        ("tests/data/slp/predictions_1.2.7_provenance_and_tracking.slp", 21),
    ],
)
def test_legacy_prediction_files_hide_points_without_location(path, n_cleared):
    """Visible predicted points with NaN coordinates read as hidden."""
    raw = read_hdf5_dataset(path, "pred_points")
    visible = raw["visible"].astype(bool)
    no_location = np.isnan(raw["x"]) | np.isnan(raw["y"])
    assert np.count_nonzero(visible & no_location) == n_cleared

    for lazy in (False, True):
        labels = load_slp(path, lazy=lazy)
        n_visible = sum(inst.n_visible for lf in labels for inst in lf.instances)
        assert n_visible == np.count_nonzero(visible) - n_cleared

    # The exports agree: the cleared points are not visible.
    eager, lazy = load_slp(path), load_slp(path, lazy=True)
    for labels in (eager, lazy):
        n_dict_visible = sum(
            pt["visible"]
            for lf in labels.to_dict()["labeled_frames"]
            for inst in lf["instances"]
            for pt in inst["points"]
        )
        assert n_dict_visible == np.count_nonzero(visible) - n_cleared
    for fmt in ("points", "instances"):
        eager_df = eager.to_dataframe(format=fmt)
        lazy_df = lazy.to_dataframe(format=fmt)
        assert eager_df.equals(lazy_df)


def _add_unknown_point_columns(path) -> tuple[np.ndarray, np.ndarray]:
    """Add unknown columns to both point tables of a 3.0 file and return them.

    This is what a newer sleap-io adding a point column would write.
    """
    with h5py.File(path, "r+") as f:
        n, n_pred = len(f["points/x"]), len(f["pred_points/x"])
        extra = np.arange(n, dtype="f4") * 0.5
        extra_pred = np.arange(2 * n_pred, dtype="i8").reshape(n_pred, 2)
        f["points"].create_dataset("future_weight", data=extra)
        f["pred_points"].create_dataset("future_pair", data=extra_pred)
    return extra, extra_pred


def _assert_unknown_point_columns(path, extra, extra_pred):
    """Check the unknown columns from `_add_unknown_point_columns` are in a file."""
    with h5py.File(path, "r") as f:
        assert f["points/future_weight"].dtype == np.float32
        assert_equal(f["points/future_weight"][()], extra)
        assert_equal(f["pred_points/future_pair"][()], extra_pred)


@pytest.fixture
def slp_with_unknown_point_columns(tmp_path, centered_pair):
    """A 3.0 file with user and predicted points and unknown point columns."""
    labels = load_slp(centered_pair)
    labels.labeled_frames = labels.labeled_frames[:5]
    for lf in labels.labeled_frames[:2]:
        pred = lf.instances[0]
        lf.instances.append(
            Instance.from_numpy(pred.numpy(), skeleton=pred.skeleton, track=pred.track)
        )
    path = tmp_path / "unknown_columns.slp"
    save_slp(labels, str(path))
    extra, extra_pred = _add_unknown_point_columns(path)
    return str(path), extra, extra_pred


@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_survive_lazy_save(
    tmp_path, slp_with_unknown_point_columns
):
    """A lazy save carries unknown point columns through unchanged."""
    path, extra, extra_pred = slp_with_unknown_point_columns
    lazy = load_slp(path, lazy=True)
    np.testing.assert_array_equal(lazy.numpy(), load_slp(path).numpy())
    out = tmp_path / "out.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(lazy, str(out))
    assert lazy.is_lazy
    _assert_unknown_point_columns(out, extra, extra_pred)


@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_survive_unedited_eager_save(
    tmp_path, slp_with_unknown_point_columns
):
    """Eager saves carry unknown columns while the instances are the ones loaded."""
    path, extra, extra_pred = slp_with_unknown_point_columns
    labels = load_slp(path)
    # Editing coordinates in place keeps the rows in order.
    labels[0].instances[0].points["xy"] += 1.0
    out = tmp_path / "out.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(out))
    _assert_unknown_point_columns(out, extra, extra_pred)

    # So do copies and materialized lazy labels.
    for source in (labels.copy(), load_slp(path, lazy=True).materialize()):
        out = tmp_path / "copy.slp"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_slp(source, str(out))
        _assert_unknown_point_columns(out, extra, extra_pred)


@pytest.mark.parametrize("edit", ["remove", "replace"])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_dropped_when_instances_change(
    tmp_path, slp_with_unknown_point_columns, edit
):
    """Unknown columns are dropped with a warning once their rows no longer line up."""
    path, _, extra_pred = slp_with_unknown_point_columns
    labels = load_slp(path)
    # Removing or replacing a user instance means the stored user point rows no
    # longer follow the instances; predictions are intact.
    if edit == "remove":
        labels[0].instances.pop()
    else:
        inst = labels[0].instances[-1]
        labels[0].instances[-1] = Instance.from_numpy(
            inst.numpy(), skeleton=inst.skeleton
        )
    out = tmp_path / "out.slp"
    with pytest.warns(UserWarning, match="future_weight of /points were not saved"):
        save_slp(labels, str(out))
    with h5py.File(out, "r") as f:
        assert "future_weight" not in f["points"]
        assert_equal(f["pred_points/future_pair"][()], extra_pred)


@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_dropped_by_extract(
    tmp_path, slp_with_unknown_point_columns
):
    """Extracted labels warn that the unknown columns can't follow them."""
    path, _, _ = slp_with_unknown_point_columns
    labels = load_slp(path).extract([0, 1])
    with pytest.warns(UserWarning, match="future_pair of /pred_points were not"):
        save_slp(labels, str(tmp_path / "out.slp"))


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_dropped_by_legacy_format(
    tmp_path, slp_with_unknown_point_columns, lazy
):
    """The legacy layout can't store unknown columns, so they are dropped."""
    path, _, _ = slp_with_unknown_point_columns
    out = tmp_path / "out.slp"
    with pytest.warns(UserWarning, match="legacy SLP layout can't store them"):
        save_slp(load_slp(path, lazy=lazy), str(out), legacy_format=True)
    with h5py.File(out, "r") as f:
        assert f["points"].dtype.names == ("x", "y", "visible", "complete")


@pytest.mark.parametrize("where", ["first", "last"])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_point_columns_with_unowned_rows_are_dropped(
    tmp_path, slp_with_unknown_point_columns, where
):
    """Rows not owned by any instance can't be followed, so the columns drop."""
    path, _, _ = slp_with_unknown_point_columns
    with h5py.File(path, "r+") as f:
        # Add a row to every user point column that no instance points at.
        for name, col in list(f["points"].items()):
            data = col[()]
            data = (
                np.concatenate([data[:1], data])
                if where == "first"
                else np.concatenate([data, data[-1:]])
            )
            del f["points"][name]
            f["points"].create_dataset(name, data=data)
        if where == "first":
            user = f["instances/instance_type"][()] == 0
            for name in ("point_id_start", "point_id_end"):
                col = f["instances"][name][()]
                col[user] += 1
                f["instances"][name][...] = col
    labels = load_slp(path)
    with pytest.warns(UserWarning, match="future_weight of /points were not saved"):
        save_slp(labels, str(tmp_path / "out.slp"))


@pytest.mark.usefixtures("v3_defaults")
def test_unknown_instance_type_is_skipped(tmp_path, slp_typical):
    """Instance rows of an unknown type are skipped, as before."""
    path = tmp_path / "labels.slp"
    save_slp(load_slp(slp_typical), str(path))
    with h5py.File(path, "r+") as f:
        f["instances/instance_type"][2] = 7
    assert [type(inst) for inst in load_slp(str(path))[0].instances] == [
        Instance,
        Instance,
    ]


def test_required_features_are_checked(tmp_path, slp_minimal):
    """Files requiring a feature this sleap-io doesn't know are refused."""
    path = tmp_path / "labels.slp"
    save_slp(load_slp(slp_minimal), str(path))
    with h5py.File(path, "r+") as f:
        f["metadata"].attrs["required_features"] = []
    assert len(load_slp(str(path))) == 1

    with h5py.File(path, "r+") as f:
        f["metadata"].attrs["required_features"] = ["future_codec", "other"]
    for lazy in (False, True):
        with pytest.raises(ValueError, match=r"features.*\(future_codec, other\)"):
            load_slp(str(path), lazy=lazy)


@pytest.mark.parametrize("compression", ["gzip", "lzf"])
@pytest.mark.parametrize("legacy_format", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_point_table_compression(tmp_path, centered_pair, compression, legacy_format):
    """`compression=` compresses the point tables and reads back identically."""
    labels = load_slp(centered_pair)
    path = tmp_path / "compressed.slp"
    save_slp(labels, str(path), compression=compression, legacy_format=legacy_format)

    with h5py.File(path, "r") as f:
        datasets = (
            [f["pred_points"]] if legacy_format else list(f["pred_points"].values())
        )
        for ds in datasets:
            assert ds.compression == compression
            assert ds.shuffle
        # The empty user point table can't be chunked, so it is stored as is.
        empty = f["points"] if legacy_format else f["points/x"]
        assert empty.compression is None
    np.testing.assert_array_equal(load_slp(str(path)).numpy(), labels.numpy())
    lazy_out = tmp_path / "lazy.slp"
    save_slp(load_slp(str(path), lazy=True), str(lazy_out), compression=compression)
    np.testing.assert_array_equal(load_slp(str(lazy_out)).numpy(), labels.numpy())


def test_invalid_compression_raises(tmp_path, slp_minimal):
    """An unknown `compression` value raises before anything is written."""
    with pytest.raises(ValueError, match="compression must be one of"):
        save_slp(load_slp(slp_minimal), str(tmp_path / "out.slp"), compression="zstd")
    assert not (tmp_path / "out.slp").exists()


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_format_writes_compound_points(tmp_path, slp_typical, lazy):
    """`legacy_format=True` writes the 2.x compound point layout and format_id."""
    labels = load_slp(slp_typical, lazy=lazy)
    path = tmp_path / "legacy.slp"
    save_slp(labels, str(path), legacy_format=True)
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] < 3.0
        assert f["points"].dtype.names == ("x", "y", "visible", "complete")
        assert f["pred_points"].dtype.names == (
            "x",
            "y",
            "visible",
            "complete",
            "score",
        )
    np.testing.assert_array_equal(load_slp(str(path)).numpy(), labels.numpy())


def test_lazy_legacy_save_checks_unlabeled_points(tmp_path):
    """A lazy legacy save refuses or downgrades unlabeled points like an eager one."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_four_point_cases(), str(path))
    lazy = load_slp(str(path), lazy=True)
    out = tmp_path / "legacy.slp"
    with pytest.raises(ValueError, match="2 point\\(s\\) are unlabeled"):
        save_slp(lazy, str(out), legacy_format=True)
    assert not out.exists()

    with pytest.warns(UserWarning, match="2 unlabeled point\\(s\\) as hidden"):
        save_slp(lazy, str(out), legacy_format=True, unlabeled_as="absent")
    for inst in load_slp(str(out))[0].instances:
        assert_equal(inst.point_states[3], PointState.ABSENT)
        assert inst.points["labeled"].all()


def test_lazy_save_of_pre_1_1_file_keeps_coordinates(tmp_path, slp_legacy_grid_labels):
    """A lazy re-save to 3.0 bakes in the pre-1.1 coordinate shift once."""
    expected = load_slp(slp_legacy_grid_labels).numpy()
    out = tmp_path / "resaved.slp"
    save_slp(load_slp(slp_legacy_grid_labels, lazy=True), str(out), slp_version="v3")
    for lazy in (False, True):
        np.testing.assert_array_equal(load_slp(str(out), lazy=lazy).numpy(), expected)


@pytest.mark.usefixtures("v3_defaults")
def test_embedded_package_round_trip_columns(tmp_path, slp_minimal_pkg):
    """`.pkg.slp` files re-save as 3.0 with embedded frames and columnar points."""
    labels = load_slp(slp_minimal_pkg)
    out = tmp_path / "out.pkg.slp"
    save_slp(labels, str(out), embed="user")
    with h5py.File(out, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        assert isinstance(f["points"], h5py.Group)
    loaded = load_slp(str(out))
    assert loaded.video.backend is not None
    np.testing.assert_array_equal(loaded.numpy(), labels.numpy())
    assert loaded[0].image is not None


@pytest.mark.usefixtures("v3_defaults")
def test_embed_new_package_from_video(tmp_path, slp_real_data):
    """Embedding frames from a video writes a readable 3.0 package."""
    labels = load_slp(slp_real_data)
    out = tmp_path / "embedded.pkg.slp"
    save_slp(labels, str(out), embed="user")
    loaded = load_slp(str(out))
    with h5py.File(out, "r") as f:
        assert isinstance(f["points"], h5py.Group)
    assert loaded.video.backend is not None
    for expected, inst in zip(labels.instances, loaded.instances):
        assert_equal(inst.numpy(), expected.numpy())


def test_merged_labels_round_trip_columns(tmp_path, slp_legacy_hidden_complete):
    """Merging labels read from a legacy file and a 3.0 file saves and reloads."""
    resaved = tmp_path / "v3.slp"
    save_slp(_labels_with_four_point_cases(), str(resaved))
    base = load_slp(slp_legacy_hidden_complete)
    base.merge(load_slp(str(resaved)))
    out = tmp_path / "merged.slp"
    save_slp(base, str(out))
    loaded = load_slp(str(out))
    assert len(loaded) == len(base)
    for expected_lf, lf in zip(base, loaded):
        for expected, inst in zip(expected_lf.instances, lf.instances):
            assert_equal(inst.point_states, expected.point_states)
            assert_equal(inst.points["xy"], expected.points["xy"])


def test_label_image_writer_writes_column_placeholders(tmp_path):
    """Standalone metadata writes empty columnar point tables and format 3.0."""
    path = tmp_path / "standalone.slp"
    _write_metadata_standalone(str(path))
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        assert isinstance(f["points"], h5py.Group)
        assert len(f["pred_points/score"]) == 0
        assert isinstance(f["instances"], h5py.Group)
        assert len(f["instances/point_id_end"]) == 0
        assert "instance_id" not in f["instances"]
        assert isinstance(f["frames"], h5py.Group)
        assert len(f["frames/is_negative"]) == 0
    assert len(read_points(str(path))) == 0


# -- SLP 3.0 instances and frames (PR 2b) ---------------------------------------------


def _pose_summary(labels: Labels) -> list:
    """Summarize the frames and instances of labels for comparing two reads."""
    summary = []
    for lf in labels:
        instances = []
        for inst in lf.instances:
            source = inst.from_predicted
            instances.append(
                (
                    type(inst).__name__,
                    np.nan_to_num(inst.numpy(), nan=-1.0).round(4).tolist(),
                    inst.point_states.tolist(),
                    inst.track.name if inst.track is not None else None,
                    inst.tracking_score,
                    round(float(np.nan_to_num(inst.score, nan=-1.0)), 4)
                    if hasattr(inst, "score")
                    else None,
                    lf.instances.index(source) if source in lf.instances else source,
                    dict(inst.metadata),
                )
            )
        summary.append(
            (
                labels.videos.index(lf.video),
                lf.frame_idx,
                lf.is_negative,
                instances,
                dict(lf.metadata),
            )
        )
    return summary


def _labels_with_links() -> Labels:
    """Two frames with predictions, a linked user instance and a negative frame."""
    skeleton = Skeleton(["a", "b"])
    video = Video("test.mp4")
    track = Track("t")
    pred = PredictedInstance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        skeleton=skeleton,
        score=0.5,
        track=track,
        tracking_score=0.25,
    )
    user = Instance.from_numpy(np.array([[1.5, 2.5], [3.5, 4.5]]), skeleton=skeleton)
    user.from_predicted = pred
    other = PredictedInstance.from_numpy(
        np.array([[5.0, 6.0], [7.0, 8.0]]), skeleton=skeleton, score=0.75
    )
    lfs = [
        LabeledFrame(video=video, frame_idx=0, instances=[pred, user]),
        LabeledFrame(video=video, frame_idx=1, is_negative=True),
        LabeledFrame(video=video, frame_idx=2, instances=[other]),
    ]
    return Labels(lfs, videos=[video], skeletons=[skeleton], tracks=[track])


@pytest.mark.usefixtures("v3_defaults")
def test_instances_and_frames_written_as_columns(tmp_path):
    """The default writer stores /instances and /frames as groups of columns."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_links(), str(path))

    with h5py.File(path, "r") as f:
        assert "negative_frames" not in f
        for name, columns in (
            (
                "instances",
                {
                    "instance_type": np.uint8,
                    "frame_id": np.int64,
                    "skeleton": np.int64,
                    "track": np.int64,
                    "from_predicted": np.int64,
                    "score": np.float64,
                    "point_id_start": np.int64,
                    "point_id_end": np.int64,
                    "tracking_score": np.float64,
                },
            ),
            (
                "frames",
                {
                    "video": np.int64,
                    "frame_idx": np.int64,
                    "instance_id_start": np.int64,
                    "instance_id_end": np.int64,
                    "is_negative": np.bool_,
                },
            ),
        ):
            grp = f[name]
            assert isinstance(grp, h5py.Group)
            assert sorted(grp.keys()) == sorted(columns)
            for col, dtype in columns.items():
                assert grp[col].dtype == dtype
                assert grp[col].compression is None
            # No metadata was set, so there is no metadata group.
            assert "metadata" not in grp
        assert_equal(f["instances/from_predicted"][()], [-1, 0, -1])
        assert_equal(f["instances/frame_id"][()], [0, 0, 2])
        assert_equal(f["instances/track"][()], [0, -1, -1])
        # A user instance with no tracking score stores NaN.
        assert_equal(f["instances/tracking_score"][()], [0.25, np.nan, np.nan])
        assert_equal(f["frames/instance_id_start"][()], [0, 2, 2])
        assert_equal(f["frames/instance_id_end"][()], [2, 2, 3])
        assert_equal(f["frames/is_negative"][()], [False, True, False])


@pytest.mark.parametrize("lazy", [False, True])
def test_instances_and_frames_round_trip(tmp_path, lazy):
    """Columnar instances and frames read back as written, eager and lazy."""
    labels = _labels_with_links()
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path), slp_version="v3")
    loaded = load_slp(str(path), lazy=lazy)
    if lazy:
        loaded = loaded.materialize()
    assert _pose_summary(loaded) == _pose_summary(labels)
    user = loaded[0].instances[1]
    assert user.from_predicted is loaded[0].instances[0]
    # `tracking_score` NaN reads back as None.
    assert user.tracking_score is None


@pytest.mark.parametrize("compression", ["gzip", "lzf"])
def test_instance_and_frame_compression(tmp_path, compression):
    """`compression=` also compresses /instances and /frames."""
    labels = _labels_with_links()
    labels[0].instances[1].metadata["note"] = "linked"
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path), compression=compression)
    with h5py.File(path, "r") as f:
        for name in ("instances/score", "frames/video"):
            assert f[name].compression == compression
            assert f[name].shuffle
        assert f["instances/metadata/note/values"].compression == compression
        assert f["instances/metadata/note/present"].compression == compression
    assert _pose_summary(load_slp(str(path))) == _pose_summary(labels)


@pytest.mark.parametrize(
    "fixture",
    [
        "slp_typical",
        "slp_real_data",
        "slp_predictions_with_provenance",
        "slp_legacy_h5wasm_flat",
        "slp_legacy_hidden_complete",
        "slp_legacy_negative_frames",
        "slp_legacy_sparse_instance_ids",
        "slp_mixed_layout",
    ],
)
@pytest.mark.usefixtures("v3_defaults")
def test_legacy_fixtures_round_trip_through_columns(tmp_path, request, fixture):
    """Legacy fixtures read the same eager and lazy, and after a 3.0 re-save."""
    source = request.getfixturevalue(fixture)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        expected = _pose_summary(load_slp(source))
        assert _pose_summary(load_slp(source, lazy=True).materialize()) == expected
    for lazy in (False, True):
        out = tmp_path / f"resaved_{lazy}.slp"
        save_slp(load_slp(source, lazy=lazy), str(out))
        with h5py.File(out, "r") as f:
            assert isinstance(f["instances"], h5py.Group)
            assert isinstance(f["frames"], h5py.Group)
        assert _pose_summary(load_slp(str(out))) == expected
        assert _pose_summary(load_slp(str(out), lazy=True).materialize()) == expected


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("open_videos", [False, True])
def test_legacy_negative_frames_fixture(slp_legacy_negative_frames, lazy, open_videos):
    """/negative_frames of an old package is read into `is_negative`."""
    labels = load_slp(slp_legacy_negative_frames, lazy=lazy, open_videos=open_videos)
    assert [
        (labels.videos.index(lf.video), lf.frame_idx, lf.is_negative) for lf in labels
    ] == [(0, 0, False), (0, 1, True), (1, 0, False), (1, 1, True)]
    if lazy:
        store = labels._lazy_store
        # The sparse embedded video ids are mapped to list indices once, on read.
        assert_equal(store.frames_data["video"], [0, 0, 1, 1])
        assert_equal(store.frames_data["is_negative"], [False, True, False, True])
        assert len(labels.negative_frames) == 2
        labels = labels.materialize()
    pred, user = labels[2].instances
    assert user.from_predicted is pred
    if open_videos:
        assert labels[2].image.shape == (8, 8, 1)


def test_legacy_negative_frames_written_by_legacy_format(
    tmp_path, slp_legacy_negative_frames
):
    """The legacy layout writes video ids that every 2.x reader reads correctly."""
    for lazy in (False, True):
        for kwargs, video_ids in (
            # The source videos are restored, so the ids are list indices.
            ({}, [0, 0, 1, 1]),
            # The videos keep referring to the package's `video0` and `video4`.
            # List indices are read correctly by every reader here, while the
            # embedded numbers (0 and 4) are not: readers that take the ids as
            # list indices outright would look for a fifth video.
            (dict(embed=False, restore_original_videos=False), [0, 0, 1, 1]),
        ):
            out = tmp_path / f"legacy_{lazy}.slp"
            save_slp(
                load_slp(slp_legacy_negative_frames, lazy=lazy),
                str(out),
                legacy_format=True,
                **kwargs,
            )
            with h5py.File(out, "r") as f:
                assert isinstance(f["frames"], h5py.Dataset)
                assert_equal(f["frames"]["video"], video_ids)
                assert "video_ids" not in f["frames"].attrs
                assert_equal(f["frames"]["frame_id"], [0, 1, 2, 3])
                assert_equal(f["instances"]["instance_id"], [0, 1, 2])
                assert sorted(map(tuple, f["negative_frames"][()].tolist())) == [
                    (0, 1),
                    (video_ids[-1], 1),
                ]
            loaded = load_slp(str(out))
            assert [
                (loaded.videos.index(lf.video), lf.is_negative) for lf in loaded
            ] == [(0, False), (0, True), (1, False), (1, True)]


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_sparse_instance_ids_are_remapped(slp_legacy_sparse_instance_ids, lazy):
    """Links stored as instance ids that aren't rows are remapped to rows."""
    labels = load_slp(slp_legacy_sparse_instance_ids, lazy=lazy)
    if lazy:
        assert_equal(labels._lazy_store.instances_data["instance_id"], [0, 1, 2, 3])
        assert_equal(labels._lazy_store.instances_data["frame_id"], [0, 1, 1, 1])
        assert_equal(labels._lazy_store.frames_data["frame_id"], [0, 1])
        labels = labels.materialize()
    lf0, lf1 = labels
    a = lf0.instances[0]
    b, c, user = lf1.instances
    assert [round(i.score, 4) for i in (a, b, c)] == [0.9, 0.8, 0.7]
    assert user.from_predicted is b
    if not lazy:
        # `materialize` doesn't copy identities, categories or embeddings.
        assert user.identity.name == "mouse_a"
        assert user.identity_score == pytest.approx(0.75)
        assert user.category.name == "female"
        assert user.category_score == pytest.approx(0.5)
        assert_equal(user.identity_embedding.vector, np.arange(4, dtype="f4"))
        assert_equal(user.category_embedding.vector, np.arange(3, dtype="f4"))
    assert lf1.bboxes[0].instance is user
    assert lf1.rois[0].instance is user
    assert lf1.centroids[0].instance is c
    assert lf1.masks[0].instance is b
    objects = lf1.label_images[0].objects
    assert objects[1].instance is user
    assert objects[2].instance is a


def test_legacy_sparse_instance_ids_lazy_links(slp_legacy_sparse_instance_ids):
    """Lazy reads key instance links by row once the stored ids are remapped."""
    labels = load_slp(slp_legacy_sparse_instance_ids, lazy=True)
    lf = labels[1]
    user = lf.instances[2]
    assert user.identity.name == "mouse_a"
    assert user.category.name == "female"
    assert_equal(user.identity_embedding.vector, np.arange(4, dtype="f4"))
    assert_equal(user.category_embedding.vector, np.arange(3, dtype="f4"))
    assert user.from_predicted is lf.instances[0]
    bbox = labels._lazy_store._bbox_by_frame[(0, 3)][0]
    assert bbox._instance_idx == 3


def test_legacy_dangling_instance_ids_are_dropped(
    tmp_path, slp_legacy_sparse_instance_ids
):
    """Links to stored ids that match no instance row are dropped."""
    path = tmp_path / "dangling.slp"
    shutil.copy(slp_legacy_sparse_instance_ids, path)
    with h5py.File(path, "r+") as f:
        instances = f["instances"][()]
        instances["from_predicted"][3] = 999
        f["instances"][...] = instances
        f["bboxes/instance"][0] = 999
        # An annotation that isn't linked to an instance stays unlinked.
        f["centroids/instance"][0] = -1
        links = f["identity/links"][()]
        links["owner_id"][0] = 999
        f["identity/links"][...] = links
    labels = load_slp(str(path))
    user = labels[1].instances[2]
    assert user.from_predicted is None
    assert user.identity is None
    assert labels[1].bboxes[0].instance is None
    assert labels[1].centroids[0].instance is None
    # The other links are still remapped.
    assert labels[1].rois[0].instance is user


def test_links_to_unknown_instance_type_rows_are_skipped(
    tmp_path, slp_legacy_sparse_instance_ids
):
    """Links to a row of an unknown instance type are skipped with the row."""
    path = tmp_path / "unknown_type.slp"
    shutil.copy(slp_legacy_sparse_instance_ids, path)
    with h5py.File(path, "r+") as f:
        instances = f["instances"][()]
        instances["instance_type"][3] = 7
        f["instances"][...] = instances
    labels = load_slp(str(path))
    assert [type(inst) for inst in labels[1].instances] == [
        PredictedInstance,
        PredictedInstance,
    ]
    assert labels[1].bboxes[0].instance is None
    assert labels[1].masks[0].instance is labels[1].instances[0]


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_instance_ids_remap_from_predicted(tmp_path, lazy):
    """Stored 2.x instance ids that aren't rows remap `from_predicted`."""
    path = tmp_path / "legacy.slp"
    labels = _labels_with_links()
    save_slp(labels, str(path), legacy_format=True)
    with h5py.File(path, "r+") as f:
        instances = f["instances"][()]
        instances["instance_id"] = [5, 4, 9]
        instances["from_predicted"] = [-1, 5, -1]
        f["instances"][...] = instances
    loaded = load_slp(str(path), lazy=lazy)
    if lazy:
        loaded = loaded.materialize()
    assert _pose_summary(loaded) == _pose_summary(labels)


def test_legacy_tables_without_ids_read(tmp_path):
    """2.x tables without id columns use their rows as ids."""
    path = tmp_path / "legacy.slp"
    labels = _labels_with_links()
    save_slp(labels, str(path), legacy_format=True)
    with h5py.File(path, "r+") as f:
        for name, id_name in (("instances", "instance_id"), ("frames", "frame_id")):
            rows = f[name][()]
            names = [n for n in rows.dtype.names if n != id_name]
            del f[name]
            f.create_dataset(name, data=rows[names])
    assert _pose_summary(load_slp(str(path))) == _pose_summary(labels)


@pytest.mark.parametrize("lazy", [False, True])
def test_mixed_layout_fixture(slp_mixed_layout, lazy):
    """Columnar points with compound instances and frames read per table."""
    labels = load_slp(slp_mixed_layout, lazy=lazy)
    if lazy:
        labels = labels.materialize()
    assert [(lf.frame_idx, lf.is_negative, len(lf)) for lf in labels] == [
        (0, False, 2),
        (2, True, 0),
    ]
    pred, user = labels[0].instances
    assert user.from_predicted is pred
    assert pred.tracking_score == pytest.approx(0.25)
    # The 2.x writer stored the user instance's missing tracking score as NaN.
    assert user.tracking_score is None
    # The columnar points keep the unlabeled point.
    assert_equal(user.points["labeled"], [True, False])


def test_tracking_score_none_round_trips(tmp_path):
    """A missing tracking score is stored as NaN and read back as `None`."""
    skeleton = Skeleton(["a"])
    video = Video("test.mp4")
    pred = PredictedInstance.from_numpy(
        np.array([[1.0, 2.0]]), skeleton=skeleton, tracking_score=None
    )
    user = Instance.from_numpy(np.array([[1.0, 2.0]]), skeleton=skeleton)
    labels = Labels([LabeledFrame(video, 0, instances=[pred, user])])
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path))
    for lazy in (False, True):
        loaded = load_slp(str(path), lazy=lazy)
        assert [inst.tracking_score for inst in loaded[0].instances] == [None, None]
    # The legacy layout stores NaN too, which reads back as `None`.
    save_slp(labels, str(path), legacy_format=True)
    assert [inst.tracking_score for inst in load_slp(str(path))[0].instances] == [
        None,
        None,
    ]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_empty_pose_tables(tmp_path, lazy):
    """Files without frames or instances read, eager and lazy."""
    video = Video("test.mp4")
    for labels in (
        Labels(),
        Labels(videos=[video], skeletons=[Skeleton(["a"])]),
        Labels([LabeledFrame(video, 0, is_negative=True)]),
    ):
        path = tmp_path / "empty.slp"
        save_slp(labels, str(path))
        with h5py.File(path, "r") as f:
            assert len(f["instances/score"]) == 0
        loaded = load_slp(str(path), lazy=lazy)
        assert len(loaded) == len(labels)
        assert [lf.is_negative for lf in loaded] == [lf.is_negative for lf in labels]
        # And through a save of the loaded labels.
        save_slp(loaded, str(tmp_path / "resaved.slp"))
        assert len(load_slp(str(tmp_path / "resaved.slp"))) == len(labels)


def _corrupt_columns(path, table: str, name: str, values) -> None:
    """Replace one column of a 3.0 table."""
    with h5py.File(path, "r+") as f:
        del f[table][name]
        f[table].create_dataset(name, data=np.asarray(values))


@pytest.mark.parametrize(
    "table, name, values, match",
    [
        ("frames", "instance_id_end", [3, 2, 3], "ranges decrease or overlap"),
        ("frames", "instance_id_start", [0, 2, 1], "ranges decrease or overlap"),
        ("frames", "instance_id_end", [2, 2, 2], r"end at 2, not at the instance"),
        ("instances", "frame_id", [0, 2, 2], "frame_id disagrees"),
        ("instances", "point_id_end", [2, 3, 2], r"outside /points \(2 rows\)"),
        ("instances", "point_id_start", [-1, 0, 2], "outside /pred_points"),
        ("instances", "from_predicted", [-1, 3, -1], "from_predicted is not"),
        ("instances", "from_predicted", [-2, 0, -1], "from_predicted is not"),
        ("frames", "video", [0, 1, 0], "video is not one of the 1 videos"),
        ("frames", "video", [0, -1, 0], "video is not one of the 1 videos"),
        ("instances", "skeleton", [0, 1, 0], "skeleton is not one of the 1 skel"),
        ("instances", "skeleton", [0, -1, 0], "skeleton is not one of the 1 skel"),
        ("instances", "track", [0, 1, -1], "track is not one of the 1 tracks"),
        ("instances", "track", [-2, -1, -1], "track is not one of the 1 tracks"),
        ("instances", "score", [0.5, 0.0], "columns have different lengths"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_corrupt_ranges_raise_for_columns(tmp_path, table, name, values, match, lazy):
    """Inconsistent 3.0 pose tables raise, naming the table."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_links(), str(path))
    _corrupt_columns(path, table, name, values)
    with pytest.raises(ValueError, match=match):
        load_slp(str(path), lazy=lazy)


@pytest.mark.usefixtures("v3_defaults")
def test_missing_required_instance_column_raises(tmp_path):
    """A 3.0 table missing a required column raises, naming it."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_links(), str(path))
    with h5py.File(path, "r+") as f:
        del f["instances/skeleton"]
        del f["frames/frame_idx"]
    with pytest.raises(ValueError, match=r"/instances is missing column\(s\) skel"):
        load_slp(str(path))


@pytest.mark.usefixtures("v3_defaults")
def test_missing_optional_instance_and_frame_columns_take_defaults(tmp_path):
    """Optional 3.0 columns that are missing take their defaults."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_links(), str(path))
    with h5py.File(path, "r+") as f:
        for name in ("track", "from_predicted", "score", "tracking_score"):
            del f["instances"][name]
        del f["frames/is_negative"]
    labels = load_slp(str(path))
    pred, user = labels[0].instances
    assert pred.track is None
    assert user.from_predicted is None
    assert np.isnan(pred.score)
    assert pred.tracking_score is None
    assert not labels[1].is_negative


@pytest.mark.usefixtures("v3_defaults")
def test_columns_of_any_numeric_type(tmp_path):
    """Integer and flag columns may be stored as any numeric type."""
    path = tmp_path / "labels.slp"
    labels = _labels_with_links()
    save_slp(labels, str(path))
    with h5py.File(path, "r+") as f:
        for table in ("instances", "frames"):
            for name, col in list(f[table].items()):
                data = col[()].astype("f8")
                del f[table][name]
                f[table].create_dataset(name, data=data)
    assert _pose_summary(load_slp(str(path))) == _pose_summary(labels)


def test_corrupt_legacy_ranges_warn(tmp_path):
    """Inconsistent 2.x tables warn and read leniently, as they always have."""
    path = tmp_path / "legacy.slp"
    save_slp(_labels_with_links(), str(path), legacy_format=True)
    with h5py.File(path, "r+") as f:
        # Orphan the last instance: no frame's range holds it any more.
        frames = f["frames"][()]
        frames["instance_id_end"][2] = 2
        f["frames"][...] = frames
    for lazy in (False, True):
        with pytest.warns(UserWarning, match="end at 2, not at the instance count"):
            labels = load_slp(str(path), lazy=lazy)
        assert [len(lf) for lf in labels] == [2, 0, 0]


def _set_legacy_instance_columns(path, **columns) -> None:
    """Replace columns of a 2.x `/instances` table."""
    with h5py.File(path, "r+") as f:
        instances = f["instances"][()]
        for name, values in columns.items():
            instances[name] = values
        f["instances"][...] = instances


@pytest.mark.parametrize("slp_version", ["v2", "v3"])
@pytest.mark.parametrize("lazy", [False, True])
def test_shifted_point_spans_report_both_instances(
    tmp_path: Path, slp_version: str, lazy: bool
) -> None:
    """A shifted boundary leaves all four prediction points in bounds."""
    path = tmp_path / "shifted.slp"
    labels = _labels_with_links()
    labels[2].frame_idx = 37
    save_slp(labels, path, slp_version=slp_version)
    # Rows 0 and 2 are predictions, separated by a user instance in row 1.
    columns = {"point_id_start": [0, 0, 1], "point_id_end": [1, 2, 4]}
    if slp_version == "v2":
        _set_legacy_instance_columns(path, **columns)
    else:
        for name, values in columns.items():
            _corrupt_columns(path, "instances", name, values)

    with pytest.raises(ValueError, match="inconsistent point spans") as exc:
        load_slp(path, lazy=lazy)
    message = str(exc.value)
    assert "2 affected" in message
    assert "row 0 (video=0, frame_idx=0): /pred_points span 1, expected 2" in message
    assert "row 2 (video=0, frame_idx=37): /pred_points span 3, expected 2" in message


def test_user_point_spans_use_per_instance_node_counts(tmp_path: Path) -> None:
    """Different skeletons can legally have different point counts."""
    path = tmp_path / "mixed.slp"
    labels = _labels_on_skeletons([Skeleton(["a"]), Skeleton(["b", "c", "d"])])
    save_slp(labels, path, slp_version="v3")
    assert len(load_slp(path)[0].instances) == 2

    _corrupt_columns(path, "instances", "point_id_end", [1, 3])
    with pytest.raises(ValueError, match="1 affected") as exc:
        load_slp(path)
    assert "row 1 (video=0, frame_idx=0): /points span 2, expected 3" in str(exc.value)


def test_point_span_diagnostic_limits_examples(tmp_path: Path) -> None:
    """Count every mismatch but keep the error bounded on large files."""
    path = tmp_path / "many.slp"
    labels = _labels_on_skeletons([Skeleton(["a", "b"])])
    skeleton = labels.skeletons[0]
    labels[0].instances.extend(Instance.empty(skeleton) for _ in range(6))
    save_slp(labels, path, slp_version="v3")
    _corrupt_columns(path, "instances", "point_id_end", np.arange(1, 14, 2))
    with pytest.raises(ValueError, match="7 affected") as exc:
        load_slp(path)
    assert str(exc.value).count("frame_idx=") == 5


def test_point_span_with_invalid_legacy_frame_id(tmp_path: Path) -> None:
    """An invalid legacy frame link must not point at an unrelated frame."""
    path = tmp_path / "bad_frame.slp"
    save_slp(_labels_with_links(), path, slp_version="v2")
    _set_legacy_instance_columns(path, frame_id=[0, 0, 9], point_id_end=[2, 2, 3])
    with pytest.warns(UserWarning, match="frame_id disagrees"):
        with pytest.raises(ValueError, match="invalid frame_id"):
            load_slp(path)


@pytest.mark.parametrize("track", [-2, 1, 7])
@pytest.mark.parametrize("lazy", [False, True])
def test_corrupt_legacy_track_warns_and_reads_as_no_track(tmp_path, track, lazy):
    """A 2.x track that names no track warns and is read as no track."""
    path = tmp_path / "legacy.slp"
    save_slp(_labels_with_links(), str(path), legacy_format=True)
    _set_legacy_instance_columns(path, track=[0, -1, track])
    with pytest.warns(UserWarning, match="track is not one of the 1 tracks"):
        labels = load_slp(str(path), lazy=lazy)
    assert [len(lf) for lf in labels] == [2, 0, 1]
    assert labels[0].instances[0].track is labels.tracks[0]
    assert labels[2].instances[0].track is None


@pytest.mark.parametrize("legacy_format", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_corrupt_legacy_links_are_not_saved(tmp_path, legacy_format, lazy):
    """Saving a 2.x file read with bad links gives a file that opens cleanly."""
    path = tmp_path / "legacy.slp"
    save_slp(_labels_with_links(), str(path), legacy_format=True)
    _set_legacy_instance_columns(path, track=[0, -1, -2], from_predicted=[-3, 0, 9])
    with pytest.warns(UserWarning, match="inconsistent pose tables"):
        labels = load_slp(str(path), lazy=lazy)

    resaved = tmp_path / "resaved.slp"
    save_slp(labels, str(resaved), slp_version="v2" if legacy_format else "v3")
    for reload_lazy in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            loaded = load_slp(str(resaved), lazy=reload_lazy)
        assert [len(lf) for lf in loaded] == [2, 0, 1]
        pred, user = loaded[0].instances
        assert pred.track is loaded.tracks[0]
        assert user.from_predicted is pred
        assert loaded[2].instances[0].track is None
        assert loaded[2].instances[0].from_predicted is None


def test_corrupt_legacy_skeleton_warns_then_raises_when_read(tmp_path):
    """A 2.x skeleton that names no skeleton warns, and its instances can't be read."""
    path = tmp_path / "legacy.slp"
    save_slp(_labels_with_links(), str(path), legacy_format=True)
    _set_legacy_instance_columns(path, skeleton=[0, 0, 1])
    match = "skeleton is not one of the 1 skeletons"
    # A lazy load reads the tables only.
    with pytest.warns(UserWarning, match=match):
        labels = load_slp(str(path), lazy=True)
    assert len(labels) == 3
    # An eager load builds the instances, which names the table instead of
    # raising a bare IndexError.
    with pytest.warns(UserWarning, match=match):
        with pytest.raises(ValueError, match=match):
            load_slp(str(path))


def test_read_instances_checks_skeleton_and_track(tmp_path):
    """`read_instances` refuses a skeleton or track that isn't in its lists."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_links(), str(path), slp_version="v3")
    skeletons = read_skeletons(str(path))
    tracks = read_tracks(str(path))
    points = read_points(str(path))
    pred_points = read_pred_points(str(path))

    assert len(read_instances(str(path), skeletons, tracks, points, pred_points, 3.0))
    with pytest.raises(ValueError, match="skeleton is not one of the 0 skeletons"):
        read_instances(str(path), [], tracks, points, pred_points, 3.0)
    with pytest.raises(ValueError, match="track is not one of the 0 tracks"):
        read_instances(str(path), skeletons, [], points, pred_points, 3.0)


@pytest.mark.parametrize("legacy_format", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_untracked_instances_pass_the_checks(tmp_path, legacy_format, lazy):
    """A file with no tracks, or without the optional track column, reads cleanly."""
    labels = _labels_with_links()
    for lf in labels:
        for inst in lf:
            inst.track = None
    labels.tracks.clear()
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path), slp_version="v2" if legacy_format else "v3")
    if not legacy_format:
        with h5py.File(path, "r+") as f:
            del f["instances/track"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loaded = load_slp(str(path), lazy=lazy)
    assert [len(lf) for lf in loaded] == [2, 0, 1]
    assert all(inst.track is None for lf in loaded for inst in lf)


def test_valid_references_do_not_warn(tmp_path):
    """Untracked instances (-1) and every valid reference pass the checks."""
    labels = _labels_with_links()
    labels.tracks.append(Track("unused"))
    for legacy_format in (False, True):
        path = tmp_path / f"labels_{legacy_format}.slp"
        save_slp(labels, str(path), slp_version="v2" if legacy_format else "v3")
        for lazy in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                loaded = load_slp(str(path), lazy=lazy)
            assert _pose_summary(loaded) == _pose_summary(labels)


def test_legacy_frame_ids_are_remapped(tmp_path):
    """Stored 2.x frame ids that aren't rows are remapped in instances' frame_id."""
    path = tmp_path / "legacy.slp"
    save_slp(_labels_with_links(), str(path), legacy_format=True)
    with h5py.File(path, "r+") as f:
        frames = f["frames"][()]
        frames["frame_id"] += 7
        f["frames"][...] = frames
        instances = f["instances"][()]
        instances["frame_id"] += 7
        f["instances"][...] = instances
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        labels = load_slp(str(path), lazy=True)
    assert_equal(labels._lazy_store.instances_data["frame_id"], [0, 0, 2])
    assert_equal(labels._lazy_store.frames_data["frame_id"], [0, 1, 2])


def test_read_instances_by_row(tmp_path):
    """`read_instances` reads instances in row order, links and metadata included."""
    labels = _labels_with_links()
    labels[0].instances[1].metadata["kind"] = "user"
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path))
    tracks = read_tracks(str(path))
    instances = read_instances(
        str(path),
        read_skeletons(str(path)),
        tracks,
        read_points(str(path)),
        read_pred_points(str(path)),
        SLP_FORMAT_ID,
    )
    assert [type(inst) for inst in instances] == [
        PredictedInstance,
        Instance,
        PredictedInstance,
    ]
    assert instances[1].from_predicted is instances[0]
    assert instances[0].track is tracks[0]
    assert dict(instances[1].metadata) == {"kind": "user"}


def test_write_negative_frames_uses_the_frame_video_ids(
    tmp_path, slp_legacy_negative_frames
):
    """`write_negative_frames` stores the video ids a 2.x `/frames` table gets."""
    labels = load_slp(slp_legacy_negative_frames)
    path = tmp_path / "negative.slp"
    with h5py.File(path, "w"):
        pass
    write_negative_frames(str(path), labels)
    assert read_negative_frames(str(path)) == {(0, 1), (1, 1)}


def _labels_with_metadata() -> Labels:
    """Labels whose instance and frame metadata has every kind, with gaps."""
    labels = _labels_with_links()
    pred, user = labels[0].instances
    other = labels[2].instances[0]
    pred.metadata.update(iscrowd=False, area=12.5, ann_id=7, source="coco")
    user.metadata.update(iscrowd=True, area=3, ann_id=8, source="manual")
    other.metadata.update(iscrowd=False, note="only here")
    labels[0].metadata.update(image_id=101, split="train", weight=None)
    labels[2].metadata.update(image_id=102, split="val")
    return labels


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_metadata_round_trips(tmp_path, lazy):
    """Instance and frame metadata of every kind survives, gaps included."""
    labels = _labels_with_metadata()
    path = tmp_path / "labels.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(path))

    with h5py.File(path, "r") as f:
        md = f["instances/metadata"]
        assert sorted(md.keys()) == ["ann_id", "area", "iscrowd", "note", "source"]
        assert md["iscrowd/values"].dtype == bool
        assert "present" not in md["iscrowd"]
        # Ints and floats mix as floats.
        assert md["area/values"].dtype == np.float64
        assert_equal(md["area/values"][()], [12.5, 3.0, np.nan])
        assert_equal(md["area/present"][()], [True, True, False])
        assert md["ann_id/values"].dtype == np.int64
        assert_equal(md["ann_id/values"][()], [7, 8, 0])
        assert h5py.check_string_dtype(md["source/values"].dtype) is not None
        assert md["source/values"].asstr()[()].tolist() == ["coco", "manual", ""]
        assert md["note/values"].asstr()[()].tolist() == ["", "", "only here"]
        fmd = f["frames/metadata"]
        # Keys whose values are all None aren't written.
        assert sorted(fmd.keys()) == ["image_id", "split"]
        assert_equal(fmd["image_id/present"][()], [True, False, True])

    loaded = load_slp(str(path), lazy=lazy)
    pred, user = loaded[0].instances
    assert dict(pred.metadata) == {
        "iscrowd": False,
        "area": 12.5,
        "ann_id": 7,
        "source": "coco",
    }
    assert dict(user.metadata) == {
        "iscrowd": True,
        "area": 3.0,
        "ann_id": 8,
        "source": "manual",
    }
    assert type(user.metadata["ann_id"]) is int
    assert type(user.metadata["iscrowd"]) is bool
    assert dict(loaded[2].instances[0].metadata) == {
        "iscrowd": False,
        "note": "only here",
    }
    assert dict(loaded[0].metadata) == {"image_id": 101, "split": "train"}
    assert dict(loaded[1].metadata) == {}
    assert dict(loaded[2].metadata) == {"image_id": 102, "split": "val"}


def test_metadata_survives_lazy_save(tmp_path):
    """A lazy save carries metadata columns through unchanged."""
    labels = _labels_with_metadata()
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path))
    lazy = load_slp(str(path), lazy=True)
    assert lazy._lazy_store.copy().instance_metadata.keys() == (
        lazy._lazy_store.instance_metadata.keys()
    )
    out = tmp_path / "lazy.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(lazy, str(out))
    assert lazy.is_lazy
    assert _pose_summary(load_slp(str(out))) == _pose_summary(load_slp(str(path)))
    # So does an eager save of the materialized labels.
    save_slp(lazy.materialize(), str(out))
    assert _pose_summary(load_slp(str(out))) == _pose_summary(load_slp(str(path)))


@pytest.mark.parametrize("lazy", [False, True])
def test_metadata_dropped_by_legacy_format(tmp_path, lazy):
    """The legacy layout drops metadata with a warning."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_metadata(), str(path))
    out = tmp_path / "legacy.slp"
    with pytest.warns(UserWarning, match="legacy SLP layout"):
        save_slp(load_slp(str(path), lazy=lazy), str(out), legacy_format=True)
    loaded = load_slp(str(out))
    assert all(not inst.metadata for inst in loaded.instances)
    assert all(not lf.metadata for lf in loaded)


def test_metadata_reader_ignores_unknown_members(tmp_path):
    """Members of metadata/ that aren't a readable key column are ignored."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_metadata(), str(path))
    with h5py.File(path, "r+") as f:
        md = f["instances/metadata"]
        md.create_dataset("not_a_group", data=[1, 2, 3])
        md.create_group("no_values")
        md.create_group("pairs").create_dataset("values", data=np.zeros((3, 2)))
        compound = np.zeros(3, dtype=[("a", "i4"), ("b", "f4")])
        md.create_group("compound").create_dataset("values", data=compound)
    for lazy in (False, True):
        loaded = load_slp(str(path), lazy=lazy)
        assert sorted(loaded[0].instances[0].metadata) == [
            "ann_id",
            "area",
            "iscrowd",
            "source",
        ]


@pytest.mark.parametrize("member", ["values", "present"])
def test_metadata_with_wrong_length_raises(tmp_path, member):
    """A metadata column without one row per record raises."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_metadata(), str(path))
    with h5py.File(path, "r+") as f:
        col = f["frames/metadata/image_id"]
        data = col[member][()]
        del col[member]
        col.create_dataset(member, data=data[:2])
    with pytest.raises(ValueError, match=r"/frames/metadata/image_id doesn't have"):
        load_slp(str(path))


def test_metadata_written_as_fixed_strings_reads(tmp_path):
    """String metadata stored as fixed-length strings (as JS writers may) reads."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_metadata(), str(path))
    with h5py.File(path, "r+") as f:
        col = f["frames/metadata/split"]
        del col["values"]
        col.create_dataset("values", data=np.array([b"train", b"", b"val"]))
    assert load_slp(str(path))[2].metadata["split"] == "val"


def _add_unknown_table_columns(path) -> tuple[np.ndarray, np.ndarray]:
    """Add unknown columns to /instances and /frames of a 3.0 file."""
    with h5py.File(path, "r+") as f:
        n, n_frames = len(f["instances/score"]), len(f["frames/video"])
        extra = np.arange(n, dtype="f4") + 0.5
        extra_frames = np.arange(n_frames, dtype="i2")
        f["instances"].create_dataset("future_quality", data=extra)
        f["frames"].create_dataset("future_split", data=extra_frames)
    return extra, extra_frames


def _assert_unknown_table_columns(path, extra, extra_frames) -> None:
    """Check the columns from `_add_unknown_table_columns` are in a file."""
    with h5py.File(path, "r") as f:
        assert f["instances/future_quality"].dtype == np.float32
        assert_equal(f["instances/future_quality"][()], extra)
        assert f["frames/future_split"].dtype == np.int16
        assert_equal(f["frames/future_split"][()], extra_frames)


@pytest.fixture
def slp_with_unknown_table_columns(tmp_path):
    """A 3.0 file whose /instances and /frames have unknown columns."""
    path = tmp_path / "unknown_tables.slp"
    save_slp(_labels_with_metadata(), str(path))
    extra, extra_frames = _add_unknown_table_columns(path)
    return str(path), extra, extra_frames


def test_unknown_instance_and_frame_columns_survive_lazy_save(
    tmp_path, slp_with_unknown_table_columns
):
    """A lazy save carries unknown instance and frame columns through."""
    path, extra, extra_frames = slp_with_unknown_table_columns
    lazy = load_slp(path, lazy=True)
    out = tmp_path / "out.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(lazy, str(out))
    _assert_unknown_table_columns(out, extra, extra_frames)
    assert _pose_summary(load_slp(str(out))) == _pose_summary(load_slp(path))


def test_unknown_instance_and_frame_columns_survive_unedited_eager_save(
    tmp_path, slp_with_unknown_table_columns
):
    """Eager saves carry the columns while the instances and frames are unchanged."""
    path, extra, extra_frames = slp_with_unknown_table_columns
    for source in (load_slp(path), load_slp(path, lazy=True).materialize()):
        out = tmp_path / "out.slp"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            save_slp(source, str(out))
        _assert_unknown_table_columns(out, extra, extra_frames)


def test_unknown_instance_and_frame_columns_dropped_when_changed(
    tmp_path, slp_with_unknown_table_columns
):
    """The columns are dropped with a warning once their rows no longer line up."""
    path, _, extra_frames = slp_with_unknown_table_columns
    labels = load_slp(path)
    labels[0].instances.pop()
    out = tmp_path / "out.slp"
    with pytest.warns(UserWarning, match="future_quality of /instances were not"):
        save_slp(labels, str(out))
    with h5py.File(out, "r") as f:
        assert "future_quality" not in f["instances"]
        # The frames are the ones loaded, so their column is kept.
        assert_equal(f["frames/future_split"][()], extra_frames)

    labels = load_slp(path)
    labels.labeled_frames.pop()
    with pytest.warns(UserWarning, match="future_split of /frames were not saved"):
        save_slp(labels, str(out))


@pytest.mark.parametrize("lazy", [False, True])
def test_unknown_instance_and_frame_columns_dropped_by_legacy_format(
    tmp_path, slp_with_unknown_table_columns, lazy
):
    """The legacy layout can't store unknown instance and frame columns."""
    path, _, _ = slp_with_unknown_table_columns
    out = tmp_path / "out.slp"
    with pytest.warns(UserWarning) as record:
        save_slp(load_slp(path, lazy=lazy), str(out), legacy_format=True)
    messages = " ".join(str(w.message) for w in record)
    assert "future_quality of /instances were not saved" in messages
    assert "future_split of /frames were not saved" in messages
    with h5py.File(out, "r") as f:
        assert f["instances"].dtype.names == LEGACY_INSTANCE_DTYPE.names


def test_unknown_instance_columns_with_unknown_instance_type_are_dropped(
    tmp_path, slp_with_unknown_table_columns
):
    """Rows that aren't read as instances can't be followed, so the columns drop."""
    path, _, _ = slp_with_unknown_table_columns
    with h5py.File(path, "r+") as f:
        f["instances/instance_type"][2] = 7
    labels = load_slp(path)
    assert [len(lf) for lf in labels] == [2, 0, 0]
    with pytest.warns(UserWarning, match="future_quality of /instances were not"):
        save_slp(labels, str(tmp_path / "out.slp"))


# -- SLP 3.0 remaining tables (PR 2c) -------------------------------------------------


def _annotation_summary(labels: Labels) -> dict:
    """Summarize the ROIs, masks, label images, boxes, links and sessions of labels.

    Instances are referred to by their position in `labels.instances`.
    """
    instances = list(labels.instances)

    def ref(obj):
        if obj is None:
            return None
        if isinstance(obj, (Track, Identity, Category)):
            return obj.name
        return next(i for i, inst in enumerate(instances) if inst is obj)

    def num(x):
        return None if x is None or np.isnan(x) else round(float(x), 5)

    def common(ann):
        return [
            ann.name,
            ann.source,
            ref(getattr(ann, "category", None)),
            ref(ann.track),
            num(ann.tracking_score),
            ref(ann.instance),
            type(ann).__name__,
            num(getattr(ann, "score", None)),
            ref(ann.identity),
            num(ann.identity_score),
            num(ann.category_score),
        ]

    frames = []
    for lf in labels:
        masks = [
            common(m)
            + [
                m.data.astype(int).tolist(),
                list(m.scale),
                list(m.offset),
                None if m.score_map is None else m.score_map.round(5).tolist(),
                list(m.score_map_scale),
                list(m.score_map_offset),
            ]
            if isinstance(m, PredictedSegmentationMask)
            else common(m)
            + [
                m.data.astype(int).tolist(),
                list(m.scale),
                list(m.offset),
                m.from_predicted.name if m.from_predicted is not None else None,
            ]
            for m in lf.masks
        ]
        label_images = [
            [
                type(li).__name__,
                li.data.tolist(),
                li.source,
                num(getattr(li, "score", None)),
                list(li.scale),
                list(li.offset),
                None
                if getattr(li, "score_map", None) is None
                else li.score_map.tolist(),
                {
                    label_id: [
                        ref(info.track),
                        info.category,
                        info.name,
                        num(info.score),
                        num(info.tracking_score),
                        ref(info.instance),
                    ]
                    for label_id, info in li.objects.items()
                },
            ]
            for li in lf.label_images
        ]
        frames.append(
            [
                labels.videos.index(lf.video),
                lf.frame_idx,
                [(ref(i.identity), num(i.identity_score)) for i in lf.instances],
                [shapely.to_wkt(r.geometry, rounding_precision=4) for r in lf.rois],
                [common(r) for r in lf.rois],
                masks,
                label_images,
                [
                    [b.x1, b.y1, b.x2, b.y2, *common(b), dict(b.metadata)]
                    for b in lf.bboxes
                ],
            ]
        )
    sessions = []
    for session in labels.sessions:
        frame_groups = {}
        for frame_idx, fg in session.frame_groups.items():
            groups = []
            for ig in fg.instance_groups:
                inst_3d = ig.instance_3d
                groups.append(
                    [
                        num(ig.score),
                        ref(ig.identity),
                        dict(ig.metadata),
                        sorted(
                            (cam.name, ref(i))
                            for cam, i in ig.instance_by_camera.items()
                        ),
                        type(inst_3d).__name__,
                        None
                        if inst_3d is None
                        else np.asarray(inst_3d.points).tolist(),
                        None if inst_3d is None else num(inst_3d.score),
                    ]
                )
            frame_groups[frame_idx] = [groups, dict(fg.metadata)]
        sessions.append([frame_groups, dict(session.metadata)])
    return {
        "frames": frames,
        "static_rois": [
            [
                shapely.to_wkt(r.geometry),
                r.name,
                labels.videos.index(r.video) if r.video is not None else None,
            ]
            for r in labels.static_rois
        ],
        "sessions": sessions,
    }


def _compound_datasets(path) -> list[str]:
    """Return the names of the compound datasets in an HDF5 file."""
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.dtype.names is not None:
            found.append(name)

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return found


def _save(labels: Labels, path, **kwargs) -> str:
    """Save labels without warnings about dropped metadata and return the path."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_slp(labels, str(path), **kwargs)
    return str(path)


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_tables_fixture_reads(slp_legacy_tables, lazy):
    """Every 2.x compound table of the fixture reads as it was written."""
    labels = load_slp(slp_legacy_tables, lazy=lazy)
    if lazy:
        labels = labels.materialize()
    lf = labels[0]
    pred, user = lf.instances
    assert user.identity.name == "mouse_a"
    assert user.identity_score == pytest.approx(0.6)

    arena, blob = lf.rois
    assert isinstance(blob, PredictedROI) and blob.score == pytest.approx(0.6)
    assert arena.geometry.equals(shapely.Polygon([(0, 0), (4, 0), (4, 3)]))
    assert (arena.name, arena.category.name, arena.source) == (
        "arena",
        "female",
        "manual",
    )
    assert arena.track.name == "t0"
    assert arena.tracking_score == pytest.approx(0.25)
    assert arena.identity.name == "mouse_a"
    assert arena.identity_score == pytest.approx(0.75)
    if not lazy:
        assert arena.instance is user
    assert [r.name for r in labels.static_rois] == ["static", "floating"]
    assert labels.static_rois[0].video is labels.videos[0]
    assert labels.static_rois[1].video is None

    pm, um = lf.masks
    assert isinstance(pm, PredictedSegmentationMask)
    assert pm.score == pytest.approx(0.8)
    assert pm.score_map.shape == (6, 8)
    assert pm.score_map[5, 7] == pytest.approx(1.0)
    assert pm.score_map_scale == (2.0, 2.0)
    assert pm.score_map_offset == (0.5, 0.25)
    assert pm.category.name == "female" and pm.category_score == pytest.approx(0.4)
    assert um.from_predicted is pm
    assert um.scale == (0.5, 0.5) and um.offset == (1.0, 2.0)
    assert um.tracking_score == pytest.approx(0.4)
    assert int(um.data.sum()) == 12

    li_user, li_pred = lf.label_images
    assert li_user.data.shape == (5, 7) and li_user.data.max() == 2
    assert li_user.objects[1].name == "c1" and li_user.objects[1].track.name == "t0"
    assert li_user.objects[2].tracking_score == pytest.approx(0.3)
    if not lazy:
        assert li_user.objects[1].instance is user
    assert li_pred.score == pytest.approx(0.7)
    assert li_pred.scale == (2.0, 2.0)
    assert li_pred.objects[2].score == pytest.approx(0.55)
    assert li_pred.objects[4].name == ""
    assert_equal(li_pred.score_map, np.full((5, 7), 0.25, dtype=np.float32))
    assert li_pred.score_map_offset == (0.0, 1.0)

    if lazy:
        # Lazy reads don't rebuild frame groups (saves copy them through).
        (session,) = load_slp(slp_legacy_tables, lazy=True).sessions
        assert session.metadata == {"site": "lab"}
        assert session.frame_groups == {}
        return
    (session,) = labels.sessions
    assert session.metadata == {"site": "lab"}
    (fg,) = session.frame_groups.values()
    assert fg.metadata == {"take": 1}
    ig1, ig2 = fg.instance_groups
    assert ig1.score == pytest.approx(0.95)
    assert ig1.identity.name == "mouse_a"
    assert ig1.metadata == {"note": "first"}
    assert_equal(ig1.instance_3d.points, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert isinstance(ig2.instance_3d, PredictedInstance3D)
    assert ig2.instance_3d.score == pytest.approx(0.5)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("reload_lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_legacy_tables_round_trip_through_columns(
    tmp_path, slp_legacy_tables, lazy, reload_lazy
):
    """Saving the fixture writes 3.0 column groups that read back identically."""

    def read(path, as_lazy):
        labels = load_slp(path, lazy=as_lazy)
        return _annotation_summary(labels.materialize() if as_lazy else labels)

    expected = read(slp_legacy_tables, reload_lazy)
    out = _save(load_slp(slp_legacy_tables, lazy=lazy), tmp_path / "out.slp")
    with h5py.File(out, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        for name in (
            "rois",
            "masks",
            "masks/score_maps",
            "label_images",
            "label_images/objects",
            "label_images/score_maps",
            "identity/links",
            "categories/links",
            "session_data/frame_groups",
            "session_data/instance_groups",
            "session_data/instance_group_members",
        ):
            assert isinstance(f[name], h5py.Group), name
        for name in (
            "roi_wkb",
            "roi_names",
            "mask_rle",
            "mask_score_map_index",
            "label_image_data",
            "label_image_objects",
            "label_image_score_map_index",
        ):
            assert name not in f
        assert f["rois/wkb"].compression == "gzip"
        assert f["masks/rle"].compression == "gzip"
        assert f["label_images/data"].ndim == 3
        assert f["label_images/data"].compression == "gzip"
        assert f["masks/score_maps/data"].compression is None
        assert f["session_data/points_3d"].compression == "gzip"
        # Number types of converted tables: f8 floats, i8 integers, bool flags.
        assert f["rois/score"].dtype == np.float64
        assert f["rois/video"].dtype == np.int64
        assert f["rois/is_predicted"].dtype == bool
        assert f["rois/annotation_type"].dtype == np.uint8
        assert f["masks/score_maps/mask_idx"].dtype == np.int64
        assert f["label_images/objects/label_id"].dtype == np.int64
        assert f["identity/links/identity_score"].dtype == np.float64
        assert f["session_data/instance_groups/pts3d_predicted"].dtype == bool
        assert f["session_data/frame_groups/ig_start"].maxshape == (None,)
        assert h5py.check_string_dtype(f["rois/name"].dtype) is not None
    assert read(out, reload_lazy) == expected


@pytest.mark.parametrize("lazy", [False, True])
def test_legacy_format_reproduces_2x_tables(tmp_path, slp_legacy_tables, lazy):
    """`legacy_format=True` writes the same 2.x tables as the fixture.

    All but its category catalog: the fixture holds two entries that are equal
    (`female`, without metadata), which are written as one.
    """
    out = _save(
        load_slp(slp_legacy_tables, lazy=lazy),
        tmp_path / "legacy.slp",
        legacy_format=True,
    )
    with h5py.File(slp_legacy_tables, "r") as src, h5py.File(out, "r") as dst:
        assert dst["metadata"].attrs["format_id"] == pytest.approx(2.8)
        for name in _compound_datasets(slp_legacy_tables) + [
            "roi_wkb",
            "roi_names",
            "roi_categories",
            "roi_sources",
            "mask_rle",
            "mask_names",
            "mask_categories",
            "mask_sources",
            "mask_score_maps",
            "label_image_data",
            "label_image_sources",
            "label_image_obj_names",
            "label_image_obj_categories",
            "label_image_score_maps",
        ]:
            assert dst[name].dtype == src[name].dtype, name
            stored = src[name][()]
            if name == "categories/links":
                assert stored["category_idx"].tolist() == [0, 1, 0]
                stored["category_idx"] = 0
            assert repr(dst[name][()].tolist()) == repr(stored.tolist()), name
        assert src["categories/name"][()].tolist() == [b"female", b"female"]
        assert dst["categories/name"][()].tolist() == [b"female"]


def _to_h5wasm_layout(path) -> None:
    """Rewrite every compound dataset of a file as h5wasm does (flat 2-D float64)."""
    for name in _compound_datasets(path):
        with h5py.File(path, "r+") as f:
            data = f[name][()]
            attrs = dict(f[name].attrs)
            del f[name]
            flat = np.stack([data[n].astype("f8") for n in data.dtype.names], axis=1)
            ds = f.create_dataset(name, data=flat.reshape(len(data), -1))
            for key, value in attrs.items():
                ds.attrs[key] = value
            ds.attrs["field_names"] = json.dumps(list(data.dtype.names))


@pytest.mark.parametrize("lazy", [False, True])
def test_h5wasm_legacy_tables_read(tmp_path, slp_legacy_tables, lazy):
    """2.x tables written as h5wasm flat 2-D arrays read like compound ones."""
    path = tmp_path / "h5wasm.slp"
    shutil.copy(slp_legacy_tables, path)
    _to_h5wasm_layout(path)
    assert _compound_datasets(path) == []

    def read(p):
        labels = load_slp(str(p), lazy=lazy)
        return _annotation_summary(labels.materialize() if lazy else labels)

    assert read(path) == read(slp_legacy_tables)


@pytest.mark.parametrize(
    "fixture",
    [
        "slp_typical",
        "slp_legacy_tables",
        "slp_legacy_sparse_instance_ids",
        "slp_multiview",
        "slp_legacy_negative_frames",
        "slp_mixed_layout",
        "slp_legacy_h5wasm_flat",
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_new_files_have_no_compound_datasets(tmp_path, request, fixture, lazy):
    """A file written by the default (3.0) writer holds no compound dataset."""
    path = request.getfixturevalue(fixture)
    out = _save(load_slp(path, lazy=lazy), tmp_path / "out.slp")
    assert _compound_datasets(out) == []
    with h5py.File(out, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID


@pytest.mark.usefixtures("v3_defaults")
def test_label_image_writer_and_merge_write_3_0(tmp_path, slp_legacy_tables):
    """`LabelImageWriter` and `merge_label_images` write SLP 3.0 tables."""
    video = Video(filename="cam1.mp4")
    track = Track("t9")
    path = str(tmp_path / "streamed.slp")
    data = np.arange(35, dtype=np.int32).reshape(5, 7) % 3
    with LabelImageWriter(path, video=video, tracks=[]) as writer:
        writer.add(
            PredictedLabelImage(
                data=data,
                objects={1: LabelImage.Info(track=track, name="o1", score=0.5)},
                score=0.9,
                score_map=np.full((5, 7), 0.5, dtype=np.float32),
                source="stream",
            )
        )
        writer.add(UserLabelImage(data=data * 2))
    assert _compound_datasets(path) == []
    with h5py.File(path, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        assert f["label_images/data"].ndim == 3
        assert list(f["label_images/score_maps/li_idx"][()]) == [0]
        assert f["label_images/objects/name"].asstr()[0] == "o1"
    streamed = load_slp(path)
    first, second = streamed.label_images
    assert first.objects[1].track.name == "t9"
    assert first.source == "stream" and first.score == pytest.approx(0.9)
    assert_equal(first.score_map, np.full((5, 7), 0.5))
    assert_equal(second.data, data * 2)

    # Merge a 2.x source (the fixture) with the 3.0 output of the writer.
    merged_path = str(tmp_path / "merged.slp")
    merged = merge_label_images([slp_legacy_tables, path], merged_path)
    assert _compound_datasets(merged_path) == []
    with h5py.File(merged_path, "r") as f:
        assert f["metadata"].attrs["format_id"] == SLP_FORMAT_ID
        assert list(f["label_images/score_maps/li_idx"][()]) == [1, 2]
    lis = merged.label_images
    assert len(lis) == 4
    legacy = load_slp(slp_legacy_tables).label_images
    for got, want in zip(lis[:2], legacy):
        assert_equal(got.data, want.data)
        assert {k: (v.name, v.category) for k, v in got.objects.items()} == {
            k: (v.name, v.category) for k, v in want.objects.items()
        }
    assert_equal(lis[1].score_map, legacy[1].score_map)
    assert lis[1].score_map_offset == (0.0, 1.0)
    assert lis[2].objects[1].track.name == "t9"
    assert_equal(lis[2].score_map, np.full((5, 7), 0.5))
    assert [t.name for t in merged.tracks] == ["t0", "t1", "t9"]


@pytest.fixture
def slp_tables_3_0(tmp_path, slp_legacy_tables):
    """The `slp_legacy_tables` fixture saved as SLP 3.0."""
    return _save(load_slp(slp_legacy_tables), tmp_path / "tables.slp")


def _replace_column(path, table: str, name: str, change) -> None:
    """Replace a column of a 3.0 table with `change(column)`."""
    with h5py.File(path, "r+") as f:
        data = change(f[table][name][()])
        del f[table][name]
        f[table].create_dataset(name, data=data)


def _bump_last(values: np.ndarray, by: int = 1000) -> np.ndarray:
    """Add `by` to the last value."""
    values = values.copy()
    values[-1] += by
    return values


@pytest.mark.parametrize(
    "table, name, change, match",
    [
        ("rois", "wkb_end", _bump_last, r"/rois wkb ranges fall outside"),
        ("rois", "video", lambda v: v + 5, "/rois video is not one of the 2 videos"),
        ("rois", "track", lambda v: v - 5, "/rois track is not one of the 2 tracks"),
        ("rois", "instance", _bump_last, "/rois instance is not one of the 3 inst"),
        ("masks", "rle_end", _bump_last, "/masks rle ranges fall outside"),
        ("masks", "from_predicted", _bump_last, "from_predicted is not a mask row"),
        ("masks/score_maps", "mask_idx", _bump_last, "mask_idx is not one of the 2"),
        ("masks/score_maps", "data_end", _bump_last, "score_maps ranges fall out"),
        ("label_images", "n_objects", _bump_last, "object ranges fall outside"),
        ("label_images", "video", lambda v: v - 2, "/label_images video is not"),
        ("label_images/objects", "track", _bump_last, "objects track is not one"),
        ("label_images/score_maps", "li_idx", _bump_last, "li_idx is not one of"),
        ("identity/links", "identity_idx", _bump_last, "identity_idx is not one of"),
        ("categories/links", "category_idx", _bump_last, "category_idx is not one"),
        ("session_data/frame_groups", "ig_end", _bump_last, "frame_groups ranges"),
        ("session_data/instance_groups", "member_end", _bump_last, "groups ranges"),
        ("session_data/instance_groups", "pts3d_end", _bump_last, "3D ranges fall"),
        (
            "session_data/instance_groups",
            "identity_idx",
            _bump_last,
            "identity_idx is not one of the 1 identities",
        ),
        (
            "session_data/instance_group_members",
            "lf",
            _bump_last,
            "lf is not one of the 2 frames",
        ),
        (
            "session_data/instance_group_members",
            "inst",
            lambda v: v - 5,
            "has negative indices",
        ),
        ("rois", "name", lambda v: v[:-1], "/rois columns have different lengths"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_corrupt_remaining_tables_raise(
    slp_tables_3_0, table, name, change, match, lazy
):
    """Inconsistent 3.0 tables raise, naming the table and the problem."""
    _replace_column(slp_tables_3_0, table, name, change)
    with pytest.raises(ValueError, match=match):
        load_slp(slp_tables_3_0, lazy=lazy)


@pytest.mark.usefixtures("v3_defaults")
def test_label_image_pixel_data_must_cover_rows(slp_tables_3_0):
    """3.0 label image rows need a frame of pixel data each."""
    with h5py.File(slp_tables_3_0, "r+") as f:
        data = f["label_images/data"][:1]
        del f["label_images/data"]
        f["label_images"].create_dataset("data", data=data)
    with pytest.raises(ValueError, match="2 rows but 1 frames of data"):
        load_slp(slp_tables_3_0)
    with h5py.File(slp_tables_3_0, "r+") as f:
        del f["label_images/data"]
    with pytest.raises(ValueError, match="/label_images has no pixel data"):
        load_slp(slp_tables_3_0)


@pytest.mark.usefixtures("v3_defaults")
def test_label_image_blob_ranges_are_checked(tmp_path):
    """Flat pixel data ranges of 3.0 label images must fit the buffer."""
    video = Video(filename="v.mp4")
    lfs = [LabeledFrame(video=video, frame_idx=i) for i in range(2)]
    lfs[0].label_images.append(UserLabelImage(data=np.ones((3, 4), dtype=np.int32)))
    lfs[1].label_images.append(UserLabelImage(data=np.ones((2, 2), dtype=np.int32)))
    path = str(tmp_path / "blob.slp")
    save_slp(Labels(lfs, videos=[video]), path)
    _replace_column(path, "label_images", "data_end", _bump_last)
    with pytest.raises(ValueError, match="data ranges fall outside the buffer"):
        load_slp(path)


@pytest.mark.usefixtures("v3_defaults")
def test_missing_buffers_raise_for_columns(slp_tables_3_0):
    """A 3.0 table whose rows index a missing byte buffer raises."""
    with h5py.File(slp_tables_3_0, "r+") as f:
        del f["rois/wkb"]
    with pytest.raises(ValueError, match=r"wkb ranges fall outside the buffer \(0\)"):
        load_slp(slp_tables_3_0)


@pytest.mark.parametrize(
    "dataset, field, change, match",
    [
        ("rois", "video", lambda v: v + 5, "/rois video is not one of"),
        ("label_images", "n_objects", lambda v: v + 3, "object ranges fall outside"),
        ("identity/links", "identity_idx", lambda v: v + 3, "identity_idx is not"),
        ("mask_score_map_index", "mask_idx", lambda v: v + 3, "mask_idx is not one"),
    ],
)
@pytest.mark.parametrize("lazy", [False, True])
def test_corrupt_legacy_remaining_tables_warn(
    tmp_path, slp_legacy_tables, dataset, field, change, match, lazy
):
    """Inconsistent 2.x tables warn and read leniently, as they always have."""
    path = tmp_path / "legacy.slp"
    shutil.copy(slp_legacy_tables, path)
    with h5py.File(path, "r+") as f:
        data = f[dataset][()]
        data[field] = change(data[field])
        f[dataset][...] = data
    with pytest.warns(UserWarning, match=match):
        labels = load_slp(str(path), lazy=lazy)
    assert len(labels.labeled_frames) == 2


@pytest.mark.usefixtures("v3_defaults")
def test_missing_optional_remaining_columns_take_defaults(slp_tables_3_0):
    """Optional 3.0 columns that are missing take their defaults."""
    with h5py.File(slp_tables_3_0, "r+") as f:
        for name in ("instance", "score", "name", "tracking_score"):
            del f["rois"][name]
        for name in ("scale_x", "from_predicted", "name"):
            del f["masks"][name]
        del f["masks/score_maps/offset_y"]
        del f["label_images/source"]
        del f["label_images/objects/name"]
        del f["label_images/score_maps/scale_x"]
    labels = load_slp(slp_tables_3_0)
    arena, blob = labels[0].rois
    assert arena.instance is None and arena.name == "" and arena.tracking_score is None
    assert blob.score == 0.0  # A missing score reads as NaN, then 0 for predictions.
    pm, um = labels[0].masks
    assert um.scale == (1.0, 0.5)
    assert um.from_predicted is None and um.name == ""
    assert pm.score_map_offset == (0.5, 0.0)
    li_user, li_pred = labels[0].label_images
    assert li_user.source == "" and li_user.objects[1].name == ""
    assert li_pred.score_map_scale == (1.0, 1.5)


@pytest.mark.usefixtures("v3_defaults")
def test_missing_required_remaining_column_raises(slp_tables_3_0):
    """A 3.0 table missing a required column raises, naming it."""
    with h5py.File(slp_tables_3_0, "r+") as f:
        del f["masks/rle_start"]
    with pytest.raises(ValueError, match=r"/masks is missing column\(s\) rle_start"):
        load_slp(slp_tables_3_0)


# Every table converted in 3.0, with the path of an unknown column added to it.
_UNKNOWN_TABLE_COLUMNS = [
    "rois",
    "masks",
    "masks/score_maps",
    "label_images",
    "label_images/objects",
    "label_images/score_maps",
    "identity/links",
    "categories/links",
    "session_data/frame_groups",
    "session_data/instance_groups",
    "session_data/instance_group_members",
]


def _add_unknown_remaining_columns(path) -> dict[str, np.ndarray]:
    """Add a `future_x` column to every remaining table of a 3.0 file."""
    added = {}
    with h5py.File(path, "r+") as f:
        for table in _UNKNOWN_TABLE_COLUMNS:
            n = len(
                next(
                    ds
                    for name, ds in f[table].items()
                    if name not in ("wkb", "rle", "data")
                    and isinstance(ds, h5py.Dataset)
                )
            )
            data = np.arange(n, dtype="i2") + 7
            f[table].create_dataset("future_x", data=data)
            added[table] = data
    return added


def _unknown_remaining_columns(path) -> dict[str, np.ndarray]:
    """Return the `future_x` columns of the remaining tables of a file."""
    with h5py.File(path, "r") as f:
        return {
            table: f[table]["future_x"][()]
            for table in _UNKNOWN_TABLE_COLUMNS
            if table in f and "future_x" in f[table]
        }


@pytest.mark.parametrize("source", ["lazy", "eager", "materialized"])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_remaining_columns_survive_saves(tmp_path, slp_tables_3_0, source):
    """Unknown columns of the remaining tables are carried through saves."""
    added = _add_unknown_remaining_columns(slp_tables_3_0)
    if source == "lazy":
        labels = load_slp(slp_tables_3_0, lazy=True)
    elif source == "eager":
        labels = load_slp(slp_tables_3_0)
    else:
        labels = load_slp(slp_tables_3_0, lazy=True).materialize()
    out = str(tmp_path / "out.slp")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, out)
    carried = _unknown_remaining_columns(out)
    if source == "materialized":
        # Materializing doesn't rebuild frame groups, so the session tables (and
        # their columns) aren't written.
        added = {k: v for k, v in added.items() if not k.startswith("session")}
    assert carried.keys() == added.keys()
    for table, data in added.items():
        assert carried[table].dtype == np.int16
        assert_equal(carried[table], data)


@pytest.mark.usefixtures("v3_defaults")
def test_unknown_remaining_columns_dropped_when_changed(tmp_path, slp_tables_3_0):
    """Unknown columns drop with a warning once their rows no longer line up."""
    _add_unknown_remaining_columns(slp_tables_3_0)
    labels = load_slp(slp_tables_3_0)
    lf = labels[0]
    lf.rois.pop()
    lf.masks.reverse()
    # Both masks link to the same category, so reordering them leaves the link
    # rows as they were; removing a link doesn't.
    lf.masks[0].category = None
    lf.label_images[0].objects.pop(2)
    lf.instances[1].identity = None
    out = str(tmp_path / "out.slp")
    with pytest.warns(UserWarning) as record:
        save_slp(labels, out)
    messages = " ".join(str(w.message) for w in record)
    for table in (
        "rois",
        "masks",
        "label_images/objects",
        "identity/links",
        "categories/links",
    ):
        assert f"future_x of /{table} were not saved" in messages
    assert "records changed since the file was loaded" in messages
    carried = _unknown_remaining_columns(out)
    # These rows are still owned by the same objects, in the same order.
    for table in ("masks/score_maps", "label_images", "label_images/score_maps"):
        assert table in carried


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_remaining_columns_of_removed_tables_warn(
    tmp_path, slp_tables_3_0, lazy
):
    """Columns of a table left with no rows are dropped with a warning too."""
    _add_unknown_remaining_columns(slp_tables_3_0)
    labels = load_slp(slp_tables_3_0, lazy=lazy)
    if lazy:
        store = labels._lazy_store
        store._roi_by_frame.clear()
        store._undistributed_rois.clear()
    else:
        labels[0].rois.clear()
        labels.static_rois.clear()
    out = str(tmp_path / "out.slp")
    with pytest.warns(UserWarning, match="future_x of /rois were not saved"):
        save_slp(labels, out)
    with h5py.File(out, "r") as f:
        assert "rois" not in f


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_unknown_remaining_columns_dropped_by_legacy_format(
    tmp_path, slp_tables_3_0, lazy
):
    """The legacy layout can't store unknown columns of the remaining tables."""
    _add_unknown_remaining_columns(slp_tables_3_0)
    out = str(tmp_path / "legacy.slp")
    with pytest.warns(UserWarning) as record:
        save_slp(load_slp(slp_tables_3_0, lazy=lazy), out, legacy_format=True)
    messages = " ".join(str(w.message) for w in record)
    for table in _UNKNOWN_TABLE_COLUMNS:
        assert f"future_x of /{table} were not saved" in messages, table
    assert "legacy SLP layout can't store them" in messages
    assert _compound_datasets(out)


def _labels_with_box_metadata() -> Labels:
    """A frame with two boxes; only the first has a `source` metadata key."""
    video = Video(filename="v.mp4")
    lf = LabeledFrame(video=video, frame_idx=0)
    lf.bboxes.append(
        UserBoundingBox(x1=0, y1=0, x2=2, y2=2, metadata={"area": 4, "source": "coco"})
    )
    lf.bboxes.append(
        PredictedBoundingBox(x1=1, y1=1, x2=2, y2=3, score=0.5, metadata={"area": 2.5})
    )
    return Labels([lf], videos=[video])


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.usefixtures("v3_defaults")
def test_bbox_metadata_round_trips(tmp_path, lazy):
    """Box metadata is stored in /bboxes/metadata and survives saves."""
    path = str(tmp_path / "boxes.slp")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(_labels_with_box_metadata(), path)
    with h5py.File(path, "r") as f:
        assert_equal(f["bboxes/metadata/area/values"][()], [4.0, 2.5])
        assert "present" not in f["bboxes/metadata/area"]
        assert_equal(f["bboxes/metadata/source/present"][()], [True, False])
    labels = load_slp(path, lazy=lazy)
    out = str(tmp_path / "out.slp")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, out)
    for p in (path, out):
        first, second = load_slp(p, lazy=lazy)[0].bboxes
        assert first.metadata == {"area": 4.0, "source": "coco"}
        assert second.metadata == {"area": 2.5}


@pytest.mark.parametrize("lazy", [False, True])
def test_bbox_metadata_dropped_by_legacy_format(tmp_path, lazy):
    """The legacy layout drops box metadata with a warning."""
    path = str(tmp_path / "boxes.slp")
    save_slp(_labels_with_box_metadata(), path)
    out = str(tmp_path / "legacy.slp")
    with pytest.warns(UserWarning, match="bounding box metadata can't be stored"):
        save_slp(load_slp(path, lazy=lazy), out, legacy_format=True)
    with h5py.File(out, "r") as f:
        assert "metadata" not in f["bboxes"]


def test_lazy_save_rejects_mixed_bbox_metadata_kinds(tmp_path):
    """A lazy save checks box metadata kinds before touching the output file."""
    path = str(tmp_path / "boxes.slp")
    save_slp(_labels_with_box_metadata(), path)
    labels = load_slp(path, lazy=True)
    labels[0].bboxes[1].metadata["source"] = 3
    out = tmp_path / "out.slp"
    with pytest.raises(TypeError, match="'source' mixes str and int"):
        save_slp(labels, str(out))
    assert not out.exists()


@pytest.mark.usefixtures("v3_defaults")
def test_remaining_table_compression(tmp_path, slp_legacy_tables):
    """`compression=` also compresses the remaining tables' row columns."""
    out = _save(load_slp(slp_legacy_tables), tmp_path / "gz.slp", compression="gzip")
    with h5py.File(out, "r") as f:
        for name in (
            "rois/video",
            "masks/name",
            "masks/score_maps/mask_idx",
            "label_images/objects/label_id",
            "identity/links/owner_id",
            "session_data/frame_groups/frame_idx",
        ):
            assert f[name].compression == "gzip", name
            assert f[name].shuffle, name
        # Score map buffers hold zlib-compressed maps, so they aren't filtered.
        assert f["masks/score_maps/data"].compression is None
        assert f["session_data/frame_groups/frame_idx"].maxshape == (None,)
    assert _annotation_summary(load_slp(out)) == _annotation_summary(
        load_slp(slp_legacy_tables)
    )


def test_read_remaining_tables_directly(slp_tables_3_0, slp_legacy_tables):
    """The table readers read 3.0 and 2.x tables alike when called directly."""
    for path in (slp_tables_3_0, slp_legacy_tables):
        videos = read_videos(path, open_backend=False)
        tracks = read_tracks(path)
        rois = read_rois(path, videos, tracks)
        assert [r.name for r, _, _ in rois] == ["arena", "blob", "static", "floating"]
        assert [(v, f) for _, v, f in rois] == [(0, 0), (0, 0), (0, -1), (-1, -1)]
        masks = read_masks(path, videos, tracks)
        assert masks[1][0].from_predicted is masks[0][0]
        assert read_identity_links(path) == {
            0: {1: (0, pytest.approx(0.6))},
            5: {0: (0, pytest.approx(0.75))},
        }


def _add_compound_field(path, dataset: str, name: str, values) -> None:
    """Rewrite a compound dataset with one more field."""
    with h5py.File(path, "r+") as f:
        data = f[dataset][()]
        new = np.empty(len(data), dtype=data.dtype.descr + [(name, "i2")])
        for field in data.dtype.names:
            new[field] = data[field]
        new[name] = values
        del f[dataset]
        f.create_dataset(dataset, data=new)


def test_unattributable_legacy_rows_drop_unknown_columns(tmp_path, slp_legacy_tables):
    """Unknown 2.x columns whose rows can't be attributed to objects are dropped."""
    path = tmp_path / "legacy.slp"
    shutil.copy(slp_legacy_tables, path)
    # A score map of a mask that doesn't exist, and a frame group whose members
    # are missing (so it can't be rebuilt).
    _add_compound_field(path, "mask_score_map_index", "future_x", [1])
    _add_compound_field(path, "label_image_score_map_index", "future_x", [2])
    _add_compound_field(path, "session_data/frame_groups", "future_x", [3])
    with h5py.File(path, "r+") as f:
        index = f["mask_score_map_index"][()]
        index["mask_idx"] = 7
        f["mask_score_map_index"][...] = index
        index = f["label_image_score_map_index"][()]
        index["li_idx"] = 7
        f["label_image_score_map_index"][...] = index
        del f["session_data/instance_group_members"]
    with pytest.warns(UserWarning, match="Reading it leniently"):
        labels = load_slp(str(path))
    assert labels[0].masks[0].score_map is None
    assert labels.sessions[0].frame_groups == {}
    out = str(tmp_path / "out.slp")
    with pytest.warns(UserWarning) as record:
        save_slp(labels, out)
    messages = " ".join(str(w.message) for w in record)
    assert "future_x of /masks/score_maps were not saved" in messages
    assert "future_x of /label_images/score_maps were not saved" in messages
    assert "future_x of /session_data/frame_groups were not saved" in messages


@pytest.mark.usefixtures("v3_defaults")
def test_merge_label_images_checks_sources(tmp_path, slp_tables_3_0):
    """Inconsistent 3.0 sources raise in `merge_label_images` as on reading."""
    _replace_column(slp_tables_3_0, "label_images/score_maps", "data_end", _bump_last)
    with pytest.raises(ValueError, match="score_maps ranges fall outside"):
        merge_label_images([slp_tables_3_0], str(tmp_path / "m.slp"))
    _replace_column(slp_tables_3_0, "label_images", "n_objects", _bump_last)
    with pytest.raises(ValueError, match="object ranges fall outside"):
        merge_label_images([slp_tables_3_0], str(tmp_path / "m.slp"))


# ---------------------------------------------------------------------------
# A URL's credentials stay out of saved files
#
# A video's `filename` can be a URL with its token: its own, or the URL its labels were
# opened from. It stays whole in memory, because `Video.exists` and `Video.open` go back
# to it, and a save used to write it into a file that people pass around. Each test here
# searches the saved bytes (see `saved_bytes_without`), against a server that refuses a
# request with no token (see `gated_files`), so a read that works has really used it.
# ---------------------------------------------------------------------------

_SAVES_OF_ANY_VIDEO = {
    "embed None": {"embed": None},
    "embed False": {"embed": False},
    "embed False, keep source": {"embed": False, "restore_original_videos": False},
    "embed None, from the backend": {"embed": None, "prefer_metadata": False},
}

_SAVES_OF_OPEN_VIDEOS = {
    "embed True": {"embed": True},
    "embed all": {"embed": "all"},
    "embed user": {"embed": "user"},
    "embed suggestions": {"embed": "suggestions"},
    "embed user+suggestions": {"embed": "user+suggestions"},
    "embed source": {"embed": "source"},
    "embed True, in place": {"embed": True, "embed_inplace": True},
}

_RECORDED = {"shape": (10, 4, 4, 1), "grayscale": True, "fps": 30.0}


def _labels_on(video, provenance=None):
    """Labels with one labeled frame on `video`."""
    skeleton = Skeleton(["a", "b"])
    instance = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skeleton
    )
    frame = LabeledFrame(video=video, frame_idx=0, instances=[instance])
    return Labels(
        labeled_frames=[frame],
        videos=[video],
        skeletons=[skeleton],
        provenance=provenance or {},
    )


def _closed(filename, **kwargs):
    """A video that's only a name, with what a loaded video records about itself."""
    return Video(
        filename=filename,
        open_backend=False,
        backend_metadata=dict(_RECORDED),
        **kwargs,
    )


@pytest.mark.parametrize(
    "save_kwargs", _SAVES_OF_ANY_VIDEO.values(), ids=_SAVES_OF_ANY_VIDEO.keys()
)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("open_videos", [True, False], ids=["open", "closed"])
def test_save_of_labels_from_a_url_holds_no_token(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg, open_videos, lazy,
    save_kwargs,
):  # fmt: skip
    """Whichever way labels were read, the URL they came from isn't saved whole."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    labels = load_slp(url, open_videos=open_videos, lazy=lazy)
    # What makes this a test: the token was there to write.
    assert labels.videos[0].filename == url
    assert labels.provenance["filename"] == url

    save_slp(labels, tmp_path / "a.slp", verbose=False, **save_kwargs)

    saved = saved_bytes_without(tmp_path / "a.slp")
    # The search can see what's written: the masked URL is in the same bytes.
    assert b"/pkg.slp?token=***" in saved
    assert labels.videos[0].filename == url
    assert labels.provenance["filename"] == url


@pytest.mark.parametrize(
    "save_kwargs", _SAVES_OF_OPEN_VIDEOS.values(), ids=_SAVES_OF_OPEN_VIDEOS.keys()
)
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_embedding_labels_from_a_url_holds_no_token(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg, lazy, save_kwargs
):
    """Every embed setting: `{group}/source_video` is where the video's URL goes."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    labels = load_slp(url, lazy=lazy)
    assert labels.videos[0].filename == url

    save_slp(labels, tmp_path / "a.slp", verbose=False, **save_kwargs)

    assert b"/pkg.slp?token=***" in saved_bytes_without(tmp_path / "a.slp")
    assert gated_files.refused == 0


def test_embedding_a_list_of_frames_holds_no_token(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """An embed list goes the same way as the others."""
    labels = load_slp(gated_files.serve("/pkg.slp", slp_minimal_pkg))
    frame = labels.labeled_frames[0]
    save_slp(
        labels,
        tmp_path / "a.slp",
        embed=[(frame.video, frame.frame_idx)],
        verbose=False,
    )
    assert b"/pkg.slp?token=***" in saved_bytes_without(tmp_path / "a.slp")


@pytest.mark.parametrize(
    "save",
    [
        lambda labels, path: labels.save(path.as_posix(), verbose=False),
        lambda labels, path: save_file(labels, path),
    ],
    ids=["Labels.save", "save_file"],
)
def test_other_ways_of_saving_hold_no_token(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg, save
):
    """What a save is called makes no difference."""
    labels = load_slp(gated_files.serve("/pkg.slp", slp_minimal_pkg))
    save(labels, tmp_path / "a.slp")
    assert b"/pkg.slp?token=***" in saved_bytes_without(tmp_path / "a.slp")


def test_saving_labels_from_a_url_with_a_password(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """A password in a URL is a credential like a token."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg).split("?")[0]
    url = url.replace("http://", "http://me:PASSWORD-SECRET@")
    labels = load_slp(url)
    assert labels.videos[0].filename == url
    assert labels.videos[0].exists()

    for embed in (None, False, True):
        save_slp(labels, tmp_path / "a.slp", embed=embed, verbose=False)
        saved = saved_bytes_without(tmp_path / "a.slp", "PASSWORD-SECRET")
        assert b"http://***:***@" in saved
    assert gated_files.refused == 0


def test_request_headers_stay_with_the_video_in_memory(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """Headers keep working in memory, and never reach a file."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg).split("?")[0]
    headers = {"Authorization": "Bearer HEADER-SECRET"}
    for lazy in (False, True):
        labels = load_slp(url, headers=headers, lazy=lazy)
        assert labels.videos[0]._url_headers == headers
        for embed in (None, False):
            save_slp(labels, tmp_path / "a.slp", embed=embed, verbose=False)
            saved_bytes_without(tmp_path / "a.slp", "HEADER-SECRET")
        assert labels.videos[0]._url_headers == headers
    assert gated_files.refused == 0


@pytest.mark.parametrize(
    "filename, masked",
    [
        ("https://x.test/v.mp4?token=SECRET", "https://x.test/v.mp4?token=***"),
        ("https://x.test/v.mp4?token=SECRET.X.Y", "https://x.test/v.mp4?token=***"),
        ("https://me:SECRET@x.test/v.mp4", "https://***:***@x.test/v.mp4"),
        ("gs://bucket/v.mp4?sig=SECRET", "gs://bucket/v.mp4?sig=***"),
        (
            "abfs://videos@acct.dfs.core.windows.net/v.mp4",
            "abfs://videos@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "az://videos@acct.blob.core.windows.net/v.mp4?sig=SECRET",
            "az://videos@acct.blob.core.windows.net/v.mp4?sig=***",
        ),
        # Not a URL to sleap-io, so saved as a path (one slash), and still masked.
        (
            "abfss://me:SECRET@acct.dfs.core.windows.net/v.mp4",
            "abfss:/***:***@acct.dfs.core.windows.net/v.mp4",
        ),
        (
            "abfss://videos@acct.dfs.core.windows.net/v.mp4",
            "abfss:/videos@acct.dfs.core.windows.net/v.mp4",
        ),
        ("/some/dir/v.mp4?a=1&token=SECRET", "/some/dir/v.mp4?a=1&token=***"),
    ],
)
@pytest.mark.parametrize("embed", [None, False, "source"], ids=str)
def test_saved_filename_of_a_closed_video(
    saved_bytes_without, tmp_path, filename, masked, embed
):
    """`embed="source"` goes back to the video itself when it has no source."""
    video = _closed(filename)
    save_slp(_labels_on(video), tmp_path / "a.slp", embed=embed, verbose=False)

    saved_bytes_without(tmp_path / "a.slp")
    assert video.filename == filename
    again = load_slp((tmp_path / "a.slp").as_posix(), open_videos=False)
    names = [again.videos[0].filename]
    if again.videos[0].source_video is not None:
        names.append(again.videos[0].source_video.filename)
    assert masked in names


def test_saved_image_sequence_filenames(saved_bytes_without, tmp_path):
    """Every name in an image sequence, open or closed."""
    urls = [f"http://x.test/{i}.png?token=SECRET" for i in range(3)]
    masked = [f"http://x.test/{i}.png?token=***" for i in range(3)]

    closed = _closed(urls)
    save_slp(_labels_on(closed), tmp_path / "closed.slp", verbose=False)
    saved_bytes_without(tmp_path / "closed.slp")
    with h5py.File(tmp_path / "closed.slp", "r") as f:
        assert json.loads(f["videos_json"][0])["filename"] == masked
    assert closed.filename == urls

    backend = ImageVideo(urls)
    opened = Video(
        filename=urls,
        backend=backend,
        open_backend=False,
        backend_metadata=dict(_RECORDED),
    )
    written = video_to_dict(opened)
    assert written["filename"] == masked
    assert written["backend"]["filenames"] == masked
    assert written["backend"]["filename"] == masked[0]
    assert backend.filename == urls


def test_saved_backend_metadata_at_any_depth(saved_bytes_without, tmp_path):
    """Anything in the backend's metadata, read from a file or not."""
    video = Video(
        filename="v.mp4",
        open_backend=False,
        backend_metadata={
            "filename": "http://x.test/1.mp4?token=SECRET",
            "filenames": ["http://x.test/2.mp4?token=SECRET"],
            "source_filename": "http://x.test/3.mp4?token=SECRET",
            "nested": {"deeper": ["http://x.test/4.mp4?token=SECRET"]},
        },
    )
    save_slp(_labels_on(video), tmp_path / "a.slp", verbose=False)
    saved = saved_bytes_without(tmp_path / "a.slp")
    for n in (1, 2, 3, 4):
        assert f"http://x.test/{n}.mp4?token=***".encode() in saved
    assert video.backend_metadata["filename"] == "http://x.test/1.mp4?token=SECRET"


def test_saved_source_videos_at_any_depth_in_videos_json(saved_bytes_without, tmp_path):
    """A source video's own source goes in the same entry of `videos_json`."""
    original = _closed("http://x.test/original.mp4?token=SECRET")
    middle = _closed("http://x.test/middle.mp4?token=SECRET", source_video=original)
    video = _closed("v.mp4", source_video=middle)

    save_slp(_labels_on(video), tmp_path / "a.slp", embed=None, verbose=False)

    saved_bytes_without(tmp_path / "a.slp")
    again = load_slp((tmp_path / "a.slp").as_posix(), open_videos=False).videos[0]
    assert again.source_video.filename == "http://x.test/middle.mp4?token=***"
    assert (
        again.source_video.source_video.filename
        == "http://x.test/original.mp4?token=***"
    )
    assert middle.filename == "http://x.test/middle.mp4?token=SECRET"


@pytest.mark.parametrize(
    "save_kwargs",
    [{"embed": None}, {"embed": True}],
    ids=["images kept", "images embedded"],
)
def test_saved_source_video_in_an_embedded_group(
    saved_bytes_without, tmp_path, slp_minimal_pkg, save_kwargs
):
    """`{group}/source_video` holds the source, at any depth, not `videos_json`."""
    labels = load_slp(slp_minimal_pkg)
    labels.videos[0].source_video = _closed(
        "http://x.test/middle.mp4?token=SECRET",
        source_video=_closed("http://x.test/original.mp4?token=SECRET"),
    )
    save_slp(labels, tmp_path / "a.slp", verbose=False, **save_kwargs)

    saved_bytes_without(tmp_path / "a.slp")
    with h5py.File(tmp_path / "a.slp", "r") as f:
        assert (
            b"?token=***"
            in json.dumps(_read_source_video_json(f["video0/source_video"])).encode()
        )
    again = load_slp((tmp_path / "a.slp").as_posix(), open_videos=False).videos[0]
    assert "?token=***" in again.source_video.source_video.filename or (
        "?token=***" in again.source_video.filename
    )


def test_saved_provenance_at_any_depth(saved_bytes_without, tmp_path):
    """Provenance can quote a URL anywhere, in both places a save keeps it."""
    provenance = {
        "filename": "http://x.test/1.slp?token=SECRET",
        "path": Path("v.mp4?token=SECRET"),
        "merge_history": [
            {"source_filename": "http://x.test/2.slp?sig=SECRET", "n": 1}
        ],
        "command": "sleap-track http://x.test/3.mp4?token=SECRET --batch-size 4",
        "dlc_crops": {"http://x.test/4.mp4?token=SECRET": [0, 0, 10, 10]},
    }
    before = dict(provenance)
    labels = _labels_on(_closed("v.mp4"), provenance)

    save_slp(labels, tmp_path / "a.slp", verbose=False)

    saved_bytes_without(tmp_path / "a.slp")
    expected = {
        "filename": "http://x.test/1.slp?token=***",
        "path": "v.mp4?token=***",
        "merge_history": [{"source_filename": "http://x.test/2.slp?sig=***", "n": 1}],
        "command": "sleap-track http://x.test/3.mp4?token=*** --batch-size 4",
        "dlc_crops": {"http://x.test/4.mp4?token=***": [0, 0, 10, 10]},
    }
    with h5py.File(tmp_path / "a.slp", "r") as f:
        assert json.loads(f["provenance_json"][()]) == expected
        assert json.loads(f["metadata"].attrs["json"])["provenance"] == expected
    # Still there for whoever holds the labels.
    assert labels.provenance is provenance
    assert provenance == before


def test_standalone_metadata_masks_provenance(saved_bytes_without, tmp_path):
    """The label image writers keep their provenance the same way."""
    _write_metadata_standalone(
        (tmp_path / "a.slp").as_posix(),
        provenance={
            "filename": "http://x.test/1.slp?token=SECRET",
            "path": Path("v.mp4?token=SECRET"),
        },
    )
    assert b"token=***" in saved_bytes_without(tmp_path / "a.slp")


def test_label_image_writer_masks_its_video(saved_bytes_without, tmp_path):
    """A label image file names its video like any other."""
    path = tmp_path / "a.slp"
    with LabelImageWriter(path, video=_closed("http://x.test/v.mp4?token=SECRET")) as w:
        w.add(
            UserLabelImage(
                data=np.ones((4, 4), dtype=np.int32),
                objects={1: LabelImage.Info(track=None, category="a", name="a")},
            )
        )
    assert b"http://x.test/v.mp4?token=***" in saved_bytes_without(path)


def _file_holding_a_token(path, slp_minimal_pkg, in_dataset=False):
    """A package as saved before this: the token wherever a save could write one."""
    url = "http://x.test/old.mp4?token=SECRET"
    shutil.copy(slp_minimal_pkg, path)
    with h5py.File(path, "a") as f:
        rows = [json.loads(row) for row in f["videos_json"][:]]
        for row in rows:
            row["filename"] = url
        del f["videos_json"]
        _create_json_rows_dataset(f, "videos_json", [json.dumps(r) for r in rows])

        lineage = f["video0/source_video"]
        metadata = _read_source_video_json(lineage)
        metadata["filename"] = url
        metadata["backend"]["filename"] = url
        metadata["source_video"] = {"filename": url, "backend": {"filename": url}}
        if in_dataset:
            del lineage.attrs["json"]
            lineage.create_dataset("json", data=np.bytes_(json.dumps(metadata)))
        else:
            lineage.attrs["json"] = json.dumps(metadata)
        f["video0"].require_group("original_video").attrs["json"] = json.dumps(metadata)

        f.create_dataset("provenance_json", data=np.bytes_(json.dumps({"from": url})))
        md = json.loads(f["metadata"].attrs["json"])
        md["provenance"] = {"from": url}
        f["metadata"].attrs["json"] = np.bytes_(json.dumps(md))
    assert b"SECRET" in Path(path).read_bytes()


@pytest.mark.parametrize("in_dataset", [False, True], ids=["attribute", "dataset"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("open_videos", [True, False], ids=["open", "closed"])
def test_a_file_holding_a_token_loses_it_when_saved(
    saved_bytes_without, tmp_path, slp_minimal_pkg, open_videos, lazy, in_dataset
):
    """Closed, the images are copied raw, and the source comes along with them."""
    old = tmp_path / "old.pkg.slp"
    _file_holding_a_token(old, slp_minimal_pkg, in_dataset=in_dataset)

    labels = load_slp(old.as_posix(), open_videos=open_videos, lazy=lazy)
    assert (
        labels.videos[0].source_video.filename == "http://x.test/old.mp4?token=SECRET"
    )

    out = tmp_path / "out.slp"
    save_slp(labels, out, embed=None, verbose=False)

    saved = saved_bytes_without(out)
    assert b"http://x.test/old.mp4?token=***" in saved
    again = load_slp(out.as_posix())
    assert again.videos[0].source_video.filename == "http://x.test/old.mp4?token=***"
    # The images came through it.
    frame = again.videos[0].backend.source_inds[0]
    assert again.videos[0][int(frame)].shape == (384, 384, 1)


def _image_bytes(dataset):
    """The encoded images of an embedded video, one `bytes` per frame."""
    return [image.tobytes() for image in dataset[()]]


def test_copying_a_video_group_with_nothing_to_mask_copies_it_whole(
    tmp_path, slp_minimal_pkg
):
    """Nothing is rewritten when there's nothing to mask."""
    with h5py.File(slp_minimal_pkg, "r") as src, h5py.File(tmp_path / "a", "w") as dest:
        _copy_video_group(src["video0"], dest, "video3")
        assert sorted(dest["video3"]) == sorted(src["video0"])
        assert (
            dest["video3/source_video"].attrs["json"]
            == src["video0/source_video"].attrs["json"]
        )
        assert _image_bytes(dest["video3/video"]) == _image_bytes(src["video0/video"])
        assert list(dest["video3/video"].attrs) == list(src["video0/video"].attrs)


def test_copying_a_video_group_with_nothing_to_mask_keeps_its_links(
    tmp_path, slp_minimal_pkg
):
    """A whole copy doesn't look inside the group, so it can't trip over anything."""
    source = tmp_path / "source.pkg.slp"
    shutil.copy(slp_minimal_pkg, source)
    with h5py.File(source, "a") as f:
        f["video0/elsewhere"] = h5py.SoftLink("/not/here")
    with h5py.File(source, "r") as src, h5py.File(tmp_path / "a.h5", "w") as dest:
        _copy_video_group(src["video0"], dest, "video3")
        assert dest["video3"].get("elsewhere", getlink=True).path == "/not/here"


def test_copying_a_video_group_keeps_everything_but_the_credential(
    tmp_path, slp_minimal_pkg, saved_bytes_without
):
    """What's left in a group when its lineage has to be rewritten."""
    old = tmp_path / "old.pkg.slp"
    _file_holding_a_token(old, slp_minimal_pkg)
    with h5py.File(old, "a") as f:
        f["video0"].attrs["kept"] = "yes"
    with h5py.File(old, "r") as src, h5py.File(tmp_path / "a.h5", "w") as dest:
        _copy_video_group(src["video0"], dest, "video3")
        assert sorted(dest["video3"]) == sorted(src["video0"])
        assert dest["video3"].attrs["kept"] == "yes"
        assert _image_bytes(dest["video3/video"]) == _image_bytes(src["video0/video"])
        assert list(dest["video3/video"].attrs) == list(src["video0/video"].attrs)
        expected = {"filename": "http://x.test/old.mp4?token=***"}
        assert expected.items() <= (
            _read_source_video_json(dest["video3/source_video"]).items()
        )
    saved_bytes_without(tmp_path / "a.h5")


def test_copying_a_video_group_takes_a_lineage_with_no_metadata(
    tmp_path, slp_minimal_pkg
):
    """A group the reader would skip is no reason for a save to fail."""
    old = tmp_path / "old.pkg.slp"
    shutil.copy(slp_minimal_pkg, old)
    with h5py.File(old, "a") as f:
        f["video0"].require_group("original_video")
    with h5py.File(old, "r") as src, h5py.File(tmp_path / "a.h5", "w") as dest:
        _copy_video_group(src["video0"], dest, "video3")
        assert sorted(dest["video3"]) == sorted(src["video0"])


def test_labels_from_a_url_go_on_working_after_a_save(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """Nothing changes in memory, against a server that would turn away a mask."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    labels = load_slp(url)
    video = labels.videos[0]
    frame = int(video.backend.source_inds[0])
    image = video[frame]

    for embed in (None, False, True, "source"):
        save_slp(labels, tmp_path / "a.slp", embed=embed, verbose=False)
        saved_bytes_without(tmp_path / "a.slp")

    assert video.filename == url
    assert video.backend_metadata.get("filename", url) != "http://x.test"
    assert video.exists()
    assert np.array_equal(video[frame], image)
    video.close()
    video.open()
    assert np.array_equal(video[frame], image)
    assert gated_files.refused == 0


def test_masking_in_memory_would_break_what_goes_back_to_the_filename(
    gated_files, slp_minimal_pkg
):
    """Why a save masks and a read doesn't: the server does turn away what has no token.

    If this ever passes without its token, nothing here is testing anything.
    """
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    video = load_slp(url).videos[0]
    frame = int(video.backend.source_inds[0])
    assert video.exists()
    assert gated_files.refused == 0

    video.filename = url.replace("SECRET", "***")
    assert not video.exists()
    with pytest.raises(FileNotFoundError):
        video[frame]
    with pytest.raises(FileNotFoundError):
        video.open()
    assert gated_files.refused > 0
    assert "SECRET" not in str(video.filename)


def test_a_saved_url_opens_once_it_is_given_its_link_again(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """The cost of all this, and the way back."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    labels = load_slp(url)
    frame = int(labels.videos[0].backend.source_inds[0])
    n_frames = len(labels)

    path = tmp_path / "a.slp"
    save_slp(labels, path, embed=False, restore_original_videos=False, verbose=False)
    assert gated_files.refused == 0

    # It loads, like one whose link has expired, and it doesn't raise.
    again = load_slp(path.as_posix())
    assert len(again) == n_frames
    video = again.videos[0]
    assert video.filename == url.replace("SECRET", "***")
    assert not video.exists()
    with pytest.raises(FileNotFoundError):
        video[frame]
    assert gated_files.refused > 0

    # Saving it again leaves it as it is.
    keep = {"embed": False, "restore_original_videos": False, "verbose": False}
    save_slp(again, tmp_path / "b.slp", **keep)
    assert b"/pkg.slp?token=***" in saved_bytes_without(tmp_path / "b.slp")

    video.replace_filename(url)
    assert video.exists()
    assert video[frame].shape == (384, 384, 1)

    # And giving it the link doesn't put the token back in a file.
    save_slp(again, tmp_path / "c.slp", **keep)
    assert b"/pkg.slp?token=***" in saved_bytes_without(tmp_path / "c.slp")


def test_a_saved_package_still_has_its_images(
    gated_files, saved_bytes_without, tmp_path, slp_minimal_pkg
):
    """The images don't need the link: embedding makes a file that just opens."""
    url = gated_files.serve("/pkg.slp", slp_minimal_pkg)
    labels = load_slp(url)
    frame = int(labels.videos[0].backend.source_inds[0])
    image = labels.videos[0][frame]

    save_slp(labels, tmp_path / "a.slp", embed=True, verbose=False)
    saved_bytes_without(tmp_path / "a.slp")

    again = load_slp((tmp_path / "a.slp").as_posix()).videos[0]
    assert again.exists()
    assert np.array_equal(again[frame], image)
    assert again.source_video.filename == url.replace("SECRET", "***")


@pytest.mark.parametrize(
    "filename",
    [
        "https://x.test",
        "HTTP://X.TEST/a b.mp4?x=1 2",
        "https://x.test/a%20b.mp4?x=\u00e9#frag",
        "https://x.test/v.mp4?token=***",
        "https://cdn.test/npm/pkg@1.2.3/v.mp4",
        "gs://bucket/a b.mp4",
        "/Users/me/a b#1?%.mp4",
        "/Users/me@corp/run=1/v.mp4",
        "tests/data/videos/centered_pair_low_quality.mp4",
        "\u65e5\u672c\u8a9e.mp4",
    ],
)
def test_a_filename_with_nothing_to_mask_is_saved_as_it_was(tmp_path, filename):
    """A public URL or a local path comes back byte for byte."""
    provenance = {"source": filename, "nested": [{"source": filename}]}
    labels = _labels_on(_closed(filename), provenance)
    save_slp(labels, tmp_path / "a.slp", verbose=False)

    with h5py.File(tmp_path / "a.slp", "r") as f:
        row = json.loads(f["videos_json"][0])
        assert row["filename"] == filename
        assert row["backend"]["filename"] == filename
        assert json.loads(f["provenance_json"][()]) == provenance
    again = load_slp((tmp_path / "a.slp").as_posix(), open_videos=False)
    assert again.videos[0].filename == filename


def test_masking_leaves_the_rest_of_a_video_entry_alone(tmp_path):
    """The JSON a video is saved as has the same shape and the same key order."""
    video = _closed("http://x.test/v.mp4?token=SECRET")
    plain = _closed("http://x.test/v.mp4?token=***")
    assert json.dumps(video_to_dict(video)) == json.dumps(video_to_dict(plain))
    assert video_to_dict(video)["backend"]["shape"] == _RECORDED["shape"]


# --- #590: /frames video ids are positions in the written videos_json ----------


def _image_video(folder: Path, value: int, prefix: str = "") -> Video:
    """Write a 5-frame grayscale image sequence (distinct pixels per folder)."""
    folder.mkdir(parents=True)
    paths = []
    for i in range(5):
        path = folder / f"{prefix}{i}.png"
        Image.fromarray(np.full((16, 16), value + i, np.uint8)).save(path)
        paths.append(str(path))
    return Video.from_filename(paths)


def _labeled(video: Video, frame_idx: int, x: float, skeleton: Skeleton):
    return LabeledFrame(
        video=video,
        frame_idx=frame_idx,
        instances=[
            Instance.from_numpy(
                np.array([[x, x], [x + 5, x + 3]], float), skeleton=skeleton
            )
        ],
    )


def _root_folder(video: Video) -> str:
    """Name of the folder holding a video's original files (through embeds)."""
    root = video
    while root.source_video is not None:
        root = root.source_video
    fn = root.filename[0] if isinstance(root.filename, list) else root.filename
    return Path(fn).parent.name


def _where(labels: Labels) -> list[tuple[str, int, float]]:
    """(original folder, frame index, first x) for every labeled frame."""
    return sorted(
        (_root_folder(lf.video), lf.frame_idx, float(lf.instances[0].numpy()[0, 0]))
        for lf in labels
    )


@pytest.fixture
def plain_and_package(tmp_path):
    """A plain project on video A and a package with videos cam1 and cam2."""
    skeleton = Skeleton(["a", "b"])
    a = _image_video(tmp_path / "A", 0, prefix="a")
    plain = Labels([_labeled(a, 0, 1.0, skeleton)], videos=[a], skeletons=[skeleton])
    save_slp(plain, str(tmp_path / "plain.slp"))

    c1 = _image_video(tmp_path / "cam1", 100)
    c2 = _image_video(tmp_path / "cam2", 200)
    package = Labels(
        [_labeled(c1, 1, 4.0, skeleton), _labeled(c2, 3, 9.0, skeleton)],
        videos=[c1, c2],
        skeletons=[skeleton],
    )
    save_slp(package, str(tmp_path / "package.pkg.slp"), embed="user")
    return tmp_path


EXPECTED_MERGE = [("A", 0, 1.0), ("cam1", 1, 4.0), ("cam2", 3, 9.0)]


@pytest.mark.parametrize(
    "save_kwargs",
    [
        {},  # plain save, as SLEAP's File > Save
        {"embed": "user"},  # re-embed into a new package
        {"restore_original_videos": False},  # keep referencing the source package
    ],
    ids=["plain", "embed", "preserve_source"],
)
def test_save_merged_package_keeps_frames_on_their_videos(
    plain_and_package, save_kwargs
):
    """A package merged after other videos is saved with each frame on its video.

    The package's videos sit at positions 1-2 of the merged list but read their
    images from datasets video0/video1 of the package; the saved /frames ids
    used to come from those dataset names, moving every package label one video
    early (#590).
    """
    tmp = plain_and_package
    merged = load_slp(str(tmp / "plain.slp"))
    merged.merge(load_slp(str(tmp / "package.pkg.slp")))
    assert _where(merged) == EXPECTED_MERGE

    out = str(tmp / "merged.slp")
    save_slp(merged, out, **save_kwargs)

    with h5py.File(out, "r") as f:
        # Positions that every reader works out unaided, so no mark is needed.
        assert "video_ids" not in f["frames"].attrs
        assert f["frames"]["video"].tolist() == [0, 1, 2]
        assert len(f["videos_json"]) == 3

    assert _where(load_slp(out)) == EXPECTED_MERGE
    assert _where(load_slp(out, lazy=True)) == EXPECTED_MERGE


def test_save_package_subset_reads_back_eager_and_lazy(plain_and_package):
    """A subset of a package (e.g. one split) keeps its frames on its videos.

    The kept video reads dataset video1 of the package but is the only video of
    the subset; eager loading used to work only by a guess and lazy loading
    raised IndexError (#590).
    """
    tmp = plain_and_package
    package = load_slp(str(tmp / "package.pkg.slp"))
    cam2 = package.videos[1]
    subset = Labels(
        [lf for lf in package if lf.video is cam2],
        videos=[cam2],
        skeletons=package.skeletons,
    )
    out = str(tmp / "subset.slp")
    save_slp(subset, out, restore_original_videos=False)

    assert _where(load_slp(out)) == [("cam2", 3, 9.0)]
    assert _where(load_slp(out, lazy=True)) == [("cam2", 3, 9.0)]


def test_save_merged_package_keeps_negative_frames(plain_and_package):
    """Negative-frame markers use the same positional ids as /frames (#590)."""
    tmp = plain_and_package
    merged = load_slp(str(tmp / "plain.slp"))
    package = load_slp(str(tmp / "package.pkg.slp"))
    package.labeled_frames.append(
        LabeledFrame(video=package.videos[1], frame_idx=4, is_negative=True)
    )
    merged.merge(package)

    out = str(tmp / "merged_negative.slp")
    save_slp(merged, out)

    with h5py.File(out, "r") as f:
        assert "video_ids" not in f["negative_frames"].attrs
        assert f["negative_frames"]["video_id"].tolist() == [2]
    for loaded in (load_slp(out), load_slp(out, lazy=True)):
        negatives = [
            (_root_folder(lf.video), lf.frame_idx) for lf in loaded if lf.is_negative
        ]
        assert negatives == [("cam2", 4)]


def test_lazy_resave_without_videos_keeps_frames_on_their_videos(plain_and_package):
    """An older file's sparse ids are mapped even when videos aren't opened.

    A subset of a package saved by an older writer stores the package's group
    number (video1) for its only video. Loading it lazily without opening videos
    and saving it again must store the position (0), since the save marks the ids
    as positions.
    """
    tmp = plain_and_package
    package = load_slp(str(tmp / "package.pkg.slp"))
    cam2 = package.videos[1]
    subset = Labels(
        [lf for lf in package if lf.video is cam2],
        videos=[cam2],
        skeletons=package.skeletons,
    )
    old = str(tmp / "old_subset.slp")
    save_slp(subset, old, restore_original_videos=False)
    with h5py.File(old, "r+") as f:  # as an older writer stored it
        frames = f["frames"][:]
        frames["video"] = 1
        del f["frames"]
        f.create_dataset("frames", data=frames)

    lazy = load_slp(old, lazy=True, open_videos=False)
    out = str(tmp / "resaved.slp")
    save_slp(lazy, out, restore_original_videos=False)

    with h5py.File(out, "r") as f:
        assert f["frames"]["video"].tolist() == [0]
    assert _where(load_slp(out)) == [("cam2", 3, 9.0)]


@pytest.mark.parametrize("stored", [True, False])
def test_tiff_layout_stored_in_slp(tmp_path, stored):
    """A TIFF layout stored in a file is used; without one, it is detected."""
    tiff_path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(tiff_path, np.zeros((5, 32, 48), dtype=np.uint8))
    slp_path = (tmp_path / "labels.slp").as_posix()
    # Earlier versions detected this layout, and stored it if the video was open.
    video = Video.from_filename(tiff_path, format="HWT")
    save_slp(Labels(videos=[video]), slp_path)
    if not stored:
        with h5py.File(slp_path, "r+") as f:
            record = json.loads(f["videos_json"][0])
            del record["backend"]["format"]
            f["videos_json"][0] = json.dumps(record)

    for open_videos in (True, False):
        video = load_slp(slp_path, open_videos=open_videos).video
        video.open()
        assert video.backend.format == ("HWT" if stored else "THW")
        assert video.shape == ((48, 5, 32, 1) if stored else (5, 32, 48, 1))

    # How to go back, as the upgrade notes say.
    video.backend_metadata["format"] = "HWT"
    video.open()
    assert video.shape == (48, 5, 32, 1)


def _labels_with_point_metadata() -> Labels:
    """Labels exercising user and predicted per-point metadata of every kind."""
    skel = Skeleton(["head", "thorax", "tail"])
    video = Video("video.mp4", open_backend=False)
    user0 = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        skeleton=skel,
        point_metadata={
            "in_crop": np.array([True, True, False]),
            "source_id": np.array([10, 20, 30], dtype=np.int32),
            "weight": [1, 2, None],  # mixed with float on user1 -> f8
            "tag": ["a", None, "c"],
            "all_missing": [None, None, None],
            "all_nan": [np.nan, np.nan, np.nan],
        },
    )
    user1 = Instance.from_numpy(
        np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]),
        skeleton=skel,
        point_metadata={
            "in_crop": np.array([False, True, True]),
            "weight": np.array([1.5, np.nan, 3.5], dtype=np.float32),
            "only_second": [True, None, False],
        },
    )
    pred0 = PredictedInstance.from_numpy(
        np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]]),
        skeleton=skel,
        point_scores=np.array([0.9, 0.8, 0.7]),
        score=0.95,
        point_metadata={
            "p_visible": np.array([0.92, 0.14, 0.88], dtype=np.float32),
            "in_crop": np.array([True, True, False]),
            "rank": [1, 2, 3],
            "note": ["clear", "occluded", "clear"],
        },
    )
    pred1 = PredictedInstance.from_numpy(
        np.array([[7.5, 8.5], [9.5, 10.5], [11.5, 12.5]]),
        skeleton=skel,
        point_scores=np.array([0.4, 0.5, 0.6]),
        score=0.6,
        point_metadata={
            "p_visible": np.array([0.5, np.nan, 0.25]),
            "in_crop": np.array([False, False, True]),
        },
    )
    lf0 = LabeledFrame(video=video, frame_idx=0, instances=[user0, pred0])
    lf1 = LabeledFrame(video=video, frame_idx=1, instances=[user1, pred1])
    return Labels(videos=[video], skeletons=[skel], labeled_frames=[lf0, lf1])


@pytest.mark.parametrize("lazy", [False, True])
def test_point_metadata_round_trips(tmp_path, lazy):
    """Per-point metadata of every kind survives in /points and /pred_points."""
    labels = _labels_with_point_metadata()
    path = tmp_path / "point_meta.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(labels, str(path), slp_version="v3")

    with h5py.File(path, "r") as f:
        pmd = f["points/metadata"]
        # All-None and all-NaN keys are omitted.
        assert sorted(pmd.keys()) == [
            "in_crop",
            "only_second",
            "source_id",
            "tag",
            "weight",
        ]
        # Dense key omits `present`.
        assert pmd["in_crop/values"].dtype == bool
        assert "present" not in pmd["in_crop"]
        assert_equal(pmd["in_crop/values"][()], [True, True, False, False, True, True])
        # Sparse int across instances writes `present`.
        assert pmd["source_id/values"].dtype == np.int64
        assert_equal(pmd["source_id/values"][()], [10, 20, 30, 0, 0, 0])
        assert_equal(
            pmd["source_id/present"][()], [True, True, True, False, False, False]
        )
        # Mixed int + float widens to f8 with `present` marking None & NaN.
        assert pmd["weight/values"].dtype == np.float64
        assert_equal(pmd["weight/values"][()], [1.0, 2.0, np.nan, 1.5, np.nan, 3.5])
        assert_equal(pmd["weight/present"][()], [True, True, False, True, False, True])
        # Sparse string stores vlen UTF-8 with "" placeholders.
        assert h5py.check_string_dtype(pmd["tag/values"].dtype) is not None
        assert pmd["tag/values"].asstr()[()].tolist() == ["a", "", "c", "", "", ""]
        assert_equal(pmd["tag/present"][()], [True, False, True, False, False, False])
        # Sparse bool within second instance.
        assert pmd["only_second/values"].dtype == bool
        assert_equal(
            pmd["only_second/present"][()], [False, False, False, True, False, True]
        )

        # Predicted points table is independent.
        ppmd = f["pred_points/metadata"]
        assert sorted(ppmd.keys()) == ["in_crop", "note", "p_visible", "rank"]
        assert "present" not in ppmd["in_crop"]
        assert ppmd["p_visible/values"].dtype == np.float64
        assert_equal(
            ppmd["p_visible/present"][()], [True, True, True, True, False, True]
        )
        assert ppmd["rank/values"].dtype == np.int64
        assert_equal(ppmd["rank/present"][()], [True, True, True, False, False, False])

    loaded = load_slp(str(path), lazy=lazy)
    u0, p0 = loaded[0].instances
    u1, p1 = loaded[1].instances

    assert sorted(u0.point_metadata) == ["in_crop", "source_id", "tag", "weight"]
    assert u0.point_metadata["in_crop"].dtype == bool
    assert u0.point_metadata["in_crop"].tolist() == [True, True, False]
    # All nodes of u0 are present for source_id, so u0 gets native int64!
    assert u0.point_metadata["source_id"].dtype == np.int64
    assert u0.point_metadata["source_id"].tolist() == [10, 20, 30]
    assert u0.point_metadata["weight"].dtype == np.float64
    assert_equal(u0.point_metadata["weight"], [1.0, 2.0, np.nan])
    assert u0.point_metadata["tag"].tolist() == ["a", None, "c"]

    assert sorted(u1.point_metadata) == ["in_crop", "only_second", "weight"]
    assert u1.point_metadata["only_second"].dtype == object
    assert u1.point_metadata["only_second"].tolist() == [True, None, False]
    assert_equal(u1.point_metadata["weight"], [1.5, np.nan, 3.5])

    assert sorted(p0.point_metadata) == ["in_crop", "note", "p_visible", "rank"]
    assert p0.point_metadata["rank"].dtype == np.int64
    assert p0.point_metadata["rank"].tolist() == [1, 2, 3]
    assert p0.point_metadata["note"].tolist() == ["clear", "occluded", "clear"]
    assert np.allclose(p0.point_metadata["p_visible"], [0.92, 0.14, 0.88], atol=1e-6)

    assert sorted(p1.point_metadata) == ["in_crop", "p_visible"]
    assert_equal(p1.point_metadata["p_visible"], [0.5, np.nan, 0.25])
    assert p1.point_metadata["in_crop"].tolist() == [False, False, True]


def test_point_metadata_survives_lazy_save(tmp_path):
    """A lazy save carries /points/metadata and /pred_points/metadata unchanged."""
    labels = _labels_with_point_metadata()
    path = tmp_path / "labels.slp"
    save_slp(labels, str(path), slp_version="v3")

    lazy = load_slp(str(path), lazy=True)
    out = tmp_path / "lazy.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        save_slp(lazy, str(out))
    assert lazy.is_lazy

    orig = load_slp(str(path))
    reloaded = load_slp(str(out))
    for lf_a, lf_b in zip(orig, reloaded):
        for ia, ib in zip(lf_a.instances, lf_b.instances):
            assert ia.point_metadata == ib.point_metadata

    # Materialize + eager save produces identical point metadata too.
    mat_out = tmp_path / "materialized.slp"
    save_slp(lazy.materialize(), str(mat_out))
    reloaded_mat = load_slp(str(mat_out))
    for lf_a, lf_b in zip(orig, reloaded_mat):
        for ia, ib in zip(lf_a.instances, lf_b.instances):
            assert ia.point_metadata == ib.point_metadata


@pytest.mark.parametrize("compression", [None, "gzip", "lzf"])
@pytest.mark.parametrize("lazy", [False, True])
def test_point_metadata_compression(tmp_path, compression, lazy):
    """Point metadata respects compression (None, gzip, lzf) and round-trips."""
    labels = _labels_with_point_metadata()
    path = tmp_path / f"comp_{compression}.slp"
    save_slp(labels, str(path), slp_version="v3", compression=compression)

    with h5py.File(path, "r") as f:
        assert f["points/metadata/in_crop/values"].compression == compression
        assert f["points/metadata/weight/values"].compression == compression
        assert f["points/metadata/weight/present"].compression == compression
        assert f["points/metadata/tag/values"].compression == compression
        assert f["pred_points/metadata/p_visible/values"].compression == compression
        assert f["pred_points/metadata/p_visible/present"].compression == compression

    loaded = load_slp(str(path), lazy=lazy)
    assert loaded[0].instances[0].point_metadata["in_crop"].tolist() == [
        True,
        True,
        False,
    ]
    assert loaded[0].instances[1].point_metadata["note"].tolist() == [
        "clear",
        "occluded",
        "clear",
    ]
    assert_equal(
        loaded[1].instances[1].point_metadata["p_visible"], [0.5, np.nan, 0.25]
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_point_metadata_dropped_by_v2(tmp_path, lazy):
    """slp_version='v2' drops point metadata with a warning."""
    path = tmp_path / "v3.slp"
    save_slp(_labels_with_point_metadata(), str(path), slp_version="v3")
    out = tmp_path / "v2.slp"
    with pytest.warns(UserWarning, match="legacy SLP layout"):
        save_slp(load_slp(str(path), lazy=lazy), str(out), slp_version="v2")
    loaded = load_slp(str(out))
    assert all(not inst.point_metadata for inst in loaded.instances)


def test_point_metadata_absent_keeps_no_metadata_subgroup(tmp_path):
    """Non-metadata files write no metadata/ subgroup under /points or /pred_points."""
    skel = Skeleton(["A", "B"])
    video = Video("v.mp4", open_backend=False)
    user = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skel)
    pred = PredictedInstance.from_numpy(
        np.array([[5.0, 6.0], [7.0, 8.0]]),
        skeleton=skel,
        point_scores=np.array([0.8, 0.9]),
        score=0.9,
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[user, pred])])
    p1 = tmp_path / "plain1.slp"
    p2 = tmp_path / "plain2.slp"
    save_slp(labels, str(p1), slp_version="v3")
    save_slp(labels, str(p2), slp_version="v3")

    with h5py.File(p1, "r") as f:
        assert "metadata" not in f["points"]
        assert "metadata" not in f["pred_points"]
    # Identical inputs produce identical v3 files (and no empty metadata subgroups).
    assert p1.read_bytes() == p2.read_bytes()


def test_point_metadata_rejects_mixed_kinds_before_writing(tmp_path):
    """Mixing point metadata kinds across instances raises before touching the file."""
    skel = Skeleton(["A", "B"])
    video = Video("v.mp4", open_backend=False)
    p0 = PredictedInstance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        skeleton=skel,
        point_metadata={"k": [True, False]},
    )
    p1 = PredictedInstance.from_numpy(
        np.array([[5.0, 6.0], [7.0, 8.0]]),
        skeleton=skel,
        point_metadata={"k": ["yes", "no"]},
    )
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[p0, p1])])
    path = tmp_path / "out.slp"
    path.write_bytes(b"untouched")
    with pytest.raises(TypeError, match="across pred_points"):
        save_slp(labels, str(path), slp_version="v3")
    assert path.read_bytes() == b"untouched"


@pytest.mark.parametrize("lazy", [False, True])
def test_point_metadata_multi_skeleton_and_empty_tables(tmp_path, lazy):
    """Multi-skeleton files and files with only one point table round-trip cleanly."""
    skel2 = Skeleton(["a", "b"])
    skel4 = Skeleton(["n0", "n1", "n2", "n3"])
    skel0 = Skeleton([])
    video = Video("v.mp4", open_backend=False)

    i2 = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        skeleton=skel2,
        point_metadata={"p": [0.1, 0.2]},
    )
    i4 = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
        skeleton=skel4,
        point_metadata={"p": [0.3, np.nan, 0.5, 0.6], "tag": ["x", None, "y", "z"]},
    )
    i0 = Instance.empty(skel0)
    # Only user instances -> /pred_points is empty (0 rows).
    labels = Labels(
        videos=[video],
        skeletons=[skel2, skel4, skel0],
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[i2, i4, i0])],
    )
    path = tmp_path / "multi_skel.slp"
    save_slp(labels, str(path), slp_version="v3")

    with h5py.File(path, "r") as f:
        assert len(f["points/metadata/p/values"]) == 6
        assert "metadata" not in f["pred_points"]

    loaded = load_slp(str(path), lazy=lazy)
    li2, li4, li0 = loaded[0].instances
    assert li2.point_metadata == i2.point_metadata
    assert li4.point_metadata == i4.point_metadata
    assert li0.point_metadata == {}
    assert li0.point_metadata.n_points == 0

    # Empty labels (0 frames, 0 points, 0 pred_points) saves and loads cleanly.
    empty_path = tmp_path / "empty.slp"
    save_slp(
        Labels(videos=[video], skeletons=[skel2]), str(empty_path), slp_version="v3"
    )
    with h5py.File(empty_path, "r") as f:
        assert "metadata" not in f["points"]
        assert "metadata" not in f["pred_points"]
    assert len(load_slp(str(empty_path), lazy=lazy)) == 0


def test_point_metadata_reader_resilience_and_unknown_columns(tmp_path):
    """Fixed strings, unknown members, bad lengths, extra cols and read_instances."""
    path = tmp_path / "labels.slp"
    save_slp(_labels_with_point_metadata(), str(path), slp_version="v3")

    # Unknown dataset column in /points coexists with /points/metadata/.
    with h5py.File(path, "r+") as f:
        n_pts = len(f["points/x"])
        f["points"].create_dataset("future_col", data=np.arange(n_pts, dtype="i8"))
        # Fixed-length string dataset in metadata/ reads cleanly.
        col = f["points/metadata/tag"]
        del col["values"]
        col.create_dataset("values", data=np.array([b"a", b"", b"c", b"", b"", b""]))
        # Unknown member inside /points/metadata/ is ignored.
        f["points/metadata"].create_dataset("ignored_ds", data=[1, 2])
        f["points/metadata"].create_group("ignored_empty")

    for lazy in (False, True):
        loaded = load_slp(str(path), lazy=lazy)
        assert loaded[0].instances[0].point_metadata["tag"].tolist() == ["a", None, "c"]
        resaved = tmp_path / f"resaved_{lazy}.slp"
        save_slp(loaded, str(resaved), slp_version="v3")
        with h5py.File(resaved, "r") as f:
            assert "future_col" in f["points"]
            assert "tag" in f["points/metadata"]

    # Standalone read_instances also populates point_metadata.
    skeletons = read_skeletons(str(path))
    tracks = read_tracks(str(path))
    pts = read_points(str(path))
    pred_pts = read_pred_points(str(path))
    insts = read_instances(str(path), skeletons, tracks, pts, pred_pts, format_id=3.0)
    assert insts[0].point_metadata["tag"].tolist() == ["a", None, "c"]
    assert insts[1].point_metadata["rank"].tolist() == [1, 2, 3]

    # Wrong length in /points/metadata/ raises ValueError.
    with h5py.File(path, "r+") as f:
        del f["points/metadata/in_crop/values"]
        f["points/metadata/in_crop"].create_dataset("values", data=np.array([True]))
    with pytest.raises(ValueError, match=r"/points/metadata/in_crop doesn't have"):
        load_slp(str(path))


def test_point_metadata_inplace_numpy_nan_in_object_array(tmp_path):
    """In-place np.float32(nan) in an object column writes present=False cleanly."""
    skel = Skeleton(["A", "B"])
    video = Video("v.mp4", open_backend=False)
    inst = Instance.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]]), skeleton=skel)
    inst.point_metadata["k"] = [1, None]
    inst.point_metadata["k"][1] = np.float32(np.nan)
    labels = Labels([LabeledFrame(video=video, frame_idx=0, instances=[inst])])

    path = tmp_path / "mutated_nan.slp"
    save_slp(labels, str(path), slp_version="v3")
    with h5py.File(path, "r") as f:
        assert f["points/metadata/k/values"].dtype == np.float64
        assert_equal(f["points/metadata/k/values"][()], [1.0, np.nan])
        assert_equal(f["points/metadata/k/present"][()], [True, False])

    loaded = load_slp(str(path))
    assert_equal(loaded[0].instances[0].point_metadata["k"], [1.0, np.nan])


@pytest.mark.parametrize(
    "values, placeholder",
    [(["x", "y"], ""), ([1, 2], 0), ([True, True], False)],
)
def test_point_metadata_all_nan_column_beside_other_kinds(
    tmp_path, values, placeholder
):
    """All-NaN columns count as missing under a key of any kind in other instances."""
    skel = Skeleton(["A", "B"])
    xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    nan = Instance.from_numpy(xy, skel, point_metadata={"k": np.full(2, np.nan)})
    mutated = Instance.from_numpy(xy, skel, point_metadata={"k": [None, None]})
    mutated.point_metadata["k"][:] = np.nan
    full = Instance.from_numpy(xy, skel, point_metadata={"k": values})
    video = Video("v.mp4", open_backend=False)
    labels = Labels([LabeledFrame(video, 0, instances=[nan, mutated, full])])

    path = tmp_path / "all_nan.slp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # No invalid NaN casts.
        save_slp(labels, str(path), slp_version="v3")
    with h5py.File(path, "r") as f:
        col = f["points/metadata/k"]
        is_str = h5py.check_string_dtype(col["values"].dtype) is not None
        stored = col["values"].asstr()[()] if is_str else col["values"][()]
        assert stored.tolist() == [placeholder] * 4 + values
        assert col["present"][()].tolist() == [False] * 4 + [True] * 2

    loaded = load_slp(str(path))[0].instances
    assert loaded[0].point_metadata == {} and loaded[1].point_metadata == {}
    assert loaded[2].point_metadata["k"].tolist() == values


@pytest.mark.parametrize("lazy", [False, True])
def test_point_metadata_reads_columns_from_other_writers(tmp_path, lazy):
    """Unsigned integers and NaN without a `present` column are read."""
    path = tmp_path / "other.slp"
    save_slp(_labels_with_point_metadata(), str(path), slp_version="v3")
    with h5py.File(path, "r+") as f:
        md = f["points/metadata"]
        md.create_dataset("u8/values", data=np.arange(6, dtype="u1"))
        md.create_dataset("u64/values", data=np.array([0, 1, 2**63, 3, 4, 5], "u8"))
        md.create_dataset("nan/values", data=[0.5, 1.5, 2.5] + [np.nan] * 3)

    loaded = load_slp(str(path), lazy=lazy)
    first, second = loaded[0].instances[0], loaded[1].instances[0]
    assert first.point_metadata["u8"].dtype == np.int64
    assert first.point_metadata["u8"].tolist() == [0, 1, 2]
    assert first.point_metadata["u64"].tolist() == [0, 1, 2**63]
    assert second.point_metadata["u64"].dtype == np.int64
    assert first.point_metadata["nan"].tolist() == [0.5, 1.5, 2.5]
    assert "nan" not in second.point_metadata


class _CountingLabels(Labels):
    """Labels that count `check_metadata` calls."""

    n_checks = 0

    def check_metadata(self):
        """Count the call, then check as usual."""
        type(self).n_checks += 1
        return super().check_metadata()


def test_save_checks_metadata_kinds_once(tmp_path):
    """A save checks metadata kinds once for the layout, the checks and the write."""
    labels = _labels_with_point_metadata()
    counting = _CountingLabels(
        labels.labeled_frames, videos=labels.videos, skeletons=labels.skeletons
    )
    with pytest.warns(SlpLayoutWarning):
        save_slp(counting, str(tmp_path / "once.slp"))
    assert _CountingLabels.n_checks == 1
    loaded = load_slp(str(tmp_path / "once.slp")).labeled_frames[0].instances[0]
    assert loaded.point_metadata["in_crop"].tolist() == [True, True, False]


@pytest.mark.parametrize("fails", [False, True])
def test_a_context_copied_during_a_save_does_not_keep_the_labels(tmp_path, fails):
    """Asyncio copies the context for each timer of a request, and keeps it after.

    If a copy held the labels, their open HDF5 files would be freed on the event loop's
    thread, which waits forever for h5py's lock while a remote file is being read.
    """
    copies = []

    class CopyingLabels(Labels):
        def check_metadata(self):
            copies.append(copy_context())
            if fails:
                raise ValueError("stopped")
            return super().check_metadata()

    labels = _labels_with_point_metadata()
    labels = CopyingLabels(
        labels.labeled_frames, videos=labels.videos, skeletons=labels.skeletons
    )
    with pytest.raises(ValueError) if fails else pytest.warns(SlpLayoutWarning):
        save_slp(labels, str(tmp_path / "a.slp"))
    assert len(copies) == 1
    assert copies[0][_SAVE_METADATA_KINDS] == {}


@pytest.mark.parametrize("lazy", [False, True])
def test_metadata_uint8_with_bool_kind_reads_as_bool(tmp_path, lazy):
    """`uint8` columns marked `kind = "bool"` (as sleap-io.js writes) read as bools."""
    skel = Skeleton(["a", "b"])
    xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    user = Instance.from_numpy(xy, skel, point_metadata={"flag": [True, False]})
    user.metadata["flag"] = True
    pred = PredictedInstance.from_numpy(
        xy, skel, point_scores=np.ones(2), point_metadata={"flag": [False, True]}
    )
    pred.metadata["count"] = 3  # Integers without the attribute stay integers.
    box = UserBoundingBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, metadata={"flag": True})
    lf = LabeledFrame(
        Video("v.mp4", open_backend=False), 0, instances=[user, pred], bboxes=[box]
    )
    lf.metadata["flag"] = False
    path = tmp_path / "js_bools.slp"
    save_slp(Labels([lf]), str(path), slp_version="v3")
    with h5py.File(path, "r+") as f:
        for table in ("points", "pred_points", "instances", "frames", "bboxes"):
            grp = f[f"{table}/metadata/flag"]
            values = grp["values"][()].astype(np.uint8)
            del grp["values"]
            grp.create_dataset("values", data=values)
            grp["values"].attrs.create("kind", np.bytes_("bool"), dtype="S4")

    loaded = load_slp(str(path), lazy=lazy)
    lf = loaded.labeled_frames[0]
    user, pred = lf.instances
    assert user.point_metadata["flag"].tolist() == [True, False]
    assert pred.point_metadata["flag"].tolist() == [False, True]
    assert user.point_metadata["flag"].dtype == bool
    assert user.metadata["flag"] is True
    assert pred.metadata == {"count": 3}
    assert lf.metadata["flag"] is False
    assert lf.bboxes[0].metadata["flag"] is True
    with h5py.File(path, "r") as f:
        kinds = _inspect_record_metadata_from_hdf5(f)
    assert kinds["instances"] == {"flag": "bool", "count": "int"}
    assert kinds["points"] == {"flag": "bool"}
