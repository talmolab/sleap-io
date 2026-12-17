"""Tests for SLEAP Analysis HDF5 I/O operations."""

import json

import h5py
import numpy as np
import pytest

import sleap_io as sio
from sleap_io.io import analysis_h5
from sleap_io.model.instance import Instance, PredictedInstance
from sleap_io.model.labeled_frame import LabeledFrame
from sleap_io.model.labels import Labels
from sleap_io.model.skeleton import Skeleton
from sleap_io.model.video import Video

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def simple_skeleton():
    """Create a simple skeleton with 2 nodes and 1 edge."""
    return Skeleton(
        nodes=["head", "tail"],
        edges=[("head", "tail")],
        symmetries=[],
        name="simple",
    )


@pytest.fixture
def complex_skeleton():
    """Create a complex skeleton with symmetries."""
    return Skeleton(
        nodes=["nose", "left_ear", "right_ear", "tail"],
        edges=[("nose", "left_ear"), ("nose", "right_ear"), ("nose", "tail")],
        symmetries=[("left_ear", "right_ear")],
        name="mouse",
    )


@pytest.fixture
def simple_labels(simple_skeleton, tmp_path):
    """Create simple Labels with 3 frames, 1 tracked instance each."""
    video = Video(str(tmp_path / "video.mp4"))
    track = sio.Track("animal1")

    frames = []
    for i in range(3):
        inst = PredictedInstance.from_numpy(
            points_data=np.array([[100.0 + i, 200.0 + i], [150.0 + i, 250.0 + i]]),
            skeleton=simple_skeleton,
            point_scores=np.array([0.9, 0.85]),
            score=0.95,
            track=track,
            tracking_score=0.88,
        )
        lf = LabeledFrame(video=video, frame_idx=i, instances=[inst])
        frames.append(lf)

    return Labels(labeled_frames=frames, tracks=[track])


@pytest.fixture
def multi_animal_labels(simple_skeleton, tmp_path):
    """Create Labels with multiple tracked animals."""
    video = Video(str(tmp_path / "video.mp4"))
    track1 = sio.Track("animal1")
    track2 = sio.Track("animal2")

    frames = []
    for i in range(3):
        inst1 = PredictedInstance.from_numpy(
            points_data=np.array([[100.0 + i, 200.0 + i], [150.0 + i, 250.0 + i]]),
            skeleton=simple_skeleton,
            point_scores=np.array([0.9, 0.85]),
            score=0.95,
            track=track1,
        )
        inst2 = PredictedInstance.from_numpy(
            points_data=np.array([[300.0 + i, 400.0 + i], [350.0 + i, 450.0 + i]]),
            skeleton=simple_skeleton,
            point_scores=np.array([0.88, 0.82]),
            score=0.92,
            track=track2,
        )
        lf = LabeledFrame(video=video, frame_idx=i, instances=[inst1, inst2])
        frames.append(lf)

    return Labels(labeled_frames=frames, tracks=[track1, track2])


@pytest.fixture
def sparse_labels(simple_skeleton, tmp_path):
    """Create Labels with sparse occupancy (some tracks missing in some frames)."""
    video = Video(str(tmp_path / "video.mp4"))
    track1 = sio.Track("animal1")
    track2 = sio.Track("animal2")
    track3 = sio.Track("spurious")  # Low occupancy track

    frames = []

    # Frame 0: all three tracks
    insts = [
        PredictedInstance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            simple_skeleton,
            np.array([0.9, 0.85]),
            0.95,
            track=track1,
        ),
        PredictedInstance.from_numpy(
            np.array([[300.0, 400.0], [350.0, 450.0]]),
            simple_skeleton,
            np.array([0.88, 0.82]),
            0.92,
            track=track2,
        ),
        PredictedInstance.from_numpy(
            np.array([[500.0, 600.0], [550.0, 650.0]]),
            simple_skeleton,
            np.array([0.5, 0.5]),
            0.5,
            track=track3,
        ),
    ]
    frames.append(LabeledFrame(video=video, frame_idx=0, instances=insts))

    # Frames 1-9: only track1 and track2
    for i in range(1, 10):
        insts = [
            PredictedInstance.from_numpy(
                np.array([[100.0 + i, 200.0 + i], [150.0 + i, 250.0 + i]]),
                simple_skeleton,
                np.array([0.9, 0.85]),
                0.95,
                track=track1,
            ),
            PredictedInstance.from_numpy(
                np.array([[300.0 + i, 400.0 + i], [350.0 + i, 450.0 + i]]),
                simple_skeleton,
                np.array([0.88, 0.82]),
                0.92,
                track=track2,
            ),
        ]
        frames.append(LabeledFrame(video=video, frame_idx=i, instances=insts))

    return Labels(labeled_frames=frames, tracks=[track1, track2, track3])


# =============================================================================
# Format Detection Tests
# =============================================================================


class TestFormatDetection:
    """Tests for Analysis HDF5 format detection."""

    def test_is_analysis_h5_file_valid(self, tmp_path):
        """Test detection of valid Analysis HDF5 file."""
        h5_path = tmp_path / "test.analysis.h5"

        # Create a minimal Analysis HDF5 file
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("track_occupancy", data=np.zeros((10, 2)))
            f.create_dataset("tracks", data=np.zeros((2, 2, 3, 10)))

        assert analysis_h5.is_analysis_h5_file(h5_path)

    def test_is_analysis_h5_file_jabs(self, tmp_path):
        """Test that JABS HDF5 files are not detected as Analysis."""
        h5_path = tmp_path / "test.h5"

        # Create a minimal JABS HDF5 file
        with h5py.File(h5_path, "w") as f:
            grp = f.create_group("poseest")
            grp.create_dataset("points", data=np.zeros((10, 12, 2)))

        assert not analysis_h5.is_analysis_h5_file(h5_path)

    def test_is_analysis_h5_file_invalid(self, tmp_path):
        """Test detection returns False for non-HDF5 files."""
        txt_path = tmp_path / "test.txt"
        txt_path.write_text("not an hdf5 file")

        assert not analysis_h5.is_analysis_h5_file(txt_path)

    def test_is_analysis_h5_file_nonexistent(self, tmp_path):
        """Test detection returns False for non-existent files."""
        assert not analysis_h5.is_analysis_h5_file(tmp_path / "nonexistent.h5")


# =============================================================================
# Write Tests
# =============================================================================


class TestWriteLabels:
    """Tests for writing Labels to Analysis HDF5."""

    def test_write_basic(self, simple_labels, tmp_path):
        """Test basic write with default options (matlab preset)."""
        h5_path = tmp_path / "output.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path)

        assert h5_path.exists()

        # Verify file structure
        with h5py.File(h5_path, "r") as f:
            assert "tracks" in f
            assert "track_occupancy" in f
            assert "point_scores" in f
            assert "instance_scores" in f
            assert "tracking_scores" in f
            assert "track_names" in f
            assert "node_names" in f
            assert "video_path" in f
            assert f.attrs["preset"] == "matlab"

    def test_write_multi_animal(self, multi_animal_labels, tmp_path):
        """Test write with multiple tracked animals."""
        h5_path = tmp_path / "multi.analysis.h5"

        analysis_h5.write_labels(multi_animal_labels, h5_path)

        with h5py.File(h5_path, "r") as f:
            track_names = [n.decode() for n in f["track_names"][:]]
            assert len(track_names) == 2
            assert "animal1" in track_names
            assert "animal2" in track_names

            # Check stored shape (matlab preset: track, xy, node, frame)
            assert f["tracks"].shape == (2, 2, 2, 3)

    def test_write_with_min_occupancy(self, sparse_labels, tmp_path):
        """Test track filtering with min_occupancy parameter."""
        h5_path = tmp_path / "filtered.analysis.h5"

        # Filter tracks with <50% occupancy
        analysis_h5.write_labels(sparse_labels, h5_path, min_occupancy=0.5)

        with h5py.File(h5_path, "r") as f:
            track_names = [n.decode() for n in f["track_names"][:]]
            assert len(track_names) == 2  # Only animal1 and animal2
            assert "spurious" not in track_names

    def test_write_standard_preset(self, simple_labels, tmp_path):
        """Test write with standard preset (Python-native ordering)."""
        h5_path = tmp_path / "standard.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, preset="standard")

        with h5py.File(h5_path, "r") as f:
            assert f.attrs["preset"] == "standard"
            # Standard: (frame, track, node, xy)
            assert f["tracks"].shape == (3, 1, 2, 2)
            dims = json.loads(f["tracks"].attrs["dims"])
            assert dims == ["frame", "track", "node", "xy"]

    def test_write_matlab_preset(self, simple_labels, tmp_path):
        """Test write with explicit matlab preset."""
        h5_path = tmp_path / "matlab.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, preset="matlab")

        with h5py.File(h5_path, "r") as f:
            assert f.attrs["preset"] == "matlab"
            # MATLAB: (track, xy, node, frame)
            assert f["tracks"].shape == (1, 2, 2, 3)
            dims = json.loads(f["tracks"].attrs["dims"])
            assert dims == ["track", "xy", "node", "frame"]

    def test_write_custom_dims(self, simple_labels, tmp_path):
        """Test write with custom explicit dimension positions."""
        h5_path = tmp_path / "custom.analysis.h5"

        # Custom ordering: (node, frame, track, xy)
        analysis_h5.write_labels(
            simple_labels,
            h5_path,
            frame_dim=1,
            track_dim=2,
            node_dim=0,
            xy_dim=3,
        )

        with h5py.File(h5_path, "r") as f:
            assert f.attrs["preset"] == "custom"
            # Custom: (node, frame, track, xy)
            assert f["tracks"].shape == (2, 3, 1, 2)
            dims = json.loads(f["tracks"].attrs["dims"])
            assert dims == ["node", "frame", "track", "xy"]

    def test_write_metadata(self, simple_labels, tmp_path):
        """Test that extended metadata is written."""
        h5_path = tmp_path / "metadata.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, save_metadata=True)

        with h5py.File(h5_path, "r") as f:
            assert f.attrs.get("format") == "analysis"
            assert f.attrs.get("sleap_io_version") == sio.__version__
            assert "skeleton_name" in f.attrs
            assert "skeleton_symmetries" in f.attrs
            assert "video_backend_metadata" in f.attrs

    def test_write_no_metadata(self, simple_labels, tmp_path):
        """Test write without extended metadata."""
        h5_path = tmp_path / "no_metadata.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, save_metadata=False)

        with h5py.File(h5_path, "r") as f:
            # format and preset are always written
            assert f.attrs.get("format") == "analysis"
            assert f.attrs.get("preset") == "matlab"
            # But skeleton_name is only in extended metadata
            assert "skeleton_name" not in f.attrs

    def test_write_dimension_attributes_matlab(self, simple_labels, tmp_path):
        """Test that dimension names are stored correctly for matlab preset."""
        h5_path = tmp_path / "dims_matlab.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, preset="matlab")

        with h5py.File(h5_path, "r") as f:
            # Check dimension attributes (matlab order: track first)
            assert json.loads(f["tracks"].attrs["dims"]) == [
                "track",
                "xy",
                "node",
                "frame",
            ]
            # For 2D arrays, track comes first EXCEPT for track_occupancy.
            # track_occupancy is stored as (frame, track) to match SLEAP's original
            # behavior - this is a quirk in the original implementation that we
            # preserve for MATLAB compatibility.
            assert json.loads(f["track_occupancy"].attrs["dims"]) == ["frame", "track"]
            assert json.loads(f["point_scores"].attrs["dims"]) == [
                "track",
                "node",
                "frame",
            ]
            assert json.loads(f["instance_scores"].attrs["dims"]) == ["track", "frame"]

    def test_write_matlab_shapes_match_sleap(self, multi_animal_labels, tmp_path):
        """Test that matlab preset produces shapes exactly matching SLEAP reference.

        The SLEAP Analysis HDF5 format stores arrays in specific shapes for MATLAB
        column-major compatibility. This test verifies our output matches SLEAP's
        write_tracking_h5.py output exactly.

        Reference shapes (from SLEAP's write_tracking_h5.py after transpose):
        - tracks:           (tracks, 2, nodes, frames)
        - track_occupancy:  (frames, tracks)  <- note: different from other 2D!
        - point_scores:     (tracks, nodes, frames)
        - instance_scores:  (tracks, frames)
        - tracking_scores:  (tracks, frames)
        """
        h5_path = tmp_path / "sleap_compat.analysis.h5"
        analysis_h5.write_labels(multi_animal_labels, h5_path, preset="matlab")

        # Expected dimensions: 3 frames, 2 tracks, 2 nodes
        n_frames, n_tracks, n_nodes = 3, 2, 2

        with h5py.File(h5_path, "r") as f:
            # Verify shapes match SLEAP reference exactly
            assert f["tracks"].shape == (n_tracks, 2, n_nodes, n_frames)
            assert f["track_occupancy"].shape == (n_frames, n_tracks)  # SLEAP quirk!
            assert f["point_scores"].shape == (n_tracks, n_nodes, n_frames)
            assert f["instance_scores"].shape == (n_tracks, n_frames)
            assert f["tracking_scores"].shape == (n_tracks, n_frames)

    def test_write_dimension_attributes_standard(self, simple_labels, tmp_path):
        """Test dimension names for standard preset."""
        h5_path = tmp_path / "dims_standard.analysis.h5"

        analysis_h5.write_labels(simple_labels, h5_path, preset="standard")

        with h5py.File(h5_path, "r") as f:
            # Check dimension attributes (standard order)
            assert json.loads(f["tracks"].attrs["dims"]) == [
                "frame",
                "track",
                "node",
                "xy",
            ]
            assert json.loads(f["track_occupancy"].attrs["dims"]) == ["frame", "track"]
            assert json.loads(f["point_scores"].attrs["dims"]) == [
                "frame",
                "track",
                "node",
            ]
            assert json.loads(f["instance_scores"].attrs["dims"]) == ["frame", "track"]

    def test_write_labels_path(self, simple_labels, tmp_path):
        """Test that labels_path is stored correctly."""
        h5_path = tmp_path / "with_path.analysis.h5"
        source_path = "/path/to/source.slp"

        analysis_h5.write_labels(simple_labels, h5_path, labels_path=source_path)

        with h5py.File(h5_path, "r") as f:
            assert f["labels_path"][()].decode() == source_path

    def test_write_with_symmetries(self, complex_skeleton, tmp_path):
        """Test write with skeleton symmetries."""
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")

        inst = PredictedInstance.from_numpy(
            np.array([[10, 20], [30, 40], [50, 60], [70, 80]]),
            complex_skeleton,
            np.array([0.9, 0.85, 0.88, 0.92]),
            0.95,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        h5_path = tmp_path / "symmetries.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        with h5py.File(h5_path, "r") as f:
            symmetries = json.loads(f.attrs["skeleton_symmetries"])
            assert len(symmetries) == 1
            assert set(symmetries[0]) == {"left_ear", "right_ear"}

    def test_write_preset_and_dims_mutually_exclusive(self, simple_labels, tmp_path):
        """Test that preset and explicit dims cannot be used together."""
        h5_path = tmp_path / "error.analysis.h5"

        with pytest.raises(ValueError, match="Cannot specify both"):
            analysis_h5.write_labels(
                simple_labels,
                h5_path,
                preset="matlab",
                frame_dim=0,
                track_dim=1,
                node_dim=2,
                xy_dim=3,
            )

    def test_write_incomplete_explicit_dims(self, simple_labels, tmp_path):
        """Test that incomplete explicit dims raises error."""
        h5_path = tmp_path / "error.analysis.h5"

        with pytest.raises(ValueError, match="all four must be specified"):
            analysis_h5.write_labels(
                simple_labels,
                h5_path,
                frame_dim=0,
                track_dim=1,
                # Missing node_dim and xy_dim
            )

    def test_write_invalid_explicit_dims(self, simple_labels, tmp_path):
        """Test that invalid explicit dims raises error."""
        h5_path = tmp_path / "error.analysis.h5"

        with pytest.raises(ValueError, match="permutation of"):
            analysis_h5.write_labels(
                simple_labels,
                h5_path,
                frame_dim=0,
                track_dim=0,  # Duplicate!
                node_dim=2,
                xy_dim=3,
            )

    def test_write_spans_full_video(self, slp_real_data, tmp_path):
        """Test that output spans the full video length, not just labeled frames."""
        labels = sio.load_slp(slp_real_data)
        video = labels.videos[0]
        video_length = len(video)
        last_labeled = max(lf.frame_idx for lf in labels.find(video))
        assert video_length > last_labeled + 1, "Fixture must have a gap"

        h5_path = tmp_path / "output.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        with h5py.File(h5_path, "r") as f:
            # matlab preset: (track, xy, node, frame)
            assert f["tracks"].shape[-1] == video_length

            tracks_data = f["tracks"][:]
            # Frames beyond last labeled frame should be NaN
            assert np.all(np.isnan(tracks_data[:, :, :, last_labeled + 1 :]))

    def test_write_spans_full_video_all_frames_false(self, slp_real_data, tmp_path):
        """Test all_frames=False still extends to end of video."""
        labels = sio.load_slp(slp_real_data)
        video = labels.videos[0]
        video_length = len(video)
        first_labeled = min(lf.frame_idx for lf in labels.find(video))

        h5_path = tmp_path / "output.analysis.h5"
        analysis_h5.write_labels(labels, h5_path, all_frames=False)

        with h5py.File(h5_path, "r") as f:
            # Frame dim should span from first_labeled to end of video
            expected_frames = video_length - first_labeled
            assert f["tracks"].shape[-1] == expected_frames


# =============================================================================
# Read Tests
# =============================================================================


class TestReadLabels:
    """Tests for reading Analysis HDF5 files."""

    def test_read_basic(self, simple_labels, tmp_path):
        """Test basic read from written file."""
        h5_path = tmp_path / "test.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert len(loaded) == 3
        assert len(loaded.tracks) == 1
        assert loaded.tracks[0].name == "animal1"

    def test_read_multi_animal(self, multi_animal_labels, tmp_path):
        """Test read with multiple animals."""
        h5_path = tmp_path / "multi.analysis.h5"
        analysis_h5.write_labels(multi_animal_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert len(loaded) == 3
        assert len(loaded.tracks) == 2
        track_names = [t.name for t in loaded.tracks]
        assert "animal1" in track_names
        assert "animal2" in track_names

    def test_read_skeleton(self, simple_labels, tmp_path):
        """Test skeleton is reconstructed correctly."""
        h5_path = tmp_path / "skel.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert len(loaded.skeletons) == 1
        skel = loaded.skeleton
        assert len(skel.nodes) == 2
        assert skel.node_names == ["head", "tail"]
        assert len(skel.edges) == 1
        assert skel.name == "simple"

    def test_read_skeleton_symmetries(self, complex_skeleton, tmp_path):
        """Test skeleton symmetries are reconstructed."""
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")

        inst = PredictedInstance.from_numpy(
            np.array([[10, 20], [30, 40], [50, 60], [70, 80]]),
            complex_skeleton,
            np.array([0.9, 0.85, 0.88, 0.92]),
            0.95,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        h5_path = tmp_path / "symmetries.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert len(loaded.skeleton.symmetries) == 1

    def test_read_with_custom_video(self, simple_labels, tmp_path):
        """Test reading with custom video path."""
        h5_path = tmp_path / "test.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        custom_video = str(tmp_path / "custom_video.mp4")
        loaded = analysis_h5.read_labels(h5_path, video=custom_video)

        assert loaded.video.filename == custom_video

    def test_read_with_video_object(self, simple_labels, tmp_path):
        """Test reading with Video object."""
        h5_path = tmp_path / "test.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        custom_video = Video(str(tmp_path / "custom_video.mp4"))
        loaded = analysis_h5.read_labels(h5_path, video=custom_video)

        assert loaded.video.filename == custom_video.filename

    def test_read_point_scores(self, simple_labels, tmp_path):
        """Test point scores are loaded correctly."""
        h5_path = tmp_path / "scores.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        inst = loaded[0].instances[0]
        assert isinstance(inst, PredictedInstance)
        assert inst.score is not None
        assert inst.points["score"][0] is not None

    def test_read_tracking_scores(self, simple_labels, tmp_path):
        """Test tracking scores are loaded correctly."""
        h5_path = tmp_path / "tracking.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        inst = loaded[0].instances[0]
        assert isinstance(inst, PredictedInstance)
        assert inst.tracking_score is not None


# =============================================================================
# Round-Trip Tests
# =============================================================================


class TestRoundTrip:
    """Tests for round-trip consistency."""

    def test_round_trip_points_matlab(self, simple_labels, tmp_path):
        """Test that point coordinates survive round-trip with matlab preset."""
        h5_path = tmp_path / "roundtrip_matlab.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path, preset="matlab")

        loaded = analysis_h5.read_labels(h5_path)

        # Compare first instance points
        orig_pts = simple_labels[0].instances[0].numpy()
        loaded_pts = loaded[0].instances[0].numpy()

        np.testing.assert_allclose(orig_pts, loaded_pts)

    def test_round_trip_points_standard(self, simple_labels, tmp_path):
        """Test that point coordinates survive round-trip with standard preset."""
        h5_path = tmp_path / "roundtrip_standard.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path, preset="standard")

        loaded = analysis_h5.read_labels(h5_path)

        # Compare first instance points
        orig_pts = simple_labels[0].instances[0].numpy()
        loaded_pts = loaded[0].instances[0].numpy()

        np.testing.assert_allclose(orig_pts, loaded_pts)

        # Verify all frames are loaded correctly
        assert len(loaded) == len(simple_labels)

    def test_round_trip_custom_dims(self, simple_labels, tmp_path):
        """Test round-trip with custom dimension ordering."""
        h5_path = tmp_path / "roundtrip_custom.analysis.h5"
        analysis_h5.write_labels(
            simple_labels,
            h5_path,
            frame_dim=2,
            track_dim=0,
            node_dim=3,
            xy_dim=1,
        )

        loaded = analysis_h5.read_labels(h5_path)

        # Compare first instance points
        orig_pts = simple_labels[0].instances[0].numpy()
        loaded_pts = loaded[0].instances[0].numpy()

        np.testing.assert_allclose(orig_pts, loaded_pts)

    def test_round_trip_multi_animal(self, multi_animal_labels, tmp_path):
        """Test round-trip with multiple animals."""
        h5_path = tmp_path / "roundtrip_multi.analysis.h5"
        analysis_h5.write_labels(multi_animal_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert len(loaded) == len(multi_animal_labels)
        assert len(loaded.tracks) == len(multi_animal_labels.tracks)

        # Compare points for all instances in first frame
        for i in range(len(multi_animal_labels[0].instances)):
            orig_pts = multi_animal_labels[0].instances[i].numpy()
            loaded_pts = loaded[0].instances[i].numpy()
            np.testing.assert_allclose(orig_pts, loaded_pts)

    def test_round_trip_provenance(self, simple_labels, tmp_path):
        """Test provenance survives round-trip."""
        simple_labels.provenance["source"] = "test"
        simple_labels.provenance["version"] = "1.0"

        h5_path = tmp_path / "provenance.analysis.h5"
        analysis_h5.write_labels(simple_labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)

        assert loaded.provenance.get("source") == "test"
        assert loaded.provenance.get("version") == "1.0"


# =============================================================================
# Integration Tests with Main API
# =============================================================================


class TestMainAPI:
    """Tests for main API integration."""

    def test_sio_save_load(self, simple_labels, tmp_path):
        """Test using sio.save_analysis_h5 and sio.load_analysis_h5."""
        h5_path = tmp_path / "api_test.analysis.h5"

        sio.save_analysis_h5(simple_labels, str(h5_path))
        loaded = sio.load_analysis_h5(str(h5_path))

        assert len(loaded) == len(simple_labels)

    def test_sio_save_with_preset(self, simple_labels, tmp_path):
        """Test sio.save_analysis_h5 with preset parameter."""
        h5_path = tmp_path / "api_preset.analysis.h5"

        sio.save_analysis_h5(simple_labels, str(h5_path), preset="standard")
        loaded = sio.load_analysis_h5(str(h5_path))

        assert len(loaded) == len(simple_labels)

        with h5py.File(h5_path, "r") as f:
            assert f.attrs["preset"] == "standard"

    def test_load_file_detection(self, simple_labels, tmp_path):
        """Test that load_file correctly detects Analysis HDF5."""
        h5_path = tmp_path / "detect.h5"
        sio.save_analysis_h5(simple_labels, str(h5_path))

        # load_file should auto-detect Analysis HDF5
        loaded = sio.load_file(str(h5_path))

        assert len(loaded) == len(simple_labels)

    def test_save_file_h5_extension(self, simple_labels, tmp_path):
        """Test save_file with .h5 extension uses analysis_h5 by default."""
        h5_path = tmp_path / "savefile.h5"

        sio.save_file(simple_labels, str(h5_path))

        # Verify it was saved as Analysis HDF5
        assert analysis_h5.is_analysis_h5_file(h5_path)

    def test_save_file_explicit_format(self, simple_labels, tmp_path):
        """Test save_file with explicit format."""
        h5_path = tmp_path / "explicit.h5"

        sio.save_file(simple_labels, str(h5_path), format="analysis_h5")

        assert analysis_h5.is_analysis_h5_file(h5_path)


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_labels(self, simple_skeleton, tmp_path):
        """Test handling of empty Labels."""
        video = Video(str(tmp_path / "video.mp4"))
        labels = Labels(videos=[video], skeletons=[simple_skeleton])

        h5_path = tmp_path / "empty.analysis.h5"

        with pytest.raises(ValueError, match="No labeled frames"):
            analysis_h5.write_labels(labels, h5_path)

    def test_single_frame(self, simple_skeleton, tmp_path):
        """Test with single frame."""
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")

        inst = PredictedInstance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            simple_skeleton,
            np.array([0.9, 0.85]),
            0.95,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=5, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        h5_path = tmp_path / "single.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded) == 1

    def test_no_skeleton_edges(self, tmp_path):
        """Test with skeleton that has no edges."""
        skeleton = Skeleton(nodes=["point1", "point2"], edges=[], name="noedges")
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")

        inst = PredictedInstance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            skeleton,
            np.array([0.9, 0.85]),
            0.95,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        h5_path = tmp_path / "noedges.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded.skeleton.edges) == 0

    def test_video_index_selection(self, simple_skeleton, tmp_path):
        """Test selecting video by index."""
        video1 = Video(str(tmp_path / "video1.mp4"))
        video2 = Video(str(tmp_path / "video2.mp4"))
        track = sio.Track("animal1")

        frames = []
        for i, video in enumerate([video1, video2]):
            inst = PredictedInstance.from_numpy(
                np.array([[100.0 + i * 100, 200.0], [150.0 + i * 100, 250.0]]),
                simple_skeleton,
                np.array([0.9, 0.85]),
                0.95,
                track=track,
            )
            lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
            frames.append(lf)

        labels = Labels(labeled_frames=frames, tracks=[track])

        h5_path = tmp_path / "video_idx.analysis.h5"
        analysis_h5.write_labels(labels, h5_path, video=1)

        with h5py.File(h5_path, "r") as f:
            assert "video2.mp4" in f["video_path"][()].decode()

    def test_invalid_preset(self, simple_labels, tmp_path):
        """Test that invalid preset raises ValueError."""
        h5_path = tmp_path / "invalid_preset.analysis.h5"

        with pytest.raises(ValueError, match="Unknown preset"):
            analysis_h5.write_labels(simple_labels, h5_path, preset="invalid")

    def test_legacy_file_without_dims(self, simple_skeleton, tmp_path):
        """Test reading legacy file without dims attributes (transpose=True)."""
        h5_path = tmp_path / "legacy.analysis.h5"

        # Create a legacy-style HDF5 file (without dims attributes)
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")
        inst = PredictedInstance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            simple_skeleton,
            np.array([0.9, 0.85]),
            0.95,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        # Write using current method
        analysis_h5.write_labels(labels, h5_path)

        # Remove dims attributes to simulate legacy file
        with h5py.File(h5_path, "r+") as f:
            for ds_name in [
                "tracks",
                "track_occupancy",
                "point_scores",
                "instance_scores",
                "tracking_scores",
            ]:
                if "dims" in f[ds_name].attrs:
                    del f[ds_name].attrs["dims"]
            # Set legacy transpose attribute instead of preset
            del f.attrs["preset"]
            f.attrs["transpose"] = True

        # Should still be able to read
        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded) == 1

    def test_legacy_file_transpose_false(self, simple_skeleton, tmp_path):
        """Test reading legacy file with transpose=False."""
        h5_path = tmp_path / "legacy_notranspose.analysis.h5"

        # Create legacy file with transpose=False format
        # Legacy shape was (frame, node, xy, track) for tracks
        with h5py.File(h5_path, "w") as f:
            # Store in legacy shape (frame, node, xy, track)
            tracks_data = np.array([[[[100.0], [150.0]], [[200.0], [250.0]]]])
            # Shape: (1, 2, 2, 1) = (frames, nodes, xy, tracks)
            f.create_dataset("tracks", data=tracks_data, compression="gzip")
            f.create_dataset("track_occupancy", data=np.array([[1]]))
            f.create_dataset("point_scores", data=np.array([[[0.9], [0.85]]]))
            f.create_dataset("instance_scores", data=np.array([[0.95]]))
            f.create_dataset("tracking_scores", data=np.array([[np.nan]]))
            f.create_dataset("track_names", data=[b"animal1"])
            f.create_dataset("node_names", data=[b"head", b"tail"])
            f.create_dataset("edge_names", data=[(b"head", b"tail")])
            f.create_dataset("edge_inds", data=[[0, 1]])
            f.create_dataset("video_path", data=str(tmp_path / "video.mp4"))
            f.create_dataset("provenance", data="{}")
            f.attrs["transpose"] = False
            f.attrs["format"] = "analysis"

        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded) == 1

    def test_user_instances(self, simple_skeleton, tmp_path):
        """Test handling of user (non-predicted) instances."""
        video = Video(str(tmp_path / "video.mp4"))
        track = sio.Track("animal1")

        # Create user instance (not PredictedInstance)
        user_inst = Instance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            simple_skeleton,
            track=track,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[user_inst])
        labels = Labels(labeled_frames=[lf], tracks=[track])

        h5_path = tmp_path / "user_instances.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded) == 1
        # Points should be preserved
        np.testing.assert_allclose(
            loaded[0].instances[0].numpy()[:, :2],  # x, y only
            user_inst.numpy()[:, :2],
        )

    def test_untracked_labels(self, simple_skeleton, tmp_path):
        """Test labels without tracks (single instance case)."""
        video = Video(str(tmp_path / "video.mp4"))

        # Create instance without track
        inst = PredictedInstance.from_numpy(
            np.array([[100.0, 200.0], [150.0, 250.0]]),
            simple_skeleton,
            np.array([0.9, 0.85]),
            0.95,
            track=None,
        )
        lf = LabeledFrame(video=video, frame_idx=0, instances=[inst])
        labels = Labels(labeled_frames=[lf], tracks=[])

        h5_path = tmp_path / "untracked.analysis.h5"
        analysis_h5.write_labels(labels, h5_path)

        loaded = analysis_h5.read_labels(h5_path)
        assert len(loaded) == 1
        # Points should be preserved even for untracked instances
        np.testing.assert_allclose(
            loaded[0].instances[0].numpy(),
            inst.numpy(),
        )

    def test_untracked_single_instance_track_count(self, simple_skeleton, tmp_path):
        """A single-instance untracked project exports exactly one track."""
        video = Video(str(tmp_path / "video.mp4"))

        lfs = []
        for i in range(3):
            inst = PredictedInstance.from_numpy(
                np.array([[100.0 + i, 200.0 + i], [150.0 + i, 250.0 + i]]),
                simple_skeleton,
                np.array([0.9, 0.85]),
                0.95,
                track=None,
            )
            lfs.append(LabeledFrame(video=video, frame_idx=i, instances=[inst]))
        labels = Labels(labeled_frames=lfs, tracks=[])

        h5_path = tmp_path / "untracked_single.analysis.h5"
        analysis_h5.write_labels(labels, h5_path, preset="standard")

        with h5py.File(h5_path, "r") as f:
            # Standard preset: (frame, track, node, xy).
            assert f["tracks"].shape == (3, 1, 2, 2)
            assert [n.decode() for n in f["track_names"][:]] == ["track_0"]

    def test_untracked_multi_animal_keeps_all_instances(
        self, simple_skeleton, tmp_path
    ):
        """Untracked multi-animal export keeps every instance (issue #430).

        Before the fix, an untracked 2-animal project collapsed to a single
        track slot, silently dropping the second instance of every frame.
        """
        video = Video(str(tmp_path / "video.mp4"))

        lfs = []
        for i in range(5):
            inst1 = PredictedInstance.from_numpy(
                np.array([[10.0 + i, 20.0 + i], [30.0 + i, 40.0 + i]]),
                simple_skeleton,
                np.array([0.9, 0.85]),
                0.95,
                track=None,
            )
            inst2 = PredictedInstance.from_numpy(
                np.array([[100.0 + i, 200.0 + i], [300.0 + i, 400.0 + i]]),
                simple_skeleton,
                np.array([0.8, 0.75]),
                0.9,
                track=None,
            )
            lfs.append(LabeledFrame(video=video, frame_idx=i, instances=[inst1, inst2]))
        labels = Labels(labeled_frames=lfs, tracks=[])

        for preset, expected_shape in [
            ("matlab", (2, 2, 2, 5)),  # (track, xy, node, frame)
            ("standard", (5, 2, 2, 2)),  # (frame, track, node, xy)
        ]:
            h5_path = tmp_path / f"untracked_multi_{preset}.analysis.h5"
            analysis_h5.write_labels(labels, h5_path, preset=preset)

            with h5py.File(h5_path, "r") as f:
                assert f["tracks"].shape == expected_shape
                assert [n.decode() for n in f["track_names"][:]] == [
                    "track_0",
                    "track_1",
                ]

            # Round-trip: both instances of every frame survive.
            loaded = analysis_h5.read_labels(h5_path)
            assert len(loaded) == 5
            for i in range(5):
                assert len(loaded[i].instances) == 2
                np.testing.assert_allclose(
                    loaded[i].instances[0].numpy(), lfs[i].instances[0].numpy()
                )
                np.testing.assert_allclose(
                    loaded[i].instances[1].numpy(), lfs[i].instances[1].numpy()
                )


# =============================================================================
# Integration with Real Data
# =============================================================================


class TestRealData:
    """Tests using real test fixtures."""

    def test_centered_pair_roundtrip(self, centered_pair, tmp_path):
        """Test round-trip with centered_pair_predictions.slp fixture."""
        labels = sio.load_slp(centered_pair)

        h5_path = tmp_path / "centered_pair.analysis.h5"
        sio.save_analysis_h5(labels, str(h5_path))

        loaded = sio.load_analysis_h5(str(h5_path))

        # Verify structure
        assert len(loaded) == len(labels)
        assert len(loaded.skeleton.nodes) == len(labels.skeleton.nodes)

    def test_centered_pair_with_filtering(self, centered_pair, tmp_path):
        """Test track filtering with real data."""
        labels = sio.load_slp(centered_pair)

        h5_path_all = tmp_path / "all_tracks.analysis.h5"
        h5_path_filtered = tmp_path / "filtered.analysis.h5"

        sio.save_analysis_h5(labels, str(h5_path_all), min_occupancy=0.0)
        sio.save_analysis_h5(labels, str(h5_path_filtered), min_occupancy=0.5)

        # Filtered file should be smaller
        assert h5_path_filtered.stat().st_size < h5_path_all.stat().st_size

    def test_centered_pair_standard_preset(self, centered_pair, tmp_path):
        """Test standard preset with real data."""
        labels = sio.load_slp(centered_pair)

        h5_path = tmp_path / "centered_pair_standard.analysis.h5"
        sio.save_analysis_h5(labels, str(h5_path), preset="standard")

        loaded = sio.load_analysis_h5(str(h5_path))

        # Verify structure
        assert len(loaded) == len(labels)


def test_write_point_labeled(tmp_path):
    """`point_labeled` marks labeled points and is ordered like `point_scores`."""
    skeleton = Skeleton(["a", "b", "c"])
    video = Video(filename="test.mp4", backend_metadata={"shape": (3, 10, 10, 1)})
    inst = Instance.from_numpy(
        np.array([[1.0, 2.0], [np.nan, np.nan], [np.nan, np.nan]]),
        skeleton=skeleton,
        labeled=[True, True, False],
    )
    labels = Labels(
        labeled_frames=[LabeledFrame(video=video, frame_idx=1, instances=[inst])],
        skeletons=[skeleton],
        videos=[video],
    )

    path = tmp_path / "labeled.analysis.h5"
    analysis_h5.write_labels(labels, path, preset="standard")
    with h5py.File(path, "r") as f:
        point_labeled = f["point_labeled"][:]
        assert json.loads(f["point_labeled"].attrs["dims"]) == [
            "frame",
            "track",
            "node",
        ]
    assert point_labeled.dtype == np.uint8
    assert point_labeled.shape == (3, 1, 3)
    np.testing.assert_array_equal(point_labeled[1, 0], [1, 1, 0])
    assert not point_labeled[[0, 2]].any()  # frames without an instance

    analysis_h5.write_labels(labels, path)  # matlab preset: (track, node, frame)
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["point_labeled"][0, :, 1], [1, 1, 0])

    # Reading restores labeled/visible/point_states; hidden/unlabeled stay NaN.
    loaded = analysis_h5.read_labels(path)
    loaded_inst = loaded[0].instances[0]
    assert np.isnan(loaded_inst.numpy()[1:]).all()
    np.testing.assert_array_equal(loaded_inst.points["visible"], [True, False, False])
    np.testing.assert_array_equal(loaded_inst.points["labeled"], [True, True, False])
    np.testing.assert_array_equal(
        loaded_inst.point_states,
        [
            sio.PointState.VISIBLE,
            sio.PointState.ABSENT,
            sio.PointState.UNLABELED,
        ],
    )


def test_write_labels_holds_no_url_credentials(tmp_path, saved_bytes_without):
    """Paths, provenance and backend metadata can all quote a URL."""
    url = "https://x.test/v.mp4?token=SECRET"
    video = Video(
        filename=url,
        open_backend=False,
        backend_metadata={"shape": (10, 4, 4, 1), "filename": url},
    )
    skeleton = Skeleton(["a", "b"])
    instance = Instance.from_numpy(np.ones((2, 2)), skeleton=skeleton)
    labels = Labels(
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[instance])],
        videos=[video],
        skeletons=[skeleton],
        provenance={"filename": "https://x.test/labels.slp?token=SECRET"},
    )
    path = tmp_path / "a.h5"

    sio.save_analysis_h5(
        labels, str(path), labels_path="https://x.test/labels.slp?token=SECRET"
    )

    saved_bytes_without(path)
    with h5py.File(path, "r") as f:
        assert f["video_path"][()].decode() == "https://x.test/v.mp4?token=***"
        assert f["labels_path"][()].decode() == "https://x.test/labels.slp?token=***"
        assert json.loads(f["provenance"][()])["filename"].endswith("?token=***")
        metadata = json.loads(f.attrs["video_backend_metadata"])
        assert metadata["filename"] == "https://x.test/v.mp4?token=***"
    assert video.filename == url
    assert labels.provenance["filename"].endswith("?token=SECRET")


def test_write_labels_keeps_a_local_path_as_it_is(tmp_path, slp_minimal):
    """With nothing to mask, nothing moves."""
    labels = sio.load_slp(slp_minimal, open_videos=False)
    path = tmp_path / "a.h5"
    sio.save_analysis_h5(labels, str(path), labels_path="/data/run=1/labels.slp")
    with h5py.File(path, "r") as f:
        assert f["video_path"][()].decode() == labels.video.filename
        assert f["labels_path"][()].decode() == "/data/run=1/labels.slp"
        assert json.loads(f["provenance"][()]) == dict(labels.provenance)


# =============================================================================
# SLP 3.0 Bridge Format Tests
# =============================================================================


def _assert_no_compound_datasets(h5_path):
    """Assert that no dataset anywhere in the HDF5 file uses a compound dtype."""
    with h5py.File(h5_path, "r") as f:

        def _check(name, obj):
            if isinstance(obj, h5py.Dataset):
                assert obj.dtype.names is None, f"Compound dataset found at /{name}"

        f.visititems(_check)


class TestPointStatesAndOccluded:
    """Tests for point_states, include_occluded, verified, and predicted flags."""

    @pytest.mark.parametrize("preset", ["matlab", "standard"])
    def test_point_states_and_include_occluded_roundtrip(self, preset, tmp_path):
        """All 4 PointState values round-trip accurately with include_occluded."""
        skel = Skeleton(["vis", "occ", "abs", "unlab"])
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (3, 100, 100, 1)}
        )
        track = sio.Track("t0")

        inst = Instance.from_numpy(
            np.array(
                [
                    [10.0, 20.0],
                    [30.5, 40.5],
                    [np.nan, np.nan],
                    [np.nan, np.nan],
                ]
            ),
            skeleton=skel,
            track=track,
            visible=[True, False, False, False],
            labeled=[True, True, True, False],
            verified=[True, False, True, False],
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=1, instances=[inst])],
            tracks=[track],
        )

        # 1) Default include_occluded=False masks OCCLUDED xy to NaN in tracks
        p_default = tmp_path / f"default_{preset}.h5"
        analysis_h5.write_labels(labels, p_default, preset=preset)
        with h5py.File(p_default, "r") as f:
            assert bool(f["tracks"].attrs["include_occluded"]) is False
            assert json.loads(f["point_states"].attrs["state_names"]) == [
                "unlabeled",
                "occluded",
                "visible",
                "absent",
            ]
            assert f["point_states"].dtype == np.int8
            assert "point_verified" in f
            if preset == "standard":
                np.testing.assert_array_equal(
                    f["point_states"][1, 0],
                    [
                        sio.PointState.VISIBLE,
                        sio.PointState.OCCLUDED,
                        sio.PointState.ABSENT,
                        sio.PointState.UNLABELED,
                    ],
                )
                assert np.all(np.isnan(f["tracks"][1, 0, 1]))
                np.testing.assert_array_equal(f["point_verified"][1, 0], [1, 0, 1, 0])
                assert f["instance_is_predicted"][1, 0] == 0

        loaded_default = analysis_h5.read_labels(p_default)
        li_def = loaded_default[0].instances[0]
        assert type(li_def) is Instance
        np.testing.assert_allclose(li_def.points["xy"][0], [10.0, 20.0])
        assert np.all(np.isnan(li_def.points["xy"][1]))
        np.testing.assert_array_equal(
            li_def.points["visible"], [True, False, False, False]
        )
        np.testing.assert_array_equal(
            li_def.points["labeled"], [True, True, True, False]
        )
        np.testing.assert_array_equal(
            li_def.points["verified"], [True, False, True, False]
        )

        # 2) include_occluded=True keeps OCCLUDED xy and round-trips all 4 states
        p_occ = tmp_path / f"occ_{preset}.h5"
        analysis_h5.write_labels(labels, p_occ, preset=preset, include_occluded=True)
        with h5py.File(p_occ, "r") as f:
            assert bool(f["tracks"].attrs["include_occluded"]) is True
            if preset == "standard":
                np.testing.assert_allclose(f["tracks"][1, 0, 1], [30.5, 40.5])
                assert np.all(np.isnan(f["tracks"][1, 0, 2]))
                assert np.all(np.isnan(f["tracks"][1, 0, 3]))

        loaded_occ = analysis_h5.read_labels(p_occ)
        li_occ = loaded_occ[0].instances[0]
        assert type(li_occ) is Instance
        np.testing.assert_allclose(li_occ.points["xy"][0], [10.0, 20.0])
        np.testing.assert_allclose(li_occ.points["xy"][1], [30.5, 40.5])
        assert np.all(np.isnan(li_occ.points["xy"][2:]))
        np.testing.assert_array_equal(
            li_occ.point_states,
            [
                sio.PointState.VISIBLE,
                sio.PointState.OCCLUDED,
                sio.PointState.ABSENT,
                sio.PointState.UNLABELED,
            ],
        )
        np.testing.assert_array_equal(
            li_occ.points["verified"], [True, False, True, False]
        )

    def test_point_verified_presence_guarded(self, simple_labels, tmp_path):
        """point_verified is omitted when no point has verified=True."""
        p = tmp_path / "no_verified.h5"
        analysis_h5.write_labels(simple_labels, p)
        with h5py.File(p, "r") as f:
            assert "point_verified" not in f

    def test_all_nan_occupied_instance_roundtrips(self, tmp_path):
        """Empty all-NaN instances with track_occupancy==1 survive round-trip."""
        skel = Skeleton(["a", "b"])
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (2, 10, 10, 1)}
        )
        track = sio.Track("t0")
        inst = Instance.from_numpy(
            np.full((2, 2), np.nan),
            skeleton=skel,
            track=track,
            visible=[False, False],
            labeled=[True, False],
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[inst])],
            tracks=[track],
        )
        p = tmp_path / "all_nan_inst.h5"
        analysis_h5.write_labels(labels, p, preset="standard")
        loaded = analysis_h5.read_labels(p)
        assert len(loaded) == 1
        assert len(loaded[0].instances) == 1
        li = loaded[0].instances[0]
        assert type(li) is Instance
        np.testing.assert_array_equal(
            li.point_states, [sio.PointState.ABSENT, sio.PointState.UNLABELED]
        )

    def test_mixed_user_and_predicted_instances_roundtrip(
        self, simple_skeleton, tmp_path
    ):
        """instance_is_predicted restores exact Instance vs PredictedInstance types."""
        video = Video(str(tmp_path / "v.mp4"))
        t1 = sio.Track("user_track")
        t2 = sio.Track("pred_track")
        u_inst = Instance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]),
            simple_skeleton,
            track=t1,
            tracking_score=0.77,
        )
        p_inst = PredictedInstance.from_numpy(
            np.array([[50.0, 60.0], [70.0, 80.0]]),
            simple_skeleton,
            point_scores=np.array([0.91, 0.82]),
            score=0.87,
            track=t2,
            tracking_score=0.93,
        )
        labels = Labels(
            labeled_frames=[
                LabeledFrame(video=video, frame_idx=0, instances=[u_inst, p_inst])
            ],
            tracks=[t1, t2],
        )
        p = tmp_path / "mixed_types.h5"
        analysis_h5.write_labels(labels, p, preset="standard")
        loaded = analysis_h5.read_labels(p)
        by_track = {inst.track.name: inst for inst in loaded[0].instances}
        assert type(by_track["user_track"]) is Instance
        assert by_track["user_track"].tracking_score == pytest.approx(0.77)
        assert type(by_track["pred_track"]) is PredictedInstance
        assert by_track["pred_track"].score == pytest.approx(0.87)
        assert by_track["pred_track"].tracking_score == pytest.approx(0.93)
        np.testing.assert_allclose(by_track["pred_track"].points["score"], [0.91, 0.82])

    def test_legacy_file_without_instance_is_predicted_defaults_to_predicted(
        self, simple_labels, tmp_path
    ):
        """Legacy files lacking instance_is_predicted load as PredictedInstance."""
        p = tmp_path / "legacy_pred.h5"
        analysis_h5.write_labels(simple_labels, p)
        with h5py.File(p, "r+") as f:
            del f["instance_is_predicted"]
            del f["point_states"]
        loaded = analysis_h5.read_labels(p)
        assert all(type(i) is PredictedInstance for i in loaded[0].instances)

    def test_point_labeled_fallback_without_point_states(self, tmp_path):
        """Files with point_labeled but no point_states still restore labeled flags."""
        skel = Skeleton(["a", "b", "c"])
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (1, 10, 10, 1)}
        )
        inst = Instance.from_numpy(
            np.array([[1.0, 2.0], [np.nan, np.nan], [np.nan, np.nan]]),
            skeleton=skel,
            labeled=[True, True, False],
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[inst])]
        )
        p = tmp_path / "labeled_only.h5"
        analysis_h5.write_labels(labels, p, preset="standard")
        with h5py.File(p, "r+") as f:
            del f["point_states"]
        loaded = analysis_h5.read_labels(p)
        np.testing.assert_array_equal(
            loaded[0].instances[0].points["labeled"], [True, True, False]
        )


class TestFrameRangeAndOptions:
    """Tests for first_frame, start_frame, end_frame, include_scores, save_file."""

    def test_first_frame_roundtrip_all_frames_false(self, simple_skeleton, tmp_path):
        """all_frames=False stores first_frame and restores exact frame indices."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (20, 10, 10, 1)}
        )
        track = sio.Track("t0")
        lfs = [
            LabeledFrame(
                video=video,
                frame_idx=fidx,
                instances=[
                    PredictedInstance.from_numpy(
                        np.array([[float(fidx), 1.0], [2.0, 3.0]]),
                        simple_skeleton,
                        track=track,
                    )
                ],
            )
            for fidx in (7, 12, 15)
        ]
        labels = Labels(labeled_frames=lfs, tracks=[track])
        p = tmp_path / "offset.h5"
        analysis_h5.write_labels(labels, p, all_frames=False, preset="standard")
        with h5py.File(p, "r") as f:
            assert int(f["first_frame"][()]) == 7
            assert f["first_frame"].dtype == np.int32
            assert f["tracks"].shape[0] == 13  # frames 7..19

        loaded = analysis_h5.read_labels(p)
        assert [lf.frame_idx for lf in loaded] == [7, 12, 15]

    def test_start_frame_and_end_frame_slicing(self, simple_skeleton, tmp_path):
        """start_frame (inclusive) and end_frame (exclusive) slice poses/annotations."""
        from shapely.geometry import box

        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (20, 100, 100, 1)}
        )
        track = sio.Track("t0")
        lfs = []
        for fidx in (2, 5, 8, 12):
            inst = PredictedInstance.from_numpy(
                np.array([[float(fidx), 10.0], [20.0, 30.0]]),
                simple_skeleton,
                track=track,
            )
            lf = LabeledFrame(
                video=video,
                frame_idx=fidx,
                instances=[inst],
                centroids=[sio.UserCentroid(x=float(fidx), y=1.0)],
            )
            lfs.append(lf)
        static_roi = sio.UserROI(geometry=box(0, 0, 50, 50), name="arena", video=video)
        labels = Labels(labeled_frames=lfs, tracks=[track], rois=[static_roi])

        p = tmp_path / "sliced.h5"
        analysis_h5.write_labels(
            labels, p, preset="standard", start_frame=5, end_frame=10
        )
        with h5py.File(p, "r") as f:
            assert int(f["first_frame"][()]) == 5
            assert f["tracks"].shape[0] == 5  # frames 5, 6, 7, 8, 9

        loaded = analysis_h5.read_labels(p)
        assert [lf.frame_idx for lf in loaded] == [5, 8]
        assert len(loaded.centroids) == 2
        assert [c.x for c in loaded.centroids] == [5.0, 8.0]
        # Static ROI (frame_idx=-1) is still preserved!
        assert len(loaded.static_rois) == 1
        assert loaded.static_rois[0].name == "arena"

    def test_invalid_frame_range_raises(self, simple_labels, tmp_path):
        """Invalid start_frame / end_frame raises ValueError."""
        with pytest.raises(ValueError, match="start_frame"):
            analysis_h5.write_labels(simple_labels, tmp_path / "e1.h5", start_frame=-1)
        with pytest.raises(ValueError, match="Empty frame range"):
            analysis_h5.write_labels(
                simple_labels, tmp_path / "e2.h5", start_frame=5, end_frame=5
            )

    def test_include_scores_false(self, simple_labels, tmp_path):
        """include_scores=False omits score datasets and reads back cleanly."""
        p = tmp_path / "no_scores.h5"
        sio.save_analysis_h5(simple_labels, str(p), include_scores=False)
        with h5py.File(p, "r") as f:
            assert "point_scores" not in f
            assert "instance_scores" not in f
            assert "tracking_scores" not in f
            assert "tracks" in f
            assert "point_states" in f

        loaded = sio.load_analysis_h5(str(p))
        assert len(loaded) == len(simple_labels)
        inst = loaded[0].instances[0]
        assert isinstance(inst, PredictedInstance)
        assert np.all(np.isnan(inst.points["score"]))
        assert inst.tracking_score is None
        np.testing.assert_allclose(inst.numpy(), simple_labels[0].instances[0].numpy())

    def test_save_file_forwards_new_kwargs(self, tmp_path):
        """save_file(..., format='analysis_h5') forwards all new v3 kwargs."""
        skel = Skeleton(["a", "b"])
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (10, 10, 10, 1)}
        )
        inst = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            skeleton=skel,
            visible=[True, False],
            labeled=[True, True],
            identity_embedding=sio.Embedding(np.array([1.0, 2.0], dtype=np.float32)),
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=3, instances=[inst])]
        )
        p = tmp_path / "savefile_v3.h5"
        sio.save_file(
            labels,
            p,
            format="analysis_h5",
            preset="standard",
            include_occluded=True,
            save_embedding_vectors=True,
            start_frame=2,
            end_frame=6,
            include_scores=False,
        )
        with h5py.File(p, "r") as f:
            assert bool(f["tracks"].attrs["include_occluded"]) is True
            assert int(f["first_frame"][()]) == 2
            assert f["tracks"].shape[0] == 4
            assert "point_scores" not in f
            assert "embeddings" in f

    def test_video_not_in_labels_videos_writes_minus_one(self, simple_labels, tmp_path):
        """video_ind is -1 when an external Video object is passed."""
        # Export using video object that IS in labels.videos first
        p1 = tmp_path / "in_list.h5"
        analysis_h5.write_labels(simple_labels, p1)
        with h5py.File(p1, "r") as f:
            assert int(f["video_ind"][()]) == 0
            assert f["video_ind"].dtype == np.int32

        # External video matching a static ROI with video=None
        from shapely.geometry import Point

        other_video = Video(str(tmp_path / "other.mp4"))
        labels2 = Labels(rois=[sio.UserROI(geometry=Point(1, 2), name="p")])
        p2 = tmp_path / "not_in_list.h5"
        analysis_h5.write_labels(labels2, p2, video=other_video)
        with h5py.File(p2, "r") as f:
            assert int(f["video_ind"][()]) == -1

    def test_provenance_with_path_object_serializes(self, simple_labels, tmp_path):
        """Path values in labels.provenance serialize cleanly without TypeError."""
        simple_labels.provenance["filename"] = tmp_path / "source.slp"
        p = tmp_path / "path_prov.h5"
        sio.save_analysis_h5(simple_labels, str(p))
        loaded = sio.load_analysis_h5(str(p))
        assert loaded.provenance["filename"] == str(p)


class TestNegativeFramesAndRecordMetadata:
    """Tests for frame_is_negative, /frame_metadata, and /instance_metadata."""

    def test_negative_frames_presence_guarded_and_roundtrip(
        self, simple_skeleton, tmp_path
    ):
        """frame_is_negative is omitted when none, round-trips empty negative frames."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (5, 10, 10, 1)}
        )
        track = sio.Track("t0")
        inst = Instance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]), simple_skeleton, track=track
        )
        lf_pos = LabeledFrame(video=video, frame_idx=1, instances=[inst])
        lf_neg = LabeledFrame(video=video, frame_idx=3, instances=[], is_negative=True)
        labels = Labels(labeled_frames=[lf_pos, lf_neg], tracks=[track])

        p = tmp_path / "neg.h5"
        analysis_h5.write_labels(labels, p, preset="standard")
        with h5py.File(p, "r") as f:
            assert "frame_is_negative" in f
            assert f["frame_is_negative"].dtype == np.uint8
            assert json.loads(f["frame_is_negative"].attrs["dims"]) == ["frame"]
            np.testing.assert_array_equal(f["frame_is_negative"][:], [0, 0, 0, 1, 0])

        loaded = analysis_h5.read_labels(p)
        assert len(loaded) == 2
        by_idx = {lf.frame_idx: lf for lf in loaded}
        assert by_idx[1].is_negative is False
        assert len(by_idx[1].instances) == 1
        assert by_idx[3].is_negative is True
        assert len(by_idx[3].instances) == 0

        # Without negative frames, dataset is omitted
        p_none = tmp_path / "no_neg.h5"
        analysis_h5.write_labels(
            Labels(labeled_frames=[lf_pos], tracks=[track]), p_none
        )
        with h5py.File(p_none, "r") as f:
            assert "frame_is_negative" not in f

    @pytest.mark.parametrize("preset", ["matlab", "standard", "custom"])
    def test_frame_and_instance_record_metadata_roundtrip(
        self, simple_skeleton, preset, tmp_path
    ):
        """Frame and instance metadata round-trip all 4 scalar kinds across presets."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (3, 10, 10, 1)}
        )
        t0 = sio.Track("t0")
        t1 = sio.Track("t1")

        i00 = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]), simple_skeleton, track=t0
        )
        i00.metadata["flag"] = True
        i00.metadata["ann_id"] = 101
        i00.metadata["area"] = 12.5
        i00.metadata["tag"] = "alpha"

        i01 = PredictedInstance.from_numpy(
            np.array([[5.0, 6.0], [7.0, 8.0]]), simple_skeleton, track=t1, score=0.9
        )
        i01.metadata["flag"] = False
        i01.metadata["ann_id"] = 2**40  # > int32, tests int64 fallback
        i01.metadata["tag"] = "beta"
        # "area" omitted on i01 -> sparse present mask

        lf0 = LabeledFrame(
            video=video,
            frame_idx=0,
            instances=[i00, i01],
            metadata={"img_id": 10, "split": "train", "qc": True, "exposure": 0.5},
        )
        lf1 = LabeledFrame(
            video=video,
            frame_idx=1,
            instances=[],
            metadata={"img_id": 11, "split": "val"},
        )
        lf2 = LabeledFrame(
            video=video,
            frame_idx=2,
            instances=[],
            metadata={"img_id": 12, "split": "test"},
        )
        labels = Labels(labeled_frames=[lf0, lf1, lf2], tracks=[t0, t1])

        p = tmp_path / f"meta_{preset}.h5"
        if preset == "custom":
            analysis_h5.write_labels(
                labels, p, frame_dim=2, track_dim=0, node_dim=3, xy_dim=1
            )
        else:
            analysis_h5.write_labels(labels, p, preset=preset)

        with h5py.File(p, "r") as f:
            # Dense keys omit present; sparse keys include present
            assert "present" not in f["frame_metadata/img_id"]
            assert "present" not in f["frame_metadata/split"]
            assert "present" in f["frame_metadata/qc"]
            assert "present" in f["frame_metadata/exposure"]
            assert f["frame_metadata/qc/values"].attrs["kind"] == "bool"
            assert f["frame_metadata/img_id/values"].attrs["kind"] == "int"
            assert f["frame_metadata/exposure/values"].attrs["kind"] == "float"
            assert f["frame_metadata/split/values"].attrs["kind"] == "str"
            assert "present" in f["instance_metadata/area"]
            assert f["instance_metadata/ann_id/values"].attrs["kind"] == "int"

        loaded = analysis_h5.read_labels(p)
        by_f = {lf.frame_idx: lf for lf in loaded}
        assert dict(by_f[0].metadata) == {
            "img_id": 10,
            "split": "train",
            "qc": True,
            "exposure": 0.5,
        }
        assert type(by_f[0].metadata["qc"]) is bool
        assert type(by_f[0].metadata["img_id"]) is int
        assert dict(by_f[1].metadata) == {"img_id": 11, "split": "val"}
        assert dict(by_f[2].metadata) == {"img_id": 12, "split": "test"}

        inst_by_t = {inst.track.name: inst for inst in by_f[0].instances}
        assert dict(inst_by_t["t0"].metadata) == {
            "flag": True,
            "ann_id": 101,
            "area": 12.5,
            "tag": "alpha",
        }
        assert dict(inst_by_t["t1"].metadata) == {
            "flag": False,
            "ann_id": 2**40,
            "tag": "beta",
        }


class TestIdentitiesAndCategories:
    """Tests for identity and category catalogs and pose-aligned 2D arrays."""

    @pytest.mark.parametrize("preset", ["matlab", "standard"])
    def test_identities_and_categories_roundtrip(
        self, simple_skeleton, preset, tmp_path
    ):
        """Identities, categories, metadata, and pose scores round-trip cleanly."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (2, 10, 10, 1)}
        )
        t0 = sio.Track("t0")
        t1 = sio.Track("t1")
        id_a = sio.Identity(name="mouse_A", metadata={"color": "#ff0000"})
        id_b = sio.Identity(name="mouse_B")
        cat_f = sio.Category(name="female", metadata={"super": "mouse"})
        cat_m = sio.Category(name="male")

        i0 = PredictedInstance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]),
            simple_skeleton,
            track=t0,
            identity=id_a,
            identity_score=0.92,
            category=cat_f,
            category_score=0.88,
        )
        i1 = Instance.from_numpy(
            np.array([[50.0, 60.0], [70.0, 80.0]]),
            simple_skeleton,
            track=t1,
            identity=id_b,
            category=cat_m,
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[i0, i1])],
            tracks=[t0, t1],
            identities=[id_a, id_b],
            categories=[cat_f, cat_m],
        )

        p = tmp_path / f"id_cat_{preset}.h5"
        analysis_h5.write_labels(labels, p, preset=preset)
        with h5py.File(p, "r") as f:
            assert [s.decode() for s in f["identity_names"][:]] == [
                "mouse_A",
                "mouse_B",
            ]
            assert "identity_metadata" in f
            assert [s.decode() for s in f["category_names"][:]] == ["female", "male"]
            assert "category_metadata" in f
            assert f["instance_identity_inds"].dtype == np.int32
            assert f["instance_category_inds"].dtype == np.int32
            assert (
                f["instance_identity_inds"].attrs["dims"]
                == f["instance_scores"].attrs["dims"]
            )

        loaded = analysis_h5.read_labels(p)
        assert [x.name for x in loaded.identities] == ["mouse_A", "mouse_B"]
        assert loaded.identities[0].metadata == {"color": "#ff0000"}
        assert loaded.identities[1].metadata == {}
        assert [x.name for x in loaded.categories] == ["female", "male"]
        assert loaded.categories[0].metadata == {"super": "mouse"}

        by_t = {inst.track.name: inst for inst in loaded[0].instances}
        assert by_t["t0"].identity is loaded.identities[0]
        assert by_t["t0"].identity_score == pytest.approx(0.92)
        assert by_t["t0"].category is loaded.categories[0]
        assert by_t["t0"].category_score == pytest.approx(0.88)
        assert by_t["t1"].identity is loaded.identities[1]
        assert by_t["t1"].identity_score is None
        assert by_t["t1"].category is loaded.categories[1]
        assert by_t["t1"].category_score is None

    def test_identities_and_categories_presence_guarded(self, simple_labels, tmp_path):
        """Catalogs and pose-aligned arrays are omitted when unused."""
        p = tmp_path / "no_id_cat.h5"
        analysis_h5.write_labels(simple_labels, p)
        with h5py.File(p, "r") as f:
            for key in (
                "identity_names",
                "identity_metadata",
                "category_names",
                "category_metadata",
                "instance_identity_inds",
                "instance_identity_scores",
                "instance_category_inds",
                "instance_category_scores",
            ):
                assert key not in f


class TestStandaloneModalities:
    """Tests for centroids, bboxes, ROIs, masks, label_images, and events."""

    def test_centroids_and_bboxes_roundtrip(self, simple_skeleton, tmp_path):
        """Centroids (2D/3D) and bboxes (rotated + metadata) round-trip with links."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (3, 100, 100, 1)}
        )
        track = sio.Track("t0")
        ident = sio.Identity("animal_1")
        cat = sio.Category("mouse")
        inst = PredictedInstance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]), simple_skeleton, track=track
        )
        c_user = sio.UserCentroid(
            x=15.0,
            y=25.0,
            z=None,
            track=track,
            tracking_score=0.5,
            identity=ident,
            identity_score=0.8,
            category=cat,
            category_score=0.9,
            instance=inst,
            name="c0",
            source="manual",
        )
        c_pred = sio.PredictedCentroid(
            x=50.0, y=60.0, z=3.25, score=0.77, name="c1", source="model"
        )
        b_user = sio.UserBoundingBox(
            x1=5.0,
            y1=10.0,
            x2=35.0,
            y2=45.0,
            angle=0.25,
            track=track,
            instance=inst,
            identity=ident,
            category=cat,
            name="b0",
            source="manual",
            metadata={"iscrowd": False, "coco_id": 42, "area": 1050.0, "lbl": "m"},
        )
        b_pred = sio.PredictedBoundingBox(
            x1=40.0,
            y1=50.0,
            x2=80.0,
            y2=90.0,
            score=0.88,
            metadata={"iscrowd": True, "coco_id": 43},
        )
        lf0 = LabeledFrame(
            video=video,
            frame_idx=0,
            instances=[inst],
            centroids=[c_user, c_pred],
            bboxes=[b_user, b_pred],
        )
        labels = Labels(
            labeled_frames=[lf0], tracks=[track], identities=[ident], categories=[cat]
        )

        p = tmp_path / "cb.h5"
        analysis_h5.write_labels(labels, p)
        _assert_no_compound_datasets(p)

        loaded = analysis_h5.read_labels(p)
        l_inst = loaded[0].instances[0]
        assert len(loaded[0].centroids) == 2
        lc0, lc1 = loaded[0].centroids
        assert isinstance(lc0, sio.UserCentroid)
        assert (lc0.x, lc0.y, lc0.z) == (15.0, 25.0, None)
        assert lc0.instance is l_inst
        assert lc0.track is loaded.tracks[0]
        assert lc0.identity is loaded.identities[0]
        assert lc0.identity_score == pytest.approx(0.8)
        assert lc0.category is loaded.categories[0]
        assert lc0.category_score == pytest.approx(0.9)
        assert lc0.name == "c0" and lc0.source == "manual"
        assert isinstance(lc1, sio.PredictedCentroid)
        assert lc1.z == pytest.approx(3.25)
        assert lc1.score == pytest.approx(0.77)

        assert len(loaded[0].bboxes) == 2
        lb0, lb1 = loaded[0].bboxes
        assert isinstance(lb0, sio.UserBoundingBox)
        assert (lb0.x1, lb0.y1, lb0.x2, lb0.y2, lb0.angle) == (
            5.0,
            10.0,
            35.0,
            45.0,
            0.25,
        )
        assert lb0.instance is l_inst
        assert dict(lb0.metadata) == {
            "iscrowd": False,
            "coco_id": 42,
            "area": 1050.0,
            "lbl": "m",
        }
        assert isinstance(lb1, sio.PredictedBoundingBox)
        assert lb1.score == pytest.approx(0.88)
        assert dict(lb1.metadata) == {"iscrowd": True, "coco_id": 43}

    def test_rois_geojson_static_and_per_frame_roundtrip(
        self, simple_skeleton, tmp_path
    ):
        """ROIs serialize as GeoJSON (no WKB), preserving static and per-frame ROIs."""
        from shapely.geometry import MultiPolygon, Point, Polygon, box

        v0 = Video(str(tmp_path / "v0.mp4"))
        v1 = Video(str(tmp_path / "v1.mp4"))
        track = sio.Track("t0")
        inst = Instance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]), simple_skeleton, track=track
        )
        r_static_v0 = sio.UserROI(
            geometry=box(0, 0, 100, 100), name="arena_v0", video=v0
        )
        r_static_any = sio.UserROI(geometry=Point(5, 5), name="global_pt", video=None)
        r_static_v1 = sio.UserROI(geometry=box(1, 1, 2, 2), name="other_vid", video=v1)
        r_frame = sio.PredictedROI(
            geometry=MultiPolygon(
                [
                    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                    Polygon([(20, 20), (30, 20), (30, 30), (20, 30)]),
                ]
            ),
            score=0.91,
            track=track,
            instance=inst,
            name="mp",
            source="sam",
        )
        labels = Labels(
            labeled_frames=[
                LabeledFrame(video=v0, frame_idx=0, instances=[inst], rois=[r_frame])
            ],
            videos=[v0, v1],
            tracks=[track],
            rois=[r_static_v0, r_static_any, r_static_v1],
        )

        p = tmp_path / "rois.h5"
        analysis_h5.write_labels(labels, p, video=v0)
        with h5py.File(p, "r") as f:
            assert "geojson" in f["rois"]
            assert "wkb" not in f["rois"]
            gjs = [json.loads(s.decode()) for s in f["rois/geojson"][:]]
            assert len(gjs) == 3  # r_static_v1 excluded
            assert gjs[0]["type"] == "Polygon"
            assert gjs[1]["type"] == "Point"
            assert gjs[2]["type"] == "MultiPolygon"
            np.testing.assert_array_equal(f["rois/frame_idx"][:], [-1, -1, 0])

        loaded = analysis_h5.read_labels(p)
        assert len(loaded.static_rois) == 2
        assert {r.name for r in loaded.static_rois} == {"arena_v0", "global_pt"}
        assert loaded.static_rois[0].geometry.equals(r_static_v0.geometry)
        assert len(loaded[0].rois) == 1
        lr = loaded[0].rois[0]
        assert isinstance(lr, sio.PredictedROI)
        assert lr.score == pytest.approx(0.91)
        assert lr.geometry.equals(r_frame.geometry)
        assert lr.instance is loaded[0].instances[0]

    def test_masks_uniform_and_mixed_and_score_maps_roundtrip(
        self, simple_skeleton, tmp_path
    ):
        """Masks store uint8 3D stack or 2D group, plus score_maps & from_predicted."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (2, 20, 20, 1)}
        )
        track = sio.Track("t0")
        inst = Instance.from_numpy(
            np.array([[2.0, 3.0], [4.0, 5.0]]), simple_skeleton, track=track
        )

        # Case 1: Uniform (10, 12) masks + uniform (5, 6) score_maps + from_predicted
        arr0 = np.zeros((10, 12), dtype=bool)
        arr0[2:5, 3:7] = True
        sm0 = np.linspace(0.0, 1.0, 30, dtype=np.float32).reshape(5, 6)
        pm = sio.PredictedSegmentationMask.from_numpy(
            arr0,
            score=0.93,
            score_map=sm0,
            score_map_scale=(0.5, 0.5),
            score_map_offset=(1.0, 2.0),
            scale=(0.5, 0.5),
            offset=(2.0, 4.0),
            track=track,
            instance=inst,
            name="m_pred",
            source="sam",
        )
        um = pm.to_user(link=True)
        lf0 = LabeledFrame(video=video, frame_idx=0, instances=[inst], masks=[pm, um])
        labels_uni = Labels(labeled_frames=[lf0], tracks=[track])

        p_uni = tmp_path / "masks_uni.h5"
        analysis_h5.write_labels(labels_uni, p_uni)
        with h5py.File(p_uni, "r") as f:
            assert isinstance(f["masks/data"], h5py.Dataset)
            assert f["masks/data"].shape == (2, 10, 12)
            assert f["masks/data"].dtype == np.uint8
            assert f["masks/data"].chunks == (1, 10, 12)
            assert json.loads(f["masks/data"].attrs["dims"]) == [
                "mask",
                "height",
                "width",
            ]
            np.testing.assert_array_equal(f["masks/from_predicted"][:], [-1, 0])
            assert isinstance(f["masks/score_maps/data"], h5py.Dataset)
            assert f["masks/score_maps/data"].shape == (1, 5, 6)
            assert f["masks/score_maps/data"].dtype == np.float32

        loaded_uni = analysis_h5.read_labels(p_uni)
        lm0, lm1 = loaded_uni[0].masks
        assert isinstance(lm0, sio.PredictedSegmentationMask)
        assert isinstance(lm1, sio.UserSegmentationMask)
        assert lm1.from_predicted is lm0
        assert lm0.instance is loaded_uni[0].instances[0]
        assert lm0.scale == (0.5, 0.5) and lm0.offset == (2.0, 4.0)
        assert lm0.score == pytest.approx(0.93)
        np.testing.assert_array_equal(lm0.data, arr0)
        np.testing.assert_allclose(lm0.score_map, sm0)
        assert lm0.score_map_scale == (0.5, 0.5)
        assert lm0.score_map_offset == (1.0, 2.0)

        # Case 2: Mixed mask shapes & mixed score_map shapes
        arr_a = np.ones((8, 10), dtype=bool)
        arr_b = np.zeros((12, 14), dtype=bool)
        arr_b[1:3, 2:4] = True
        sm_a = np.full((4, 5), 0.25, dtype=np.float32)
        sm_b = np.full((6, 7), 0.75, dtype=np.float32)
        pm_a = sio.PredictedSegmentationMask.from_numpy(
            arr_a, score=0.8, score_map=sm_a
        )
        pm_b = sio.PredictedSegmentationMask.from_numpy(
            arr_b, score=0.9, score_map=sm_b
        )
        labels_mix = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=0, masks=[pm_a, pm_b])]
        )
        p_mix = tmp_path / "masks_mix.h5"
        analysis_h5.write_labels(labels_mix, p_mix)
        with h5py.File(p_mix, "r") as f:
            assert isinstance(f["masks/data"], h5py.Group)
            assert f["masks/data/0"].shape == (8, 10)
            assert f["masks/data/1"].shape == (12, 14)
            assert json.loads(f["masks/data/0"].attrs["dims"]) == ["height", "width"]
            assert isinstance(f["masks/score_maps/data"], h5py.Group)
            assert f["masks/score_maps/data/0"].shape == (4, 5)
            assert f["masks/score_maps/data/1"].shape == (6, 7)

        loaded_mix = analysis_h5.read_labels(p_mix)
        assert len(loaded_mix[0].masks) == 2
        np.testing.assert_array_equal(loaded_mix[0].masks[0].data, arr_a)
        np.testing.assert_array_equal(loaded_mix[0].masks[1].data, arr_b)
        np.testing.assert_allclose(loaded_mix[0].masks[0].score_map, sm_a)
        np.testing.assert_allclose(loaded_mix[0].masks[1].score_map, sm_b)

    def test_label_images_uniform_and_mixed_and_objects_roundtrip(
        self, simple_skeleton, tmp_path
    ):
        """LabelImages round-trip uniform/mixed arrays, objects, links, score_maps."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (2, 10, 10, 1)}
        )
        t0 = sio.Track("cell_0")
        inst = Instance.from_numpy(
            np.array([[2.0, 2.0], [5.0, 5.0]]), simple_skeleton, track=t0
        )

        # Uniform case (two 8x8 label images; second has 0 objects)
        d0 = np.zeros((8, 8), dtype=np.int32)
        d0[1:4, 1:4] = 1
        d0[5:7, 5:7] = 2
        sm0 = np.full((4, 4), 0.6, dtype=np.float32)
        li0 = sio.PredictedLabelImage(
            data=d0,
            objects={
                1: sio.LabelImage.Info(
                    track=t0,
                    tracking_score=0.95,
                    category="neuron",
                    name="n1",
                    instance=inst,
                    score=0.88,
                ),
                2: sio.LabelImage.Info(category="glia", name="g2"),
            },
            score=0.9,
            score_map=sm0,
            score_map_scale=(0.5, 0.5),
            score_map_offset=(0.5, 1.0),
            source="cellpose",
            scale=(1.0, 1.0),
            offset=(0.0, 0.0),
        )
        d1 = np.zeros((8, 8), dtype=np.int32)
        li1 = sio.UserLabelImage(data=d1, objects={}, source="manual")

        labels = Labels(
            labeled_frames=[
                LabeledFrame(
                    video=video, frame_idx=0, instances=[inst], label_images=[li0]
                ),
                LabeledFrame(video=video, frame_idx=1, label_images=[li1]),
            ],
            tracks=[t0],
        )
        p_uni = tmp_path / "li_uni.h5"
        analysis_h5.write_labels(labels, p_uni)
        with h5py.File(p_uni, "r") as f:
            assert isinstance(f["label_images/data"], h5py.Dataset)
            assert f["label_images/data"].shape == (2, 8, 8)
            assert f["label_images/data"].dtype == np.int32
            assert f["label_images/data"].chunks == (1, 8, 8)
            assert json.loads(f["label_images/data"].attrs["dims"]) == [
                "label_image",
                "height",
                "width",
            ]
            assert isinstance(f["label_images/score_maps/data"], h5py.Dataset)

        loaded = analysis_h5.read_labels(p_uni)
        lli0 = loaded[0].label_images[0]
        lli1 = loaded[1].label_images[0]
        assert isinstance(lli0, sio.PredictedLabelImage)
        assert lli0.score == pytest.approx(0.9)
        assert lli0.source == "cellpose"
        np.testing.assert_array_equal(lli0.data, d0)
        np.testing.assert_allclose(lli0.score_map, sm0)
        assert lli0.score_map_scale == (0.5, 0.5)
        assert lli0.score_map_offset == (0.5, 1.0)
        assert set(lli0.objects.keys()) == {1, 2}
        assert lli0.objects[1].track is loaded.tracks[0]
        assert lli0.objects[1].tracking_score == pytest.approx(0.95)
        assert lli0.objects[1].score == pytest.approx(0.88)
        assert lli0.objects[1].instance is loaded[0].instances[0]
        assert lli0.objects[1].category == "neuron"
        assert lli0.objects[2].name == "g2"
        assert isinstance(lli1, sio.UserLabelImage)
        assert lli1.objects == {}

        # Mixed sizes
        li_a = sio.UserLabelImage(data=np.ones((6, 7), dtype=np.int32))
        li_b = sio.UserLabelImage(data=np.ones((9, 11), dtype=np.int32))
        labels_mix = Labels(
            labeled_frames=[
                LabeledFrame(video=video, frame_idx=0, label_images=[li_a, li_b])
            ]
        )
        p_mix = tmp_path / "li_mix.h5"
        analysis_h5.write_labels(labels_mix, p_mix)
        with h5py.File(p_mix, "r") as f:
            assert isinstance(f["label_images/data"], h5py.Group)
            assert f["label_images/data/0"].shape == (6, 7)
            assert f["label_images/data/1"].shape == (9, 11)
        loaded_mix = analysis_h5.read_labels(p_mix)
        assert loaded_mix[0].label_images[0].data.shape == (6, 7)
        assert loaded_mix[0].label_images[1].data.shape == (9, 11)

    def test_events_and_event_types_roundtrip(self, tmp_path):
        """EventTypes and UserEvent/PredictedEvent (with score traces) round-trip."""
        v0 = Video(str(tmp_path / "v0.mp4"))
        v1 = Video(str(tmp_path / "v1.mp4"))
        t0 = sio.Track("mouse0")
        ident1 = sio.Identity("mouse_B")

        et_attack = sio.EventType(
            name="attack",
            description="aggressive bout",
            metadata={"color": "#ff0000"},
        )
        et_stim = sio.EventType(name="light_on")

        ev_user = sio.UserEvent(
            type=et_attack,
            video=v0,
            start_frame=10,
            end_frame=15,
            subject=t0,
            target=ident1,
            name="bout_1",
            source="annotator",
            metadata={"note": "clear"},
        )
        trace = np.array([0.6, 0.8, 0.95, 0.7], dtype=np.float32)
        ev_pred = sio.PredictedEvent(
            type=et_stim,
            video=v0,
            start_frame=20,
            end_frame=23,
            subject=None,
            target=None,
            score=0.85,
            scores=trace,
            source="classifier",
        )
        ev_pred_notrace = sio.PredictedEvent(
            type=et_attack,
            video=v0,
            start_frame=30,
            end_frame=30,
            subject=ident1,
            score=None,
            scores=None,
        )
        ev_other_vid = sio.UserEvent(type=et_stim, video=v1, start_frame=0, end_frame=5)

        labels = Labels(
            videos=[v0, v1],
            tracks=[t0],
            identities=[ident1],
            event_types=[et_attack, et_stim],
            events=[ev_user, ev_pred, ev_pred_notrace, ev_other_vid],
        )

        p = tmp_path / "events.h5"
        analysis_h5.write_labels(labels, p, video=v0)
        with h5py.File(p, "r") as f:
            assert "event_types" in f
            assert "events" in f
            assert len(f["events/start_frame"]) == 3  # ev_other_vid excluded
            np.testing.assert_array_equal(f["events/score_offsets"][:], [0, 0, 4, 4])
            assert f["events/scores"].dtype == np.float32

        loaded = analysis_h5.read_labels(p)
        assert [et.name for et in loaded.event_types] == ["attack", "light_on"]
        assert loaded.event_types[0].description == "aggressive bout"
        assert loaded.event_types[0].metadata == {"color": "#ff0000"}
        assert len(loaded.events) == 3

        e0, e1, e2 = loaded.events
        assert isinstance(e0, sio.UserEvent)
        assert (e0.start_frame, e0.end_frame) == (10, 15)
        assert e0.type is loaded.event_types[0]
        assert isinstance(e0.subject, sio.Track) and e0.subject.name == "mouse0"
        assert isinstance(e0.target, sio.Identity) and e0.target.name == "mouse_B"
        assert e0.name == "bout_1" and e0.metadata == {"note": "clear"}

        assert isinstance(e1, sio.PredictedEvent)
        assert e1.score == pytest.approx(0.85)
        np.testing.assert_allclose(e1.scores, trace)
        assert e1.subject is None and e1.target is None

        assert isinstance(e2, sio.PredictedEvent)
        assert e2.is_instantaneous
        assert e2.score is None and e2.scores is None
        assert isinstance(e2.subject, sio.Identity) and e2.subject.name == "mouse_B"


class TestCamerasAnd3D:
    """Tests for /cameras and 3D multi-camera RecordingSession round-trip."""

    @pytest.mark.parametrize("preset", ["matlab", "standard", "custom"])
    def test_cameras_and_3d_poses_roundtrip(self, simple_skeleton, preset, tmp_path):
        """Cameras calibration and 3D poses round-trip across all presets."""
        v0 = Video("https://x.test/cam0.mp4?token=SECRET")
        v1 = Video(str(tmp_path / "cam1.mp4"))
        cam0 = sio.Camera(
            name="left",
            size=(640, 480),
            matrix=np.array(
                [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
            ),
            dist=np.array([0.1, -0.05, 0.0, 0.0, 0.01]),
            rvec=np.array([0.1, 0.2, 0.3]),
            tvec=np.array([1.0, 2.0, 3.0]),
        )
        cam1 = sio.Camera(
            name="right",
            size=(640, 480),
            matrix=np.eye(3),
            dist=np.zeros(5),
            rvec=np.array([-0.1, 0.0, 0.0]),
            tvec=np.array([-1.0, 0.0, 2.0]),
        )
        cg = sio.CameraGroup(cameras=[cam0, cam1], metadata={"rig": "arena_v2"})
        session = sio.RecordingSession(
            camera_group=cg, metadata={"session_name": "run1"}
        )
        session.add_video(v0, cam0)
        session.add_video(v1, cam1)

        ident = sio.Identity("animal_A")
        track = sio.Track("t0")
        inst_2d = PredictedInstance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]),
            simple_skeleton,
            track=track,
            identity=ident,
        )
        lf0 = LabeledFrame(video=v0, frame_idx=0, instances=[inst_2d])

        pts3d_pred = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        ps3d = np.array([0.95, 0.85], dtype=np.float64)
        inst3d_pred = sio.PredictedInstance3D(
            points=pts3d_pred, skeleton=simple_skeleton, score=0.9, point_scores=ps3d
        )
        ig0 = sio.InstanceGroup(
            instance_by_camera={cam0: inst_2d},
            score=0.9,
            instance_3d=inst3d_pred,
            identity=ident,
        )

        pts3d_user = np.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=np.float64)
        inst3d_user = sio.Instance3D(
            points=pts3d_user, skeleton=simple_skeleton, score=None
        )
        ig1 = sio.InstanceGroup(instance_3d=inst3d_user, identity=ident)

        session.frame_groups[0] = sio.FrameGroup(
            frame_idx=0, instance_groups=[ig0], labeled_frame_by_camera={cam0: lf0}
        )
        session.frame_groups[1] = sio.FrameGroup(frame_idx=1, instance_groups=[ig1])

        labels = Labels(
            labeled_frames=[lf0],
            videos=[v0, v1],
            tracks=[track],
            identities=[ident],
            sessions=[session],
        )

        p = tmp_path / f"session3d_{preset}.h5"
        if preset == "custom":
            analysis_h5.write_labels(
                labels, p, video=v0, frame_dim=1, track_dim=2, node_dim=0, xy_dim=3
            )
        else:
            analysis_h5.write_labels(labels, p, video=v0, preset=preset)

        with h5py.File(p, "r") as f:
            assert "cameras" in f
            assert int(f["cameras"].attrs["camera_index"]) == 0
            # URL credentials masked in camera video_paths
            assert (
                f["cameras/video_paths"][0].decode()
                == "https://x.test/cam0.mp4?token=***"
            )
            np.testing.assert_array_equal(f["cameras/video_inds"][:], [0, 1])
            dims_3d_tracks = json.loads(f["tracks_3d"].attrs["dims"])
            assert "xyz" in dims_3d_tracks
            if preset == "standard":
                assert dims_3d_tracks == ["frame", "track", "node", "xyz"]
                assert f["tracks_3d"].shape == (2, 1, 2, 3)
            elif preset == "matlab":
                assert dims_3d_tracks == ["track", "xyz", "node", "frame"]
                assert f["tracks_3d"].shape == (1, 3, 2, 2)
                assert json.loads(f["track_occupancy_3d"].attrs["dims"]) == [
                    "frame",
                    "track",
                ]
            else:
                assert dims_3d_tracks == ["node", "frame", "track", "xyz"]
            assert [s.decode() for s in f["track_names_3d"][:]] == ["animal_A"]
            np.testing.assert_array_equal(f["identity_inds_3d"][:], [0])

        loaded = analysis_h5.read_labels(p)
        assert len(loaded.sessions) == 1
        lsess = loaded.sessions[0]
        assert lsess.metadata == {"session_name": "run1"}
        assert lsess.camera_group.metadata == {"rig": "arena_v2"}
        assert len(lsess.camera_group.cameras) == 2
        assert lsess.camera_group.cameras[0].name == "left"
        assert lsess.camera_group.cameras[0].size == (640, 480)
        np.testing.assert_allclose(lsess.camera_group.cameras[0].matrix, cam0.matrix)
        np.testing.assert_allclose(lsess.camera_group.cameras[0].dist, cam0.dist)
        np.testing.assert_allclose(lsess.camera_group.cameras[0].rvec, cam0.rvec)
        np.testing.assert_allclose(lsess.camera_group.cameras[0].tvec, cam0.tvec)

        fg0 = lsess.frame_groups[0]
        lig0 = fg0.instance_groups[0]
        assert isinstance(lig0.instance_3d, sio.PredictedInstance3D)
        np.testing.assert_allclose(lig0.instance_3d.points, pts3d_pred)
        np.testing.assert_allclose(lig0.instance_3d.point_scores, ps3d)
        assert lig0.instance_3d.score == pytest.approx(0.9)
        assert lig0.identity is loaded.identities[0]
        assert (
            lig0.get_instance(lsess.camera_group.cameras[0]) is loaded[0].instances[0]
        )

        fg1 = lsess.frame_groups[1]
        lig1 = fg1.instance_groups[0]
        assert type(lig1.instance_3d) is sio.Instance3D
        np.testing.assert_allclose(lig1.instance_3d.points, pts3d_user)

    def test_3d_include_scores_false_and_camera_only_session(
        self, simple_skeleton, tmp_path
    ):
        """include_scores=False omits 3D scores; camera-only omits tracks_3d."""
        v0 = Video(str(tmp_path / "cam0.mp4"))
        cam0 = sio.Camera(name="c0")
        session = sio.RecordingSession(camera_group=sio.CameraGroup(cameras=[cam0]))
        session.add_video(v0, cam0)

        # Camera-only (no 3D instances)
        labels_cam_only = Labels(videos=[v0], sessions=[session])
        p_cam = tmp_path / "cam_only.h5"
        analysis_h5.write_labels(labels_cam_only, p_cam)
        with h5py.File(p_cam, "r") as f:
            assert "cameras" in f
            assert "tracks_3d" not in f
        loaded_cam = analysis_h5.read_labels(p_cam)
        assert len(loaded_cam.sessions) == 1
        assert len(loaded_cam.sessions[0].frame_groups) == 0

        # With 3D + include_scores=False
        inst3d = sio.PredictedInstance3D(
            points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            skeleton=simple_skeleton,
            score=0.9,
            point_scores=np.array([0.8, 0.9]),
        )
        session.frame_groups[0] = sio.FrameGroup(
            frame_idx=0, instance_groups=[sio.InstanceGroup(instance_3d=inst3d)]
        )
        labels_3d = Labels(videos=[v0], skeletons=[simple_skeleton], sessions=[session])
        p_noscore = tmp_path / "3d_noscore.h5"
        analysis_h5.write_labels(labels_3d, p_noscore, include_scores=False)
        with h5py.File(p_noscore, "r") as f:
            assert "tracks_3d" in f
            assert "point_scores_3d" not in f
            assert "instance_scores_3d" not in f
        loaded_3d = analysis_h5.read_labels(p_noscore)
        lig = loaded_3d.sessions[0].frame_groups[0].instance_groups[0]
        assert isinstance(lig.instance_3d, sio.PredictedInstance3D)
        assert lig.instance_3d.point_scores is None
        assert lig.instance_3d.score is None


class TestEmbeddings:
    """Tests for opt-in /embeddings across all 5 owner types."""

    def test_embeddings_opt_in_and_roundtrip_all_owners(
        self, simple_skeleton, tmp_path
    ):
        """Identity & category embeddings are opt-in and round-trip for all 5 owners."""
        from shapely.geometry import box

        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (2, 10, 10, 1)}
        )
        track = sio.Track("t0")

        v_id_inst = np.arange(8, dtype=np.float32) * 0.1
        v_cat_inst = np.arange(4, dtype=np.float64) * 0.5
        v_id_cent = np.arange(8, dtype=np.float32) * 0.2
        v_id_mask = np.arange(8, dtype=np.float32) * 0.3
        v_cat_bbox = np.arange(4, dtype=np.float64) * 0.7
        v_id_roi = np.arange(8, dtype=np.float32) * 0.4
        v_cat_roi = np.arange(4, dtype=np.float64) * 0.9

        inst = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            simple_skeleton,
            track=track,
            identity_embedding=sio.Embedding(v_id_inst),
            category_embedding=sio.Embedding(v_cat_inst),
        )
        cent = sio.UserCentroid(
            x=5.0, y=6.0, identity_embedding=sio.Embedding(v_id_cent)
        )
        mask = sio.UserSegmentationMask.from_numpy(
            np.ones((4, 4), dtype=bool), identity_embedding=sio.Embedding(v_id_mask)
        )
        bbox = sio.UserBoundingBox(
            x1=0.0,
            y1=0.0,
            x2=5.0,
            y2=5.0,
            category_embedding=sio.Embedding(v_cat_bbox),
        )
        roi = sio.UserROI(
            geometry=box(0, 0, 5, 5),
            identity_embedding=sio.Embedding(v_id_roi),
            category_embedding=sio.Embedding(v_cat_roi),
        )

        labels = Labels(
            labeled_frames=[
                LabeledFrame(
                    video=video,
                    frame_idx=1,
                    instances=[inst],
                    centroids=[cent],
                    masks=[mask],
                    bboxes=[bbox],
                    rois=[roi],
                )
            ],
            tracks=[track],
        )

        # Default save_embedding_vectors=False omits /embeddings
        p_off = tmp_path / "emb_off.h5"
        analysis_h5.write_labels(labels, p_off)
        with h5py.File(p_off, "r") as f:
            assert "embeddings" not in f

        # Opt-in save_embedding_vectors=True writes and round-trips both sections
        p_on = tmp_path / "emb_on.h5"
        analysis_h5.write_labels(labels, p_on, save_embedding_vectors=True)
        with h5py.File(p_on, "r") as f:
            assert "embeddings" in f
            assert f["embeddings/identity_vectors"].shape == (4, 8)
            assert f["embeddings/identity_vectors"].dtype == np.float32
            assert f["embeddings/category_vectors"].shape == (3, 4)
            assert f["embeddings/category_vectors"].dtype == np.float64
            np.testing.assert_array_equal(
                f["embeddings/identity_owner_type"][:], [0, 2, 3, 5]
            )
            np.testing.assert_array_equal(
                f["embeddings/identity_owner_frame"][:], [1, -1, -1, -1]
            )

        loaded = analysis_h5.read_labels(p_on)
        lf = loaded[0]
        np.testing.assert_allclose(lf.instances[0].identity_embedding.vector, v_id_inst)
        np.testing.assert_allclose(
            lf.instances[0].category_embedding.vector, v_cat_inst
        )
        np.testing.assert_allclose(lf.centroids[0].identity_embedding.vector, v_id_cent)
        assert lf.centroids[0].category_embedding is None
        np.testing.assert_allclose(lf.masks[0].identity_embedding.vector, v_id_mask)
        np.testing.assert_allclose(lf.bboxes[0].category_embedding.vector, v_cat_bbox)
        assert lf.bboxes[0].identity_embedding is None
        np.testing.assert_allclose(lf.rois[0].identity_embedding.vector, v_id_roi)
        np.testing.assert_allclose(lf.rois[0].category_embedding.vector, v_cat_roi)


class TestPoseFreeFiles:
    """Tests for pose-free Analysis HDF5 files (no pose arrays, no skeleton)."""

    def test_pose_free_detection_and_full_roundtrip(self, tmp_path):
        """Pose-free project omits pose/skeleton arrays and round-trips cleanly."""
        from shapely.geometry import box

        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (4, 20, 20, 1)}
        )
        t0 = sio.Track("obj0")
        cat = sio.Category("cell")
        lf0 = LabeledFrame(
            video=video,
            frame_idx=0,
            bboxes=[
                sio.UserBoundingBox(x1=1, y1=2, x2=10, y2=12, track=t0, category=cat)
            ],
            centroids=[sio.PredictedCentroid(x=5.0, y=6.0, score=0.8, track=t0)],
            masks=[sio.UserSegmentationMask.from_numpy(np.ones((6, 6), dtype=bool))],
            label_images=[sio.UserLabelImage(data=np.ones((6, 6), dtype=np.int32))],
            metadata={"batch": "A"},
        )
        lf2 = LabeledFrame(video=video, frame_idx=2, is_negative=True)
        static_roi = sio.UserROI(geometry=box(0, 0, 20, 20), name="roi0", video=video)
        ev = sio.UserEvent(
            type="pulse", video=video, start_frame=0, end_frame=2, subject=t0
        )
        labels = Labels(
            labeled_frames=[lf0, lf2],
            videos=[video],
            tracks=[t0],
            categories=[cat],
            events=[ev],
            rois=[static_roi],
        )
        assert len(labels.skeletons) == 0

        p = tmp_path / "pose_free.h5"
        sio.save_analysis_h5(labels, str(p))
        _assert_no_compound_datasets(p)

        # File detection succeeds even without track_occupancy!
        assert analysis_h5.is_analysis_h5_file(p)
        with h5py.File(p, "r") as f:
            assert f.attrs["format"] == "analysis"
            assert "tracks" not in f
            assert "track_occupancy" not in f
            assert "node_names" not in f
            assert "edge_names" not in f
            assert "edge_inds" not in f
            assert "track_names" in f

        # sio.load_file auto-detects pose-free Analysis HDF5
        loaded = sio.load_file(str(p))
        assert len(loaded.skeletons) == 0
        assert len(loaded.bboxes) == 1
        assert len(loaded.centroids) == 1
        assert len(loaded.masks) == 1
        assert len(loaded.label_images) == 1
        assert len(loaded.static_rois) == 1
        assert len(loaded.events) == 1
        by_f = {lf.frame_idx: lf for lf in loaded}
        assert by_f[0].metadata["batch"] == "A"
        assert by_f[2].is_negative is True
        assert loaded.bboxes[0].track is loaded.tracks[0]
        assert loaded.events[0].subject is loaded.tracks[0]

    def test_pose_free_without_tracks_omits_track_names(self, tmp_path):
        """Pose-free project with no tracks omits track_names cleanly."""
        video = Video(str(tmp_path / "v.mp4"))
        lf = LabeledFrame(
            video=video,
            frame_idx=0,
            bboxes=[sio.UserBoundingBox(x1=0, y1=0, x2=5, y2=5)],
        )
        labels = Labels(labeled_frames=[lf], videos=[video])
        p = tmp_path / "pose_free_notracks.h5"
        analysis_h5.write_labels(labels, p)
        with h5py.File(p, "r") as f:
            assert "track_names" not in f
            assert "tracks" not in f
        loaded = analysis_h5.read_labels(p)
        assert len(loaded.tracks) == 0
        assert len(loaded.bboxes) == 1


class TestAdditionalEdgeCasesAndInspect:
    """Additional edge cases, kitchen-sink round-trip, and inspect integration."""

    def test_embedding_dim_mismatch_raises(self, simple_skeleton, tmp_path):
        """Mismatched embedding vector dimensions raise ValueError."""
        video = Video(str(tmp_path / "v.mp4"))
        c0 = sio.UserCentroid(
            x=1.0, y=2.0, identity_embedding=sio.Embedding(np.zeros(4))
        )
        c1 = sio.UserCentroid(
            x=3.0, y=4.0, identity_embedding=sio.Embedding(np.zeros(8))
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=0, centroids=[c0, c1])]
        )
        with pytest.raises(ValueError, match="same dimensionality"):
            analysis_h5.write_labels(
                labels, tmp_path / "bad_emb.h5", save_embedding_vectors=True
            )

    def test_label_image_mixed_score_maps(self, tmp_path):
        """Mixed score_map shapes on PredictedLabelImage use 2D group layout."""
        video = Video(str(tmp_path / "v.mp4"))
        li0 = sio.PredictedLabelImage(
            data=np.ones((6, 6), dtype=np.int32),
            score=0.9,
            score_map=np.full((3, 3), 0.4, dtype=np.float32),
        )
        li1 = sio.PredictedLabelImage(
            data=np.ones((6, 6), dtype=np.int32),
            score=0.8,
            score_map=np.full((6, 6), 0.7, dtype=np.float32),
        )
        labels = Labels(
            labeled_frames=[
                LabeledFrame(video=video, frame_idx=0, label_images=[li0]),
                LabeledFrame(video=video, frame_idx=1, label_images=[li1]),
            ]
        )
        p = tmp_path / "li_mix_sm.h5"
        analysis_h5.write_labels(labels, p)
        with h5py.File(p, "r") as f:
            assert isinstance(f["label_images/score_maps/data"], h5py.Group)
            assert f["label_images/score_maps/data/0"].shape == (3, 3)
            assert f["label_images/score_maps/data/1"].shape == (6, 6)
        loaded = analysis_h5.read_labels(p)
        assert loaded[0].label_images[0].score_map.shape == (3, 3)
        assert loaded[1].label_images[0].score_map.shape == (6, 6)

    def test_events_filtered_by_frame_range(self, tmp_path):
        """Events outside [start_frame, end_frame) are excluded; overlapping kept."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (30, 10, 10, 1)}
        )
        e_before = sio.UserEvent(type="a", video=video, start_frame=0, end_frame=4)
        e_overlap = sio.UserEvent(type="a", video=video, start_frame=3, end_frame=8)
        e_inside = sio.UserEvent(type="a", video=video, start_frame=10, end_frame=12)
        e_after = sio.UserEvent(type="a", video=video, start_frame=15, end_frame=20)
        labels = Labels(videos=[video], events=[e_before, e_overlap, e_inside, e_after])
        p = tmp_path / "ev_range.h5"
        analysis_h5.write_labels(labels, p, start_frame=5, end_frame=15)
        loaded = analysis_h5.read_labels(p)
        assert [(e.start_frame, e.end_frame) for e in loaded.events] == [
            (3, 8),
            (10, 12),
        ]

    def test_3d_track_slotted_and_untracked(self, simple_skeleton, tmp_path):
        """3D poses without identities slot by Track (when present) or positionally."""
        v0 = Video(str(tmp_path / "cam0.mp4"))
        cam0 = sio.Camera(name="c0")
        t0 = sio.Track("mouse_a")
        inst_2d = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]), simple_skeleton, track=t0
        )
        lf0 = LabeledFrame(video=v0, frame_idx=0, instances=[inst_2d])
        session = sio.RecordingSession(camera_group=sio.CameraGroup(cameras=[cam0]))
        session.add_video(v0, cam0)
        ig = sio.InstanceGroup(
            instance_by_camera={cam0: inst_2d},
            instance_3d=sio.Instance3D(
                points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                skeleton=simple_skeleton,
            ),
        )
        session.frame_groups[0] = sio.FrameGroup(
            frame_idx=0, instance_groups=[ig], labeled_frame_by_camera={cam0: lf0}
        )
        labels = Labels(
            labeled_frames=[lf0], videos=[v0], tracks=[t0], sessions=[session]
        )
        p = tmp_path / "3d_tracked.h5"
        analysis_h5.write_labels(labels, p)
        with h5py.File(p, "r") as f:
            assert [s.decode() for s in f["track_names_3d"][:]] == ["mouse_a"]
            np.testing.assert_array_equal(f["identity_inds_3d"][:], [-1])
        loaded = analysis_h5.read_labels(p)
        lig = loaded.sessions[0].frame_groups[0].instance_groups[0]
        assert (
            lig.get_instance(loaded.sessions[0].camera_group.cameras[0])
            is loaded[0].instances[0]
        )

    def test_to_analysis_arrays_backwards_compat_and_new_kwargs(self, tmp_path):
        """to_analysis_arrays preserves 7/8-tuple signature and supports new kwargs."""
        from sleap_io.codecs.numpy import to_analysis_arrays

        skel = Skeleton(["a", "b"])
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (10, 10, 10, 1)}
        )
        inst = Instance.from_numpy(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            skeleton=skel,
            visible=[True, False],
            labeled=[True, True],
        )
        labels = Labels(
            labeled_frames=[LabeledFrame(video=video, frame_idx=4, instances=[inst])]
        )
        res7 = to_analysis_arrays(labels)
        assert len(res7) == 7
        assert np.all(np.isnan(res7[1][4, 0, 1]))

        res8 = to_analysis_arrays(
            labels,
            return_labeled=True,
            include_occluded=True,
            start_frame=3,
            end_frame=6,
        )
        assert len(res8) == 8
        assert res8[6] == 3  # first_frame
        assert res8[1].shape == (3, 1, 2, 2)
        np.testing.assert_allclose(res8[1][1, 0, 1], [3.0, 4.0])
        np.testing.assert_array_equal(res8[7][1, 0], [1, 1])

    def test_kitchen_sink_all_modalities_and_inspect(self, simple_skeleton, tmp_path):
        """Full SLP 3.0 file has zero compound datasets and passes inspect."""
        from shapely.geometry import box

        from sleap_io.io._slp_inspect import inspect_analysis_h5_file

        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (3, 16, 16, 1)}
        )
        track = sio.Track("t0")
        ident = sio.Identity("id0", metadata={"strain": "B6"})
        cat = sio.Category("mouse", metadata={"sex": "F"})
        inst = PredictedInstance.from_numpy(
            np.array([[2.0, 3.0], [4.0, 5.0]]),
            simple_skeleton,
            point_scores=np.array([0.9, 0.8]),
            score=0.85,
            track=track,
            identity=ident,
            identity_score=0.95,
            category=cat,
            category_score=0.88,
            identity_embedding=sio.Embedding(np.array([1.0, 2.0], dtype=np.float32)),
            visible=[True, False],
            labeled=[True, True],
            verified=[True, False],
        )
        inst.metadata["k"] = "v"

        cam0 = sio.Camera(name="cam0", size=(16, 16))
        sess = sio.RecordingSession(camera_group=sio.CameraGroup(cameras=[cam0]))
        sess.add_video(video, cam0)
        lf0 = LabeledFrame(
            video=video,
            frame_idx=0,
            instances=[inst],
            centroids=[sio.UserCentroid(x=3.0, y=4.0, instance=inst)],
            bboxes=[sio.UserBoundingBox(x1=1, y1=1, x2=6, y2=6, metadata={"m": 1})],
            rois=[sio.UserROI(geometry=box(0, 0, 8, 8))],
            masks=[sio.UserSegmentationMask.from_numpy(np.ones((8, 8), dtype=bool))],
            label_images=[sio.UserLabelImage(data=np.ones((8, 8), dtype=np.int32))],
            metadata={"frame_tag": "ok"},
        )
        lf1 = LabeledFrame(video=video, frame_idx=1, is_negative=True)
        sess.frame_groups[0] = sio.FrameGroup(
            frame_idx=0,
            instance_groups=[
                sio.InstanceGroup(
                    instance_by_camera={cam0: inst},
                    instance_3d=sio.Instance3D(
                        points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                        skeleton=simple_skeleton,
                    ),
                    identity=ident,
                )
            ],
            labeled_frame_by_camera={cam0: lf0},
        )
        ev = sio.UserEvent(type="groom", video=video, start_frame=0, end_frame=2)
        labels = Labels(
            labeled_frames=[lf0, lf1],
            videos=[video],
            tracks=[track],
            identities=[ident],
            categories=[cat],
            events=[ev],
            sessions=[sess],
        )

        p = tmp_path / "kitchen_sink.h5"
        sio.save_analysis_h5(
            labels,
            str(p),
            preset="standard",
            include_occluded=True,
            save_embedding_vectors=True,
        )
        _assert_no_compound_datasets(p)

        info = inspect_analysis_h5_file(p)
        assert info is not None
        assert info.preset == "standard"
        assert info.include_occluded is True
        expected_modalities = {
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
        }
        assert expected_modalities.issubset(set(info.modalities))

        loaded = sio.load_analysis_h5(str(p))
        assert len(loaded) == 2
        assert loaded[0].instances[0].point_states.tolist() == [
            sio.PointState.VISIBLE,
            sio.PointState.OCCLUDED,
        ]
        assert loaded[0].instances[0].metadata["k"] == "v"
        assert loaded[0].metadata["frame_tag"] == "ok"
        assert loaded[1].is_negative is True
        assert len(loaded.sessions) == 1
        assert len(loaded.events) == 1
        assert loaded[0].instances[0].identity_embedding is not None

    def test_untracked_pose_with_tracked_standalone_modality(
        self, simple_skeleton, tmp_path
    ):
        """Untracked poses are preserved when tracks exist only on standalone items."""
        video = Video(
            str(tmp_path / "v.mp4"), backend_metadata={"shape": (3, 100, 100, 1)}
        )
        t_bbox = sio.Track("bbox_only")
        inst = Instance.from_numpy(
            np.array([[10.0, 20.0], [30.0, 40.0]]), simple_skeleton, track=None
        )
        bbox = sio.UserBoundingBox(
            x1=0.0, y1=0.0, x2=50.0, y2=50.0, track=t_bbox, instance=inst
        )
        labels = Labels(
            labeled_frames=[
                LabeledFrame(video=video, frame_idx=0, instances=[inst], bboxes=[bbox])
            ],
            videos=[video],
            skeletons=[simple_skeleton],
            tracks=[t_bbox],
        )

        p = tmp_path / "untracked_pose_tracked_bbox.h5"
        sio.save_analysis_h5(labels, str(p), preset="standard")
        with h5py.File(p, "r") as f:
            assert f["tracks"].shape == (3, 1, 2, 2)
            assert [s.decode() for s in f["track_names"][:]] == [
                "track_0",
                "bbox_only",
            ]
            np.testing.assert_array_equal(f["bboxes/track_idx"][:], [1])
            np.testing.assert_array_equal(f["bboxes/instance_slot"][:], [0])

        loaded = sio.load_analysis_h5(str(p))
        assert len(loaded[0].instances) == 1
        np.testing.assert_allclose(loaded[0].instances[0].numpy(), inst.numpy())
        assert len(loaded[0].bboxes) == 1
        assert loaded[0].bboxes[0].track.name == "bbox_only"
        assert loaded[0].bboxes[0].instance is loaded[0].instances[0]


def test_write_warns_point_metadata_not_saved(tmp_path):
    """Point metadata, which analysis HDF5 doesn't store, is dropped with a warning."""
    skel = Skeleton(["a", "b"])
    video = Video("v.mp4", open_backend=False)
    inst = Instance.from_numpy(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        skel,
        point_metadata={"vis_p": [0.5, 0.9], "tag": ["x", None]},
    )
    labels = Labels([LabeledFrame(video, 0, instances=[inst])])
    with pytest.warns(UserWarning, match=r"Point metadata .*keys: tag, vis_p"):
        analysis_h5.write_labels(labels, tmp_path / "out.h5", video=0)
