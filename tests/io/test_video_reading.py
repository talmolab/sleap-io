"""Tests for methods in the sleap_io.io.video_reading file."""

import copy
import gc
import os
import pickle
import platform
import signal
import sys
import threading
import time
import warnings
from pathlib import Path

import attrs
import h5py
import imageio.v3 as iio
import numpy as np
import pytest
import tifffile
from numpy.testing import assert_equal
from PIL import Image
from pytest_httpserver import HTTPServer

import sleap_io as sio
from sleap_io.io import video_reading
from sleap_io.io.video_reading import (
    PYAV_PREFERRED_CODECS,
    CropVideoBackend,
    HDF5Video,
    ImageVideo,
    MediaVideo,
    TiffVideo,
    VideoBackend,
    _frame_timestamps,
    _FrameTimestamps,
    _has_tiff_orientation,
    _probe_video_codec,
    get_default_decoder_threads,
    get_default_frame_timestamps,
    set_default_decoder_threads,
    set_default_frame_timestamps,
)
from sleap_io.transform.frame import crop_frame
from tests.fixtures.videos import (
    AV1_SQUARE_SIZE,
    AV1_SQUARE_STEP,
    AV1_VIDEO_FRAMES,
    VFR_VIDEO_FRAMES,
    vfr_marker,
    vfr_pts_ms,
    write_marker_video,
)

try:
    import cv2
except ImportError:
    cv2 = None


def test_video_backend_from_filename(centered_pair_low_quality_path, slp_minimal_pkg):
    """Test initialization of `VideoBackend` object from filename."""
    backend = VideoBackend.from_filename(centered_pair_low_quality_path)
    assert type(backend) is MediaVideo
    assert backend.filename == centered_pair_low_quality_path
    assert backend.shape == (1100, 384, 384, 1)

    backend = VideoBackend.from_filename(slp_minimal_pkg)
    assert type(backend) is HDF5Video
    assert backend.filename == slp_minimal_pkg
    assert backend.shape == (1, 384, 384, 1)


def test_shape_caching(centered_pair_low_quality_path):
    backend = VideoBackend.from_filename(centered_pair_low_quality_path)
    assert backend._cached_shape is None
    assert backend.shape == (1100, 384, 384, 1)
    assert backend._cached_shape == (1100, 384, 384, 1)

    assert len(backend) == 1100
    assert backend.frames == 1100


def test_get_frame(centered_pair_low_quality_path):
    backend = VideoBackend.from_filename(centered_pair_low_quality_path)

    # First frame
    img = backend.get_frame(0)
    assert img.shape == (384, 384, 1)
    assert img.dtype == "uint8"

    # Last frame
    img = backend.get_frame(len(backend) - 1)
    assert img.shape == (384, 384, 1)
    assert img.dtype == "uint8"

    # Multi-frame
    imgs = backend.get_frames(np.arange(3))
    assert imgs.shape == (3, 384, 384, 1)
    assert imgs.dtype == "uint8"

    # __getitem__
    assert backend[0].shape == (384, 384, 1)
    assert backend[:3].shape == (3, 384, 384, 1)
    assert_equal(backend[:3], backend.get_frames(np.arange(3)))
    assert_equal(backend[-3:], backend.get_frames(range(1097, 1100)))
    assert_equal(backend[-3:-1], backend.get_frames(range(1097, 1099)))

    with pytest.raises(IndexError):
        backend.get_frame(1100)


@pytest.mark.parametrize("keep_open", [False, True])
def test_mediavideo(centered_pair_low_quality_path, keep_open):
    # Test with FFMPEG backend
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="FFMPEG", keep_open=keep_open
    )
    assert type(backend) is MediaVideo
    assert backend.filename == centered_pair_low_quality_path
    assert backend.shape == (1100, 384, 384, 1)
    assert backend[0].shape == (384, 384, 1)
    assert backend[:3].shape == (3, 384, 384, 1)
    if keep_open:
        assert backend._open_reader is not None
        assert backend[0].shape == (384, 384, 1)
        assert type(backend._open_reader).__name__ == "LegacyPlugin"
    else:
        assert backend._open_reader is None

    # Test with pyav backend (if installed)
    try:
        import av  # noqa: F401

        backend = VideoBackend.from_filename(
            centered_pair_low_quality_path, plugin="pyav", keep_open=keep_open
        )
        assert type(backend) is MediaVideo
        assert backend.filename == centered_pair_low_quality_path
        assert backend.shape == (1100, 384, 384, 1)
        assert backend[0].shape == (384, 384, 1)
        assert backend[:3].shape == (3, 384, 384, 1)
        if keep_open:
            assert backend._open_reader is not None
            assert backend[0].shape == (384, 384, 1)
            assert type(backend._open_reader).__name__ == "_PyAVPlugin"
        else:
            assert backend._open_reader is None
    except ImportError:
        pass

    # Test with opencv backend
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="opencv", keep_open=keep_open
    )
    assert type(backend) is MediaVideo
    assert backend.filename == centered_pair_low_quality_path
    assert backend.shape == (1100, 384, 384, 1)
    assert backend[0].shape == (384, 384, 1)
    assert backend[:3].shape == (3, 384, 384, 1)
    if keep_open:
        assert backend._open_reader is not None
        assert backend[0].shape == (384, 384, 1)
        assert type(backend._open_reader).__name__ == "VideoCapture"
    else:
        assert backend._open_reader is None


@pytest.mark.parametrize("keep_open", [False, True])
def test_hdf5video_rank4(centered_pair_low_quality_path, tmp_path, keep_open):
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, keep_open=keep_open
    )
    imgs = backend[:3]
    assert imgs.shape == (3, 384, 384, 1)

    with h5py.File(tmp_path / "test.h5", "w") as f:
        f.create_dataset("images", data=imgs)

    backend = VideoBackend.from_filename(tmp_path / "test.h5")
    assert type(backend) is HDF5Video

    assert backend.shape == (3, 384, 384, 1)
    assert backend[0].shape == (384, 384, 1)
    assert backend[:].shape == (3, 384, 384, 1)
    assert not backend.has_embedded_images
    if keep_open:
        assert backend._open_reader is not None
        assert backend[0].shape == (384, 384, 1)


def test_hdf5video_embedded(slp_minimal_pkg):
    backend = VideoBackend.from_filename(slp_minimal_pkg)
    assert type(backend) is HDF5Video

    assert backend.shape == (1, 384, 384, 1)
    assert backend.dataset == "video0/video"
    assert backend[0].shape == (384, 384, 1)
    assert backend[[0]].shape == (1, 384, 384, 1)
    assert (
        backend.source_filename
        == "tests/data/json_format_v1/centered_pair_low_quality.mp4"
    )
    assert backend.has_embedded_images


def test_hdf5video_get_frame_raw_bytes(slp_minimal_pkg):
    """Test get_frame_raw_bytes() method of HDF5Video for fast path copying."""
    backend = VideoBackend.from_filename(slp_minimal_pkg)
    assert type(backend) is HDF5Video
    assert backend.has_embedded_images

    # Get raw bytes for frame 0
    raw_bytes = backend.get_frame_raw_bytes(0)

    # Should return int8 numpy array with PNG bytes
    assert raw_bytes is not None
    assert isinstance(raw_bytes, np.ndarray)
    assert raw_bytes.dtype == np.int8

    # Verify PNG magic bytes (137, 80, 78, 71 = \x89PNG)
    # These are stored as int8, so 137 becomes -119
    png_magic = raw_bytes[:4].view(np.uint8)
    assert list(png_magic) == [137, 80, 78, 71]

    # Raw bytes should decode to the same image as normal read
    decoded_via_backend = backend[0]
    import cv2

    decoded_from_raw = cv2.imdecode(raw_bytes.view(np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded_from_raw.ndim == 2:
        decoded_from_raw = np.expand_dims(decoded_from_raw, axis=-1)
    assert decoded_via_backend.shape == decoded_from_raw.shape
    np.testing.assert_array_equal(decoded_via_backend, decoded_from_raw)


def test_hdf5video_get_frame_raw_bytes_unavailable_frame(slp_minimal_pkg):
    """Test get_frame_raw_bytes() returns None for unavailable frames."""
    backend = VideoBackend.from_filename(slp_minimal_pkg)
    assert type(backend) is HDF5Video

    # Frame 999 doesn't exist (only frame 0 is embedded)
    raw_bytes = backend.get_frame_raw_bytes(999)
    assert raw_bytes is None


def test_hdf5video_get_frame_raw_bytes_non_embedded(tmpdir):
    """Test get_frame_raw_bytes() returns None for non-embedded HDF5 videos."""
    # Create an HDF5 file with raw image data (not encoded)
    h5_path = str(tmpdir / "raw_video.h5")
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("video", data=np.zeros((5, 64, 64, 1), dtype=np.uint8))
        ds.attrs["format"] = "hdf5"  # Raw format, not encoded

    backend = HDF5Video(filename=h5_path, dataset="video")
    assert not backend.has_embedded_images

    # Should return None because images are not encoded
    raw_bytes = backend.get_frame_raw_bytes(0)
    assert raw_bytes is None


def test_hdf5video_get_frame_raw_bytes_keep_open_false(slp_minimal_pkg):
    """Test get_frame_raw_bytes() works with keep_open=False."""
    backend = HDF5Video.from_filename(slp_minimal_pkg, keep_open=False)
    assert type(backend) is HDF5Video
    assert backend.keep_open is False

    # Get raw bytes for frame 0 - should work with keep_open=False
    raw_bytes = backend.get_frame_raw_bytes(0)

    # Should still return valid PNG bytes
    assert raw_bytes is not None
    assert isinstance(raw_bytes, np.ndarray)

    # Verify PNG magic bytes
    png_magic = raw_bytes[:4].view(np.uint8)
    assert list(png_magic) == [137, 80, 78, 71]


def test_hdf5video_pickle_drops_reader(slp_minimal_pkg):
    """Pickling an HDF5Video drops the open reader and stays readable."""
    backend = VideoBackend.from_filename(slp_minimal_pkg)
    assert type(backend) is HDF5Video

    # Force the cached reader handle to be populated by reading a frame.
    _ = backend[0]
    assert backend._open_reader is not None

    restored = pickle.loads(pickle.dumps(backend))
    assert type(restored) is HDF5Video

    # The unpicklable h5py handle must not survive the round-trip.
    assert restored._open_reader is None
    assert restored._url_file is None

    # Shape (and lazy reopening) still works after unpickling.
    assert restored.shape == backend.shape
    assert_equal(restored[0], backend[0])


def test_hdf5video_url_reads_frames(httpserver, slp_minimal_pkg):
    """An HDF5Video with a URL filename reads frames via fsspec over HTTP.

    The fixture is served with a plain 200 (no Range/206 support) to confirm
    small files load via a full read.
    """
    file_bytes = Path(slp_minimal_pkg).read_bytes()
    httpserver.expect_request("/labels.pkg.slp").respond_with_data(
        file_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/labels.pkg.slp")

    # Construct the HDF5Video directly against the URL and exercise _open_h5.
    # Use the "download" stream mode (full read into memory) so it works against
    # a server that only returns 200 with no Range support.
    backend = HDF5Video(filename=url, dataset=None, keep_open=False)
    object.__setattr__(backend, "_url_stream_mode", "download")
    object.__setattr__(backend, "_url_file", None)
    assert type(backend) is HDF5Video

    # Re-run heuristic detection over the URL now that download mode is set so
    # the embedded image format/dataset are read from the remote file.
    backend.__attrs_post_init__()
    assert backend.dataset == "video0/video"
    assert backend.has_embedded_images

    # _open_h5() should open the remote file and yield a usable handle.
    with backend._open_h5() as f:
        assert "video0/video" in f

    # Reading the first frame should pull bytes over HTTP and decode them.
    frame = backend[0]
    assert frame.shape == (384, 384, 1)

    # Compare against a local read of the same fixture for parity.
    local = HDF5Video(filename=slp_minimal_pkg, dataset="video0/video", keep_open=False)
    assert_equal(frame, local[0])


def test_hdf5video_post_init_closes_probe_handle_local(slp_minimal_pkg):
    """`__attrs_post_init__` does not leak the probe HDF5 handle (local).

    Re-running the heuristic probe must leave no open h5py file handle behind:
    the probe handle is closed in a `finally` block regardless of early returns.
    """
    backend = HDF5Video(filename=slp_minimal_pkg, dataset=None, keep_open=False)
    # The post-init probe ran during construction; it must not have stashed an
    # open file handle (local files have no cached `_url_file`).
    assert backend._url_file is None
    # Re-running the probe explicitly must also leave nothing dangling.
    backend.__attrs_post_init__()
    assert backend._url_file is None
    # Opening a fresh handle and checking the file object closes cleanly proves
    # the probe did not hold the file open exclusively.
    with h5py.File(slp_minimal_pkg, "r") as f:
        assert "video0/video" in f


def test_hdf5video_post_init_releases_probe_url_file(httpserver, slp_minimal_pkg):
    """`__attrs_post_init__` releases a URL file-like opened solely to probe.

    A probe-time open must not leak the cached fsspec `_url_file`, so that a
    later (possibly authenticated) read reopens cleanly rather than reusing the
    probe handle.
    """
    file_bytes = Path(slp_minimal_pkg).read_bytes()
    httpserver.expect_request("/labels.pkg.slp").respond_with_data(
        file_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/labels.pkg.slp")

    backend = HDF5Video(filename=url, dataset=None, keep_open=False)
    object.__setattr__(backend, "_url_stream_mode", "download")
    object.__setattr__(backend, "_url_file", None)

    backend.__attrs_post_init__()
    # The probe detected the embedded dataset...
    assert backend.dataset == "video0/video"
    # ...but did not leave the cached fsspec file-like dangling.
    assert backend._url_file is None


def test_hdf5video_close_releases_url_file(httpserver, slp_minimal_pkg):
    """`HDF5Video.close()` closes and drops the cached fsspec URL file-like."""
    file_bytes = Path(slp_minimal_pkg).read_bytes()
    httpserver.expect_request("/labels.pkg.slp").respond_with_data(
        file_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/labels.pkg.slp")

    backend = HDF5Video(
        filename=url, dataset=None, keep_open=True, url_stream_mode="download"
    )
    _ = backend[0]
    assert backend._url_file is not None
    assert backend._open_reader is not None
    url_file = backend._url_file

    backend.close()
    assert backend._url_file is None
    assert backend._open_reader is None
    # The fsspec/BytesIO handle is deterministically closed, not left to GC.
    assert url_file.closed is True


def test_hdf5video_close_idempotent(httpserver, slp_minimal_pkg):
    """`HDF5Video.close()` is safe to call twice (no raise, stays released)."""
    file_bytes = Path(slp_minimal_pkg).read_bytes()
    httpserver.expect_request("/labels.pkg.slp").respond_with_data(
        file_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/labels.pkg.slp")

    backend = HDF5Video(
        filename=url, dataset=None, keep_open=True, url_stream_mode="download"
    )
    _ = backend[0]
    backend.close()
    backend.close()  # second call must not raise
    assert backend._url_file is None
    assert backend._open_reader is None


def test_hdf5video_close_local_releases_reader(slp_minimal_pkg):
    """`HDF5Video.close()` releases the local reader; reopens lazily."""
    backend = HDF5Video(filename=slp_minimal_pkg, dataset="video0/video")
    _ = backend[0]
    assert backend._open_reader is not None
    assert backend._url_file is None  # local files have no URL file-like

    backend.close()
    assert backend._open_reader is None
    assert backend._url_file is None
    # The reader is lazily reopened on the next read.
    assert backend[0].shape == (384, 384, 1)


def test_hdf5video_close_preserves_url_context(httpserver, slp_minimal_pkg):
    """`close()` releases handles but keeps the URL auth/stream context.

    The auth headers and stream mode must survive a close so a reopened read
    stays authenticated.
    """
    file_bytes = Path(slp_minimal_pkg).read_bytes()
    httpserver.expect_request("/labels.pkg.slp").respond_with_data(
        file_bytes, content_type="application/octet-stream"
    )
    url = httpserver.url_for("/labels.pkg.slp")

    backend = HDF5Video(
        filename=url,
        dataset=None,
        keep_open=True,
        url_headers={"Authorization": "Bearer x"},
        url_stream_mode="download",
    )
    _ = backend[0]
    backend.close()
    assert backend._url_headers == {"Authorization": "Bearer x"}
    assert backend._url_stream_mode == "download"


def test_mediavideo_close_releases_reader(centered_pair_low_quality_path):
    """`VideoBackend.close()` releases a MediaVideo reader (close or release)."""
    backend = VideoBackend.from_filename(centered_pair_low_quality_path, keep_open=True)
    assert type(backend) is MediaVideo
    _ = backend[0]
    assert backend._open_reader is not None
    reader = backend._open_reader

    backend.close()
    assert backend._open_reader is None
    # An OpenCV VideoCapture is genuinely released (no longer opened); an
    # imageio reader is closed. The duck-typed closer handles both.
    if hasattr(reader, "isOpened"):
        assert reader.isOpened() is False
    # Reopens lazily on the next read.
    assert backend[0] is not None

    # A subsequent read still works (reopens the URL lazily).
    frame = backend[0]
    assert frame.shape == (384, 384, 1)


def test_hdf5video_get_frame_raw_bytes_fixed_length(tmpdir):
    """Test get_frame_raw_bytes() with fixed-length dataset (strips trailing zeros)."""
    import cv2

    # Create a test image and encode it to PNG
    test_img = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".png", test_img)
    png_bytes = encoded.flatten().astype(np.int8)

    # Create HDF5 with fixed-length dataset (padded with zeros)
    h5_path = str(tmpdir / "fixed_length.h5")
    max_size = len(png_bytes) + 1000  # Add padding space
    with h5py.File(h5_path, "w") as f:
        ds = f.create_dataset("video", shape=(1, max_size), dtype=np.int8)
        ds[0, : len(png_bytes)] = png_bytes  # Rest is zeros (padding)
        ds.attrs["format"] = "png"
        ds.attrs["imgformat"] = "png"

    # Read back with get_frame_raw_bytes - should strip trailing zeros
    backend = HDF5Video(filename=h5_path, dataset="video", keep_open=False)
    assert backend.has_embedded_images is True

    raw_bytes = backend.get_frame_raw_bytes(0)
    assert raw_bytes is not None

    # Should have stripped trailing zeros - length should match original
    assert len(raw_bytes) == len(png_bytes)
    np.testing.assert_array_equal(raw_bytes, png_bytes)


def test_imagevideo(centered_pair_frame_paths):
    backend = VideoBackend.from_filename(centered_pair_frame_paths)
    assert type(backend) is ImageVideo
    assert backend.shape == (3, 384, 384, 1)
    assert backend[0].shape == (384, 384, 1)
    assert backend[:3].shape == (3, 384, 384, 1)

    img_folder = Path(centered_pair_frame_paths[0]).parent
    imgs = ImageVideo.find_images(img_folder)
    assert imgs == centered_pair_frame_paths

    backend = VideoBackend.from_filename(img_folder)
    assert type(backend) is ImageVideo
    assert backend.shape == (3, 384, 384, 1)

    backend = VideoBackend.from_filename(centered_pair_frame_paths[0])
    assert type(backend) is ImageVideo
    assert backend.shape == (1, 384, 384, 1)


class _UnindexableList(list):
    """A list whose items cannot be fetched by index, only iterated."""

    def __getitem__(self, ind):
        raise AssertionError("frame reads must not index the filename list")


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_imagevideo_reads_do_not_index_filename(centered_pair_frame_paths, plugin):
    """Per-frame reads use the compact path lookup, not the `filename` list.

    Indexing a list of `str` writes the item's reference count, which copies its
    memory page into forked workers that share the parent heap copy-on-write.
    """
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    reference = ImageVideo(centered_pair_frame_paths, plugin=plugin)
    backend = ImageVideo(_UnindexableList(centered_pair_frame_paths), plugin=plugin)

    assert backend.shape == reference.shape
    for i in range(len(centered_pair_frame_paths)):
        assert_equal(backend.get_frame(i), reference.get_frame(i))
        assert_equal(
            backend.get_frame(i, downscale=2), reference.get_frame(i, downscale=2)
        )
        assert backend.get_frame_size(i) == (384, 384)
        assert_equal(backend.get_frame_raw_bytes(i), reference.get_frame_raw_bytes(i))
    assert_equal(backend[0:3], reference[0:3])


def test_imagevideo_frame_path(tmp_path, centered_pair_frame_paths):
    backend = ImageVideo(centered_pair_frame_paths)
    assert [backend._frame_path(i) for i in range(3)] == centered_pair_frame_paths
    assert backend._frame_path(-1) == centered_pair_frame_paths[-1]
    assert backend._frame_path(np.int64(1)) == centered_pair_frame_paths[1]
    with pytest.raises(IndexError):
        backend._frame_path(3)
    with pytest.raises(IndexError):
        backend._frame_path(-4)

    # A single path is looked up as a one-item list.
    single_path = Path(centered_pair_frame_paths[0])
    assert ImageVideo(single_path)._frame_path(0) == str(single_path)

    # Non-ASCII paths and `Path` objects round-trip.
    unicode_path = tmp_path / "größe 画像.jpg"
    unicode_path.write_bytes(Path(centered_pair_frame_paths[0]).read_bytes())
    # Read with Pillow: `cv2.imread` cannot open non-ASCII paths on Windows.
    backend = ImageVideo([unicode_path, centered_pair_frame_paths[1]], plugin="imageio")
    assert backend._frame_path(0) == str(unicode_path)
    assert_equal(backend[0], ImageVideo(centered_pair_frame_paths, plugin="imageio")[0])


def test_imagevideo_filename_reassignment(centered_pair_frame_paths):
    """Reassigning `filename` rebuilds the path lookup on the next read."""
    backend = ImageVideo(centered_pair_frame_paths[:1])
    backend.filename = list(reversed(centered_pair_frame_paths))
    assert backend._frame_path(0) == centered_pair_frame_paths[-1]
    assert_equal(backend.get_frame(0), ImageVideo(centered_pair_frame_paths)[2])


def test_imagevideo_pickle_and_copy(centered_pair_frame_paths):
    """Pickling and copying keep the paths and rebuild the lookup."""
    backend = ImageVideo(centered_pair_frame_paths)
    expected = backend[0:3]
    for clone in (
        pickle.loads(pickle.dumps(backend)),
        copy.deepcopy(backend),
        copy.copy(backend),
    ):
        assert clone.filename == centered_pair_frame_paths
        assert clone._path_source is clone.filename
        assert_equal(clone[0:3], expected)
    # The derived lookup is not stored in the pickled state.
    state = backend.__getstate__()
    assert state["_path_bytes"] is None and state["_path_offsets"] is None
    # The lookup does not affect equality.
    assert ImageVideo(centered_pair_frame_paths) == ImageVideo(
        centered_pair_frame_paths
    )


def test_imagevideo_get_frame_raw_bytes(tmp_path, centered_pair_frame_paths):
    """ImageVideo.get_frame_raw_bytes returns source bytes for JPEG/PNG, else None."""
    import cv2

    # JPEG source: returns the exact file bytes.
    backend = ImageVideo(centered_pair_frame_paths)
    raw = backend.get_frame_raw_bytes(0)
    assert raw is not None
    assert raw.dtype == np.dtype("int8")
    assert raw.tobytes() == Path(centered_pair_frame_paths[0]).read_bytes()

    # Unsupported (non-PNG/JPEG) format returns None -> caller re-encodes instead.
    bmp = tmp_path / "frame.bmp"
    cv2.imwrite(str(bmp), np.zeros((8, 8, 3), dtype=np.uint8))
    assert ImageVideo([str(bmp)]).get_frame_raw_bytes(0) is None

    # Unreadable file returns None (does not raise).
    missing = tmp_path / "gone.jpg"
    cv2.imwrite(str(missing), np.zeros((8, 8, 3), dtype=np.uint8))
    backend_missing = ImageVideo([str(missing)])
    missing.unlink()
    assert backend_missing.get_frame_raw_bytes(0) is None


def _oriented_rgb_image() -> np.ndarray:
    """Return a 30x40 RGB image with distinct, asymmetric corner markers."""
    img = np.full((30, 40, 3), 64, dtype=np.uint8)
    img[:5, :10] = (255, 0, 0)
    img[-5:, -10:] = (0, 0, 255)
    return img


def _save_with_orientation(path: Path, img: np.ndarray, orientation: int) -> Path:
    """Save an image with PIL, tagging it with an EXIF/TIFF `Orientation`."""
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.fromarray(img).save(path, exif=exif.tobytes(), quality=95)
    return path


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_imagevideo_jpeg_orientation_not_applied(tmp_path, plugin, orientation):
    """JPEG frames and shape are the stored pixels, ignoring EXIF orientation."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    img = _oriented_rgb_image()
    tagged = _save_with_orientation(tmp_path / "tagged.jpg", img, orientation)
    untagged = tmp_path / "untagged.jpg"
    Image.fromarray(img).save(untagged, quality=95)
    expected = iio.imread(untagged)

    backend = ImageVideo([str(tagged)], plugin=plugin)
    assert backend.shape == (1, 30, 40, 3)
    assert_equal(backend[0], expected)


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_imagevideo_tiff_orientation_not_applied(tmp_path, plugin, orientation):
    """TIFF frames and shape are the stored pixels with both plugins.

    OpenCV applies the TIFF `Orientation` tag even with `IMREAD_UNCHANGED` (flipping
    orientations 2-4 and failing on 5-8), so the opencv plugin must not decode
    oriented TIFFs itself.
    """
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    img = _oriented_rgb_image()
    path = _save_with_orientation(tmp_path / "tagged.tif", img, orientation)

    backend = ImageVideo([str(path)], plugin=plugin)
    assert backend.shape == (1, 30, 40, 3)
    assert_equal(backend[0], img)


def test_has_tiff_orientation(tmp_path):
    img = _oriented_rgb_image()
    assert _has_tiff_orientation(str(tmp_path / "missing.png")) is False
    plain = tmp_path / "plain.tif"
    Image.fromarray(img).save(plain)
    assert _has_tiff_orientation(str(plain)) is False
    top_left = _save_with_orientation(tmp_path / "o1.tif", img, 1)
    assert _has_tiff_orientation(str(top_left)) is False
    rotated = _save_with_orientation(tmp_path / "o6.TIFF", img, 6)
    assert _has_tiff_orientation(str(rotated)) is True
    # JPEG orientation is ignored by every decoder, so it is not reported.
    jpeg = _save_with_orientation(tmp_path / "o6.jpg", img, 6)
    assert _has_tiff_orientation(str(jpeg)) is False


def _smooth_image(height: int, width: int, channels: int) -> np.ndarray:
    """Return a smooth uint8 gradient image (squeezed to 2D for one channel)."""
    yy, xx = np.mgrid[:height, :width]
    planes = [
        (64 + 64 * np.sin(xx / 17.0) + 48 * np.cos(yy / 13.0)) + 16 * c
        for c in range(channels)
    ]
    img = np.clip(np.stack(planes, axis=-1), 0, 255).astype(np.uint8)
    return img[..., 0] if channels == 1 else img


def _block_mean(img: np.ndarray, k: int) -> np.ndarray:
    """Downscale an `(H, W, C)` image whose sides are multiples of `k` by `k`."""
    h, w, c = img.shape
    return img.reshape(h // k, k, w // k, k, c).astype(float).mean(axis=(1, 3))


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("downscale", [2, 4, 8])
@pytest.mark.parametrize("channels", [3, 1])
def test_imagevideo_downscale_jpeg(tmp_path, plugin, downscale, channels):
    """JPEG frames decode at reduced size and match a full decode downscaled."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    path = tmp_path / "img.jpg"
    Image.fromarray(_smooth_image(96, 160, channels)).save(path, quality=95)

    backend = ImageVideo([str(path)], plugin=plugin)
    full = backend.get_frame(0)
    reduced = backend.get_frame(0, downscale=downscale)

    assert full.shape == (96, 160, channels)
    assert reduced.shape == (96 // downscale, 160 // downscale, channels)
    assert reduced.dtype == full.dtype
    assert backend.grayscale is (channels == 1)
    # Equal to the full decode at reduced size, up to libjpeg's DCT scaling.
    diff = np.abs(reduced.astype(float) - _block_mean(full, downscale))
    assert diff.mean() < 1.5


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("downscale", [2, 4, 8])
def test_imagevideo_downscale_odd_size(tmp_path, plugin, downscale):
    """Sides that are not multiples of the factor round up, like libjpeg."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    path = tmp_path / "img.jpg"
    Image.fromarray(_smooth_image(101, 203, 3)).save(path, quality=95)

    reduced = ImageVideo([str(path)], plugin=plugin).get_frame(0, downscale)
    assert reduced.shape == (-(-101 // downscale), -(-203 // downscale), 3)


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_imagevideo_downscale_matches_plugins(tmp_path, plugin):
    """Reduced RGB frames are in RGB order with either plugin."""
    if cv2 is None:
        pytest.skip("OpenCV not installed")
    path = tmp_path / "img.jpg"
    Image.fromarray(_smooth_image(96, 160, 3)).save(path, quality=95)

    reduced = ImageVideo([str(path)], plugin=plugin).get_frame(0, downscale=2)
    other = "imageio" if plugin == "opencv" else "opencv"
    expected = ImageVideo([str(path)], plugin=other).get_frame(0, downscale=2)
    assert np.abs(reduced.astype(int) - expected.astype(int)).max() <= 2


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_imagevideo_downscale_forced_grayscale(tmp_path, plugin):
    """`grayscale=True` keeps the first channel of reduced RGB frames."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    path = tmp_path / "img.jpg"
    Image.fromarray(_smooth_image(96, 160, 3)).save(path, quality=95)

    color = ImageVideo([str(path)], plugin=plugin, grayscale=False)
    gray = ImageVideo([str(path)], plugin=plugin, grayscale=True)
    reduced = gray.get_frame(0, downscale=4)
    assert reduced.shape == (24, 40, 1)
    assert_equal(reduced, color.get_frame(0, downscale=4)[..., [0]])


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_imagevideo_downscale_orientation_not_applied(tmp_path, plugin, orientation):
    """Reduced JPEG frames and sizes ignore EXIF orientation, like full reads."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    img = _smooth_image(96, 160, 3)
    tagged = _save_with_orientation(tmp_path / "tagged.jpg", img, orientation)
    untagged = tmp_path / "untagged.jpg"
    Image.fromarray(img).save(untagged, quality=95)

    backend = ImageVideo([str(tagged)], plugin=plugin)
    expected = ImageVideo([str(untagged)], plugin=plugin).get_frame(0, downscale=2)
    assert backend.get_frame_size(0) == (96, 160)
    assert_equal(backend.get_frame(0, downscale=2), expected)


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_imagevideo_downscale_png_full_frame(tmp_path, plugin):
    """Formats that cannot decode at reduced size return the full frame."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    path = tmp_path / "img.png"
    Image.fromarray(_smooth_image(30, 40, 3)).save(path)

    backend = ImageVideo([str(path)], plugin=plugin)
    assert_equal(backend.get_frame(0, downscale=4), backend.get_frame(0))


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_imagevideo_downscale_one_matches_get_frame(centered_pair_frame_paths, plugin):
    """`downscale=1` is a full read, identical to indexing."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not installed")
    backend = ImageVideo(centered_pair_frame_paths, plugin=plugin)
    reference = ImageVideo(centered_pair_frame_paths, plugin=plugin)
    for i in range(len(centered_pair_frame_paths)):
        assert_equal(backend.get_frame(i, downscale=1), reference[i])
    assert backend.get_frame(0, downscale=2).shape == (192, 192, 1)


def test_imagevideo_downscale_unreadable_jpeg(tmp_path):
    """The opencv plugin raises for a JPEG that Pillow opens but libjpeg rejects."""
    if cv2 is None:
        pytest.skip("OpenCV not installed")
    good = tmp_path / "good.jpg"
    bad = tmp_path / "bad.jpg"
    Image.fromarray(_smooth_image(30, 40, 3)).save(good)
    data = bytearray(good.read_bytes())
    # Corrupt the first Huffman table: its code counts now sum far past 256, which
    # libjpeg rejects, while Pillow skips the table when opening the header.
    dht = data.find(b"\xff\xc4")
    data[dht + 5 : dht + 21] = b"\xff" * 16
    bad.write_bytes(bytes(data))

    backend = ImageVideo([str(good), str(bad)], plugin="opencv")
    with pytest.raises(ValueError, match="Failed to read image"):
        backend.get_frame(1, downscale=2)


@pytest.mark.parametrize("downscale", [0, 3, 16, 2.5])
def test_get_frame_invalid_downscale(centered_pair_frame_paths, downscale):
    backend = ImageVideo(centered_pair_frame_paths)
    with pytest.raises(ValueError, match="downscale"):
        backend.get_frame(0, downscale=downscale)


def test_get_frame_downscale_out_of_range(centered_pair_frame_paths):
    backend = ImageVideo(centered_pair_frame_paths)
    with pytest.raises(IndexError):
        backend.get_frame(3, downscale=2)


def test_get_frame_integral_float_downscale(centered_pair_frame_paths):
    backend = ImageVideo(centered_pair_frame_paths)
    assert backend.get_frame(0, downscale=2.0).shape == (192, 192, 1)


def test_imagevideo_get_frame_size(tmp_path):
    """Per-image sizes come from the file headers, even when images differ."""
    jpg = tmp_path / "a.jpg"
    png = tmp_path / "b.png"
    Image.fromarray(_smooth_image(101, 203, 3)).save(jpg)
    Image.fromarray(_smooth_image(30, 40, 1)).save(png)

    backend = ImageVideo([str(jpg), str(png)])
    assert backend.get_frame_size(0) == (101, 203)
    assert backend.get_frame_size(1) == (30, 40)
    with pytest.raises(IndexError):
        backend.get_frame_size(2)


def test_media_video_downscale_and_frame_size(centered_pair_low_quality_path):
    """Backends that cannot reduce return full frames and the video size."""
    backend = MediaVideo(centered_pair_low_quality_path)
    assert_equal(backend.get_frame(5, downscale=4), backend.get_frame(5))
    assert backend.get_frame_size(5) == (384, 384)
    with pytest.raises(IndexError):
        backend.get_frame_size(len(backend))


def test_crop_backend_downscale_and_frame_size(centered_pair_frame_paths):
    """Cropped views read full crops and report the crop size."""
    crop = CropVideoBackend.wrap(
        ImageVideo(centered_pair_frame_paths), (10, 20, 110, 70)
    )
    assert crop.get_frame_size(0) == (50, 100)
    assert_equal(crop.get_frame(0, downscale=2), crop.get_frame(0))


def test_opencv_bgr_to_rgb_conversion(tmp_path):
    """Test that OpenCV backend correctly converts BGR to RGB."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        pytest.skip("OpenCV not installed")

    # Create a test video with known color pattern
    # We'll create a simple video with distinct R, G, B channels
    video_path = tmp_path / "test_color.mp4"
    height, width = 100, 100
    fps = 1

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    # Frame 1: Pure red (BGR: [0, 0, 255])
    frame1 = np.zeros((height, width, 3), dtype=np.uint8)
    frame1[:, :, 2] = 255  # Red channel in BGR
    writer.write(frame1)

    # Frame 2: Pure green (BGR: [0, 255, 0])
    frame2 = np.zeros((height, width, 3), dtype=np.uint8)
    frame2[:, :, 1] = 255  # Green channel
    writer.write(frame2)

    # Frame 3: Pure blue (BGR: [255, 0, 0])
    frame3 = np.zeros((height, width, 3), dtype=np.uint8)
    frame3[:, :, 0] = 255  # Blue channel in BGR
    writer.write(frame3)

    writer.release()

    # Test reading with OpenCV backend
    backend = MediaVideo(str(video_path), plugin="opencv", keep_open=False)

    # Test single frame reading (with tolerance for compression artifacts)
    frame = backend._read_frame(0)
    # Should be red in RGB (255, 0, 0) - allow for compression artifacts
    assert frame[50, 50, 0] > 240  # R channel should be high
    assert frame[50, 50, 1] < 20  # G channel should be low
    assert frame[50, 50, 2] < 20  # B channel should be low

    frame = backend._read_frame(1)
    # Should be green in RGB (0, 255, 0)
    assert frame[50, 50, 0] < 20  # R channel should be low
    assert frame[50, 50, 1] > 240  # G channel should be high
    assert frame[50, 50, 2] < 20  # B channel should be low

    frame = backend._read_frame(2)
    # Should be blue in RGB (0, 0, 255)
    assert frame[50, 50, 0] < 20  # R channel should be low
    assert frame[50, 50, 1] < 20  # G channel should be low
    assert frame[50, 50, 2] > 240  # B channel should be high

    # Test batch frame reading
    frames = backend._read_frames([0, 1, 2])
    # Frame 0: red (with tolerance)
    assert (
        frames[0, 50, 50, 0] > 240
        and frames[0, 50, 50, 1] < 20
        and frames[0, 50, 50, 2] < 20
    )
    # Frame 1: green
    assert (
        frames[1, 50, 50, 0] < 20
        and frames[1, 50, 50, 1] > 240
        and frames[1, 50, 50, 2] < 20
    )
    # Frame 2: blue
    assert (
        frames[2, 50, 50, 0] < 20
        and frames[2, 50, 50, 1] < 20
        and frames[2, 50, 50, 2] > 240
    )


def test_opencv_keep_open_reader_initialization(tmp_path):
    """Test that OpenCV backend correctly initializes reader with keep_open=True."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        pytest.skip("OpenCV not installed")

    # Create a simple test video
    video_path = tmp_path / "test_keep_open.mp4"
    height, width = 50, 50
    fps = 1
    num_frames = 5

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    for i in range(num_frames):
        # Create frames with different intensities for identification
        frame = np.full((height, width, 3), i * 50, dtype=np.uint8)
        writer.write(frame)

    writer.release()

    # Test with keep_open=True
    backend = MediaVideo(str(video_path), plugin="opencv", keep_open=True)

    # Initially no open reader
    assert backend._open_reader is None

    # First read should create the reader
    frame1 = backend._read_frame(0)
    assert backend._open_reader is not None
    assert type(backend._open_reader).__name__ == "VideoCapture"
    first_reader = backend._open_reader

    # Subsequent reads should use the same reader
    frame2 = backend._read_frame(1)
    assert backend._open_reader is first_reader  # Same object

    # Test random access with the persistent reader
    frame4 = backend._read_frame(3)
    assert backend._open_reader is first_reader

    # Verify frame content is correct (intensity should match frame index * 50)
    # Allow for compression artifacts
    assert np.mean(frame1) == pytest.approx(0, abs=5)
    assert np.mean(frame2) == pytest.approx(50, abs=5)
    assert np.mean(frame4) == pytest.approx(150, abs=5)

    # Test with keep_open=False for comparison
    backend2 = MediaVideo(str(video_path), plugin="opencv", keep_open=False)

    # Should not maintain an open reader
    assert backend2._open_reader is None
    frame = backend2._read_frame(0)
    assert backend2._open_reader is None  # Reader not kept after read

    # Verify we can still read frames correctly
    assert np.mean(frame) == pytest.approx(0, abs=5)


def test_tiff_single_page(single_page_tiff_path):
    """Test that single-page TIFF files are handled by ImageVideo backend."""
    backend = VideoBackend.from_filename(single_page_tiff_path)
    assert type(backend) is ImageVideo
    assert backend.num_frames == 1

    # Test frame reading
    frame = backend.get_frame(0)
    assert frame.shape == (128, 128, 1)  # Grayscale
    assert frame.dtype == np.uint8

    # Test that we can't read beyond the single frame
    with pytest.raises(IndexError):
        backend.get_frame(1)


def test_tiff_multipage(multipage_tiff_path):
    """Test that multi-page TIFF files are handled by TiffVideo backend."""
    backend = VideoBackend.from_filename(multipage_tiff_path)
    assert type(backend) is TiffVideo
    assert backend.num_frames == 8

    # Test reading individual frames
    frame0 = backend.get_frame(0)
    assert frame0.shape == (128, 128, 1)
    assert frame0.dtype == np.uint8

    frame7 = backend.get_frame(7)
    assert frame7.shape == (128, 128, 1)

    # Test reading multiple frames
    frames = backend.get_frames([0, 3, 7])
    assert frames.shape == (3, 128, 128, 1)

    # Test frame index bounds
    with pytest.raises(IndexError):
        backend.get_frame(8)

    # Test slicing
    frames_slice = backend[2:5]
    assert frames_slice.shape == (3, 128, 128, 1)


def test_tiff_stacked_channels(stacked_tiff_path):
    """Test that stacked TIFF (H,W,T) is handled by TiffVideo backend."""
    backend = VideoBackend.from_filename(stacked_tiff_path)
    assert type(backend) is TiffVideo
    assert backend.format == "HWT"
    assert backend.num_frames == 8

    # This should read frames from the HWT format
    frame = backend.get_frame(0)
    assert frame.shape == (128, 128, 1)  # Single channel per frame

    # Test multiple frames
    frames = backend.get_frames([0, 3, 7])
    assert frames.shape == (3, 128, 128, 1)


def test_tiff_image_sequence(tiff_image_sequence_path):
    """Test that a directory of TIFF files is handled by ImageVideo backend."""
    backend = VideoBackend.from_filename(tiff_image_sequence_path)
    assert type(backend) is ImageVideo
    assert backend.num_frames == 8

    # Test reading frames
    frame0 = backend.get_frame(0)
    assert frame0.shape == (128, 128, 1)

    frames = backend.get_frames([0, 4, 7])
    assert frames.shape == (3, 128, 128, 1)


def test_is_multipage_tiff(
    single_page_tiff_path, multipage_tiff_path, stacked_tiff_path
):
    """Test the TiffVideo.is_multipage static method."""
    from sleap_io.io.video_reading import TiffVideo

    assert TiffVideo.is_multipage(single_page_tiff_path) is False
    assert TiffVideo.is_multipage(multipage_tiff_path) is True
    assert TiffVideo.is_multipage(stacked_tiff_path) is False

    # Test with non-existent file
    assert TiffVideo.is_multipage("non_existent.tif") is False


def test_tiff_format_detection(
    single_page_tiff_path, multipage_tiff_path, stacked_tiff_path
):
    """Test the TiffVideo.detect_format static method."""
    from sleap_io.io.video_reading import TiffVideo

    # Test single page detection
    format_type, metadata = TiffVideo.detect_format(single_page_tiff_path)
    assert format_type == "single_frame"
    assert metadata["shape"] == (128, 128)  # Grayscale

    # Test multi-page detection
    format_type, metadata = TiffVideo.detect_format(multipage_tiff_path)
    assert format_type == "multi_page"
    assert len(metadata["shape"]) in (2, 3)  # Could be (H, W) or (H, W, C)

    # Test stacked/multi-channel detection
    format_type, metadata = TiffVideo.detect_format(stacked_tiff_path)
    assert format_type == "rank3_video"  # Detected as HWT (square frames)
    assert metadata["shape"] == (128, 128, 8)
    assert metadata.get("format") == "HWT"
    assert metadata["n_frames"] == 8  # T dimension


def test_tiff_rank3_format_detection():
    """Test TiffVideo._detect_rank3_format static method."""
    from sleap_io.io.video_reading import TiffVideo

    # Test HWC format (single frame with channels)
    format_type, metadata = TiffVideo._detect_rank3_format((480, 640, 3))
    assert format_type == "single_frame"
    assert metadata["format"] == "HWC"

    # Test THW format (when last two dims are equal)
    format_type, metadata = TiffVideo._detect_rank3_format((10, 128, 128))
    assert format_type == "rank3_video"
    assert metadata["format"] == "THW"
    assert metadata["n_frames"] == 10
    assert metadata["height"] == 128
    assert metadata["width"] == 128

    # Test HWT format (square frames)
    format_type, metadata = TiffVideo._detect_rank3_format((128, 128, 10))
    assert format_type == "rank3_video"
    assert metadata["format"] == "HWT"
    assert metadata["height"] == 128
    assert metadata["width"] == 128
    assert metadata["n_frames"] == 10

    # Test HWT format (non-square), one page with the frames as samples
    format_type, metadata = TiffVideo._detect_rank3_format(
        (480, 640, 10), page=(480, 640, 10)
    )
    assert format_type == "rank3_video"
    assert metadata["format"] == "HWT"
    assert metadata["height"] == 480
    assert metadata["width"] == 640
    assert metadata["n_frames"] == 10

    # Test THW format (non-square), without page tags and with ones that don't fit
    for page in (None, (7, 9, 1)):
        format_type, metadata = TiffVideo._detect_rank3_format((10, 480, 640), page)
        assert format_type == "rank3_video"
        assert metadata["format"] == "THW"
        assert metadata["n_frames"] == 10
        assert metadata["height"] == 480
        assert metadata["width"] == 640


def test_tiff_rank4_format_detection():
    """Test TiffVideo._detect_rank4_format static method."""
    from sleap_io.io.video_reading import TiffVideo

    # Test CHWT format
    format_type, metadata = TiffVideo._detect_rank4_format((3, 480, 640, 10))
    assert format_type == "rank4_video"
    assert metadata["format"] == "CHWT"
    assert metadata["channels"] == 3
    assert metadata["height"] == 480
    assert metadata["width"] == 640
    assert metadata["n_frames"] == 10

    # Test THWC format
    format_type, metadata = TiffVideo._detect_rank4_format((10, 480, 640, 3))
    assert format_type == "rank4_video"
    assert metadata["format"] == "THWC"
    assert metadata["n_frames"] == 10
    assert metadata["height"] == 480
    assert metadata["width"] == 640
    assert metadata["channels"] == 3

    # Test ambiguous case (defaults to THWC)
    format_type, metadata = TiffVideo._detect_rank4_format((10, 480, 640, 10))
    assert format_type == "rank4_video"
    assert metadata["format"] == "THWC"


def test_tiff_format_detection_edge_cases(tmp_path):
    """Test TiffVideo.detect_format edge cases."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Test exception handling
    format_type, metadata = TiffVideo.detect_format("non_existent_file.tif")
    assert format_type == "single_frame"
    assert metadata["shape"] is None

    # Create a rank-4 test file
    rank4_path = tmp_path / "rank4.tif"
    rank4_data = np.zeros((10, 128, 128, 3), dtype=np.uint8)
    iio.imwrite(rank4_path, rank4_data)

    format_type, metadata = TiffVideo.detect_format(str(rank4_path))
    assert format_type == "rank4_video"
    assert metadata["format"] == "THWC"

    # imageio might save 5D as multi-page, so let's just check the other edge case
    # is covered


def test_tiff_thw_format_reading(tmp_path):
    """Test reading THW format TIFF files."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Create a THW format TIFF (10 frames of 50x50)
    thw_path = tmp_path / "thw.tif"
    thw_data = np.random.randint(0, 255, (10, 50, 50), dtype=np.uint8)
    iio.imwrite(thw_path, thw_data)

    # Create TiffVideo with explicit THW format
    video = TiffVideo(str(thw_path), format="THW")
    assert video.num_frames == 10

    # Test single frame reading
    frame = video._read_frame(0)
    assert frame.shape == (50, 50, 1)
    np.testing.assert_array_equal(frame[:, :, 0], thw_data[0])

    # Test multiple frame reading
    frames = video._read_frames([0, 5, 9])
    assert frames.shape == (3, 50, 50, 1)
    np.testing.assert_array_equal(frames[0, :, :, 0], thw_data[0])
    np.testing.assert_array_equal(frames[1, :, :, 0], thw_data[5])
    np.testing.assert_array_equal(frames[2, :, :, 0], thw_data[9])


def test_tiff_rank4_format_reading(tmp_path):
    """Test reading rank-4 format TIFF files."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Test THWC format
    thwc_path = tmp_path / "thwc.tif"
    thwc_data = np.random.randint(0, 255, (5, 64, 64, 3), dtype=np.uint8)
    iio.imwrite(thwc_path, thwc_data)

    video = TiffVideo(str(thwc_path), format="THWC")
    assert video.num_frames == 5

    frame = video._read_frame(2)
    assert frame.shape == (64, 64, 3)
    np.testing.assert_array_equal(frame, thwc_data[2])

    frames = video._read_frames([0, 2, 4])
    assert frames.shape == (3, 64, 64, 3)
    np.testing.assert_array_equal(frames, thwc_data[[0, 2, 4]])

    # Note: imageio may not preserve 4D arrays as expected, so we'll skip CHWT test
    # and just test the format error handling

    # Test unknown format error
    video_bad = TiffVideo(str(thwc_path), format="UNKNOWN")
    with pytest.raises(ValueError, match="Unknown format"):
        video_bad._read_frame(0)
    with pytest.raises(ValueError, match="Unknown format"):
        video_bad._read_frames([0, 1])


def test_tiff_chwt_format_with_mocking(tmp_path, monkeypatch):
    """Test CHWT format reading using mocking since imageio doesn't preserve 4D."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Create mock CHWT data (3 channels, 64 height, 64 width, 5 time points)
    chwt_data = np.random.randint(0, 255, (3, 64, 64, 5), dtype=np.uint8)
    chwt_path = tmp_path / "chwt.tif"

    # Mock iio.imread to return our CHWT data
    def mock_imread(filename, index=None):
        if index is not None:
            # For multi-page check, only return data for index 0
            if index > 0:
                raise IndexError("index out of range")
            # Return the full 4D array even with index (simulating single-page TIFF)
            return chwt_data
        # Return full 4D array
        return chwt_data

    monkeypatch.setattr("imageio.v3.imread", mock_imread)

    # Test CHWT format detection
    format_type, metadata = TiffVideo.detect_format(str(chwt_path))
    assert format_type == "rank4_video"
    assert metadata["format"] == "CHWT"
    assert metadata["channels"] == 3
    assert metadata["height"] == 64
    assert metadata["width"] == 64
    assert metadata["n_frames"] == 5

    # Test CHWT format reading
    video = TiffVideo(str(chwt_path), format="CHWT")

    # Test single frame reading
    frame = video._read_frame(2)
    assert frame.shape == (64, 64, 3)
    expected_frame = np.moveaxis(chwt_data[:, :, :, 2], 0, -1)  # CHW -> HWC
    np.testing.assert_array_equal(frame, expected_frame)

    # Test multiple frame reading
    frames = video._read_frames([0, 2, 4])
    assert frames.shape == (3, 64, 64, 3)
    expected_frames = np.moveaxis(chwt_data[:, :, :, [0, 2, 4]], -1, 0)  # CHWT -> TCHW
    expected_frames = np.moveaxis(expected_frames, 1, -1)  # TCHW -> THWC
    np.testing.assert_array_equal(frames, expected_frames)


def test_tiff_attrs_post_init(tmp_path, monkeypatch):
    """Test TiffVideo.__attrs_post_init__ auto-detection."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Create a rank-3 HWT format file
    hwt_path = tmp_path / "hwt_auto.tif"
    hwt_data = np.random.randint(0, 255, (128, 128, 8), dtype=np.uint8)
    iio.imwrite(hwt_path, hwt_data)

    # Create TiffVideo without specifying format (triggers __attrs_post_init__)
    video = TiffVideo(str(hwt_path))
    assert video.format == "HWT"  # Should auto-detect HWT format

    # Test with a rank-4 file
    thwc_path = tmp_path / "thwc_auto.tif"
    thwc_data = np.random.randint(0, 255, (5, 64, 64, 3), dtype=np.uint8)
    iio.imwrite(thwc_path, thwc_data)

    video2 = TiffVideo(str(thwc_path))
    assert video2.format == "THWC"  # Should auto-detect THWC format

    # Test with multi-page detection
    def mock_imread_multipage(filename, index=None):
        if index == 1:
            return np.zeros((64, 64), dtype=np.uint8)
        elif index == 0:
            return np.zeros((64, 64), dtype=np.uint8)
        else:
            raise IndexError("index out of range")

    monkeypatch.setattr("imageio.v3.imread", mock_imread_multipage)

    video3 = TiffVideo(str(tmp_path / "multipage.tif"))
    assert video3.format == "multi_page"

    # Test with single_frame detection (falls back to multi_page)
    def mock_imread_single(filename, index=None):
        if index is not None:
            if index == 0:
                return np.zeros((64, 64, 3), dtype=np.uint8)  # HWC single frame
            else:
                raise IndexError("single page")
        return np.zeros((64, 64, 3), dtype=np.uint8)

    monkeypatch.setattr("imageio.v3.imread", mock_imread_single)

    video4 = TiffVideo(str(tmp_path / "single.tif"))
    assert video4.format == "multi_page"  # Falls back to multi_page for single_frame


def test_tiff_detect_format_edge_cases_extended(tmp_path, monkeypatch):
    """Test TiffVideo.detect_format with unusual ndim values."""
    import numpy as np

    from sleap_io.io.video_reading import TiffVideo

    # Test with 5D array (unusual ndim)
    def mock_imread_5d(filename, index=None):
        if index is not None:
            if index == 0:
                return np.zeros((2, 3, 64, 64, 10), dtype=np.uint8)
            else:
                raise IndexError("single page")
        return np.zeros((2, 3, 64, 64, 10), dtype=np.uint8)  # 5D array

    monkeypatch.setattr("imageio.v3.imread", mock_imread_5d)

    format_type, metadata = TiffVideo.detect_format(str(tmp_path / "5d.tif"))
    assert format_type == "single_frame"  # Falls back to single_frame for unusual ndim
    assert metadata["shape"] == (2, 3, 64, 64, 10)

    # Test with 1D array
    def mock_imread_1d(filename, index=None):
        if index is not None:
            if index == 0:
                return np.zeros(100, dtype=np.uint8)
            else:
                raise IndexError("single page")
        return np.zeros(100, dtype=np.uint8)  # 1D array

    monkeypatch.setattr("imageio.v3.imread", mock_imread_1d)

    format_type, metadata = TiffVideo.detect_format(str(tmp_path / "1d.tif"))
    assert format_type == "single_frame"
    assert metadata["shape"] == (100,)


def test_plugin_name_normalization():
    """Test plugin name normalization with various aliases."""
    from sleap_io.io.video_reading import normalize_plugin_name

    # Test opencv aliases
    assert normalize_plugin_name("opencv") == "opencv"
    assert normalize_plugin_name("OpenCV") == "opencv"
    assert normalize_plugin_name("cv") == "opencv"
    assert normalize_plugin_name("cv2") == "opencv"
    assert normalize_plugin_name("CV2") == "opencv"
    assert normalize_plugin_name("ocv") == "opencv"

    # Test FFMPEG aliases
    assert normalize_plugin_name("FFMPEG") == "FFMPEG"
    assert normalize_plugin_name("ffmpeg") == "FFMPEG"
    assert normalize_plugin_name("imageio-ffmpeg") == "FFMPEG"
    assert normalize_plugin_name("imageio_ffmpeg") == "FFMPEG"

    # Test pyav aliases
    assert normalize_plugin_name("pyav") == "pyav"
    assert normalize_plugin_name("PyAV") == "pyav"
    assert normalize_plugin_name("av") == "pyav"
    assert normalize_plugin_name("AV") == "pyav"

    # Test invalid plugin
    with pytest.raises(ValueError, match="Unknown plugin"):
        normalize_plugin_name("invalid_plugin")


def test_image_plugin_name_normalization():
    """Test image plugin name normalization with various aliases."""
    from sleap_io.io.video_reading import normalize_image_plugin_name

    # Test opencv aliases
    assert normalize_image_plugin_name("opencv") == "opencv"
    assert normalize_image_plugin_name("OpenCV") == "opencv"
    assert normalize_image_plugin_name("cv") == "opencv"
    assert normalize_image_plugin_name("cv2") == "opencv"
    assert normalize_image_plugin_name("CV2") == "opencv"
    assert normalize_image_plugin_name("ocv") == "opencv"

    # Test imageio aliases
    assert normalize_image_plugin_name("imageio") == "imageio"
    assert normalize_image_plugin_name("iio") == "imageio"

    # Test invalid plugin
    with pytest.raises(ValueError, match="Unknown image plugin"):
        normalize_image_plugin_name("invalid_plugin")

    # Test invalid plugin that's valid for video but not images
    with pytest.raises(ValueError, match="Unknown image plugin"):
        normalize_image_plugin_name("pyav")


def test_global_default_plugin():
    """Test global default plugin functionality."""
    import sleap_io as sio

    # Test initial state
    assert sio.get_default_video_plugin() is None

    # Test setting default
    sio.set_default_video_plugin("opencv")
    assert sio.get_default_video_plugin() == "opencv"

    # Test setting with alias
    sio.set_default_video_plugin("cv2")
    assert sio.get_default_video_plugin() == "opencv"

    # Test clearing default
    sio.set_default_video_plugin(None)
    assert sio.get_default_video_plugin() is None

    # Test invalid plugin
    with pytest.raises(ValueError):
        sio.set_default_video_plugin("invalid")


def test_media_video_with_plugin(centered_pair_low_quality_path):
    """Test MediaVideo creation with explicit plugin."""
    import sleap_io as sio

    # Clear any global default
    sio.set_default_video_plugin(None)

    # Test with explicit plugin
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="opencv"
    )
    assert isinstance(backend, MediaVideo)
    assert backend.plugin == "opencv"

    # Test with plugin alias
    backend = VideoBackend.from_filename(centered_pair_low_quality_path, plugin="cv2")
    assert backend.plugin == "opencv"

    # Test with different plugin
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="FFMPEG"
    )
    assert backend.plugin == "FFMPEG"


def test_media_video_uses_global_default(centered_pair_low_quality_path):
    """Test MediaVideo uses global default when no plugin specified."""
    import sleap_io as sio

    # Set global default
    sio.set_default_video_plugin("FFMPEG")

    # Create without explicit plugin
    backend = VideoBackend.from_filename(centered_pair_low_quality_path)
    assert isinstance(backend, MediaVideo)
    assert backend.plugin == "FFMPEG"

    # Reset to avoid affecting other tests
    sio.set_default_video_plugin(None)


def _square_left_edge(frame: np.ndarray) -> int:
    """Return the x of the left edge of the bright square in an AV1 fixture frame."""
    bright_cols = np.flatnonzero(frame[..., 0].max(axis=0) > 128)
    return int(bright_cols[0])


def test_probe_video_codec(av1_video_path, centered_pair_low_quality_path, tmp_path):
    """Test reading the codec of a media file's first video stream."""
    assert "av1" in PYAV_PREFERRED_CODECS
    assert _probe_video_codec(av1_video_path) == "av1"
    assert _probe_video_codec(centered_pair_low_quality_path) == "h264"

    # Missing, unreadable and video-less files have no video codec.
    assert _probe_video_codec((tmp_path / "missing.mp4").as_posix()) is None
    not_video = tmp_path / "not_video.mp4"
    not_video.write_bytes(b"this is not a video")
    assert _probe_video_codec(not_video.as_posix()) is None

    av = pytest.importorskip("av")
    audio_only = tmp_path / "audio_only.mp4"
    with av.open(audio_only.as_posix(), "w") as container:
        stream = container.add_stream("aac", rate=8000)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono"
        )
        frame.sample_rate = 8000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert _probe_video_codec(audio_only.as_posix()) is None


def test_media_video_av1_defaults_to_pyav(av1_video_path):
    """Test that an AV1 video is read with pyav when no plugin is set."""
    sio.set_default_video_plugin(None)
    backend = MediaVideo(av1_video_path)
    assert backend.plugin == "pyav"

    frames = backend[:]
    assert frames.shape == (AV1_VIDEO_FRAMES, 128, 128, 1)
    for i, frame in enumerate(frames):
        assert abs(_square_left_edge(frame) - (4 + AV1_SQUARE_STEP * i)) <= 2


@pytest.mark.skipif(cv2 is None, reason="OpenCV is only the default when installed")
def test_media_video_h264_still_defaults_to_opencv(centered_pair_low_quality_path):
    """Test that the codec rule leaves non-AV1 videos on OpenCV."""
    sio.set_default_video_plugin(None)
    assert MediaVideo(centered_pair_low_quality_path).plugin == "opencv"


def test_media_video_av1_explicit_plugin_wins(av1_video_path):
    """Test that an explicit or global plugin overrides the AV1 codec rule."""
    sio.set_default_video_plugin(None)
    assert MediaVideo(av1_video_path, plugin="FFMPEG").plugin == "FFMPEG"
    assert (
        VideoBackend.from_filename(av1_video_path, plugin="FFMPEG").plugin == "FFMPEG"
    )

    sio.set_default_video_plugin("FFMPEG")
    try:
        assert MediaVideo(av1_video_path).plugin == "FFMPEG"
    finally:
        sio.set_default_video_plugin(None)


def test_load_video_av1_random_access(av1_video_path):
    """Test seeking around an AV1 video loaded with the default plugin."""
    sio.set_default_video_plugin(None)
    video = sio.load_video(av1_video_path)
    assert video.backend.plugin == "pyav"
    assert video.shape == (AV1_VIDEO_FRAMES, 128, 128, 1)

    # Backward and forward jumps, across the keyframe at frame 8.
    for i in (11, 3, 15, 0, 9, 7):
        frame = video[i]
        assert abs(_square_left_edge(frame) - (4 + AV1_SQUARE_STEP * i)) <= 2
        assert (frame[..., 0] > 128).sum() == pytest.approx(AV1_SQUARE_SIZE**2, rel=0.2)


@pytest.mark.parametrize("keep_open", [True, False])
def test_media_video_pyav_frame_threading_reads_same_frames(
    centered_pair_low_quality_path, keep_open
):
    """Test frame-threaded pyav decoding returns the same frames as single-threaded."""
    pytest.importorskip("av")
    inds = [500, 3, 4, 5, 1099, 250, 0, 251]
    with iio.imopen(centered_pair_low_quality_path, "r", plugin="pyav") as reader:
        expected = np.stack([reader.read(index=i) for i in inds])

    backend = MediaVideo(
        centered_pair_low_quality_path, plugin="pyav", keep_open=keep_open
    )
    assert backend._imageio_read_kwargs == {"thread_type": "AUTO"}
    assert_equal(backend._read_frames(inds), expected)
    for i, frame in zip(inds, expected):
        assert_equal(backend._read_frame(i), frame)

    assert (
        MediaVideo(centered_pair_low_quality_path, plugin="FFMPEG")._imageio_read_kwargs
        == {}
    )


def _write_all_keyframes_h264(path: Path, n_frames: int) -> np.ndarray:
    """Write an H.264 video in which every frame is a keyframe, without B-frames.

    Frame `i` is a flat gray of value 20 + 8 * i, so frames stay distinguishable
    after compression.

    Returns:
        The frames that were written, as `(n_frames, 32, 48, 3)` uint8.
    """
    frames = np.stack(
        [np.full((32, 48, 3), 20 + 8 * i, dtype=np.uint8) for i in range(n_frames)]
    )
    with sio.VideoWriter(path, fps=30, output_params=["-g", "1", "-bf", "0"]) as w:
        for frame in frames:
            w.write_frame(frame)
    return frames


@pytest.mark.parametrize("keep_open", [True, False])
@pytest.mark.parametrize("plugin", ["opencv", "FFMPEG", "pyav"])
def test_media_video_one_frame_video(tmp_path, plugin, keep_open):
    """Test reading a video that holds a single frame, more than once."""
    if plugin == "opencv" and cv2 is None:
        pytest.skip("OpenCV not available")
    if plugin == "pyav":
        pytest.importorskip("av")
    path = tmp_path / "one_frame.mp4"
    expected = _write_all_keyframes_h264(path, 1)[0]

    video = sio.load_video(path.as_posix(), plugin=plugin, grayscale=False)
    assert video.shape == (1, 32, 48, 3)

    # The shape is read from frame 0 first, so every read below goes back to it.
    backend = MediaVideo(
        path.as_posix(), plugin=plugin, keep_open=keep_open, grayscale=False
    )
    assert backend.shape == (1, 32, 48, 3)
    for _ in range(3):
        assert np.abs(backend[0].astype(int) - expected).max() <= 2
    frames = backend.get_frames([0, 0])
    assert frames.shape == (2, 32, 48, 3)
    assert np.abs(frames.astype(int) - expected).max() <= 2


@pytest.mark.skipif(cv2 is None, reason="OpenCV not available")
def test_media_video_opencv_read_past_end_raises(tmp_path):
    """Test OpenCV reads past the last frame still fail after a fresh capture."""
    path = tmp_path / "one_frame.mp4"
    _write_all_keyframes_h264(path, 1)
    backend = MediaVideo(path.as_posix(), plugin="opencv", keep_open=True)
    with pytest.raises(IndexError, match="Failed to read frame index 1"):
        backend._read_frame(1)
    with pytest.raises(IndexError, match="Failed to read frame index 1"):
        backend._read_frames([0, 1])


@pytest.mark.parametrize("keep_open", [True, False])
def test_media_video_pyav_reads_last_frames(tmp_path, keep_open):
    """Test pyav reads the right frame near the end of a video, in any order.

    With every frame a keyframe, the keyframe of each of the last frames is within
    the frame-threading decoder's delay of the end of the file, where imageio's own
    seek returns the next frame instead (or raises for the last frame).
    """
    pytest.importorskip("av")
    n_frames = 24
    path = (tmp_path / "keyframes.mp4").as_posix()
    _write_all_keyframes_h264(Path(path), n_frames)
    expected = iio.imread(path, plugin="pyav")  # One sequential pass, no seeking.

    backend = MediaVideo(path, plugin="pyav", keep_open=keep_open, grayscale=False)
    inds = [n_frames - 1, n_frames - 1, 0, n_frames - 2, 5] + list(
        range(n_frames - 1, -1, -1)
    )
    for i in inds:
        assert_equal(backend._read_frame(i), expected[i])
    assert_equal(backend._read_frames(inds), expected[inds])


def test_pyav_plugin_seek_without_constant_framerate(tmp_path):
    """Test the fixed pyav plugin keeps imageio's variable frame rate seek."""
    pytest.importorskip("av")
    path = (tmp_path / "keyframes.mp4").as_posix()
    _write_all_keyframes_h264(Path(path), 6)
    expected = iio.imread(path, plugin="pyav")

    with iio.imopen(path, "r", plugin=video_reading._PyAVPlugin) as reader:
        for i in [2, 4, 1, 5, 0]:
            assert_equal(reader.read(index=i, constant_framerate=False), expected[i])


def test_load_video_av1_one_frame(av1_one_frame_video_path):
    """Test reading a one-frame AV1 video, which is read with pyav by default."""
    sio.set_default_video_plugin(None)
    video = sio.load_video(av1_one_frame_video_path)
    assert video.backend.plugin == "pyav"
    assert video.shape == (1, 128, 128, 1)
    for _ in range(3):
        assert abs(_square_left_edge(video[0]) - 4) <= 2


@pytest.mark.parametrize("plugin", ["opencv", "imageio"])
def test_image_video_plugin_consistency(centered_pair_frame_paths, plugin):
    """Test ImageVideo with different plugins produces consistent output."""
    import sys

    # Skip if opencv not available
    if plugin == "opencv" and "cv2" not in sys.modules:
        pytest.skip("OpenCV not available")

    # Create backend with specified plugin
    backend = ImageVideo(centered_pair_frame_paths, plugin=plugin)
    assert backend.plugin == plugin

    # Read a frame
    frame = backend[0]
    assert frame.ndim == 3  # Should always be 3D (H, W, C)

    # Verify both plugins return the same frames
    backend_opencv = ImageVideo(centered_pair_frame_paths, plugin="opencv")
    backend_imageio = ImageVideo(centered_pair_frame_paths, plugin="imageio")

    frame_opencv = backend_opencv[0]
    frame_imageio = backend_imageio[0]

    # Should be identical
    np.testing.assert_array_equal(frame_opencv, frame_imageio)

    # If image is color (3 channels), verify BGR->RGB conversion for OpenCV
    if cv2 is not None and frame.shape[-1] == 3:
        # Read with OpenCV directly (will be BGR for color images)
        bgr_frame = cv2.imread(centered_pair_frame_paths[0])
        if bgr_frame is not None and bgr_frame.ndim == 3:
            bgr_to_rgb = bgr_frame[..., ::-1]
            # Our plugin should match the converted version
            np.testing.assert_array_equal(frame_opencv, bgr_to_rgb)


def test_image_video_default_plugin(centered_pair_frame_paths):
    """Test ImageVideo respects global default image plugin."""
    import sleap_io as sio

    original = sio.get_default_image_plugin()
    try:
        # Set global default to opencv
        sio.set_default_image_plugin("opencv")
        backend = ImageVideo(centered_pair_frame_paths)
        assert backend.plugin == "opencv"

        # Set global default to imageio
        sio.set_default_image_plugin("imageio")
        backend = ImageVideo(centered_pair_frame_paths)
        assert backend.plugin == "imageio"
    finally:
        # Restore original default
        sio.set_default_image_plugin(original)


def test_image_video_explicit_plugin_overrides_default(centered_pair_frame_paths):
    """Test that explicit plugin parameter overrides global default."""
    import sleap_io as sio

    original = sio.get_default_image_plugin()
    try:
        # Set global default to opencv
        sio.set_default_image_plugin("opencv")

        # But explicitly request imageio
        backend = ImageVideo(centered_pair_frame_paths, plugin="imageio")
        assert backend.plugin == "imageio"

        # And vice versa
        sio.set_default_image_plugin("imageio")
        backend = ImageVideo(centered_pair_frame_paths, plugin="opencv")
        assert backend.plugin == "opencv"
    finally:
        # Restore original default
        sio.set_default_image_plugin(original)


def test_image_video_plugin_with_grayscale(centered_pair_frame_paths):
    """Test ImageVideo plugin works correctly with grayscale images."""
    import sys

    # Skip if opencv not available
    if "cv2" not in sys.modules:
        pytest.skip("OpenCV not available")

    # Test that both plugins handle images correctly (grayscale or color)
    backend_opencv = ImageVideo(centered_pair_frame_paths, plugin="opencv")
    backend_imageio = ImageVideo(centered_pair_frame_paths, plugin="imageio")

    frame_opencv = backend_opencv[0]
    frame_imageio = backend_imageio[0]

    # Both should return identical frames
    np.testing.assert_array_equal(frame_opencv, frame_imageio)
    assert frame_opencv.ndim == 3  # Always 3D (H, W, C)
    assert frame_opencv.shape[-1] in (1, 3)  # Grayscale or RGB


def test_image_video_default_plugin_without_opencv(
    centered_pair_frame_paths, monkeypatch
):
    """Test ImageVideo defaults to imageio when opencv not available."""
    import sys

    # Mock sys.modules to simulate opencv not being available
    if "cv2" in sys.modules:
        monkeypatch.delitem(sys.modules, "cv2")

    # Clear any global default
    import sleap_io as sio

    original_default = sio.get_default_image_plugin()
    try:
        sio.set_default_image_plugin(None)

        # Create ImageVideo without specifying plugin
        backend = ImageVideo(centered_pair_frame_paths)

        # Should default to imageio since opencv is not available
        assert backend.plugin == "imageio"
    finally:
        # Restore
        sio.set_default_image_plugin(original_default)


def test_get_available_backends():
    """Test backend availability detection."""
    import sleap_io as sio

    # Get available backends
    video_backends = sio.get_available_video_backends()
    assert isinstance(video_backends, list)
    # At minimum, we should have some backends if imageio modules are loaded
    # But we can't guarantee which ones without knowing the environment

    image_backends = sio.get_available_image_backends()
    assert isinstance(image_backends, list)
    # imageio should always be available (core dependency)
    assert "imageio" in image_backends


def test_installation_instructions():
    """Test installation instruction helper."""
    import sleap_io as sio

    # Test specific plugin instructions for video
    opencv_instructions = sio.get_installation_instructions("opencv")
    assert "pip install sleap-io[opencv]" in opencv_instructions

    ffmpeg_instructions = sio.get_installation_instructions("FFMPEG")
    assert "Included by default" in ffmpeg_instructions

    pyav_instructions = sio.get_installation_instructions("pyav")
    assert "pip install sleap-io[pyav]" in pyav_instructions

    # Test with alias
    cv2_instructions = sio.get_installation_instructions("cv2")
    assert "pip install sleap-io[opencv]" in cv2_instructions

    # Test all plugins (default)
    all_instructions = sio.get_installation_instructions()
    assert "opencv" in all_instructions
    assert "FFMPEG" in all_instructions
    assert "pyav" in all_instructions
    assert "pip install sleap-io" in all_instructions

    # Test image backend instructions
    opencv_img_instructions = sio.get_installation_instructions("opencv", "image")
    assert "pip install sleap-io[opencv]" in opencv_img_instructions

    imageio_instructions = sio.get_installation_instructions("imageio", "image")
    assert "Already installed" in imageio_instructions

    # Test all image plugins
    all_img_instructions = sio.get_installation_instructions(None, "image")
    assert "opencv" in all_img_instructions
    assert "imageio" in all_img_instructions


def test_preferred_backend_warning(centered_pair_low_quality_path, monkeypatch):
    """Test warning when preferred backend not available."""
    import sys
    import warnings

    import sleap_io as sio

    # Save original state
    original = sio.get_default_video_plugin()

    try:
        # Mock sys.modules to simulate opencv not being available
        if "cv2" in sys.modules:
            monkeypatch.delitem(sys.modules, "cv2")

        # Refresh backend availability tracking
        from sleap_io.io import video_reading

        video_reading._AVAILABLE_VIDEO_BACKENDS["opencv"] = False

        # Set preferred backend to opencv (which we mocked as unavailable)
        sio.set_default_video_plugin("opencv")

        # Try to create a video backend
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # This should trigger a warning and fall back to auto-detection
            backend = VideoBackend.from_filename(centered_pair_low_quality_path)

            # Check that a warning was raised
            assert len(w) > 0
            warning_message = str(w[0].message)
            assert "not available" in warning_message
            assert "opencv" in warning_message

            # Should have fallen back to another backend
            assert isinstance(backend, MediaVideo)
            # Should NOT be opencv since it's unavailable
            assert backend.plugin != "opencv"

    finally:
        # Restore original state
        sio.set_default_video_plugin(original)


@pytest.mark.skipif("av" not in sys.modules, reason="pyav is not installed")
def test_media_video_defaults_to_pyav_as_last_resort(
    centered_pair_low_quality_path, monkeypatch
):
    """Test that pyav is the default only when OpenCV and FFMPEG are missing."""
    sio.set_default_video_plugin(None)
    for module in ["cv2", "imageio_ffmpeg"]:
        monkeypatch.delitem(sys.modules, module, raising=False)
    assert MediaVideo(centered_pair_low_quality_path).plugin == "pyav"


def test_no_video_backends_error(monkeypatch):
    """Test error message when no video backends are available."""
    import sys

    from sleap_io.io import video_reading

    # Save original backend availability state
    original_backends = video_reading._AVAILABLE_VIDEO_BACKENDS.copy()

    try:
        # Remove all video backend modules from sys.modules
        for module in ["cv2", "imageio_ffmpeg", "av"]:
            if module in sys.modules:
                monkeypatch.delitem(sys.modules, module)

        # Update availability tracking to reflect no backends
        video_reading._AVAILABLE_VIDEO_BACKENDS = {
            "opencv": False,
            "FFMPEG": False,
            "pyav": False,
        }

        # Try to create a MediaVideo which should fail with helpful error
        with pytest.raises(ImportError) as exc_info:
            MediaVideo(filename="test.mp4")

        # Check error message contains helpful installation instructions
        error_msg = str(exc_info.value)
        assert "No video backend plugins are available" in error_msg
        assert "bundled imageio-ffmpeg should be available" in error_msg
        assert "pip install sleap-io[opencv]" in error_msg
        assert "pip install sleap-io[pyav]" in error_msg
        assert "io.sleap.ai" in error_msg

    finally:
        # Restore original state
        video_reading._AVAILABLE_VIDEO_BACKENDS = original_backends


def test_no_image_backends_warning(centered_pair_frame_paths, monkeypatch):
    """Test warning when preferred image backend is not available."""
    import sys
    import warnings

    import sleap_io as sio
    from sleap_io.io import video_reading

    # Save original state
    original = sio.get_default_image_plugin()
    original_backends = video_reading._AVAILABLE_IMAGE_BACKENDS.copy()

    try:
        # Remove opencv from sys.modules
        if "cv2" in sys.modules:
            monkeypatch.delitem(sys.modules, "cv2")

        # Update availability tracking
        video_reading._AVAILABLE_IMAGE_BACKENDS = {
            "opencv": False,
            "imageio": True,
        }

        # Set preferred backend to opencv (which we mocked as unavailable)
        sio.set_default_image_plugin("opencv")

        # Try to create an ImageVideo
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # This should trigger a warning and fall back to imageio
            backend = ImageVideo(centered_pair_frame_paths)

            # Check that a warning was raised
            assert len(w) > 0
            warning_message = str(w[0].message)
            assert "not available" in warning_message
            assert "opencv" in warning_message

            # Should have fallen back to imageio
            assert backend.plugin == "imageio"

    finally:
        # Restore original state
        sio.set_default_image_plugin(original)
        video_reading._AVAILABLE_IMAGE_BACKENDS = original_backends


def test_mediavideo_fps(centered_pair_low_quality_path):
    """Test FPS property on MediaVideo backend."""
    # Test with FFMPEG backend
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="FFMPEG"
    )
    assert isinstance(backend, MediaVideo)
    assert backend.fps == 15.0

    # Test with OpenCV backend
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path, plugin="opencv"
    )
    assert isinstance(backend, MediaVideo)
    assert backend.fps == 15.0

    # Test that FPS can be overridden
    backend.fps = 30.0
    assert backend.fps == 30.0

    # Test that None resets to reading from file
    backend.fps = None
    assert backend.fps == 15.0


def test_fps_setter_validation():
    """Test that FPS setter validates input."""
    backend = ImageVideo.__new__(ImageVideo)
    backend._fps = None

    # Valid values
    backend.fps = 30.0
    assert backend.fps == 30.0

    backend.fps = 0.5
    assert backend.fps == 0.5

    backend.fps = None
    assert backend.fps is None

    # Invalid values
    with pytest.raises(ValueError, match="FPS must be positive"):
        backend.fps = 0

    with pytest.raises(ValueError, match="FPS must be positive"):
        backend.fps = -10.0


def test_imagevideo_fps(centered_pair_frame_paths):
    """Test FPS property on ImageVideo backend."""
    backend = VideoBackend.from_filename(centered_pair_frame_paths)
    assert isinstance(backend, ImageVideo)

    # ImageVideo has no inherent FPS
    assert backend.fps is None

    # Can set FPS explicitly
    backend.fps = 25.0
    assert backend.fps == 25.0


def test_hdf5video_fps_from_attrs(tmp_path):
    """Test FPS property on HDF5Video with fps attribute."""
    # Create HDF5 file with fps attribute
    h5_path = tmp_path / "test_fps.h5"
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("video0")
        ds = grp.create_dataset("video", shape=(5, 100, 100, 3), dtype="uint8")
        ds.attrs["format"] = "hdf5"
        ds.attrs["fps"] = 24.0
        ds.attrs["height"] = 100
        ds.attrs["width"] = 100
        ds.attrs["channels"] = 3

    backend = VideoBackend.from_filename(h5_path, dataset="video0/video")
    assert isinstance(backend, HDF5Video)
    assert backend.fps == 24.0


def test_hdf5video_fps_explicit(tmp_path, centered_pair_low_quality_path):
    """Test explicit FPS setting on HDF5Video."""
    # Create simple HDF5 video without fps attribute
    source = VideoBackend.from_filename(centered_pair_low_quality_path)
    imgs = source[:3]

    h5_path = tmp_path / "test.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("images", data=imgs)

    backend = VideoBackend.from_filename(h5_path)
    assert isinstance(backend, HDF5Video)
    assert backend.fps is None

    # Set FPS explicitly
    backend.fps = 30.0
    assert backend.fps == 30.0


def test_tiffvideo_fps(tmp_path):
    """Test FPS property on TiffVideo backend."""
    # Create multi-page TIFF
    tiff_path = tmp_path / "test.tif"
    frames = np.random.randint(0, 255, (5, 100, 100), dtype=np.uint8)
    iio.imwrite(tiff_path, frames)

    backend = VideoBackend.from_filename(tiff_path)
    assert isinstance(backend, TiffVideo)

    # TiffVideo has no inherent FPS
    assert backend.fps is None

    # Can set FPS explicitly
    backend.fps = 10.0
    assert backend.fps == 10.0


# ---------------------------------------------------------------------------
# Remote (URL) media video loading via pyav.
#
# av.open / imageio's pyav plugin stream the full body via a plain GET (no
# Range requests), so a simple ``respond_with_data`` 200 server is sufficient
# to back these tests with a real fixture video's bytes.
# ---------------------------------------------------------------------------


def _serve_video(server: HTTPServer, path: str, route: str) -> str:
    """Serve a local video file's bytes at ``route`` and return its URL.

    Args:
        server: A running ``pytest_httpserver`` server.
        path: Local path to the fixture video to serve.
        route: The URL route to bind (e.g. ``"/video.mp4"``).

    Returns:
        The full URL the served bytes are reachable at.
    """
    data = Path(path).read_bytes()
    server.expect_request(route).respond_with_data(data, content_type="video/mp4")
    return server.url_for(route)


def test_from_filename_url_routes_to_mediavideo(
    httpserver, centered_pair_low_quality_path
):
    """A media-video URL is routed to MediaVideo with the pyav plugin."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    backend = VideoBackend.from_filename(url)
    assert type(backend) is MediaVideo
    assert backend.filename == url
    # URLs default to the pyav plugin (validated/normalized on the backend).
    assert backend.plugin == "pyav"


def test_from_filename_url_respects_explicit_plugin(
    httpserver, centered_pair_low_quality_path
):
    """An explicit ``plugin`` on a URL is honored (not overridden by the default)."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    backend = VideoBackend.from_filename(url, plugin="pyav")
    assert type(backend) is MediaVideo
    assert backend.plugin == "pyav"
    assert backend[0].shape == (384, 384, 1)


def test_from_filename_url_with_query_string_matches_extension(
    httpserver, centered_pair_low_quality_path
):
    """A URL carrying a ``?query`` still matches the mp4 extension and reads."""
    base = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    url = base + "?token=secret&x=1"
    backend = VideoBackend.from_filename(url)
    assert type(backend) is MediaVideo
    assert backend[0].shape == (384, 384, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"headers": {"Authorization": "Bearer SECRET"}},
        {"url_headers": {"Authorization": "Bearer SECRET"}},
        {"stream_mode": "filecache"},
        {"url_stream_mode": "download"},
    ],
)
def test_from_filename_url_media_rejects_auth_kwargs(kwargs):
    """Auth/stream kwargs on a remote media URL raise instead of being dropped.

    Regression: remote media video is decoded by handing the URL to ``av.open``,
    which cannot forward HTTP headers or use an fsspec stream mode. Previously
    these kwargs were silently dropped, returning an unauthenticated backend.
    """
    url = "https://example.com/video.mp4?token=abc"
    with pytest.raises(ValueError, match="Remote media video cannot be"):
        VideoBackend.from_filename(url, **kwargs)


def test_from_filename_url_media_redacts_token_in_auth_error():
    """The auth-kwarg rejection error redacts the URL's token query param."""
    url = "https://example.com/video.mp4?token=supersecret"
    with pytest.raises(ValueError) as excinfo:
        VideoBackend.from_filename(url, headers={"Authorization": "Bearer X"})
    assert "supersecret" not in str(excinfo.value)


def test_load_video_url_media_rejects_headers():
    """``load_video(url, headers=...)`` rejects rather than silently dropping.

    This is the documented auth surface (docs/remote.md), so a user following
    the docs must get a clear error rather than an unauthenticated backend.
    """
    url = "https://example.com/video.mp4"
    with pytest.raises(ValueError, match="Remote media video cannot be"):
        sio.load_video(url, headers={"Authorization": "Bearer SECRET"})


def test_from_filename_url_media_default_stream_mode_ok(
    httpserver, centered_pair_low_quality_path
):
    """Passing the default ``stream_mode='auto'`` does not trip the auth guard."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    backend = VideoBackend.from_filename(url, stream_mode="auto")
    assert type(backend) is MediaVideo


def test_from_filename_local_media_ignores_auth_kwargs(centered_pair_low_quality_path):
    """Local media files are unaffected: auth kwargs are still no-ops, no error."""
    backend = VideoBackend.from_filename(
        centered_pair_low_quality_path,
        headers={"Authorization": "Bearer X"},
        stream_mode="filecache",
    )
    assert type(backend) is MediaVideo
    assert backend.filename == centered_pair_low_quality_path


def test_load_video_url_reads_first_frame(httpserver, centered_pair_low_quality_path):
    """A frame read over http matches the frame read from the local file."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")

    # Decode the local file with pyav, as remote videos are.
    local = sio.load_video(centered_pair_low_quality_path, plugin="pyav")
    remote = sio.load_video(url)

    local_frame = local[0]
    remote_frame = remote[0]
    assert remote_frame.shape == local_frame.shape
    assert remote_frame.dtype == local_frame.dtype
    assert_equal(remote_frame, local_frame)


def test_load_video_url_num_frames(httpserver, centered_pair_low_quality_path):
    """num_frames over http (via pyav improps) matches the local value."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    local = sio.load_video(centered_pair_low_quality_path)
    remote = sio.load_video(url)
    assert remote.backend.num_frames == local.backend.num_frames == 1100


def test_load_video_url_img_shape(httpserver, centered_pair_low_quality_path):
    """img_shape over http (via a pyav test-frame read) matches the local value."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    local = sio.load_video(centered_pair_low_quality_path)
    remote = sio.load_video(url)
    assert remote.backend.img_shape == local.backend.img_shape == (384, 384, 1)


def test_load_video_url_fps(httpserver, centered_pair_low_quality_path):
    """FPS over http (via av.open) matches the local value."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    local = sio.load_video(centered_pair_low_quality_path)
    remote = sio.load_video(url)
    assert remote.backend.fps == local.backend.fps == 15.0


def test_load_video_url_full_shape(httpserver, centered_pair_low_quality_path):
    """The full (frames, h, w, c) shape over http matches the local value."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    local = sio.load_video(centered_pair_low_quality_path)
    remote = sio.load_video(url)
    assert remote.shape == local.shape == (1100, 384, 384, 1)


def test_load_video_url_get_frames(httpserver, centered_pair_low_quality_path):
    """Reading multiple frames over http matches the local frames."""
    url = _serve_video(httpserver, centered_pair_low_quality_path, "/video.mp4")
    # Decode the local file with pyav, as remote videos are.
    local = sio.load_video(centered_pair_low_quality_path, plugin="pyav")
    remote = sio.load_video(url)
    assert_equal(remote[:3], local[:3])


def test_remote_fps_is_cached(httpserver, centered_pair_low_quality_path):
    """Reading ``fps`` on a remote video downloads once, then is cached.

    Regression: ``MediaVideo.fps`` previously re-read container metadata on every
    access, and ``av.open`` over http streams the full body each time (no Range
    requests), so repeated ``fps`` access re-downloaded the whole video.
    """
    data = Path(centered_pair_low_quality_path).read_bytes()
    get_count = {"n": 0}

    def handler(request):
        get_count["n"] += 1
        from werkzeug.wrappers import Response

        return Response(data, content_type="video/mp4")

    httpserver.expect_request("/video.mp4").respond_with_handler(handler)
    url = httpserver.url_for("/video.mp4")

    video = sio.load_video(url)
    assert video.backend.fps == 15.0
    downloads_after_first = get_count["n"]
    assert downloads_after_first == 1

    # A second access (and any helper that reads fps repeatedly) is free.
    assert video.backend.fps == 15.0
    assert video.frame_to_seconds(15) == 1.0
    assert get_count["n"] == downloads_after_first
    assert video.backend._fps == 15.0


def test_from_filename_cloud_scheme_video_raises(centered_pair_low_quality_path):
    """A cloud-scheme media URL is rejected before reaching the decoder.

    Only http/https remote video is supported; cloud schemes (s3/gs/...) are
    recognized as remote by ``_is_url`` but must not be handed to ``av.open``.
    """
    for url in ("s3://bucket/video.mp4", "gs://bucket/clip.mov"):
        with pytest.raises(NotImplementedError, match="http/https"):
            VideoBackend.from_filename(url)


def test_from_filename_cloud_scheme_video_does_not_leak_credentials():
    """The cloud-scheme rejection redacts credentials in its error message."""
    url = "s3://AKIA:secretkey@bucket/video.mp4?X-Amz-Security-Token=topsecret"
    with pytest.raises(NotImplementedError) as exc_info:
        VideoBackend.from_filename(url)
    message = str(exc_info.value)
    assert "secretkey" not in message
    assert "topsecret" not in message


def test_remote_video_open_error_redacts_url():
    """A failed open of a tokenized remote video redacts the URL in the error.

    Regression: ``Video.open`` raised ``FileNotFoundError`` with the raw URL,
    leaking ``?token=`` credentials into tracebacks/logs.
    """
    url = "https://host.invalid/video.mp4?token=supersecret"
    video = sio.load_video(url)
    with pytest.raises(FileNotFoundError) as exc_info:
        video[0]
    message = str(exc_info.value)
    assert "supersecret" not in message
    assert "token=***" in message


@pytest.mark.parametrize(
    "secret",
    ["?X-Amz-Signature=SECRET&token=SECRET", "#token=SECRET", "?api_key=SECRET"],
)
def test_remote_video_decode_error_redacts_url(httpserver, secret):
    """A remote video the decoder can't read raises with no credential shown.

    Regression: imageio's error for the raw link was chained under the `OSError`,
    so the traceback showed it whole.
    """
    import traceback

    httpserver.expect_request("/v.mp4").respond_with_data(
        b"not a video" * 100, content_type="video/mp4"
    )
    # Built here so that no line the traceback quotes holds the secret.
    url = httpserver.url_for("/v.mp4") + secret.replace("SECRET", "SEC" + "RET")
    video = sio.load_video(url)
    with pytest.raises(OSError) as exc_info:
        video[0]
    text = "".join(traceback.format_exception(exc_info.value))
    assert "SECRET" not in text
    assert "/v.mp4" in text


def test_backend_repr_redacts_url():
    """A backend's repr shows its link without credentials."""
    url = "https://me:a/SECRET@x.test/v.mp4?X-Amz-Signature=SECRET"
    backend = MediaVideo.__new__(MediaVideo)
    for field in attrs.fields(MediaVideo):
        object.__setattr__(backend, field.name, None)
    object.__setattr__(backend, "filename", url)
    assert "SECRET" not in repr(backend)
    assert "filename='https://***:***@x.test/v.mp4?X-Amz-Signature=***'" in repr(
        backend
    )

    images = ImageVideo.__new__(ImageVideo)
    for field in attrs.fields(ImageVideo):
        object.__setattr__(images, field.name, None)
    object.__setattr__(images, "filename", ["https://x.test/0.png#token=SECRET"])
    assert "filename=['https://x.test/0.png#token=***']" in repr(images)


def test_from_filename_unknown_type_redacts_url():
    """An unknown video type is reported without the link's credentials."""
    with pytest.raises(ValueError, match="Unknown video file type") as exc_info:
        VideoBackend.from_filename("https://x.test/v.xyz#token=SECRET")
    assert "SECRET" not in str(exc_info.value)
    assert "https://x.test/v.xyz#token=***" in str(exc_info.value)


def test_is_pyav_available_when_installed():
    """``_is_pyav_available`` reports True in the test environment (av installed).

    The complementary False branch only fires for an install lacking the
    ``[pyav]`` extra; it is marked ``# pragma: no cover`` rather than forced via
    monkeypatching, since ``av`` is a required dependency of the test suite.
    """
    from sleap_io.io.video_reading import _is_pyav_available

    assert _is_pyav_available() is True


# ---------------------------------------------------------------------------
# CropVideoBackend
# ---------------------------------------------------------------------------


def _make_chunked_hdf5(path, data, input_format="channels_last", chunks=None):
    """Write a raw rank-4 HDF5 dataset and return an HDF5Video over it.

    Args:
        path: Destination file path.
        data: Rank-4 array to store (on-disk layout matching ``input_format``).
        input_format: Either "channels_last" or "channels_first".
        chunks: Chunk shape passed to ``create_dataset`` (None = whole-frame).

    Returns:
        An ``HDF5Video`` opened over the written dataset.
    """
    with h5py.File(path, "w") as f:
        f.create_dataset("video", data=data, chunks=chunks)
    return HDF5Video(filename=str(path), dataset="video", input_format=input_format)


def test_crop_backend_basic_shape(centered_pair_low_quality_path):
    """Cropped img_shape/shape/len/num_frames report the cropped view."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    crop = (10, 20, 110, 120)
    cb = CropVideoBackend.wrap(inner, crop)

    assert isinstance(cb, VideoBackend)
    assert cb.num_frames == inner.num_frames
    assert cb.img_shape == (100, 100, 1)
    assert cb.shape == (inner.num_frames, 100, 100, 1)
    assert len(cb) == inner.num_frames
    assert cb.filename == centered_pair_low_quality_path


def test_crop_backend_byte_parity(centered_pair_low_quality_path):
    """Cropped frame is byte-identical to crop_frame(full, rect)."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    crop = (30, 40, 130, 150)
    cb = CropVideoBackend.wrap(inner, crop)

    full = inner.get_frame(0)
    ref = crop_frame(full, crop)
    assert_equal(cb[0], ref)


def test_crop_backend_oob_negative_pads(centered_pair_low_quality_path):
    """Negative-origin crop pads with the fill value."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    crop = (-10, -5, 20, 25)
    cb = CropVideoBackend.wrap(inner, crop, fill=7)

    full = inner.get_frame(0)
    ref = crop_frame(full, crop, fill=7)
    assert cb[0].shape == (30, 30, 1)
    assert_equal(cb[0], ref)


def test_crop_backend_oob_oversized_pads(centered_pair_low_quality_path):
    """Oversized crop (beyond source bounds) pads with the fill value."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    crop = (360, 360, 420, 420)
    cb = CropVideoBackend.wrap(inner, crop, fill=3)

    full = inner.get_frame(0)
    ref = crop_frame(full, crop, fill=3)
    assert cb[0].shape == (60, 60, 1)
    assert_equal(cb[0], ref)


def test_crop_backend_grayscale_full_frame_detection(
    centered_pair_low_quality_path,
):
    """Grayscale is detected on the UNCROPPED frame, even for a 1px-wide crop."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    cb = CropVideoBackend.wrap(inner, (10, 10, 11, 60))  # 1px wide
    # Construction is lazy: grayscale is unresolved until first access (no decode).
    assert cb.grayscale is None
    # img_shape mirrors the inner's channel count (1 here) WITHOUT forcing the
    # wrapper's own grayscale resolution or a decode.
    assert cb.img_shape == (50, 1, 1)
    assert cb.grayscale is None
    # detect_grayscale resolves from the inner full frame, not the crop.
    assert cb.detect_grayscale() is True
    assert cb.grayscale is True
    # read_test_frame returns the UNCROPPED inner frame.
    assert cb.read_test_frame().shape[0] == inner.read_test_frame().shape[0]


def test_crop_backend_getitem_scalar_list_slice(
    centered_pair_low_quality_path,
):
    """Scalar/list/slice __getitem__ all return the cropped view."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    cb = CropVideoBackend.wrap(inner, (0, 0, 50, 50))

    assert cb[0].shape == (50, 50, 1)
    assert cb[[0, 1, 2]].shape == (3, 50, 50, 1)
    assert cb[0:3].shape == (3, 50, 50, 1)

    full = inner.get_frames([0, 1, 2])
    ref = np.stack([crop_frame(f, (0, 0, 50, 50)) for f in full], axis=0)
    assert_equal(cb[[0, 1, 2]], ref)


def test_crop_backend_has_frame_delegates(centered_pair_low_quality_path):
    """has_frame delegates to the inner backend."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    cb = CropVideoBackend.wrap(inner, (0, 0, 50, 50))
    assert cb.has_frame(0) is True
    assert cb.has_frame(10**9) is False


@pytest.mark.parametrize("crop", [(5, 5, 55, 65), (-5, -5, 45, 45)])
def test_crop_backend_batched_image_video_parity(centered_pair_frame_paths, crop):
    """Batched crop over an ImageVideo (base-default _read_frames) is byte-parity.

    The in-bounds rect exercises the fast slice+copy path; the OOB rect exercises the
    np.stack(crop_frame) padded fallback that the MediaVideo batched test never hits.
    ImageVideo uses the base-default _read_frames (applies grayscale early), so this
    also guards the D-114 idempotent-grayscale invariant.
    """
    inner = VideoBackend.from_filename(centered_pair_frame_paths)
    assert isinstance(inner, ImageVideo)
    cb = CropVideoBackend.wrap(inner, crop, fill=7)
    full = inner.get_frames([0, 1, 2])
    ref = np.stack([crop_frame(f, crop, fill=7) for f in full], axis=0)
    out = cb[[0, 1, 2]]
    assert out.dtype != object
    assert_equal(out, ref)


def test_crop_backend_deepcopy_roundtrip(centered_pair_low_quality_path):
    """Deepcopy preserves crop/fill and frame parity."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path, keep_open=False)
    cb = CropVideoBackend.wrap(inner, (5, 6, 55, 66), fill=4)
    ref = cb[0].copy()

    cc = copy.deepcopy(cb)
    assert cc.crop == (5, 6, 55, 66)
    assert cc.fill == 4
    assert cc.owns_inner is True
    assert_equal(cc[0], ref)


def test_crop_backend_pickle_roundtrip(centered_pair_low_quality_path):
    """Pickle preserves crop/fill/filename and frame parity."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path, keep_open=False)
    cb = CropVideoBackend.wrap(inner, (5, 6, 55, 66), fill=4)
    ref = cb[0].copy()

    pk = pickle.loads(pickle.dumps(cb))
    assert pk.crop == (5, 6, 55, 66)
    assert pk.fill == 4
    assert pk.filename == centered_pair_low_quality_path
    assert_equal(pk[0], ref)


def test_crop_backend_identity_equality(centered_pair_low_quality_path):
    """Equality is by object identity (eq=False), robust to cache state."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    a = CropVideoBackend.wrap(inner, (0, 0, 50, 50))
    b = CropVideoBackend.wrap(inner, (0, 0, 50, 50))
    _ = a.shape  # populate a's cached shape only
    assert a == a
    assert a != b  # distinct instances despite identical crop/fill


def test_crop_backend_channels_first_parity(tmp_path):
    """channels_first synthetic HDF5 crop matches crop_frame byte-for-byte."""
    n, h, w, c = 3, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    disk = np.transpose(data, (0, 3, 2, 1)).copy()  # (N, C, W, H)
    inner = _make_chunked_hdf5(
        tmp_path / "cf.h5", disk, "channels_first", chunks=(1, c, 8, 8)
    )
    cb = CropVideoBackend.wrap(inner, (5, 6, 25, 26))

    ref = crop_frame(inner._read_frame(0), (5, 6, 25, 26))
    assert_equal(cb[0], ref)


def test_crop_backend_flatten_byte_parity(centered_pair_low_quality_path):
    """crop-of-crop FLATTENS (inner not a crop) with byte-parity to nested."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    c1 = CropVideoBackend.wrap(inner, (10, 10, 110, 110))
    c2 = CropVideoBackend.wrap(c1, (5, 5, 40, 40))

    # Flattened: inner is the original (never a crop), crop is composed.
    assert not isinstance(c2.inner, CropVideoBackend)
    assert c2.crop == (15, 15, 50, 50)

    full = inner.get_frame(0)
    nested = crop_frame(crop_frame(full, (10, 10, 110, 110)), (5, 5, 40, 40))
    assert_equal(c2[0], nested)


def test_crop_backend_nest_when_outer_exceeds_inner(
    centered_pair_low_quality_path,
):
    """F-2: outer crop exceeding the inner frame must NEST (byte-parity)."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    c1 = CropVideoBackend.wrap(inner, (10, 10, 110, 110))  # 100x100 frame
    c2 = CropVideoBackend.wrap(c1, (-1, -1, 40, 40))  # exceeds [0,100]x[0,100]

    assert isinstance(c2.inner, CropVideoBackend)

    full = inner.get_frame(0)
    nested = crop_frame(crop_frame(full, (10, 10, 110, 110)), (-1, -1, 40, 40))
    assert_equal(c2[0], nested)


def test_crop_backend_nest_when_fill_mismatch(centered_pair_low_quality_path):
    """Crop-of-crop with mismatched fills must NEST (byte-parity)."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    c1 = CropVideoBackend.wrap(inner, (10, 10, 110, 110), fill=0)
    c2 = CropVideoBackend.wrap(c1, (-2, -2, 40, 40), fill=9)

    assert isinstance(c2.inner, CropVideoBackend)

    full = inner.get_frame(0)
    nested = crop_frame(
        crop_frame(full, (10, 10, 110, 110), fill=0), (-2, -2, 40, 40), fill=9
    )
    assert_equal(c2[0], nested)


def test_crop_backend_owns_inner_false_does_not_close(tmp_path):
    """owns_inner=False: close does NOT close the (shared) inner."""
    data = np.arange(4 * 16 * 16 * 3, dtype=np.uint8).reshape(4, 16, 16, 3)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 4, 4, 3)
    )
    _ = inner._read_frame(0)
    assert inner._open_reader is not None

    cb = CropVideoBackend.wrap(inner, (2, 2, 12, 12), owns_inner=False)
    cb.close()
    assert inner._open_reader is not None  # sibling-safe: inner stays open


def test_crop_backend_owns_inner_true_closes(tmp_path):
    """owns_inner=True (default): close cascades to the inner."""
    data = np.arange(4 * 16 * 16 * 3, dtype=np.uint8).reshape(4, 16, 16, 3)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 4, 4, 3)
    )
    _ = inner._read_frame(0)
    assert inner._open_reader is not None

    cb = CropVideoBackend.wrap(inner, (2, 2, 12, 12))
    cb.close()
    assert inner._open_reader is None


def test_crop_backend_dataset_delegation(slp_minimal_pkg):
    """dataset/input_format delegate to the inner backend."""
    inner = VideoBackend.from_filename(slp_minimal_pkg)
    cb = CropVideoBackend.wrap(inner, (5, 5, 55, 55))
    assert cb.dataset == inner.dataset
    assert cb.input_format == inner.input_format


def test_crop_backend_to_crop_to_source_coords(centered_pair_low_quality_path):
    """to_crop_coords / to_source_coords translate by (x1, y1) and invert."""
    inner = VideoBackend.from_filename(centered_pair_low_quality_path)
    cb = CropVideoBackend.wrap(inner, (10, 20, 110, 120))

    pts = np.array([[15.0, 25.0], [np.nan, np.nan], [110.0, 120.0]])
    cropped = cb.to_crop_coords(pts)
    assert_equal(cropped[0], np.array([5.0, 5.0]))
    assert np.isnan(cropped[1]).all()
    # Round-trip back to source coordinates.
    back = cb.to_source_coords(cropped)
    assert_equal(back[0], pts[0])
    assert np.isnan(back[1]).all()
    assert_equal(back[2], pts[2])


# ---------------------------------------------------------------------------
# HDF5 pushdown
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "crop",
    [(5, 5, 30, 30), (-3, -4, 12, 11), (40, 30, 60, 47), (-4, -4, 47, 47)],
)
def test_hdf5_read_crop_channels_last_parity(tmp_path, crop):
    """read_crop byte-parity with crop_frame (channels_last, sub-frame chunks).

    Covers inside, off-each-edge, and straddle cases. Crops are chosen so the
    reference ``crop_frame`` has a non-empty valid source region on both axes
    (it does not support a crop wholly beyond the frame on one axis); the
    fully-outside pushdown case is exercised separately in
    :func:`test_hdf5_pushdown_fully_outside_all_fill`.
    """
    n, h, w, c = 3, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "cl.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    assert inner._can_push_crop is True

    ref = crop_frame(inner._read_frame(0), crop, fill=9)
    out = inner.read_crop(0, crop, fill=9)
    assert out is not None
    assert out.dtype == data.dtype
    assert_equal(out, ref)


def test_hdf5_pushdown_fully_outside_all_fill(tmp_path):
    """A crop wholly outside the frame pushes down to an all-fill array."""
    n, h, w, c = 2, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    crop = (-30, -30, -10, -10)  # entirely above/left of the frame
    out = inner.read_crop(0, crop, fill=4)
    assert out is not None
    assert_equal(out, np.full((20, 20, c), 4, dtype=data.dtype))


@pytest.mark.parametrize(
    "crop",
    [(5, 6, 30, 31), (-3, -4, 12, 11), (60, 40, 90, 70)],
)
def test_hdf5_read_crop_channels_first_parity(tmp_path, crop):
    """read_crop byte-parity with crop_frame (channels_first, sub-frame chunks)."""
    n, h, w, c = 3, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    disk = np.transpose(data, (0, 3, 2, 1)).copy()  # (N, C, W, H)
    inner = _make_chunked_hdf5(
        tmp_path / "cf.h5", disk, "channels_first", chunks=(1, c, 16, 16)
    )
    assert inner._can_push_crop is True

    ref = crop_frame(inner._read_frame(0), crop, fill=9)
    out = inner.read_crop(0, crop, fill=9)
    assert out is not None
    assert_equal(out, ref)


def test_hdf5_read_crops_batched_parity(tmp_path):
    """Batched read_crops byte-parity with stacked per-frame crop_frame."""
    n, h, w, c = 4, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "cl.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    crop = (5, 5, 30, 30)
    out = inner.read_crops([0, 1, 2], crop, fill=2)
    ref = np.stack(
        [crop_frame(inner._read_frame(i), crop, fill=2) for i in range(3)], axis=0
    )
    assert out is not None
    assert_equal(out, ref)


def test_hdf5_pushdown_whole_frame_chunk_falls_back(tmp_path):
    """Whole-frame chunking disables pushdown (dataset-level gate)."""
    n, h, w, c = 2, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "whole.h5", data, "channels_last", chunks=(1, h, w, c)
    )
    assert inner._can_push_crop is False
    assert inner.read_crop(0, (5, 5, 20, 20)) is None


def test_hdf5_pushdown_unchunked_falls_back(tmp_path):
    """Contiguous (unchunked) datasets disable pushdown."""
    n, h, w, c = 2, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "contig.h5", data, "channels_last", chunks=None
    )
    assert inner._can_push_crop is False
    assert inner.read_crop(0, (5, 5, 20, 20)) is None


def test_hdf5_pushdown_per_call_gate_full_span_falls_back(tmp_path):
    """A crop as large as the chunk-spanned frame falls back (per-call gate)."""
    n, h, w, c = 2, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    assert inner._can_push_crop is True
    # A crop covering the entire frame spans every chunk -> no benefit -> None.
    assert inner.read_crop(0, (0, 0, w, h)) is None


def test_hdf5_read_crops_per_call_gate_full_span_falls_back(tmp_path):
    """Batched read_crops returns a clean None (not an object array) on gate decline.

    Regression: a full-span crop makes every per-frame read_crop return None; the
    batched path must return None (so the wrapper falls back to full decode + crop),
    never ``np.stack([None, None])`` which yields a corrupt object array.
    """
    n, h, w, c = 3, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    assert inner._can_push_crop is True
    assert inner.read_crops([0, 1, 2], (0, 0, w, h)) is None
    # keep_open=False reopen branch must also fall back cleanly.
    inner_ko = _make_chunked_hdf5(
        tmp_path / "v2.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    inner_ko.keep_open = False
    assert inner_ko.read_crops([0, 1], (0, 0, w, h)) is None


def test_crop_backend_batched_full_span_fallback_parity(tmp_path):
    """Wrapper batched read over a full-span crop returns a real array, not object."""
    n, h, w, c = 3, 32, 40, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    cb = CropVideoBackend.wrap(inner, (0, 0, w, h))  # no-op crop, spans all chunks
    out = cb[[0, 1, 2]]
    assert out.dtype != object
    assert out.dtype == data.dtype
    ref = np.stack(
        [crop_frame(inner._read_frame(i), (0, 0, w, h)) for i in range(3)], axis=0
    )
    assert_equal(out, ref[..., [0]] if cb.grayscale else ref)


def test_hdf5_pushdown_oob_parity(tmp_path):
    """Out-of-bounds pushdown crop pads exactly as crop_frame."""
    n, h, w, c = 2, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    inner = _make_chunked_hdf5(
        tmp_path / "v.h5", data, "channels_last", chunks=(1, 16, 16, c)
    )
    crop = (-8, -8, 8, 8)
    out = inner.read_crop(0, crop, fill=5)
    ref = crop_frame(inner._read_frame(0), crop, fill=5)
    assert out is not None
    assert out.shape == (16, 16, c)
    assert_equal(out, ref)


def test_hdf5_pushdown_keep_open_false_parity(tmp_path):
    """Pushdown works with keep_open=False (reopens per call)."""
    n, h, w, c = 2, 48, 64, 3
    data = np.arange(n * h * w * c, dtype=np.uint8).reshape(n, h, w, c)
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f.create_dataset("video", data=data, chunks=(1, 16, 16, c))
    inner = HDF5Video(filename=str(tmp_path / "v.h5"), dataset="video", keep_open=False)
    crop = (5, 5, 30, 30)
    out = inner.read_crop(0, crop)
    ref = crop_frame(inner._read_frame(0), crop)
    assert out is not None
    assert_equal(out, ref)
    out_b = inner.read_crops([0, 1], crop)
    assert out_b is not None
    assert out_b.shape == (2, 25, 25, c)


def test_hdf5_pushdown_embedded_falls_back(slp_minimal_pkg):
    """Embedded/frame_map inner disables pushdown; crop still works via fallback."""
    inner = VideoBackend.from_filename(slp_minimal_pkg)
    assert inner.frame_map  # embedded subset with a frame map
    assert inner._can_push_crop is False

    fidx = list(inner.frame_map.keys())[0]
    assert inner.read_crop(fidx, (5, 5, 30, 30)) is None
    assert inner.read_crops([fidx], (5, 5, 30, 30)) is None

    # The crop view still works (full decode + crop_frame), shape/grayscale safe.
    cb = CropVideoBackend.wrap(inner, (5, 5, 55, 55))
    assert cb.img_shape == (50, 50, 1)  # channel count mirrors the inner
    assert cb.detect_grayscale() is True
    ref = crop_frame(inner._read_frame(fidx), (5, 5, 55, 55))
    assert_equal(cb[fidx], ref[..., [0]])


def test_hdf5video_img_shape_respects_grayscale(small_robot_path, tmp_path):
    """Toggling grayscale on an embedded RGB video should update the channel count."""
    video = sio.load_video(small_robot_path)
    skeleton = sio.Skeleton(["a"])
    instance = sio.Instance.from_numpy(np.array([[10.0, 10.0]]), skeleton=skeleton)
    frame = sio.LabeledFrame(video=video, frame_idx=0, instances=[instance])
    labels = sio.Labels(videos=[video], skeletons=[skeleton], labeled_frames=[frame])
    pkg_path = str(tmp_path / "robot.pkg.slp")
    labels.save(pkg_path, embed="user")

    embedded = sio.load_slp(pkg_path).video
    assert type(embedded.backend) is HDF5Video
    assert embedded.shape[-1] == 3

    # Turning grayscale on: shape must match the 1-channel frames.
    embedded.grayscale = True
    assert embedded[0].shape[-1] == 1
    assert embedded.shape[-1] == 1
    assert embedded.grayscale is True

    # Turning it back off: the toggle must work in both directions.
    embedded.grayscale = False
    assert embedded[0].shape[-1] == 3
    assert embedded.shape[-1] == 3
    assert embedded.grayscale is False


def test_hdf5_video_keeps_its_dataset_open(tmp_path):
    """A kept-open reader reuses one dataset handle, so its chunk cache lasts."""
    import pickle

    path = tmp_path / "frames.h5"
    frames = np.arange(5 * 4 * 3, dtype=np.uint8).reshape(5, 4, 3, 1)
    with h5py.File(path, "w") as f:
        f.create_dataset("frames", data=frames, chunks=(2, 4, 3, 1), compression="gzip")
    video = HDF5Video(str(path), dataset="frames", keep_open=True)
    np.testing.assert_array_equal(video.get_frame(0), frames[0])
    handle = video._open_dataset
    np.testing.assert_array_equal(video.get_frame(3), frames[3])
    np.testing.assert_array_equal(video.get_frames([1, 2]), frames[[1, 2]])
    assert video._open_dataset is handle

    # Pickling drops the handle; closing drops it too, and reads reopen.
    restored = pickle.loads(pickle.dumps(video))
    assert restored._open_dataset is None
    np.testing.assert_array_equal(restored.get_frame(4), frames[4])
    video.close()
    assert video._open_dataset is None
    np.testing.assert_array_equal(video.get_frame(4), frames[4])

    # Without keep_open nothing stays open.
    closed = HDF5Video(str(path), dataset="frames", keep_open=False)
    np.testing.assert_array_equal(closed.get_frame(2), frames[2])
    assert closed._open_dataset is None and closed._open_reader is None


def test_hdf5_video_chunk_cache_fits_a_few_chunks(tmp_path):
    """The kept-open dataset's chunk cache holds a few chunks, within bounds."""
    path = tmp_path / "frames.h5"
    frames = np.zeros((40, 64, 64, 1), dtype=np.uint8)
    with h5py.File(path, "w") as f:
        f.create_dataset("a", data=frames, chunks=(8, 64, 64, 1), compression="gzip")
        f.create_dataset("b", data=frames)  # Contiguous: no cache needed.
    video = HDF5Video(str(path), dataset="a", keep_open=True)
    video.get_frame(0)
    _, nbytes, _ = video._open_dataset.id.get_access_plist().get_chunk_cache()
    assert nbytes == max(4 * 8 * 64 * 64, 1 << 20)
    # A changed dataset name is followed.
    video.dataset = "b"
    video.get_frame(1)
    assert video._open_dataset.name == "/b"
    video.close()


def _write_h264_clip(path, color_tags: dict) -> str:
    """Write a 3-frame 64x48 color H.264 clip with pyav, tagged with `color_tags`.

    The frames are the same for every call, so two clips differ only in their tags.
    Single-threaded encoding and reformatting keep both clips deterministic across
    repeated calls on multi-core runners.
    """
    av = pytest.importorskip("av")
    from av.video.reformatter import VideoReformatter

    try:
        av.codec.Codec("libx264", "w")
    except Exception:
        pytest.skip("pyav has no H.264 encoder")
    reformatter = VideoReformatter()
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {"crf": "0", "threads": "1"}
        for name, value in color_tags.items():
            setattr(stream.codec_context, name, value)
        for i in range(3):
            rgb = np.zeros((48, 64, 3), dtype=np.uint8)
            rgb[..., 0] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
            rgb[..., 1] = 60 * i + 30
            rgb[..., 2] = np.linspace(255, 0, 48, dtype=np.uint8)[:, None]
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            yuv = reformatter.reformat(frame, format="yuv420p", threads=1)
            yuv.pts = i
            for packet in stream.encode(yuv):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return Path(path).as_posix()


def test_pyav_reads_ignore_color_tags(tmp_path):
    """Test that pyav reads convert to RGB as before pyav 17, ignoring color tags.

    pyav 17 and later convert with the frame's tagged color matrix (here BT.709);
    sleap-io keeps pyav 15's BT.601 conversion so that reads do not change.
    """
    av = pytest.importorskip("av")
    untagged = _write_h264_clip(tmp_path / "untagged.mp4", {})
    bt709 = {"colorspace": 1, "color_primaries": 1, "color_trc": 1, "color_range": 1}
    tagged = _write_h264_clip(tmp_path / "bt709.mp4", bt709)
    with av.open(tagged) as container:
        assert int(container.streams.video[0].codec_context.colorspace) == 1

    expected = sio.load_video(untagged, plugin="pyav", grayscale=False)[:]
    frames = sio.load_video(tagged, plugin="pyav", grayscale=False)[:]
    assert frames.shape == (3, 48, 64, 3)
    assert_equal(frames, expected)


@pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_pyav_read_in_forked_child(centered_pair_low_quality_path):
    """Test that a forked child can read a video after the parent read one.

    pyav's default reformatter keeps a pool of worker threads per thread, which a
    forked child inherits without its threads; a child converting a frame with it
    hangs. The reader's own single-threaded reformatter avoids that.
    """
    pytest.importorskip("av")
    path = centered_pair_low_quality_path
    video = sio.load_video(path, plugin="pyav", grayscale=False)
    video[0]
    # Collect garbage first: a pyav reader left in a reference cycle by an earlier
    # test would otherwise be freed in the child, where its decoder threads are
    # gone, and hang it for a reason this test is not about.
    gc.collect()

    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            sio.load_video(path, plugin="pyav", grayscale=False)[3]
            code = 0
        finally:
            os._exit(code)

    deadline = time.monotonic() + 60
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung reading a video through pyav")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0
    video.close()


def _encode_synthetic_video(
    path: Path,
    frames_rgb: np.ndarray,
    *,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
    fps: int = 25,
    gop_size: int | None = None,
) -> Path:
    """Encode synthetic `(N, H, W, 3)` RGB uint8 frames with PyAV."""
    import av

    n, h, w, _ = frames_rgb.shape
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = pix_fmt
        if gop_size is not None:
            stream.codec_context.gop_size = gop_size
        if codec == "libx264":
            stream.options = {"crf": "18", "preset": "ultrafast"}
        for arr in frames_rgb:
            if pix_fmt in ("gray", "gray8"):
                av_frame = av.VideoFrame.from_ndarray(arr[..., 0], format="gray")
            else:
                av_frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(
                    format=pix_fmt
                )
            for packet in stream.encode(av_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.skipif(cv2 is None, reason="OpenCV not available")
@pytest.mark.parametrize("keep_open", [True, False])
def test_opencv_rgb_and_grayscale_c_contiguous_and_parity(tmp_path, keep_open):
    """OpenCV RGB and grayscale reads are C-contiguous and bit-exact with BGR->RGB."""
    pytest.importorskip("av")
    h, w, n = 98, 130, 8  # non-16-divisible width

    # Color video with distinct R/G/B spatial patterns per frame
    color_frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    xs = np.linspace(20, 230, w, dtype=np.uint8)[None, :]
    ys = np.linspace(30, 220, h, dtype=np.uint8)[:, None]
    for i in range(n):
        color_frames[i, :, :, 0] = np.clip(xs.astype(int) + i * 3, 0, 255)
        color_frames[i, :, :, 1] = np.clip(ys.astype(int) + i * 2, 0, 255)
        color_frames[i, :, :, 2] = 40 + i * 20
    color_path = _encode_synthetic_video(
        tmp_path / "color_130x98.mp4", color_frames, pix_fmt="yuv420p"
    )

    # Grayscale video (R == G == B)
    gray_frames = np.repeat(color_frames[..., 0:1], 3, axis=-1)
    gray_path = _encode_synthetic_video(
        tmp_path / "gray_130x98.mp4", gray_frames, pix_fmt="yuv420p"
    )

    # Ground-truth raw OpenCV BGR reads
    def _raw_bgr(p: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(p))
        out = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out.append(frame)
        cap.release()
        return np.stack(out, axis=0)

    raw_color_rgb = np.ascontiguousarray(_raw_bgr(color_path)[..., ::-1])
    raw_gray_rgb = np.ascontiguousarray(_raw_bgr(gray_path)[..., ::-1])

    # 1. Color video: RGB C-contiguous + bit-exact, forced grayscale keeps channel 0 (R)
    b_color = MediaVideo(
        str(color_path), plugin="opencv", keep_open=keep_open, grayscale=False
    )
    f0 = b_color.get_frame(0)
    assert f0.shape == (h, w, 3)
    assert f0.flags["C_CONTIGUOUS"]
    assert f0.flags["WRITEABLE"]
    assert_equal(f0, raw_color_rgb[0])

    batch = b_color.get_frames([0, 3, 7, 2])
    assert batch.shape == (4, h, w, 3)
    assert batch.flags["C_CONTIGUOUS"]
    assert_equal(batch, raw_color_rgb[[0, 3, 7, 2]])
    b_color.close()

    b_color_gray = MediaVideo(
        str(color_path), plugin="opencv", keep_open=keep_open, grayscale=True
    )
    fg = b_color_gray.get_frame(2)
    assert fg.shape == (h, w, 1)
    assert fg.flags["C_CONTIGUOUS"]
    assert_equal(fg, raw_color_rgb[2, ..., 0:1])

    bg = b_color_gray.get_frames([0, 2, 5])
    assert bg.shape == (3, h, w, 1)
    assert bg.flags["C_CONTIGUOUS"]
    assert_equal(bg, raw_color_rgb[[0, 2, 5], ..., 0:1])
    b_color_gray.close()

    # 2. Grayscale video: autodetect on get_frames and single-frame fast path
    b_gray = MediaVideo(str(gray_path), plugin="opencv", keep_open=keep_open)
    assert b_gray.grayscale is None
    bg_auto = b_gray.get_frames([0, 1, 2, 3])
    assert b_gray.grayscale is True
    assert bg_auto.shape == (4, h, w, 1)
    assert bg_auto.flags["C_CONTIGUOUS"]
    assert_equal(bg_auto, raw_gray_rgb[:4, ..., 0:1])

    fg_single = b_gray.get_frame(6)
    assert fg_single.shape == (h, w, 1)
    assert fg_single.flags["C_CONTIGUOUS"]
    assert_equal(fg_single, raw_gray_rgb[6, ..., 0:1])
    b_gray.close()


# On ARM64, FFmpeg's aarch64 NEON yuv2rgb_neon.S uses lower-precision fixed-point
# rounding that can differ by up to 2 LSB from C/x86_64 13-bit swscale (and from
# the exact BT.601 MPEG-to-full-range luminance LUT).
_IS_ARM64 = platform.machine().lower() in ("arm64", "aarch64")


def test_pyav_y_plane_direct_extraction_formats_and_stride(monkeypatch):
    """Direct Y-plane extraction handles padded strides, formats, and fallbacks."""
    av = pytest.importorskip("av")
    import sys

    class _NoClosePyAVPlugin(video_reading._PyAVPlugin):
        def __init__(self):
            pass

        def close(self):
            pass

    plugin = _NoClosePyAVPlugin()

    # Test all direct Y-plane formats with non-16-divisible widths (line_size > width)
    cases = [
        ("yuv420p", 134, 66, 0),
        ("yuvj420p", 134, 66, 0),
        ("yuv422p", 134, 66, 0),
        ("yuv444p", 133, 65, 1),
        ("nv12", 134, 66, 1),  # compared against swscale gray (<= 1 LSB)
        ("gray", 133, 65, 0),
        ("gray8", 133, 65, 0),
    ]
    for fmt, w, h, max_tol in cases:
        frame = av.VideoFrame(w, h, fmt)
        plane = frame.planes[0]
        assert plane.line_size > w, f"Expected padded stride for {fmt} width={w}"

        # Distinct 2D gradient so any stride skew fails loudly
        y_vals = (
            (np.arange(h)[:, None] * 3 + np.arange(w)[None, :] * 5) % 220 + 16
        ).astype(np.uint8)
        y_buf = np.frombuffer(plane, dtype=np.uint8).reshape(h, plane.line_size)
        y_buf[:, :w] = y_vals
        y_buf[:, w:] = 255  # poison stride padding bytes
        for idx in range(1, len(frame.planes)):
            np.frombuffer(frame.planes[idx], dtype=np.uint8)[:] = 128

        out = plugin._unpack_frame(frame, format="gray")
        assert out.shape == (h, w)
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]
        assert out.flags["WRITEABLE"]

        # Direct Y-plane + LUT extraction must be bit-exact on every architecture.
        expected_exact = (
            y_vals
            if fmt in video_reading._PYAV_Y_PLANE_FULL_RANGE
            else video_reading._YUV_MPEG_TO_FULL_LUT[y_vals]
        )
        assert_equal(out, expected_exact)

        # Compare against swscale reference (rgb24[..., 0] for YUV/gray, gray for nv12)
        if fmt == "nv12":
            ref = frame.reformat(format="gray").to_ndarray()
        else:
            ref = frame.reformat(format="rgb24").to_ndarray()[..., 0]
        eff_tol = (
            max(max_tol, 2) if (_IS_ARM64 and fmt not in ("gray", "gray8")) else max_tol
        )
        diff = np.abs(out.astype(np.int16) - ref.astype(np.int16)).max()
        assert diff <= eff_tol, f"{fmt}: max_diff={diff} > {eff_tol}"

        # Also verify pure-NumPy LUT path without cv2 matches cv2 path bit-for-bit
        if fmt in video_reading._PYAV_Y_PLANE_LIMITED_RANGE:
            monkeypatch.delitem(sys.modules, "cv2", raising=False)
            out_nocv = plugin._unpack_frame(frame, format="gray")
            assert out_nocv.flags["C_CONTIGUOUS"]
            assert out_nocv.flags["WRITEABLE"]
            assert_equal(out_nocv, out)
            monkeypatch.undo()

    # Test unusual formats fallback (10-bit YUV and RGB-native formats)
    for fmt, w, h in [
        ("yuv420p10le", 66, 34),
        ("rgb24", 65, 33),
        ("rgb24", 64, 32),  # ls == w fast path in gray fallback
        ("bgr24", 65, 33),
        ("gbrp", 65, 33),
        ("rgba", 65, 33),
        ("gray16le", 65, 33),
    ]:
        frame = av.VideoFrame(w, h, fmt)
        out = plugin._unpack_frame(frame, format="gray")
        assert out.shape == (h, w)
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]
        assert out.flags["WRITEABLE"]

        ref = frame.reformat(format="gray").to_ndarray()
        assert_equal(out, ref)


@pytest.mark.parametrize("keep_open", [True, False])
def test_pyav_non_16_divisible_width_end_to_end(tmp_path, keep_open):
    """End-to-end PyAV reads handle padded widths, Y-plane, RGB, and fallbacks."""
    pytest.importorskip("av")

    h, w, n = 98, 130, 6
    grad = ((np.arange(h)[:, None] * 2 + np.arange(w)[None, :] * 3) % 200 + 20).astype(
        np.uint8
    )
    gray_rgb = np.stack(
        [
            np.repeat(
                np.clip(grad.astype(int) + i * 5, 0, 255).astype(np.uint8)[..., None],
                3,
                axis=-1,
            )
            for i in range(n)
        ],
        axis=0,
    )

    for tag, codec, pix_fmt, ext, tol, compare_gray in [
        ("yuv420p", "libx264", "yuv420p", "mp4", 0, False),
        ("yuvj420p", "libx264", "yuvj420p", "mp4", 0, True),
        ("yuv422p", "libx264", "yuv422p", "mp4", 0, False),
        ("yuv444p", "libx264", "yuv444p", "mp4", 1, False),
        ("yuv420p10le", "libx264", "yuv420p10le", "mp4", 0, True),
        ("png_gray", "png", "gray", "mov", 0, False),
        ("png_rgb24", "png", "rgb24", "mov", 1, False),
    ]:
        vpath = _encode_synthetic_video(
            tmp_path / f"{tag}.{ext}", gray_rgb, codec=codec, pix_fmt=pix_fmt
        )
        with iio.imopen(str(vpath), "r", plugin="pyav") as ref_reader:
            ref_rgb = np.stack([ref_reader.read(index=i) for i in range(n)], axis=0)
        if compare_gray:
            with iio.imopen(str(vpath), "r", plugin="pyav") as ref_reader:
                ref_gray = np.stack(
                    [
                        ref_reader.read(index=i, format="gray")[..., None]
                        for i in range(n)
                    ],
                    axis=0,
                )
        else:
            ref_gray = ref_rgb[..., 0:1]

        eff_tol = (
            max(tol, 2)
            if (_IS_ARM64 and not compare_gray and pix_fmt != "gray")
            else tol
        )

        # Grayscale path (direct Y-plane or fallback)
        b_gray = MediaVideo(
            str(vpath), plugin="pyav", keep_open=keep_open, grayscale=True
        )
        for i in range(n):
            f = b_gray.get_frame(i)
            assert f.shape == (h, w, 1)
            assert f.dtype == np.uint8
            assert f.flags["C_CONTIGUOUS"]
            assert f.flags["WRITEABLE"]
            diff = np.abs(f.astype(np.int16) - ref_gray[i].astype(np.int16)).max()
            assert diff <= eff_tol, f"{tag} frame {i}: max_diff={diff} > {eff_tol}"

        batch_g = b_gray.get_frames([0, 2, 5, 1])
        assert batch_g.shape == (4, h, w, 1)
        assert batch_g.flags["C_CONTIGUOUS"]
        diff_b = np.abs(
            batch_g.astype(np.int16) - ref_gray[[0, 2, 5, 1]].astype(np.int16)
        ).max()
        assert diff_b <= eff_tol
        b_gray.close()

        # RGB path (C-contiguous even for padded line_size)
        b_rgb = MediaVideo(
            str(vpath), plugin="pyav", keep_open=keep_open, grayscale=False
        )
        f_rgb = b_rgb.get_frame(3)
        assert f_rgb.shape == (h, w, 3)
        assert f_rgb.flags["C_CONTIGUOUS"]
        assert_equal(f_rgb, ref_rgb[3])

        batch_rgb = b_rgb.get_frames([0, 3, 5])
        assert batch_rgb.shape == (3, h, w, 3)
        assert batch_rgb.flags["C_CONTIGUOUS"]
        assert_equal(batch_rgb, ref_rgb[[0, 3, 5]])
        b_rgb.close()


@pytest.mark.parametrize("keep_open", [True, False])
@pytest.mark.parametrize("grayscale", [True, False])
def test_pyav_multithreaded_sequential_and_random_seek(tmp_path, keep_open, grayscale):
    """Multi-threaded PyAV sequential and random-access seeks return exact frames."""
    pytest.importorskip("av")
    n, h, w = 40, 98, 130
    frames = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        val = 15 + i * 5
        frames[i, :, :, :] = val
        # Distinct bright block moving with frame index
        x0 = 4 + (i * 2) % (w - 20)
        frames[i, 10:30, x0 : x0 + 16, :] = 240
    vpath = _encode_synthetic_video(
        tmp_path / f"seek_{grayscale}_{keep_open}.mp4",
        frames,
        pix_fmt="yuv420p",
        gop_size=8,
    )

    # Reference single sequential decode without seeking
    ref_rgb = iio.imread(str(vpath), plugin="pyav")
    ref = ref_rgb[..., 0:1] if grayscale else ref_rgb

    backend = MediaVideo(
        str(vpath), plugin="pyav", keep_open=keep_open, grayscale=grayscale
    )
    assert backend._imageio_read_kwargs == {"thread_type": "AUTO"}

    # Sequential pass
    seq_frames = []
    for i in range(n):
        f = backend.get_frame(i)
        assert f.flags["C_CONTIGUOUS"]
        if grayscale and _IS_ARM64:
            diff = np.abs(f.astype(np.int16) - ref[i].astype(np.int16)).max()
            assert diff <= 2, f"frame {i}: max_diff={diff} > 2"
        else:
            assert_equal(f, ref[i])
        seq_frames.append(f)
    seq = np.stack(seq_frames, axis=0)

    # Random access (forward, backward, keyframe boundaries, last frame)
    # must match sequential decode bit-for-bit on every architecture.
    rand_inds = [n - 1, 0, 25, 7, 8, 9, n - 2, 1, n - 1, 15, 16, 0]
    for i in rand_inds:
        f = backend.get_frame(i)
        assert f.flags["C_CONTIGUOUS"]
        assert_equal(f, seq[i])

    batch = backend.get_frames(rand_inds)
    assert batch.flags["C_CONTIGUOUS"]
    assert_equal(batch, seq[rand_inds])
    backend.close()


def test_pyav_plugin_thread_type_open_codec_safe(centered_pair_low_quality_path):
    """Setting thread_type after codec open or on unsupported codecs does not fail."""
    pytest.importorskip("av")
    with iio.imopen(
        centered_pair_low_quality_path, "r", plugin=video_reading._PyAVPlugin
    ) as reader:
        # Read frame 0 without thread_type (opens the codec context)
        f0 = reader.read(index=0, format="rgb24")
        assert f0.flags["C_CONTIGUOUS"]
        # Subsequent read requesting thread_type="AUTO" must not raise on open codec
        f1 = reader.read(index=1, format="rgb24", thread_type="AUTO")
        assert f1.flags["C_CONTIGUOUS"]
        assert f1.shape == f0.shape


def test_real_test_videos_parity_and_contiguity(
    centered_pair_low_quality_path, small_robot_path
):
    """Verify parity and C-contiguity on real test videos across backends."""
    pytest.importorskip("av")

    # Grayscale video (centered_pair_low_quality.mp4, yuv420p)
    v_pyav = sio.load_video(centered_pair_low_quality_path, plugin="pyav")
    assert v_pyav.shape == (1100, 384, 384, 1)
    assert v_pyav.grayscale is True
    f_pyav = v_pyav[0]
    b_pyav = v_pyav[[0, 10, 500, 1099]]
    assert f_pyav.flags["C_CONTIGUOUS"]
    assert b_pyav.flags["C_CONTIGUOUS"]

    # Compare against RGB24 channel 0 (0 LSB on x86_64; <= 2 LSB on ARM64 NEON)
    f_pyav_rgb = v_pyav.backend._read_frame(0)
    assert f_pyav_rgb.flags["C_CONTIGUOUS"]
    if _IS_ARM64:
        assert (
            np.abs(
                f_pyav.astype(np.int16) - f_pyav_rgb[..., 0:1].astype(np.int16)
            ).max()
            <= 2
        )
    else:
        assert_equal(f_pyav, f_pyav_rgb[..., 0:1])

    if cv2 is not None:
        v_cv = sio.load_video(centered_pair_low_quality_path, plugin="opencv")
        assert v_cv.grayscale is True
        f_cv = v_cv[0]
        b_cv = v_cv[[0, 10, 500, 1099]]
        assert f_cv.flags["C_CONTIGUOUS"]
        assert b_cv.flags["C_CONTIGUOUS"]
        if _IS_ARM64:
            assert np.abs(f_cv.astype(np.int16) - f_pyav.astype(np.int16)).max() <= 2
            assert np.abs(b_cv.astype(np.int16) - b_pyav.astype(np.int16)).max() <= 2
        else:
            assert_equal(f_cv, f_pyav)
            assert_equal(b_cv, b_pyav)
        v_cv.close()
    v_pyav.close()

    # Color video with padded stride (small_robot_3_frame.mp4, 560x320 yuvj420p, ls=640)
    v_rob_pyav = sio.load_video(small_robot_path, plugin="pyav")
    assert v_rob_pyav.grayscale is False
    rf_pyav = v_rob_pyav[0]
    rb_pyav = v_rob_pyav[:]
    assert rf_pyav.flags["C_CONTIGUOUS"]
    assert rb_pyav.flags["C_CONTIGUOUS"]
    ref_rob = iio.imread(small_robot_path, plugin="pyav")
    assert_equal(rb_pyav, ref_rob)

    if cv2 is not None:
        v_rob_cv = sio.load_video(small_robot_path, plugin="opencv")
        assert v_rob_cv.grayscale is False
        rf_cv = v_rob_cv[0]
        rb_cv = v_rob_cv[:]
        assert rf_cv.flags["C_CONTIGUOUS"]
        assert rb_cv.flags["C_CONTIGUOUS"]
        if _IS_ARM64:
            assert np.abs(rf_cv.astype(np.int16) - rf_pyav.astype(np.int16)).max() <= 2
            assert np.abs(rb_cv.astype(np.int16) - rb_pyav.astype(np.int16)).max() <= 2
        else:
            assert_equal(rf_cv, rf_pyav)
            assert_equal(rb_cv, rb_pyav)
        v_rob_cv.close()
    v_rob_pyav.close()


@pytest.mark.skipif(cv2 is None, reason="OpenCV not available")
def test_image_video_and_embedded_opencv_c_contiguous(
    centered_pair_frame_paths, small_robot_path, tmp_path
):
    """ImageVideo and embedded HDF5Video OpenCV paths return C-contiguous frames."""
    iv = ImageVideo(centered_pair_frame_paths, plugin="opencv")
    img = iv[0]
    assert img.flags["C_CONTIGUOUS"]

    # Embedded RGB video decoded via OpenCV
    video = sio.load_video(small_robot_path, plugin="opencv")
    skeleton = sio.Skeleton(["a"])
    inst = sio.Instance.from_numpy(np.array([[10.0, 10.0]]), skeleton=skeleton)
    lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[inst])
    pkg_path = str(tmp_path / "robot_contig.pkg.slp")
    sio.Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton]).save(
        pkg_path, embed="user"
    )
    video.close()

    emb = sio.load_slp(pkg_path).video
    emb_frame = emb[0]
    assert emb_frame.shape[-1] == 3
    assert emb_frame.flags["C_CONTIGUOUS"]
    emb.close()


@pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_pyav_rgb_background_thread_fork_no_deadlock(small_robot_path):
    """Background-thread PyAV RGB decoding must not deadlock os.fork() in main thread.

    Simulates VideoProvider prefetching RGB frames in a background thread while the
    main thread forks (e.g. torch.compile / DataLoader workers). A multi-threaded
    swscale reformatter in the background thread would leave live worker mutexes
    across fork and hang the child; per-thread single-threaded reformatting avoids it.
    """
    pytest.importorskip("av")
    video = sio.load_video(small_robot_path, plugin="pyav", grayscale=False)
    n_frames = len(video)
    _ = video[0]
    gc.collect()

    started = threading.Event()
    stop = threading.Event()

    def _prefetch_worker() -> None:
        idx = 0
        while not stop.is_set():
            _ = video[idx % n_frames]
            idx += 1
            if idx == 5:
                started.set()

    worker = threading.Thread(target=_prefetch_worker, daemon=True)
    worker.start()
    try:
        assert started.wait(timeout=5.0), "background decode worker did not start"
        # Let the worker decode continuously across the fork boundary.
        time.sleep(0.01)

        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in child
            code = 1
            try:
                frame = sio.load_video(
                    small_robot_path, plugin="pyav", grayscale=False
                )[1 % n_frames]
                if frame.shape[-1] == 3 and frame.flags["C_CONTIGUOUS"]:
                    code = 0
            finally:
                os._exit(code)

        deadline = time.monotonic() + 5.0
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                pytest.fail(
                    "forked child hung (>5s) while background thread decoded PyAV RGB"
                )
            time.sleep(0.02)
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        stop.set()
        worker.join(timeout=5.0)
        assert not worker.is_alive(), "background PyAV decode worker hung after fork"
        video.close()


def test_fast_decode_helpers_and_fallback_branches(
    centered_pair_low_quality_path, small_robot_path, tmp_path, monkeypatch
):
    """Exercise helper edge cases, autodetect get_frames paths, and error fallbacks."""
    # _to_single_channel: non-contiguous 1-channel, non-uint8, non-contiguous 4D, no cv2
    ch1_nc = np.arange(24, dtype=np.uint8).reshape(4, 6, 1)[:, ::2, :]
    assert not ch1_nc.flags["C_CONTIGUOUS"]
    out_ch1 = video_reading._to_single_channel(ch1_nc)
    assert out_ch1.flags["C_CONTIGUOUS"]
    assert_equal(out_ch1, ch1_nc)

    f32 = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
    out_f32 = video_reading._to_single_channel(f32)
    assert out_f32.flags["C_CONTIGUOUS"]
    assert_equal(out_f32, f32[..., 0:1])

    batch_nc = np.arange(2 * 4 * 6 * 3, dtype=np.uint8).reshape(2, 4, 6, 3)[
        :, :, ::2, :
    ]
    assert not batch_nc.flags["C_CONTIGUOUS"]
    out_bnc = video_reading._to_single_channel(batch_nc)
    assert out_bnc.flags["C_CONTIGUOUS"]
    assert_equal(out_bnc, batch_nc[..., 0:1])

    # _opencv_bgr_to_rgb / _opencv_bgr_to_gray edge shapes
    if cv2 is not None:
        img_2d = np.arange(12, dtype=np.uint8).reshape(3, 4)
        assert_equal(video_reading._opencv_bgr_to_rgb(img_2d), img_2d[..., None])
        assert_equal(video_reading._opencv_bgr_to_gray(img_2d), img_2d[..., None])

        img_bgra = np.arange(48, dtype=np.uint8).reshape(3, 4, 4)
        rgba = video_reading._opencv_bgr_to_rgb(img_bgra)
        assert rgba.flags["C_CONTIGUOUS"]
        assert_equal(rgba, img_bgra[..., [2, 1, 0, 3]])

        img_1c = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
        assert_equal(video_reading._opencv_bgr_to_rgb(img_1c), img_1c)
        assert_equal(video_reading._opencv_bgr_to_gray(img_1c), img_1c)

        # ImageVideo OpenCV RGB conversion path
        rgb_png = tmp_path / "rgb_sample.png"
        rgb_img = np.zeros((16, 20, 3), dtype=np.uint8)
        rgb_img[..., 0] = 200
        rgb_img[..., 2] = 50
        cv2.imwrite(str(rgb_png), rgb_img[..., ::-1])
        iv_rgb = ImageVideo([str(rgb_png)], plugin="opencv")
        loaded_rgb = iv_rgb[0]
        assert loaded_rgb.flags["C_CONTIGUOUS"]
        assert_equal(loaded_rgb, rgb_img)

    # MediaVideo autodetect get_frames (1-frame gray, 1-frame & multi color, empty)
    av = pytest.importorskip("av")
    mv_gray1 = MediaVideo(centered_pair_low_quality_path, plugin="pyav", keep_open=True)
    assert mv_gray1.grayscale is None
    g1 = mv_gray1.get_frames([0])
    assert mv_gray1.grayscale is True
    assert g1.shape == (1, 384, 384, 1)
    assert g1.flags["C_CONTIGUOUS"]
    mv_gray1.close()

    mv_col1 = MediaVideo(small_robot_path, plugin="pyav", keep_open=True)
    assert mv_col1.grayscale is None
    c1 = mv_col1.get_frames([0])
    assert mv_col1.grayscale is False
    assert c1.shape == (1, 320, 560, 3)
    assert c1.flags["C_CONTIGUOUS"]
    # _read_frames with n == 1 and empty list
    c1_again = mv_col1.get_frames([0])
    assert c1_again.flags["C_CONTIGUOUS"]
    assert_equal(c1_again, c1)
    with pytest.raises(ValueError):
        mv_col1.get_frames([])
    with pytest.raises(ValueError):
        mv_col1._read_frames([])
    mv_col1.close()

    mv_col_multi = MediaVideo(small_robot_path, plugin="pyav", keep_open=True)
    assert mv_col_multi.grayscale is None
    cm = mv_col_multi.get_frames([0, 1, 2])
    assert mv_col_multi.grayscale is False
    assert cm.shape == (3, 320, 560, 3)
    assert cm.flags["C_CONTIGUOUS"]
    mv_col_multi.close()

    # Direct _read_frames_gray opening reader lazily when keep_open=True
    mv_lazy = MediaVideo(
        centered_pair_low_quality_path, plugin="pyav", keep_open=True, grayscale=True
    )
    assert mv_lazy._open_reader is None
    bm = mv_lazy.get_frames([0, 1])
    assert mv_lazy._open_reader is not None
    assert bm.shape == (2, 384, 384, 1)
    mv_lazy.close()

    # Unknown plugin raises ValueError in _read_frames
    mv_bad = MediaVideo(centered_pair_low_quality_path, plugin="pyav", keep_open=False)
    object.__setattr__(mv_bad, "plugin", "unknown")
    with pytest.raises(ValueError, match="Unknown plugin"):
        mv_bad._read_frames([0])

    # Reader failure & non-contiguous fallback branches in MediaVideo gray helpers
    mv_pyav_err = MediaVideo(
        centered_pair_low_quality_path, plugin="pyav", keep_open=True, grayscale=True
    )

    class _FakePyAVReader:
        def __init__(self, responses):
            self._responses = list(responses)

        def read(self, **kwargs):
            return self._responses.pop(0)

    mv_pyav_err._open_reader = _FakePyAVReader([None])
    with pytest.raises(IndexError):
        mv_pyav_err._read_frame_pyav_gray(0)

    nc_frame = np.arange(32, dtype=np.uint8).reshape(4, 8, 1)[:, ::2, :]
    assert not nc_frame.flags["C_CONTIGUOUS"]
    mv_pyav_err._open_reader = _FakePyAVReader([nc_frame])
    contig = mv_pyav_err._read_frame_pyav_gray(0)
    assert contig.flags["C_CONTIGUOUS"]
    assert_equal(contig, nc_frame)

    mv_pyav_err._open_reader = _FakePyAVReader([None])
    with pytest.raises(IndexError):
        mv_pyav_err._read_frames_gray([0, 1])

    mv_pyav_err._open_reader = _FakePyAVReader([np.zeros((4, 4), dtype=np.uint8), None])
    with pytest.raises(IndexError):
        mv_pyav_err._read_frames_gray([0, 1])
    mv_pyav_err._open_reader = None

    if cv2 is not None:
        mv_cv_err = MediaVideo(
            centered_pair_low_quality_path,
            plugin="opencv",
            keep_open=False,
            grayscale=True,
        )
        monkeypatch.setattr(
            MediaVideo, "_opencv_read", lambda self, reader, idx: (reader, None)
        )
        with pytest.raises(IndexError):
            mv_cv_err._read_frame_opencv_gray(0)
        with pytest.raises(IndexError):
            mv_cv_err._read_frames_gray([0])
        monkeypatch.undo()

    # _PyAVPlugin tagged-color single-threaded reformatter & non-rgb24 format branch
    class _FakeReformatter:
        def __init__(self):
            self.calls = 0

        def reformat(self, frame, *, format, **kwargs):
            self.calls += 1
            assert kwargs.get("threads") == 1
            return frame.reformat(format=format)

    class _NoClosePlugin(video_reading._PyAVPlugin):
        def __init__(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(video_reading, "_PYAV_TAGGED_COLOR", True)
    monkeypatch.setattr(video_reading, "VideoReformatter", _FakeReformatter)
    plug = _NoClosePlugin()
    rgb_frame = av.VideoFrame(32, 16, "rgb24")
    bgr = plug._unpack_frame(rgb_frame, format="bgr24")
    assert bgr.shape == (16, 32, 3)
    # Second call reuses thread-local reformatter
    bgr2 = plug._unpack_frame(rgb_frame, format="bgr24")
    assert bgr2.shape == (16, 32, 3)
    assert plug._reformatters.reformatter.calls == 2

    # thread_type setter raising ValueError is swallowed cleanly
    with iio.imopen(
        centered_pair_low_quality_path, "r", plugin=video_reading._PyAVPlugin
    ) as reader:
        real_stream = reader._video_stream

        class _RejectThreadTypeStream:
            codec_context = real_stream.codec_context

            @property
            def thread_type(self):
                return "NONE"

            @thread_type.setter
            def thread_type(self, value):
                raise ValueError("unsupported thread_type")

        reader._video_stream = _RejectThreadTypeStream()
        monkeypatch.setattr(
            video_reading.PyAVPlugin,
            "read",
            lambda self, **kw: np.zeros((4, 4, 3), dtype=np.uint8),
        )
        f = reader.read(index=0, format="rgb24", thread_type="AUTO")
        assert f.flags["C_CONTIGUOUS"]
        reader._video_stream = real_stream
    monkeypatch.undo()

    # HDF5Video RGB<->BGR flip without cv2
    if cv2 is not None:
        video = sio.load_video(small_robot_path, plugin="opencv")
        skeleton = sio.Skeleton(["a"])
        inst = sio.Instance.from_numpy(np.array([[10.0, 10.0]]), skeleton=skeleton)
        lf = sio.LabeledFrame(video=video, frame_idx=0, instances=[inst])
        pkg_path = str(tmp_path / "robot_nocv2.pkg.slp")
        sio.Labels(labeled_frames=[lf], videos=[video], skeletons=[skeleton]).save(
            pkg_path, embed="user"
        )
        video.close()

        emb = sio.load_slp(pkg_path).video
        emb.backend.channel_order = "BGR"
        monkeypatch.delitem(sys.modules, "cv2", raising=False)
        flipped = emb[0]
        assert flipped.flags["C_CONTIGUOUS"]
        assert flipped.shape[-1] == 3
        emb.close()


def _decoded_markers(path: str) -> list[int]:
    """Indices shown by every frame of a marker video, decoded in order by pyav."""
    av = pytest.importorskip("av")
    with av.open(path) as container:
        return [vfr_marker(f.to_ndarray(format="gray")) for f in container.decode()]


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_frame_timestamps_option(vfr_video_path, plugin):
    """`frame_timestamps`: MP4 by default, MKV when asked for ("scan"), or never.

    Without the timestamps, frames are found from the frame rate: other frames
    than the ones asked for in this video, and an estimated MKV frame count.
    """
    if plugin == "opencv":
        pytest.importorskip("cv2")
    is_mkv = vfr_video_path.endswith(".mkv")
    order = [80, 3, 60, 21, 45, 89]

    def read(mode):
        video = sio.load_video(
            vfr_video_path, plugin=plugin, grayscale=True, frame_timestamps=mode
        )
        try:
            assert video.backend.frame_timestamps == mode
            markers = []
            for i in order:
                try:
                    markers.append(vfr_marker(video[i]))
                except IndexError:
                    markers.append(None)
            return len(video), markers, video.backend._timestamps() is not None
        finally:
            video.close()

    n, markers, used = read("scan")
    assert (n, markers, used) == (VFR_VIDEO_FRAMES, order, True)

    n, markers, used = read("auto")
    assert used == (not is_mkv)
    if not is_mkv:
        assert (n, markers) == (VFR_VIDEO_FRAMES, order)

    n, markers, used = read("off")
    assert not used
    assert markers != order or n != VFR_VIDEO_FRAMES

    with pytest.raises(ValueError):
        MediaVideo(vfr_video_path, plugin=plugin, frame_timestamps="always")

    # The FFMPEG plugin resamples to a constant frame rate: never read for it.
    ffmpeg = MediaVideo(vfr_video_path, plugin="FFMPEG", frame_timestamps="scan")
    assert ffmpeg._timestamps() is None


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
@pytest.mark.parametrize("keep_open", [True, False])
def test_media_video_vfr_frames(vfr_video_path, plugin, keep_open):
    """Frames of a variable frame rate video are the same in any read order.

    Without the timestamps of every frame, seeking assumes a constant frame rate
    and lands on other frames, and MKV frame counts are estimated.
    """
    if plugin == "opencv":
        pytest.importorskip("cv2")
    n = VFR_VIDEO_FRAMES
    backend = MediaVideo(
        vfr_video_path,
        plugin=plugin,
        grayscale=True,
        keep_open=keep_open,
        frame_timestamps="scan",
    )
    try:
        assert backend.num_frames == n

        # Backwards, far ahead, around the dropped frame and the change of rate.
        order = [n - 1, 0, 60, 21, 20, 19, 44, 45, 46, 89, 3, 70, 71, 2]
        for frame_idx in order:
            assert vfr_marker(backend.get_frame(frame_idx)) == frame_idx

        inds = [80, 5, 5, 46, 30]
        assert [vfr_marker(f) for f in backend.get_frames(inds)] == inds
        buf = np.empty((len(inds), 96, 128, 1), dtype=np.uint8)
        got = backend.read_batch_into(inds, buf)
        assert [vfr_marker(f) for f in got] == inds

        frames = backend.get_frames(list(range(n)))
        assert [vfr_marker(f) for f in frames] == list(range(n))
    finally:
        backend.close()

    # Color reads, with grayscale detected from the first frame read.
    backend = MediaVideo(
        vfr_video_path, plugin=plugin, keep_open=keep_open, frame_timestamps="scan"
    )
    try:
        assert [vfr_marker(f) for f in backend.get_frames([77, 12])] == [77, 12]
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_vfr_seek_lands_after_frame(tmp_path, plugin):
    """Frames just before a change to a lower frame rate, read after later ones.

    OpenCV seeks by its own (average) frame rate and lands after those frames; the
    read starts again from earlier.
    """
    if plugin == "opencv":
        pytest.importorskip("cv2")
    n = 150
    pts = [round(i * 1000 / 30) for i in range(75)]
    pts += [pts[-1] + round((k + 1) * 1000 / 15) for k in range(n - 75)]
    path = write_marker_video(tmp_path / "two_rates.mp4", pts)
    backend = MediaVideo(path, plugin=plugin, grayscale=True)
    try:
        for frame_idx in [149, 120, 60, 20, 140, 74, 75]:
            assert vfr_marker(backend.get_frame(frame_idx)) == frame_idx
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_one_frame_mkv(tmp_path, plugin):
    """The single frame of an MKV can be read again (OpenCV reopens the file)."""
    if plugin == "opencv":
        pytest.importorskip("cv2")
    path = write_marker_video(tmp_path / "one.mkv", [0])
    backend = MediaVideo(path, plugin=plugin, grayscale=True, frame_timestamps="scan")
    try:
        assert backend.num_frames == 1
        for _ in range(3):
            assert vfr_marker(backend.get_frame(0)) == 0
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_vfr_undecodable_leading_frames(tmp_path, plugin):
    """A video cut at a keyframe of an open GOP starts with frames none can decode.

    They are stored, with timestamps, but decoders drop them, so they are not
    frames of the video.
    """
    if plugin == "opencv":
        pytest.importorskip("cv2")
    av = pytest.importorskip("av")
    source = write_marker_video(
        tmp_path / "open_gop.mkv",
        vfr_pts_ms(),
        codec="libx265",
        height=160,
        width=160,
        gop_size=12,
    )
    path = tmp_path / "cut.mkv"
    with av.open(source) as src, av.open(path.as_posix(), "w") as dst:
        in_stream = src.streams.video[0]
        out_stream = dst.add_stream_from_template(in_stream)
        keyframes = 0
        for packet in src.demux(in_stream):
            if packet.size == 0:
                continue
            keyframes += packet.is_keyframe
            if keyframes >= 2:
                packet.stream = out_stream
                dst.mux(packet)

    expected = _decoded_markers(path.as_posix())
    with av.open(path.as_posix()) as container:
        n_packets = sum(p.size > 0 for p in container.demux(video=0))
    assert len(expected) < n_packets  # The leading frames are dropped.
    assert len(_frame_timestamps(path.as_posix(), "scan")) == len(expected)

    backend = MediaVideo(
        path.as_posix(), plugin=plugin, grayscale=True, frame_timestamps="scan"
    )
    try:
        assert backend.num_frames == len(expected)
        for frame_idx in [len(expected) - 1, 0, 40, 10]:
            assert vfr_marker(backend.get_frame(frame_idx)) == expected[frame_idx]
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_vfr_edit_list(tmp_path, plugin):
    """An MP4 cut without re-encoding starts at its edit list, not its first packet.

    `ffmpeg -ss ... -c copy` keeps the packets from the keyframe before the cut and
    marks those before it as discarded, which are not frames of the video.
    """
    if plugin == "opencv":
        pytest.importorskip("cv2")
    import subprocess

    import imageio_ffmpeg

    source = write_marker_video(tmp_path / "source.mp4", vfr_pts_ms())
    path = tmp_path / "cut.mp4"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-ss", "1.0"]
        + ["-i", source, "-c", "copy", path.as_posix()],
        check=True,
    )
    expected = _decoded_markers(path.as_posix())
    assert expected[0] > 0  # The video starts after the cut.

    backend = MediaVideo(path.as_posix(), plugin=plugin, grayscale=True)
    try:
        assert backend.num_frames == len(expected)
        for frame_idx in [len(expected) - 1, 0, len(expected) // 2, 1]:
            assert vfr_marker(backend.get_frame(frame_idx)) == expected[frame_idx]
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_media_video_vfr_read_past_end(vfr_video_path, plugin):
    """A read past the last frame of a variable frame rate video raises."""
    if plugin == "opencv":
        pytest.importorskip("cv2")
    backend = MediaVideo(
        vfr_video_path, plugin=plugin, grayscale=True, frame_timestamps="scan"
    )
    try:
        buf = np.empty((1, 96, 128, 1), dtype=np.uint8)
        with pytest.raises(IndexError):
            backend.read_batch_into([VFR_VIDEO_FRAMES], buf)
        assert vfr_marker(backend.read_batch_into([7], buf)[0]) == 7
    finally:
        backend.close()


def test_pyav_vfr_second_frame_first(vfr_video_path):
    """The second frame read first (the first one is decoded on the way)."""
    backend = MediaVideo(
        vfr_video_path, plugin="pyav", grayscale=True, frame_timestamps="scan"
    )
    try:
        buf = np.empty((1, 96, 128, 1), dtype=np.uint8)
        assert vfr_marker(backend.read_batch_into([1], buf)[0]) == 1
        assert vfr_marker(backend.read_batch_into([0], buf)[0]) == 0
    finally:
        backend.close()


def test_media_video_vfr_pickle_keeps_timestamps(vfr_video_path):
    """A pickled backend keeps the timestamps it read (no second scan)."""
    backend = MediaVideo(
        vfr_video_path, plugin="pyav", grayscale=True, frame_timestamps="scan"
    )
    try:
        assert backend.num_frames == VFR_VIDEO_FRAMES
        clone = pickle.loads(pickle.dumps(backend))
        assert clone._frame_ts_checked
        assert len(clone._frame_ts) == VFR_VIDEO_FRAMES
        assert vfr_marker(clone.get_frame(50)) == 50
        clone.close()
    finally:
        backend.close()


@pytest.fixture
def reset_default_frame_timestamps():
    """Clear the process-wide default of `frame_timestamps` after the test."""
    yield
    set_default_frame_timestamps(None)


def test_default_frame_timestamps_exported(reset_default_frame_timestamps):
    """The process-wide default is set and read from the top-level package."""
    for name in ("get_default_frame_timestamps", "set_default_frame_timestamps"):
        assert name in sio.__all__
    assert sio.get_default_frame_timestamps() is None
    for mode in ("off", None):
        sio.set_default_frame_timestamps(mode)
        assert sio.get_default_frame_timestamps() == mode


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_default_frame_timestamps(tmp_path, plugin, reset_default_frame_timestamps):
    """The process-wide default applies unless `frame_timestamps` is passed."""
    if plugin == "opencv":
        pytest.importorskip("cv2")
    path = write_marker_video(tmp_path / "vfr.mp4", vfr_pts_ms())
    assert get_default_frame_timestamps() is None
    opened_before = sio.load_video(path, plugin=plugin)
    assert opened_before.backend.frame_timestamps == "auto"

    set_default_frame_timestamps("off")
    assert get_default_frame_timestamps() == "off"
    video = sio.load_video(path, plugin=plugin)
    assert video.backend.frame_timestamps == "off"
    assert video.backend._timestamps() is None
    explicit = sio.load_video(path, plugin=plugin, frame_timestamps="auto")
    assert len(explicit.backend._timestamps()) == VFR_VIDEO_FRAMES
    reader = sio.NVDECVideoReader(path, use_nvdec=False)
    assert reader.frame_timestamps == "off"
    assert reader._timestamps is None
    reader.close()

    # An open video keeps reading as it did until it is opened again.
    assert opened_before.backend.frame_timestamps == "auto"
    opened_before.open()
    assert opened_before.backend.frame_timestamps == "off"

    set_default_frame_timestamps(None)
    assert MediaVideo(path, plugin=plugin).frame_timestamps == "auto"
    with pytest.raises(ValueError, match="frame_timestamps"):
        set_default_frame_timestamps("always")


@pytest.mark.parametrize("keep_open", [True, False])
def test_opencv_timestamps_do_not_match(tmp_path, keep_open):
    """OpenCV reports other times than the timestamps: frames are read in order."""
    pytest.importorskip("cv2")
    path = write_marker_video(tmp_path / "vfr.mp4", vfr_pts_ms())
    timestamps = _frame_timestamps(path, "scan")
    backend = MediaVideo(path, plugin="opencv", grayscale=True, keep_open=keep_open)
    # As if OpenCV measured times from 10 s before the stream starts.
    backend._frame_ts = _FrameTimestamps(
        timestamps.pts,
        timestamps.keyframe_pts,
        timestamps.time_base,
        timestamps.start_time - int(10 / timestamps.time_base),
    )
    backend._frame_ts_checked = True
    try:
        for frame_idx in [30, 31, 5, 60, 0]:
            assert vfr_marker(backend.get_frame(frame_idx)) == frame_idx
        assert backend._opencv_in_order
    finally:
        backend.close()


@pytest.mark.parametrize("bad", [[0, 2, -1], [0, 2, 100_000]])
@pytest.mark.parametrize(
    "fixture_name, plugin",
    [
        ("centered_pair_low_quality_path", "opencv"),
        ("centered_pair_low_quality_path", "pyav"),
        ("centered_pair_low_quality_path", "FFMPEG"),
        ("centered_pair_frame_paths", "imageio"),
        ("multipage_tiff_path", None),
        ("stacked_tiff_path", None),
        ("slp_minimal_pkg", None),
    ],
)
@pytest.mark.parametrize("crop", [False, True])
def test_read_batch_into_out_of_range(request, fixture_name, plugin, bad, crop):
    """An index out of range raises before any frame is read, on every backend."""
    if plugin == "opencv":
        pytest.importorskip("cv2")
    kwargs = {} if plugin is None else {"plugin": plugin}
    filename = request.getfixturevalue(fixture_name)
    h, w, c = VideoBackend.from_filename(filename, **kwargs).img_shape
    backend = VideoBackend.from_filename(filename, **kwargs)
    if crop:
        h, w = 32, 32
        backend = CropVideoBackend.wrap(backend, (0, 0, w, h))
    if fixture_name == "slp_minimal_pkg":
        bad = [0 if i == 2 else i for i in bad]
    out = np.full((len(bad), h, w, c), 7, dtype=np.uint8)
    try:
        with pytest.raises(IndexError, match=f"^Frame index {bad[-1]} out of range"):
            backend.read_batch_into(bad, out)
        assert (out == 7).all()
        assert backend.grayscale is None
        backend.read_batch_into([0], out)
        assert not (out[0] == 7).all()
    finally:
        backend.close()


@pytest.mark.parametrize(
    "shape, options, expected_format, expected_shape",
    [
        ((5, 32, 48), {}, "THW", (5, 32, 48, 1)),
        (  # One page, of 3 planes.
            (3, 32, 48),
            {"planarconfig": "separate", "photometric": "rgb"},
            "THW",
            (3, 32, 48, 1),
        ),
        (
            (32, 48, 5),
            {"planarconfig": "contig", "photometric": "minisblack"},
            "HWT",
            (5, 32, 48, 1),
        ),
        ((64, 64, 10), {}, "HWT", (10, 64, 64, 1)),
        ((10, 64, 64), {}, "THW", (10, 64, 64, 1)),
        ((5, 32, 48, 3), {"photometric": "rgb"}, "THWC", (5, 32, 48, 3)),
        ((3, 32, 48, 3), {"photometric": "rgb"}, "THWC", (3, 32, 48, 3)),
        ((1, 32, 48, 3), {"photometric": "rgb"}, "THWC", (1, 32, 48, 3)),
        ((3, 32, 48, 10), {}, "CHWT", (10, 32, 48, 3)),
    ],
)
def test_tiff_detected_layout(
    tmp_path, shape, options, expected_format, expected_shape
):
    """The layout of a stack without axes metadata is detected."""
    stack = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, stack, **options)

    backend = VideoBackend.from_filename(path, grayscale=expected_shape[-1] == 1)

    assert type(backend) is TiffVideo
    assert backend.format == expected_format
    assert backend.shape == expected_shape
    last = expected_shape[0] - 1
    expected = {
        "THW": lambda: stack[last, :, :, None],
        "HWT": lambda: stack[:, :, last, None],
        "THWC": lambda: stack[last],
        "CHWT": lambda: np.moveaxis(stack[..., last], 0, -1),
    }[expected_format]()
    np.testing.assert_array_equal(backend.get_frame(last), expected)


@pytest.mark.parametrize(
    "shape, options, expected_format",
    [
        ((3, 6, 8, 3), {"photometric": "rgb"}, "THWC"),
        ((1, 6, 8, 3), {"photometric": "rgb"}, "THWC"),
        ((3, 6, 8, 4), {"photometric": "rgb"}, "THWC"),
        ((3, 6, 8, 1), {}, "THWC"),
        (
            (3, 6, 8, 5),
            {"photometric": "minisblack", "planarconfig": "contig"},
            "THWC",
        ),
        ((3, 6, 8, 7), {}, "CHWT"),  # Pages of 8x7.
    ],
)
def test_tiff_detected_layout_one_or_three_first(
    tmp_path, shape, options, expected_format
):
    """One or three come first as frames only if each page is a whole frame.

    sleap-io.js is tested with the same cases, so that both read the same frames.
    """
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint8), **options)
    assert VideoBackend.from_filename(path).format == expected_format


def test_tiff_detected_layout_as_many_frames_as_rows(tmp_path):
    """A stack with as many frames as rows can't be told from one of square frames."""
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, np.zeros((6, 6, 8), dtype=np.uint8))
    assert VideoBackend.from_filename(path).shape == (8, 6, 6, 1)
    assert VideoBackend.from_filename(path, format="THW").shape == (6, 6, 8, 1)


@pytest.mark.parametrize(
    "shape, axes, kinds, expected_format",
    [
        ((6, 6, 8), "TYX", ("imagej", "ome", "shaped"), "THW"),
        ((6, 6, 6), "TYX", ("imagej", "ome", "shaped"), "THW"),
        ((3, 6, 8, 3), "TYXS", ("imagej", "ome", "shaped"), "THWC"),
        ((6, 6, 8), "ZYX", ("shaped",), "THW"),
        # One frame per page, whatever the axes before the last two.
        ((6, 6, 8), "ZYX", ("imagej", "ome"), "multi_page"),
        ((3, 6, 8), "CYX", ("imagej", "ome"), "multi_page"),
        ((5, 3, 6, 8), "TCYX", ("imagej", "ome"), "multi_page"),
        ((2, 3, 2, 6, 8), "TZCYX", ("imagej", "ome"), "multi_page"),
        # Axes that tifffile does not know.
        ((6, 6, 8), "QYX", ("shaped",), "HWT"),
    ],
)
def test_tiff_layout_from_axes(tmp_path, shape, axes, kinds, expected_format):
    """The axes in a file come before what its shape suggests.

    sleap-io.js is tested with the same kinds of files.
    """
    stack = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    frames = stack if axes.endswith("S") else stack[..., None]
    if expected_format == "HWT":
        frames = np.moveaxis(stack, -1, 0)[..., None]
    frames = frames.reshape((-1, *frames.shape[-3:]))
    for kind in kinds:
        path = (tmp_path / f"{kind}.tif").as_posix()
        options = {} if kind == "shaped" else {kind: True}
        if axes.endswith("S"):
            options["photometric"] = "rgb"
        tifffile.imwrite(path, stack, metadata={"axes": axes}, **options)

        backend = VideoBackend.from_filename(path, grayscale=not axes.endswith("S"))

        assert backend.format == expected_format
        assert backend.shape == frames.shape
        np.testing.assert_array_equal(backend.get_frames(range(len(frames))), frames)
        last = len(frames) - 1
        np.testing.assert_array_equal(backend.get_frame(last), frames[last])


def test_tiff_layout_without_metadata(tmp_path):
    """Each page of a file that says nothing about its layout is a frame."""
    stack = np.arange(6 * 6 * 8, dtype=np.uint16).astype(np.uint8).reshape(6, 6, 8)
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, stack, metadata=None)
    backend = VideoBackend.from_filename(path, grayscale=True)
    assert backend.format == "THW"
    np.testing.assert_array_equal(backend.get_frames(range(6))[..., 0], stack)


def test_tiff_image_and_thumbnail(tmp_path):
    """An image and a smaller one are one frame."""
    image = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    path = (tmp_path / "image.tif").as_posix()
    with tifffile.TiffWriter(path) as tif:
        tif.write(image)
        tif.write(image[::4, ::4])
    backend = VideoBackend.from_filename(path)
    assert backend.format == "multi_page"
    assert backend.shape == (1, 32, 48, 1)
    np.testing.assert_array_equal(backend.get_frame(0)[..., 0], image)


def test_tiff_multi_page_of_one_array(tmp_path):
    """`multi_page` reads the pages of an array, also of one with color planes."""
    stack = np.random.default_rng(0).integers(0, 255, (3, 6, 8), dtype=np.uint8)
    path = (tmp_path / "planes.tif").as_posix()
    tifffile.imwrite(path, stack, photometric="rgb", planarconfig="separate")
    backend = VideoBackend.from_filename(path, format="multi_page")
    assert backend.shape == (1, 6, 8, 3)
    np.testing.assert_array_equal(backend.get_frame(0), np.moveaxis(stack, 0, -1))
    with pytest.raises(IndexError):
        backend.get_frame(1)


@pytest.mark.parametrize(
    "shape, expected_format",
    [((5, 6, 8, 4), "THWC"), ((3, 6, 8, 5), "THWC"), ((4, 6, 8, 5), "CHWT")],
)
def test_tiff_shape_counts_all_channels(tmp_path, shape, expected_format):
    """The shape has as many channels as the frames, which have all of them."""
    stack = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, stack, photometric="minisblack", planarconfig="contig")
    backend = VideoBackend.from_filename(path, format=expected_format)
    if expected_format == "CHWT":
        stack = np.moveaxis(stack, (3, 0), (0, 3))
    assert backend.shape == stack.shape
    np.testing.assert_array_equal(backend.get_frames(range(len(stack))), stack)
    np.testing.assert_array_equal(backend.get_frame(1), stack[1])
    assert VideoBackend.from_filename(path, grayscale=True).shape[-1] == 1


@pytest.mark.parametrize(
    "shape, options",
    [
        # RGB and RGBA pages that say nothing else.
        ((6, 8, 3), {"photometric": "rgb", "metadata": None}),
        ((6, 8, 4), {"photometric": "rgb", "metadata": None}),
        (
            (3, 6, 8),
            {"photometric": "rgb", "planarconfig": "separate", "metadata": None},
        ),
        # Samples first.
        (
            (3, 6, 8),
            {
                "photometric": "minisblack",
                "planarconfig": "separate",
                "metadata": {"axes": "SYX"},
            },
        ),
        ((6, 8, 4), {"photometric": "rgb", "metadata": {"axes": "YXS"}}),
    ],
)
def test_tiff_color_image(tmp_path, shape, options):
    """A page of colors is one frame with all of its channels."""
    image = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    path = (tmp_path / "image.tif").as_posix()
    tifffile.imwrite(path, image, **options)
    if options.get("planarconfig") == "separate":
        image = np.moveaxis(image, 0, -1)
    backend = VideoBackend.from_filename(path)
    assert backend.shape == (1, *image.shape)
    np.testing.assert_array_equal(backend.get_frame(0), image)


@pytest.mark.parametrize(
    "shape, options, expected_format",
    [
        ((6, 8, 4), {"planarconfig": "contig", "metadata": None}, "HWT"),
        ((6, 8, 5), {"planarconfig": "contig", "metadata": {"axes": "YXS"}}, "HWT"),
        ((6, 8, 4), {"planarconfig": "contig", "metadata": {"axes": "YXS"}}, "HWT"),
        ((4, 6, 8), {"planarconfig": "separate", "metadata": None}, "THW"),
        ((2, 6, 8), {"planarconfig": "separate", "metadata": {"axes": "SYX"}}, "THW"),
        ((5, 6, 8), {"planarconfig": "separate", "metadata": {"axes": "SYX"}}, "THW"),
        ((3, 6, 8), {"planarconfig": "separate", "metadata": {"axes": "CYX"}}, "THW"),
    ],
)
def test_tiff_samples_that_are_not_colors(tmp_path, shape, options, expected_format):
    """Samples of a page that are not colors are frames."""
    stack = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    path = (tmp_path / "stack.tif").as_posix()
    tifffile.imwrite(path, stack, photometric="minisblack", **options)
    backend = VideoBackend.from_filename(path, grayscale=True)
    assert backend.format == expected_format
    if expected_format == "HWT":
        stack = np.moveaxis(stack, -1, 0)
    assert backend.shape == (*stack.shape, 1)
    np.testing.assert_array_equal(backend.get_frame(1)[..., 0], stack[1])


@pytest.mark.parametrize(
    "options, expected_format",
    [
        # An array of 3 pages, and of one page of 3 planes.
        ({"photometric": "minisblack"}, "THW"),
        ({"photometric": "minisblack", "planarconfig": "separate"}, "THW"),
        ({"photometric": "rgb", "planarconfig": "separate"}, "THW"),
        # Separate pages.
        ({"metadata": None}, "multi_page"),
    ],
)
def test_tiff_pages_of_other_sizes(tmp_path, options, expected_format):
    """Pages after the first that is shaped differently are not frames."""
    stack = np.random.default_rng(0).integers(0, 255, (3, 32, 48), dtype=np.uint8)
    path = (tmp_path / "stack.tif").as_posix()
    with tifffile.TiffWriter(path) as tif:
        for array in [stack] if expected_format == "THW" else stack:
            tif.write(array, **options)
        tif.write(np.zeros((16, 16), dtype=np.uint8))
    backend = VideoBackend.from_filename(path, grayscale=True)
    assert backend.format == expected_format
    assert backend.shape == (3, 32, 48, 1)
    np.testing.assert_array_equal(backend.get_frames(range(3))[..., 0], stack)
    np.testing.assert_array_equal(backend.get_frame(2)[..., 0], stack[2])
    with pytest.raises(IndexError):
        backend.get_frame(3)


def test_tiff_detected_layout_single_frame(tmp_path):
    """A single RGB page is an image, not a stack."""
    path = (tmp_path / "image.tif").as_posix()
    tifffile.imwrite(path, np.zeros((32, 48, 3), dtype=np.uint8), photometric="rgb")
    backend = VideoBackend.from_filename(path)
    assert type(backend) is ImageVideo
    assert backend.shape[:3] == (1, 32, 48)


def test_tiff_explicit_format(tmp_path):
    """An explicit `format` is used in place of the one guessed from the shape."""
    n, h, w = 6, 20, 32
    stack = np.random.default_rng(0).integers(0, 255, (n, h, w), dtype=np.uint8)
    path = (tmp_path / "stack.tif").as_posix()
    iio.imwrite(path, stack)
    assert VideoBackend.from_filename(path).format == "THW"

    backend = VideoBackend.from_filename(path, format="HWT", grayscale=True)
    assert type(backend) is TiffVideo
    assert backend.format == "HWT"
    assert backend.shape == (w, n, h, 1)
    np.testing.assert_array_equal(
        backend.get_frames(range(w))[..., 0], np.moveaxis(stack, -1, 0)
    )

    # A layout that does not fit the file, and one that does not exist.
    with pytest.raises(ValueError, match="cannot be read with format THWC"):
        VideoBackend.from_filename(path, format="THWC").num_frames
    with pytest.raises(ValueError, match="TIFF format must be one of"):
        VideoBackend.from_filename(path, format="TWH")


def test_tiff_explicit_format_narrow_frames(tmp_path):
    """Frames 3 pixels wide are a stack, not an RGB image, if `format` says so."""
    stack = np.arange(6 * 20 * 3, dtype=np.uint8).reshape(6, 20, 3)
    path = (tmp_path / "stack.tif").as_posix()
    iio.imwrite(path, stack)
    assert type(VideoBackend.from_filename(path)) is ImageVideo
    backend = VideoBackend.from_filename(path, format="THW", grayscale=True)
    assert backend.shape == (6, 20, 3, 1)
    np.testing.assert_array_equal(backend.get_frame(4)[..., 0], stack[4])


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
@pytest.mark.parametrize("grayscale", [None, True])
def test_read_batch_into_estimated_num_frames(tmp_path, plugin, grayscale):
    """Frames past an estimated frame count that is too low can be read."""
    if plugin == "opencv":
        pytest.importorskip("cv2")
    n = 60
    path = write_marker_video(
        tmp_path / "e.mkv", [round(i * 1000 / 60) for i in range(n)]
    )
    backend = MediaVideo(path, plugin=plugin, grayscale=grayscale)
    assert backend.num_frames < n  # 60 fps, but the header says 30.
    c = 1 if backend.detect_grayscale() else 3
    backend.close()

    backend = MediaVideo(path, plugin=plugin, grayscale=grayscale)
    reader = sio.NVDECVideoReader(path, use_nvdec=False, grayscale=c == 1)
    out = np.zeros((n, 96, 128, c), dtype=np.uint8)
    try:
        for read_batch_into in (backend.read_batch_into, reader.read_batch_into):
            out[:] = 0
            frames = read_batch_into(list(range(n)), out)
            assert [vfr_marker(f) for f in frames] == list(range(n))
            with pytest.raises(IndexError, match="^Frame index -1 out of range"):
                read_batch_into([0, -1], out)
        if plugin == "pyav":
            with pytest.raises(IndexError):
                MediaVideo(path, plugin=plugin, grayscale=grayscale).read_batch_into(
                    [n + 50], out
                )
    finally:
        backend.close()
        reader.close()

    # With the timestamps the count is exact, and is checked first.
    backend = MediaVideo(path, plugin=plugin, frame_timestamps="scan")
    out[:] = 7
    with pytest.raises(IndexError, match=f"^Frame index {n} out of range"):
        backend.read_batch_into([0, n], out)
    assert (out == 7).all()
    backend.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_metadata_closes_reader(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """Reading metadata opens the reader once and does not leave it open."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    assert reader_counter.n_opened == 0

    assert backend.shape == (1100, 384, 384, 1)
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 0
    assert backend._open_reader is None

    # What was found is kept, so none of these open the video again.
    assert len(backend) == 1100
    assert backend.frames == 1100
    assert backend.num_frames == 1100
    assert backend.fps == 15.0
    assert backend.has_frame(5)
    assert backend.get_frame_size(5) == (384, 384)
    assert backend.shape == (1100, 384, 384, 1)
    assert reader_counter.n_opened == 1

    # These read a frame every time, and close the reader they open for it.
    assert backend.img_shape == (384, 384, 1)
    assert backend.detect_grayscale() is True
    assert reader_counter.n_opened == 3
    assert reader_counter.n_open == 0
    assert backend._open_reader is None


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
@pytest.mark.parametrize("metadata", ["num_frames", "fps", "img_shape"])
def test_mediavideo_single_metadata_closes_reader(
    centered_pair_low_quality_path, plugin, metadata, reader_counter
):
    """Each piece of metadata closes the reader it opens when read on its own."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    expected = {"num_frames": 1100, "fps": 15.0, "img_shape": (384, 384, 1)}
    assert getattr(backend, metadata) == expected[metadata]
    assert reader_counter.n_open == 0
    assert backend._open_reader is None

    # Asking again answers the same, also once frames have been read.
    assert getattr(backend, metadata) == expected[metadata]
    assert backend[0].shape == (384, 384, 1)
    assert getattr(backend, metadata) == expected[metadata]
    assert reader_counter.n_open == 1


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_metadata_closes_reader_without_keep_open(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """With `keep_open=False`, readers opened for metadata are released at once."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin, keep_open=False)
    assert backend.fps == 15.0
    assert backend.num_frames == 1100
    assert backend.shape == (1100, 384, 384, 1)
    assert backend[0].shape == (384, 384, 1)
    assert reader_counter.n_opened > 0
    assert reader_counter.n_open == 0
    assert backend._open_reader is None


@pytest.mark.parametrize("keep_open", [True, False])
def test_mediavideo_reader_opencv(
    centered_pair_low_quality_path, keep_open, reader_counter
):
    """`reader` gives the kept reader, or a new one that the caller releases."""
    backend = MediaVideo(
        centered_pair_low_quality_path, plugin="opencv", keep_open=keep_open
    )
    reader = backend.reader
    assert reader.isOpened()
    assert (backend._open_reader is reader) == keep_open
    assert reader_counter.n_opened == 1

    if keep_open:
        assert backend.reader is reader
        backend.close()
    else:
        reader.release()
    assert reader_counter.n_open == 0


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_frame_reads_keep_reader(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """Reading frames opens one reader and keeps it, also across metadata reads."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)

    # The first read finds the shape too, with the reader it goes on to read with.
    first = backend[0]
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 1
    reader = backend._open_reader
    assert reader is not None

    assert backend.shape == (1100, 384, 384, 1)
    assert backend.fps == 15.0
    assert backend.img_shape == (384, 384, 1)
    assert backend.detect_grayscale() is True
    assert_equal(backend.get_frame(0), first)
    assert backend[1:3].shape == (2, 384, 384, 1)
    assert backend.get_frames([4, 5]).shape == (2, 384, 384, 1)
    out = np.empty((2, 384, 384, 1), dtype=np.uint8)
    assert_equal(backend.read_batch_into([0, 1], out)[0], first)
    assert backend._open_reader is reader
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 1

    backend.close()
    assert reader_counter.n_open == 0

    # The reader is opened again by the next read.
    assert_equal(backend[0], first)
    assert reader_counter.n_opened == 2
    assert reader_counter.n_open == 1


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
@pytest.mark.parametrize(
    "read",
    [
        lambda backend: backend[:2],
        lambda backend: backend.get_frames([0, 1]),
        lambda backend: backend.read_batch([0, 1]),
        lambda backend: backend.read_batch_into(
            [0, 1], np.empty((2, 384, 384, 1), dtype=np.uint8)
        ),
    ],
    ids=["slice", "get_frames", "read_batch", "read_batch_into"],
)
def test_mediavideo_first_read_opens_one_reader(
    centered_pair_low_quality_path, plugin, read, reader_counter
):
    """However the first frames are read, the video is opened once and kept open."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    assert read(backend).shape == (2, 384, 384, 1)
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 1


def test_mediavideo_metadata_closes_reader_after_failed_read(
    centered_pair_low_quality_path, reader_counter
):
    """A frame read that fails does not stop metadata reads from closing readers."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
    with pytest.raises(IndexError):
        backend.get_frame(5000)
    backend.close()
    assert reader_counter.n_open == 0

    assert backend.img_shape == (384, 384, 1)
    assert reader_counter.n_opened == 2
    assert reader_counter.n_open == 0


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_crop_backend_metadata_closes_reader(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """Metadata of a crop closes the inner reader it opens, but not one in use."""
    inner = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    crop = CropVideoBackend.wrap(inner, crop=(10, 20, 110, 220))
    assert crop.shape == (1100, 200, 100, 1)
    assert len(crop) == 1100
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 0
    assert inner._open_reader is None

    # A tile that shares its inner backend closes what it opened, too.
    shared = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    tile = CropVideoBackend.wrap(shared, crop=(0, 0, 64, 64), owns_inner=False)
    assert tile.shape == (1100, 64, 64, 1)
    assert reader_counter.n_open == 0

    # Reading frames keeps the inner reader, as do metadata reads afterwards.
    other = CropVideoBackend.wrap(shared, crop=(64, 0, 128, 64), owns_inner=False)
    assert tile[0].shape == (64, 64, 1)
    assert other.shape == (1100, 64, 64, 1)
    assert other.detect_grayscale() is True
    assert reader_counter.n_opened == 3
    assert reader_counter.n_open == 1
    assert shared._open_reader is not None


def test_hdf5video_metadata_closes_reader(tmp_path):
    """Reading a test frame for metadata does not leave the HDF5 file open."""
    path = tmp_path / "frames.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("images", data=np.zeros((3, 8, 8, 1), dtype="uint8"))

    backend = HDF5Video(path.as_posix())
    assert backend.detect_grayscale() is True
    assert backend.shape == (3, 8, 8, 1)
    assert backend._open_reader is None
    assert backend._open_dataset is None

    # Once frames are read, the file stays open, also across metadata reads.
    assert backend[0].shape == (8, 8, 1)
    reader = backend._open_reader
    assert reader is not None
    assert backend.detect_grayscale() is True
    assert backend.img_shape == (8, 8, 1)
    assert backend._open_reader is reader
    backend.close()
    assert backend._open_reader is None


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_video_backend_pickle_while_reading(centered_pair_low_quality_path, plugin):
    """A backend copied in the middle of a frame read still closes its readers."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    backend._reader_holds = 1
    restored = pickle.loads(pickle.dumps(backend))
    assert restored._reader_holds == 0
    assert restored.shape == (1100, 384, 384, 1)
    assert restored._open_reader is None


@pytest.fixture
def full_collections():
    """Record the full garbage collections that run while the test does."""
    collections = []

    def count_full_collections(phase: str, info: dict) -> None:
        if phase == "start" and info["generation"] == 2:
            collections.append(info)

    gc.callbacks.append(count_full_collections)
    yield collections
    gc.callbacks.remove(count_full_collections)


def test_pyav_reader_closes_once(centered_pair_low_quality_path, full_collections):
    """Closing a PyAV reader again, as imageio does, does not collect garbage again."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin="pyav")
    frame = backend[0]
    reader = backend._open_reader
    # A filter graph is a reference cycle that imageio's close collects.
    reader.set_video_filter(filter_sequence=[("null", "")])
    backend.close()
    reader.close()
    del reader
    assert len(full_collections) == 1

    # A reader opened afterwards reads as before.
    assert_equal(backend[0], frame)
    backend.close()


def test_pyav_metadata_read_does_not_collect_garbage(
    centered_pair_low_quality_path, full_collections
):
    """Closing a PyAV reader with no filter graph runs no full collection."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin="pyav")
    assert backend.shape == (1100, 384, 384, 1)
    assert backend._open_reader is None
    frame = backend[0]
    backend.close()
    assert len(full_collections) == 0
    assert_equal(backend[0], frame)
    backend.close()


class _InterleavingHDF5Video(HDF5Video):
    """An HDF5Video whose first metadata read ends during a frame read elsewhere.

    The metadata read, on the thread named "metadata", waits in `num_frames` until
    a frame read on another thread has the frame dataset, and that frame read then
    waits for the metadata read to end before it reads from the dataset.
    """

    def start(self) -> None:
        """Set up the events and start the metadata read."""
        self.metadata_started = threading.Event()
        self.frame_read_has_dataset = threading.Event()
        self.metadata_thread = threading.Thread(
            target=lambda: self.shape, name="metadata"
        )
        self.metadata_thread.start()
        assert self.metadata_started.wait(5)

    @property
    def num_frames(self) -> int:
        """Wait for the frame read on the metadata read's first call."""
        if threading.current_thread().name == "metadata":
            self.metadata_started.set()
            self.frame_read_has_dataset.wait(5)
        return super().num_frames

    def _frame_dataset(self):
        """Hand out the dataset to a frame read only once the metadata read ended."""
        ds, f = super()._frame_dataset()
        if threading.current_thread().name != "metadata":
            self.frame_read_has_dataset.set()
            self.metadata_thread.join(5)
        return ds, f


@pytest.mark.parametrize(
    "method", ["get_frame_raw_bytes", "read_test_frame", "read_crop", "read_crops"]
)
def test_hdf5_metadata_read_keeps_reader_of_frame_read(
    tmp_path, slp_minimal_pkg, method
):
    """A metadata read does not close the reader a frame read on another thread has.

    Each of these reads a frame with the backend's reader, and holds it so that a
    metadata read that opened the reader and ends meanwhile leaves it open.
    """
    if method.startswith("read_crop"):
        data = np.arange(3 * 48 * 64, dtype=np.uint8).reshape(3, 48, 64, 1)
        path = tmp_path / "chunked.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("video", data=data, chunks=(1, 16, 16, 1))
        filename, dataset = str(path), "video"
        args = (
            (0, (5, 5, 30, 30)) if method == "read_crop" else ([0, 1], (5, 5, 30, 30))
        )
    else:
        filename, dataset = slp_minimal_pkg, "video0/video"
        args = (0,) if method == "get_frame_raw_bytes" else ()
    expected = getattr(HDF5Video(filename=filename, dataset=dataset), method)(*args)
    assert expected is not None

    backend = _InterleavingHDF5Video(filename=filename, dataset=dataset)
    backend.close()
    backend.start()
    assert_equal(getattr(backend, method)(*args), expected)
    backend.metadata_thread.join(5)
    assert backend.shape[0] == len(HDF5Video(filename=filename, dataset=dataset))
    backend.close()


def test_mediavideo_url_metadata_keeps_reader(
    centered_pair_low_quality_path, reader_counter
):
    """A video at a URL keeps the reader of a metadata read: it is slow to reopen."""
    # The kept reader leaves its connection open with the video half read, and the
    # frame rate is read over a second connection. A server with one thread (the
    # `httpserver` fixture) can still be sending the first response then, and never
    # gets to the second request: the read hangs for good.
    with HTTPServer(
        host=HTTPServer.DEFAULT_LISTEN_HOST, port=0, threaded=True
    ) as server:
        url = _serve_video(server, centered_pair_low_quality_path, "/video.mp4")
        backend = VideoBackend.from_filename(url)
        try:
            assert backend.shape == (1100, 384, 384, 1)
            reader = backend._open_reader
            assert reader is not None
            assert backend.fps == 15.0

            assert backend[0].shape == (384, 384, 1)
            assert backend._open_reader is reader
            assert reader_counter.n_opened == 1
        finally:
            backend.close()
        assert reader_counter.n_open == 0


class _GatedMediaVideo(MediaVideo):
    """A `MediaVideo` whose reads wait at gates, to order the reads of two threads.

    `gates` maps `(thread name, point)` to a pair of events: when that thread gets
    to that point, right after reading a frame, it sets the first event and waits
    for the second. The points are "test_frame" and "frame".
    """

    def _wait_at(self, point: str) -> None:
        reached, go = self.gates.get(
            (threading.current_thread().name, point), (None, None)
        )
        if reached is not None and not reached.is_set():
            reached.set()
            assert go.wait(60)

    def read_test_frame(self) -> np.ndarray:
        img = super().read_test_frame()
        self._wait_at("test_frame")
        return img

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        img = super()._read_frame(frame_idx)
        self._wait_at("frame")
        return img


def _run_gated(backend: _GatedMediaVideo, name: str, point: str, read) -> tuple:
    """Start `read(backend)` on a thread that waits at `point`, once it is there.

    Returns the thread, the event that lets it go on, and a dict that gets the
    result of the read or the error it raised.
    """
    reached, go, outcome = threading.Event(), threading.Event(), {}
    backend.gates[(name, point)] = (reached, go)

    def target() -> None:
        try:
            outcome["result"] = read(backend)
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=target, name=name)
    thread.start()
    assert reached.wait(60)
    return thread, go, outcome


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_metadata_keeps_reader_of_other_thread(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """A metadata read does not close the reader a frame read on another thread uses."""
    reference = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    expected = reference[1]
    reference.close()
    n_opened = reader_counter.n_opened
    backend = _GatedMediaVideo(centered_pair_low_quality_path, plugin=plugin)
    backend.gates = {}
    gos = []
    try:
        # A metadata read opens the reader, and is still under way...
        meta, meta_go, meta_outcome = _run_gated(
            backend, "meta", "test_frame", lambda backend: backend.img_shape
        )
        gos.append(meta_go)
        reader = backend._open_reader
        assert reader is not None
        # ...when a frame read starts on another thread, with that reader.
        frames, frames_go, frames_outcome = _run_gated(
            backend, "frames", "frame", lambda backend: backend.get_frame(1)
        )
        gos.append(frames_go)

        # The metadata read ends first: the reader is in use, so it stays open.
        meta_go.set()
        meta.join(60)
        assert meta_outcome == {"result": (384, 384, 1)}
        assert backend._open_reader is reader
        assert reader_counter.n_open == 1

        frames_go.set()
        frames.join(60)
    finally:
        for go in gos:
            go.set()
    assert_equal(frames_outcome["result"], expected)
    # It was used to read frames, so it is kept like any reader that was.
    assert backend._open_reader is reader
    assert reader_counter.n_opened == n_opened + 1
    assert backend._reader_holds == 0
    backend.close()
    assert reader_counter.n_open == 0


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_metadata_on_two_threads_closes_reader_last(
    centered_pair_low_quality_path, plugin, reader_counter
):
    """Of two metadata reads at once, the one that ends last closes the reader."""
    backend = _GatedMediaVideo(centered_pair_low_quality_path, plugin=plugin)
    backend.gates = {}
    gos = []
    try:
        first, first_go, first_outcome = _run_gated(
            backend, "first", "test_frame", lambda backend: backend.img_shape
        )
        gos.append(first_go)
        reader = backend._open_reader
        second, second_go, second_outcome = _run_gated(
            backend, "second", "test_frame", lambda backend: backend.img_shape
        )
        gos.append(second_go)

        first_go.set()
        first.join(60)
        assert first_outcome == {"result": (384, 384, 1)}
        assert backend._open_reader is reader
        assert reader_counter.n_open == 1

        second_go.set()
        second.join(60)
    finally:
        for go in gos:
            go.set()
    assert second_outcome == {"result": (384, 384, 1)}
    assert backend._open_reader is None
    assert reader_counter.n_opened == 1
    assert reader_counter.n_open == 0


def test_reader_locks_reset(centered_pair_low_quality_path):
    """The locks of the reader bookkeeping are replaced by unlocked ones."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
    lock = video_reading._reader_lock(backend)
    assert video_reading._reader_lock(backend) is lock
    with lock:
        video_reading._reset_reader_locks()
        assert video_reading._reader_lock(backend) is not lock
        assert backend.shape == (1100, 384, 384, 1)
    assert backend._open_reader is None


@pytest.mark.skipif(sys.platform != "linux", reason="fork is only safe on Linux")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_reader_lock_held_at_fork(centered_pair_low_quality_path):
    """A forked child reads a video whose reader lock was held when it forked.

    Another thread can be in the middle of a read when the process forks. The
    child gets the lock as it was, with no thread left to release it.
    """
    backend = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
    with video_reading._reader_lock(backend):
        pid = os.fork()
        if pid == 0:  # pragma: no cover - runs in the child
            code = 1
            try:
                if backend.shape == (1100, 384, 384, 1):
                    code = 0
            finally:
                os._exit(code)

    deadline = time.monotonic() + 60
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung on a reader lock held at the fork")
        time.sleep(0.05)
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.fixture
def reset_default_decoder_threads():
    """Clear the default number of decoder threads after a test that sets it."""
    yield
    set_default_decoder_threads(None)


def _decoder_threads_in_use(backend: MediaVideo) -> int:
    """Return the number of threads the open reader of `backend` decodes with."""
    reader = backend._open_reader
    if backend.plugin == "opencv":
        return int(reader.get(cv2.CAP_PROP_N_THREADS))
    return reader._video_stream.codec_context.thread_count


def test_default_decoder_threads(reset_default_decoder_threads):
    """The default number of decoder threads can be set, read and cleared."""
    for name in ("get_default_decoder_threads", "set_default_decoder_threads"):
        assert name in sio.__all__
    assert sio.get_default_decoder_threads() is None
    for n in (0, 1, 4, np.int64(2)):
        sio.set_default_decoder_threads(n)
        assert get_default_decoder_threads() == n
        assert type(get_default_decoder_threads()) is int
    set_default_decoder_threads(None)
    assert get_default_decoder_threads() is None


@pytest.mark.parametrize("n", [-1, 1.5, "2", True])
def test_decoder_threads_invalid(
    centered_pair_low_quality_path, n, reset_default_decoder_threads
):
    """A thread count that is not a whole number of 0 or more is refused."""
    with pytest.raises(ValueError, match="decoder_threads"):
        set_default_decoder_threads(n)
    assert get_default_decoder_threads() is None
    with pytest.raises(ValueError, match="decoder_threads"):
        MediaVideo(centered_pair_low_quality_path, plugin="opencv", decoder_threads=n)
    backend = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
    with pytest.raises(ValueError, match="decoder_threads"):
        backend.decoder_threads = n
    assert backend.decoder_threads is None


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_decoder_threads(centered_pair_low_quality_path, plugin):
    """`decoder_threads` sets the threads of the reader and not the frames read."""
    default = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    frames = default[[0, 1, 500]]
    assert default.decoder_threads is None

    # 0 asks for the decoder's own choice, which is also what the default gives.
    auto = MediaVideo(centered_pair_low_quality_path, plugin=plugin, decoder_threads=0)
    assert_equal(auto[[0, 1, 500]], frames)
    assert _decoder_threads_in_use(auto) == _decoder_threads_in_use(default)

    for n in (1, 2):
        backend = VideoBackend.from_filename(
            centered_pair_low_quality_path, plugin=plugin, decoder_threads=n
        )
        assert backend.decoder_threads == n
        assert_equal(backend[[0, 1, 500]], frames)
        assert _decoder_threads_in_use(backend) == n
        # Also for the readers opened for single reads when not kept open.
        backend.close()
        backend.keep_open = False
        assert_equal(backend[[0, 1, 500]], frames)
        assert backend.shape == (1100, 384, 384, 1)


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_default_decoder_threads(
    centered_pair_low_quality_path, plugin, reset_default_decoder_threads
):
    """The default applies when a reader is opened, unless the video has its own."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    chosen = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    chosen.decoder_threads = 2
    set_default_decoder_threads(1)
    frame = backend[0]
    assert backend.decoder_threads is None
    assert _decoder_threads_in_use(backend) == 1
    assert_equal(chosen[0], frame)
    assert _decoder_threads_in_use(chosen) == 2

    # An open reader keeps its threads until it is closed and opened again.
    set_default_decoder_threads(2)
    assert_equal(backend[1], chosen[1])
    assert _decoder_threads_in_use(backend) == 1
    backend.close()
    assert_equal(backend[0], frame)
    assert _decoder_threads_in_use(backend) == 2


def test_mediavideo_decoder_threads_unreadable_video(tmp_path):
    """A video OpenCV cannot open with a thread count is opened without one."""
    path = tmp_path / "not_a_video.mp4"
    path.write_bytes(b"not a video")
    n_frames = []
    for n in (None, 1):
        backend = MediaVideo(path.as_posix(), plugin="opencv", decoder_threads=n)
        n_frames.append(backend.num_frames)
        with pytest.raises(IndexError):
            backend._read_frame(0)
        assert not backend._open_reader.isOpened()
    assert n_frames[0] == n_frames[1]


def test_mediavideo_decoder_threads_ffmpeg(
    centered_pair_low_quality_path, reset_default_decoder_threads
):
    """The FFMPEG plugin reads as usual whatever the number of decoder threads."""
    frame = MediaVideo(centered_pair_low_quality_path, plugin="FFMPEG")[0]
    set_default_decoder_threads(1)
    backend = MediaVideo(centered_pair_low_quality_path, plugin="FFMPEG")
    assert_equal(backend[0], frame)
    backend.close()


def test_mediavideo_decoder_threads_pickle(
    centered_pair_low_quality_path, reset_default_decoder_threads
):
    """A copy of a backend equals it and follows the default of this process."""
    path = centered_pair_low_quality_path
    backend = MediaVideo(path, plugin="opencv")
    library_default = MediaVideo(path, plugin="opencv")
    library_default[0]
    assert pickle.loads(pickle.dumps(backend)) == backend

    set_default_decoder_threads(2)
    for restored in (pickle.loads(pickle.dumps(backend)), copy.deepcopy(backend)):
        assert restored.decoder_threads is None
        assert restored == backend
        restored[0]
        assert _decoder_threads_in_use(restored) == 2
        # Clearing the default reaches the copy as it does the original.
        restored.close()
        set_default_decoder_threads(None)
        restored[0]
        assert _decoder_threads_in_use(restored) == _decoder_threads_in_use(
            library_default
        )
        restored.close()
        set_default_decoder_threads(2)

    backend.decoder_threads = 1
    assert copy.deepcopy(backend).decoder_threads == 1
    assert copy.deepcopy(backend) == backend
    library_default.close()


@pytest.mark.parametrize("plugin", ["opencv", "pyav"])
def test_mediavideo_decoder_threads_from_other_process(
    centered_pair_low_quality_path, plugin, reset_default_decoder_threads
):
    """A backend pickled in another process brings the default it had there."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin=plugin)
    set_default_decoder_threads(2)
    state = backend.__getstate__()
    assert state["_pickled_decoder_threads"] == (os.getpid(), 2)
    # As if pickled by another process, and unpickled in one without a default.
    state["_pickled_decoder_threads"] = (os.getpid() + 1, 2)
    set_default_decoder_threads(None)
    restored = MediaVideo.__new__(MediaVideo)
    restored.__setstate__(state)
    assert restored.decoder_threads is None
    assert restored[0].shape == (384, 384, 1)
    assert _decoder_threads_in_use(restored) == 2
    # Pickled again from here, it keeps what it brought.
    assert restored.__getstate__()["_pickled_decoder_threads"] == (os.getpid() + 1, 2)

    # A default set in this process wins, as does a number chosen for the backend.
    for n, chosen in ((1, None), (1, 4)):
        restored.close()
        set_default_decoder_threads(n)
        restored.decoder_threads = chosen
        assert restored[0].shape == (384, 384, 1)
        assert _decoder_threads_in_use(restored) == (chosen or n)
    restored.close()


def test_mediavideo_state_without_new_fields(centered_pair_low_quality_path):
    """A backend pickled before these fields existed gets their defaults."""
    backend = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
    state = backend.__getstate__()
    for name in (
        "decoder_threads",
        "_pickled_decoder_threads",
        "_num_frames",
        "_reader_holds",
        "_close_reader_when_idle",
    ):
        del state[name]
    old = MediaVideo.__new__(MediaVideo)
    old.__setstate__(state)
    assert old.decoder_threads is None
    assert old == backend
    assert old.shape == (1100, 384, 384, 1)
    assert old._open_reader is None


def test_mediavideo_decoder_threads_old_opencv(
    centered_pair_low_quality_path, monkeypatch, reader_counter
):
    """An OpenCV without `CAP_PROP_N_THREADS` reads with its own number of threads."""
    frame = MediaVideo(centered_pair_low_quality_path, plugin="opencv")[0]
    n_opened = reader_counter.n_opened
    monkeypatch.delattr(cv2, "CAP_PROP_N_THREADS")
    backend = MediaVideo(
        centered_pair_low_quality_path, plugin="opencv", decoder_threads=1
    )
    with pytest.warns(UserWarning, match="cannot set the number of decoder threads"):
        assert_equal(backend[0], frame)
    assert reader_counter.n_opened == n_opened + 1

    # Without a number of threads there is nothing to warn about.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = MediaVideo(centered_pair_low_quality_path, plugin="opencv")
        assert_equal(default[0], frame)
