"""Tests for fast PyAV default I/O, zero-alloc `read_batch_into`, and NVDEC reader."""

from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import h5py
import imageio.v3 as iio
import numpy as np
import pytest

import sleap_io as sio
from sleap_io.io.nvdec import NVDECVideoReader, is_nvdec_available, probe_nvdec
from sleap_io.io.video_reading import MediaVideo
from tests.fixtures.videos import VFR_MARKER_BLOCK, VFR_VIDEO_FRAMES, vfr_marker


def _make_synthetic_mp4(
    path: Path,
    n_frames: int = 24,
    h: int = 64,
    w: int = 80,
    color: bool = False,
    pix_fmt: str = "yuv420p",
    codec: str = "libx264",
    options: dict | None = None,
) -> Path:
    """Create a deterministic clip using PyAV (H.264 unless `codec` is given).

    The container is chosen by the extension of `path`.
    """
    av = pytest.importorskip("av")
    with av.open(path.as_posix(), "w") as container:
        stream = container.add_stream(codec, rate=30)
        stream.width = w
        stream.height = h
        stream.pix_fmt = pix_fmt
        if options is not None:
            stream.options = options
        elif codec == "libx264":
            stream.options = {"crf": "18", "preset": "ultrafast"}
        for i in range(n_frames):
            x0 = (i * 3) % (w - 16)
            y0 = (i * 2) % (h - 16)
            if pix_fmt == "gray":
                img = np.zeros((h, w), dtype=np.uint8)
                img[y0 : y0 + 16, x0 : x0 + 16] = 200
                frame = av.VideoFrame.from_ndarray(img, format="gray")
            else:
                img = np.zeros((h, w, 3), dtype=np.uint8)
                if color:
                    img[y0 : y0 + 16, x0 : x0 + 16, 0] = 220
                    img[y0 : y0 + 16, x0 : x0 + 16, 1] = 80
                    img[y0 : y0 + 16, x0 : x0 + 16, 2] = 40
                else:
                    img[y0 : y0 + 16, x0 : x0 + 16, :] = 200
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_pyav_is_opt_in(tmp_path):
    """PyAV is used when asked for, not because it is installed."""
    pytest.importorskip("av")
    pytest.importorskip("cv2")
    clip = _make_synthetic_mp4(tmp_path / "synth_gray.mp4", n_frames=8)

    sio.set_default_video_plugin(None)
    video = sio.load_video(clip)
    try:
        assert isinstance(video.backend, MediaVideo)
        assert video.backend.plugin == "opencv"
    finally:
        video.close()

    video = sio.load_video(clip, plugin="pyav")
    try:
        assert video.backend.plugin == "pyav"
    finally:
        video.close()

    sio.set_default_video_plugin("pyav")
    try:
        video = sio.load_video(clip)
        try:
            assert video.backend.plugin == "pyav"
        finally:
            video.close()
    finally:
        sio.set_default_video_plugin(None)


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("keep_open", [True, False])
def test_read_batch_into_exact_parity_pyav(tmp_path, color, keep_open):
    """read_batch_into matches read_batch across sequential/random/partial batches."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / f"synth_{'rgb' if color else 'gray'}.mp4",
        n_frames=24,
        h=64,
        w=80,
        color=color,
    )

    v = sio.load_video(clip, plugin="pyav", keep_open=keep_open)
    try:
        _, h, w, c = v.shape
        assert c == (3 if color else 1)

        # Oversized reusable buffer (simulates fixed-size pinned ring buffer).
        buf = np.empty((16, h, w, c), dtype=np.uint8)

        # 1. Sequential full batch.
        seq_inds = list(range(0, 16))
        ref_seq = v.read_batch(seq_inds)
        got_seq = v.read_batch_into(seq_inds, buf)
        assert np.shares_memory(got_seq, buf)
        assert got_seq.shape == (16, h, w, c)
        np.testing.assert_array_equal(got_seq, ref_seq)

        # 2. Tail partial batch into same buffer (returns view of buf[:8]).
        tail_inds = list(range(16, 24))
        ref_tail = v.read_batch(tail_inds)
        got_tail = v.read_batch_into(tail_inds, buf)
        assert np.shares_memory(got_tail, buf)
        assert got_tail.shape == (8, h, w, c)
        np.testing.assert_array_equal(got_tail, ref_tail)

        # 3. Non-sequential / backwards seek / repeated indices.
        rand_inds = [20, 3, 15, 0, 15, 7]
        ref_rand = v.read_batch(rand_inds)
        got_rand = v.read_batch_into(rand_inds, buf)
        assert np.shares_memory(got_rand, buf)
        np.testing.assert_array_equal(got_rand, ref_rand)

        # 4. Empty batch.
        got_empty = v.read_batch_into([], buf)
        assert got_empty.shape == (0, h, w, c)
    finally:
        v.close()


def test_read_batch_into_grayscale_autodetect_and_validation(tmp_path):
    """read_batch_into handles grayscale=None auto-detection and validates shape."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_auto.mp4", n_frames=10, h=48, w=64, color=False
    )

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=None, keep_open=True)
    try:
        out = np.empty((4, 48, 64, 1), dtype=np.uint8)
        got = backend.read_batch_into([0, 1, 2, 3], out)
        assert backend.grayscale is True
        assert np.shares_memory(got, out)
        ref = backend.read_batch([0, 1, 2, 3])
        np.testing.assert_array_equal(got, ref)

        with pytest.raises(ValueError, match="4D"):
            backend.read_batch_into([0], np.empty((48, 64, 1), dtype=np.uint8))
        with pytest.raises(ValueError, match="smaller than"):
            backend.read_batch_into([0, 1, 2], np.empty((2, 48, 64, 1), dtype=np.uint8))
        with pytest.raises(ValueError, match="channel"):
            backend.read_batch_into([0], np.empty((1, 48, 64, 3), dtype=np.uint8))
    finally:
        backend.close()


def test_read_batch_into_opencv_and_ffmpeg(tmp_path):
    """read_batch_into works across opencv and FFMPEG plugins as well."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_plugins.mp4", n_frames=8, h=48, w=64, color=True
    )

    for plugin in ["opencv", "FFMPEG"]:
        if plugin == "opencv" and "cv2" not in sys.modules:
            continue
        backend = MediaVideo(clip.as_posix(), plugin=plugin, grayscale=False)
        try:
            inds = [0, 2, 5, 7]
            ref = backend.read_batch(inds)
            buf = np.empty((6, 48, 64, 3), dtype=np.uint8)
            got = backend.read_batch_into(inds, buf)
            assert np.shares_memory(got, buf)
            np.testing.assert_array_equal(got, ref)
        finally:
            backend.close()


def test_pyav_metadata_probes_avoid_redundant_decode_ffmpeg_and_improps(
    tmp_path, monkeypatch
):
    """PyAV metadata probing avoids double test-frame decode, ffmpeg, and improps."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_meta.mp4", n_frames=12, h=48, w=64, color=False
    )

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=None)
    calls = {"read_test_frame": 0}
    orig_read_test_frame = MediaVideo.read_test_frame

    def counting_read_test_frame(self):
        calls["read_test_frame"] += 1
        return orig_read_test_frame(self)

    def forbid_improps(*args, **kwargs):
        raise AssertionError("iio.improps should not be called for pyav num_frames")

    def forbid_immeta(*args, **kwargs):
        raise AssertionError("iio.immeta(FFMPEG) should not be called for pyav fps")

    monkeypatch.setattr(MediaVideo, "read_test_frame", counting_read_test_frame)
    monkeypatch.setattr(iio, "improps", forbid_improps)
    monkeypatch.setattr(iio, "immeta", forbid_immeta)

    try:
        assert backend.img_shape == (48, 64, 1)
        assert calls["read_test_frame"] == 1
        assert backend.num_frames == 12
        assert backend.fps == pytest.approx(30.0)
    finally:
        backend.close()


def test_nvdec_reader_synthetic_and_fallback(tmp_path):
    """NVDECVideoReader matches PyAV on synthetic H.264 and handles fallback/strict."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_nvdec.mp4", n_frames=16, h=64, w=80, color=False
    )

    # 1. Forced PyAV fallback.
    with NVDECVideoReader(clip, use_nvdec=False) as reader:
        assert reader.using_nvdec is False
        assert reader.backend_name == "pyav"
        assert reader.grayscale is True
        buf = np.empty((8, 64, 80, 1), dtype=np.uint8)
        got = reader.read_batch_into([0, 1, 5, 10], buf)
        ref = reader.read_batch([0, 1, 5, 10])
        np.testing.assert_array_equal(got, ref)

    # 2. Strict mode raises when NVDEC disabled or file missing.
    with pytest.raises(RuntimeError):
        NVDECVideoReader(clip, use_nvdec=False, strict=True)

    ok, reason, _ = probe_nvdec(tmp_path / "does_not_exist.mp4")
    assert ok is False
    assert "not found" in reason.lower()

    # 3. Auto mode: uses NVDEC when available, else transparent PyAV fallback.
    with NVDECVideoReader(clip) as reader:
        ref_v = sio.load_video(clip, plugin="pyav")
        try:
            inds = [0, 1, 5, 12, 3, 12]
            ref = ref_v.read_batch(inds)
            buf = np.empty((len(inds), 64, 80, 1), dtype=np.uint8)
            got = reader.read_batch_into(inds, buf)
            assert np.shares_memory(got, buf)
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(reader.read_batch(inds), ref)

            # GPU sequential batch streaming (works with both NVDEC and PyAV fallback).
            try:
                import torch  # noqa: F401
            except ImportError:
                torch = None
            if torch is not None:
                reader.reset()
                fidxs, gpu_batch = reader.read_next_batch_gpu(8, layout="NCHW")
                assert fidxs == list(range(8))
                assert tuple(gpu_batch.shape) == (8, 1, 64, 80)
                got_cpu = gpu_batch.permute(0, 2, 3, 1).cpu().numpy()
                np.testing.assert_array_equal(got_cpu, ref_v.read_batch(fidxs))
        finally:
            ref_v.close()


def test_nvdec_monochrome_400_zero_crash_fallback(tmp_path):
    """Monochrome 4:0:0 H.264 is rejected cleanly by probe_nvdec and falls back."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_mono400.mp4",
        n_frames=10,
        h=64,
        w=80,
        pix_fmt="gray",
    )

    ok, reason, _ = probe_nvdec(clip)
    assert ok is False
    assert len(reason) > 0

    with NVDECVideoReader(clip) as reader:
        assert reader.using_nvdec is False
        assert reader.backend_name == "pyav"
        assert reader.fallback_reason is not None

        ref_v = sio.load_video(clip, plugin="pyav")
        try:
            inds = [0, 2, 5, 9]
            ref = ref_v.read_batch(inds)
            buf = np.empty((8, 64, 80, 1), dtype=np.uint8)
            got = reader.read_batch_into(inds, buf)
            assert np.shares_memory(got, buf)
            np.testing.assert_array_equal(got, ref)
        finally:
            ref_v.close()


@pytest.mark.parametrize("ext, codec", [("mkv", "libx264"), ("webm", "libvpx-vp9")])
def test_num_frames_without_container_frame_count(tmp_path, ext, codec):
    """MKV and WebM store no frame count: pyav estimates it instead of reporting 0."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(tmp_path / f"synth.{ext}", n_frames=12, codec=codec)

    backend = MediaVideo(clip.as_posix(), plugin="pyav")
    try:
        assert backend.num_frames == 12
        assert backend.shape == (12, 64, 80, 1)
        # `get_frame` checks the index against `num_frames`.
        assert backend.get_frame(11).shape == (64, 80, 1)
    finally:
        backend.close()

    if "cv2" in sys.modules:
        opencv_backend = MediaVideo(clip.as_posix(), plugin="opencv")
        try:
            assert opencv_backend.num_frames == 12
        finally:
            opencv_backend.close()

    # The default plugin reads these containers too.
    sio.set_default_video_plugin(None)
    default_backend = MediaVideo(clip.as_posix())
    try:
        assert default_backend.num_frames == 12
        assert default_backend.get_frames([0, 11]).shape == (2, 64, 80, 1)
    finally:
        default_backend.close()


def test_num_frames_pyav_unreadable_file(tmp_path):
    """A file pyav cannot open is reported by imageio, as for the other plugins."""
    pytest.importorskip("av")
    not_video = tmp_path / "not_a_video.mp4"
    not_video.write_bytes(b"not a video")
    backend = MediaVideo(not_video.as_posix(), plugin="pyav", grayscale=False)
    with pytest.raises(Exception):
        backend.num_frames


@pytest.mark.parametrize("color", [False, True])
def test_read_batch_into_pyav_padded_rows(tmp_path, color):
    """read_batch_into handles frames whose rows are padded (width not aligned)."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_padded.mp4", n_frames=8, h=50, w=90, color=color
    )
    c = 3 if color else 1

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=not color)
    try:
        inds = [0, 3, 7]
        ref = backend.read_batch(inds)
        assert ref.shape == (3, 50, 90, c)

        buf = np.empty((3, 50, 90, c), dtype=np.uint8)
        np.testing.assert_array_equal(backend.read_batch_into(inds, buf), ref)

        # A buffer that is not C-contiguous is filled as well.
        strided = np.empty((3, 50, 180, c), dtype=np.uint8)[:, :, ::2]
        np.testing.assert_array_equal(backend.read_batch_into(inds, strided), ref)

        # A float buffer receives the same values.
        as_float = np.empty((3, 50, 90, c), dtype=np.float32)
        np.testing.assert_array_equal(backend.read_batch_into(inds, as_float), ref)
    finally:
        backend.close()


@pytest.mark.parametrize("pix_fmt", ["yuvj420p", "yuv420p10le"])
def test_read_batch_into_pyav_gray_pixel_formats(tmp_path, pix_fmt):
    """Grayscale read_batch_into matches read_batch for full-range and 10-bit video."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / f"synth_{pix_fmt}.mp4", n_frames=6, h=48, w=90, pix_fmt=pix_fmt
    )

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        inds = [0, 2, 5]
        ref = backend.read_batch(inds)
        buf = np.empty((3, 48, 90, 1), dtype=np.uint8)
        np.testing.assert_array_equal(backend.read_batch_into(inds, buf), ref)
    finally:
        backend.close()


@pytest.mark.parametrize("grayscale", [True, False])
def test_read_batch_into_pyav_errors(tmp_path, grayscale):
    """read_batch_into on pyav rejects a wrong frame size and bad frame indices."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_errors.mp4", n_frames=8, h=48, w=64, color=not grayscale
    )
    c = 1 if grayscale else 3

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=grayscale)
    try:
        with pytest.raises(TypeError, match="numpy.ndarray"):
            backend.read_batch_into([0], [[[[0]]]])
        with pytest.raises(ValueError, match="does not match"):
            backend.read_batch_into([0, 1], np.empty((2, 50, 70, c), dtype=np.uint8))
        buf = np.empty((4, 48, 64, c), dtype=np.uint8)
        with pytest.raises(IndexError):
            backend.read_batch_into([-1], buf)
        with pytest.raises(IndexError):
            backend.read_batch_into([6, 7, 8], buf)
        # The reader still works after a failed read.
        np.testing.assert_array_equal(
            backend.read_batch_into([2, 3], buf), backend.read_batch([2, 3])
        )
    finally:
        backend.close()


def test_read_batch_into_autodetect_single_frame_and_wrong_shape(tmp_path):
    """read_batch_into with grayscale=None checks the buffer against the first frame."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_auto1.mp4", n_frames=6, h=48, w=64, color=True
    )

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=None)
    try:
        with pytest.raises(ValueError, match="does not match"):
            backend.read_batch_into([0], np.empty((1, 48, 64, 1), dtype=np.uint8))
    finally:
        backend.close()

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=None)
    try:
        out = np.empty((2, 48, 64, 3), dtype=np.uint8)
        got = backend.read_batch_into([4], out)
        assert backend.grayscale is False
        assert got.shape == (1, 48, 64, 3)
        np.testing.assert_array_equal(got, backend.read_batch([4]))
    finally:
        backend.close()


@pytest.mark.parametrize("grayscale", [True, False, None])
@pytest.mark.parametrize("keep_open", [True, False])
def test_read_batch_into_opencv(tmp_path, grayscale, keep_open):
    """read_batch_into on opencv matches read_batch and validates the frame size."""
    pytest.importorskip("cv2")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_opencv.mp4", n_frames=8, h=48, w=64, color=grayscale is False
    )
    c = 3 if grayscale is False else 1

    backend = MediaVideo(
        clip.as_posix(), plugin="opencv", grayscale=grayscale, keep_open=keep_open
    )
    try:
        inds = [0, 2, 5, 7]
        buf = np.empty((6, 48, 64, c), dtype=np.uint8)
        got = backend.read_batch_into(inds, buf)
        assert np.shares_memory(got, buf)
        np.testing.assert_array_equal(got, backend.read_batch(inds))

        # A buffer OpenCV cannot write into directly is filled as well.
        as_float = np.empty((4, 48, 64, c), dtype=np.float32)
        np.testing.assert_array_equal(
            backend.read_batch_into(inds, as_float), backend.read_batch(inds)
        )

        # OpenCV would silently skip a buffer of another frame size.
        wrong = np.full((2, 50, 70, c), 7, dtype=np.uint8)
        with pytest.raises(ValueError, match="does not match"):
            backend.read_batch_into([0, 1], wrong)

        with pytest.raises(IndexError):
            backend.read_batch_into([100], buf)
    finally:
        backend.close()


def test_read_batch_into_ffmpeg_wrong_frame_size(tmp_path):
    """read_batch_into on FFMPEG rejects a buffer of another frame size."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_ffmpeg.mp4", n_frames=6, h=48, w=64, color=True
    )

    backend = MediaVideo(clip.as_posix(), plugin="FFMPEG", grayscale=False)
    try:
        with pytest.raises(ValueError, match="does not match"):
            backend.read_batch_into([0, 1], np.empty((2, 50, 70, 3), dtype=np.uint8))
    finally:
        backend.close()


@pytest.mark.parametrize("plugin", ["pyav", "opencv", "FFMPEG"])
@pytest.mark.parametrize("grayscale", [True, False, None])
def test_read_batch_into_media_dtypes(tmp_path, plugin, grayscale):
    """Media frames fill a wider buffer exactly and are refused by a lossy one."""
    pytest.importorskip("av")
    if plugin == "opencv":
        pytest.importorskip("cv2")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_dtypes.mp4", n_frames=6, h=48, w=64, color=grayscale is False
    )
    c = 3 if grayscale is False else 1
    inds = [0, 1, 4]

    for dtype in (np.int8, bool):
        backend = MediaVideo(clip.as_posix(), plugin=plugin, grayscale=grayscale)
        try:
            out = np.ones((3, 48, 64, c), dtype=dtype)
            with pytest.raises(TypeError, match=f"{out.dtype} cannot hold .* uint8"):
                backend.read_batch_into(inds, out)
            assert (out == 1).all()
        finally:
            backend.close()

    for dtype in (np.uint16, np.int16, np.float32):
        backend = MediaVideo(clip.as_posix(), plugin=plugin, grayscale=grayscale)
        try:
            out = np.empty((3, 48, 64, c), dtype=dtype)
            got = backend.read_batch_into(inds, out)
            ref = backend.read_batch(inds)
            assert ref.dtype == np.uint8 and ref.max() > 127
            np.testing.assert_array_equal(got, ref)
        finally:
            backend.close()


def test_read_batch_into_pyav_reader_dtypes(tmp_path):
    """The PyAV reader refuses a lossy buffer, whatever pixel format it decodes to."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_gray10.mp4", n_frames=4, h=48, w=64, pix_fmt="yuv420p10le"
    )
    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    with backend._imopen() as reader:
        out = np.ones((2, 48, 64, 1), dtype=np.int8)
        with pytest.raises(TypeError, match="int8 cannot hold .* uint8"):
            reader.read_batch_into([0, 1], out, format="gray")
        assert (out == 1).all()

        out = np.ones((2, 48, 64), dtype=np.uint8)
        with pytest.raises(TypeError, match="uint8 cannot hold .* uint16"):
            reader.read_batch_into([0, 1], out, format="gray16le")
        assert (out == 1).all()

        wide = np.ones((2, 48, 64), dtype=np.uint16)
        reader.read_batch_into([0, 1], wide, format="gray16le")
        ref = reader.read(index=1, format="gray16le")
        assert ref.max() > 255
        np.testing.assert_array_equal(wide[1], ref)


@pytest.mark.parametrize("dtype", [np.uint8, np.int16])
def test_read_batch_into_16bit_frames_lossy_buffer(tmp_path, dtype):
    """16-bit frames are refused by a buffer that can't hold them."""
    path = (tmp_path / "frames16.h5").as_posix()
    frames = np.arange(3 * 8 * 10, dtype=np.uint16).reshape(3, 8, 10, 1) * 250
    with h5py.File(path, "w") as f:
        f["frames"] = frames
    video = sio.load_video(path, dataset="frames")
    out = np.full((3, 8, 10, 1), 7, dtype=dtype)
    with pytest.raises(TypeError, match=f"{out.dtype} cannot hold .* uint16"):
        video.read_batch_into([0, 2], out)
    assert (out == 7).all()


@pytest.mark.parametrize("frame_dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_read_batch_into_lossless_buffer(tmp_path, frame_dtype, dtype):
    """Frames are read exactly into a buffer of the same or a wider dtype."""
    path = (tmp_path / "frames.h5").as_posix()
    frames = np.arange(3 * 8 * 10).reshape(3, 8, 10, 1) * 250
    frames = frames.astype(frame_dtype)
    with h5py.File(path, "w") as f:
        f["frames"] = frames
    video = sio.load_video(path, dataset="frames")
    out = np.empty((3, 8, 10, 1), dtype=dtype)
    got = video.read_batch_into([0, 1, 2], out)
    assert got.dtype == dtype
    np.testing.assert_array_equal(got, frames)


def test_read_batch_into_generic_backend(centered_pair_frame_paths):
    """Backends without a direct decode path fill the buffer from get_frames."""
    video = sio.load_video(centered_pair_frame_paths)
    try:
        n, h, w, c = video.shape
        inds = [2, 0]
        ref = video.read_batch(inds)
        np.testing.assert_array_equal(ref, video.backend.get_frames(inds))

        buf = np.empty((n, h, w, c), dtype=ref.dtype)
        got = video.read_batch_into(inds, buf)
        assert np.shares_memory(got, buf)
        np.testing.assert_array_equal(got, ref)

        assert video.read_batch_into([], buf).shape == (0, h, w, c)

        with pytest.raises(TypeError, match="numpy.ndarray"):
            video.read_batch_into(inds, buf.tolist())
        with pytest.raises(ValueError, match="4D"):
            video.read_batch_into(inds, buf[0])
        with pytest.raises(ValueError, match="smaller than"):
            video.read_batch_into(inds, buf[:1])
        with pytest.raises(ValueError, match="does not match"):
            video.read_batch_into(inds, np.empty((n, h + 1, w, c), dtype=ref.dtype))
    finally:
        video.close()


def test_nvdec_reader_cpu_fallback_api(tmp_path):
    """The CPU fallback of NVDECVideoReader validates buffers and can be reset."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_fallback.mp4", n_frames=10, h=48, w=64, color=True
    )

    assert isinstance(is_nvdec_available(), bool)
    ok, reason, _ = probe_nvdec("https://example.com/video.mp4")
    assert ok is False
    assert "local" in reason

    # Explicit `grayscale` skips the detection from the first frame.
    with NVDECVideoReader(clip, grayscale=True, use_nvdec=False) as reader:
        assert reader.grayscale is True
        assert reader.shape == (10, 48, 64, 1)

    reader = NVDECVideoReader(clip, use_nvdec=False)
    try:
        assert reader.fallback_reason == "NVDEC disabled by caller"
        assert reader.grayscale is False
        assert len(reader) == 10
        assert reader.shape == (10, 48, 64, 3)

        buf = np.empty((4, 48, 64, 3), dtype=np.uint8)
        assert reader.read_batch_into([], buf).shape == (0, 48, 64, 3)
        first = reader.read_batch_into([0, 1, 2], buf).copy()

        with pytest.raises(TypeError, match="numpy.ndarray"):
            reader.read_batch_into([0], buf.tolist())
        with pytest.raises(ValueError, match="4D"):
            reader.read_batch_into([0], buf[0])
        with pytest.raises(ValueError, match="smaller than"):
            reader.read_batch_into([0, 1], buf[:1])
        with pytest.raises(ValueError, match="does not match"):
            reader.read_batch_into([0], np.empty((1, 48, 64, 1), dtype=np.uint8))
        with pytest.raises(ValueError, match="uint8"):
            reader.read_batch_into([0], np.empty((1, 48, 64, 3), dtype=np.float32))

        reader.reset()
        np.testing.assert_array_equal(reader.read_batch([0, 1, 2]), first)
    finally:
        reader.close()
        reader.close()  # Closing twice is fine.


def test_nvdec_reader_num_frames_without_container_frame_count(tmp_path):
    """NVDECVideoReader reports the frame count of an MKV (no count in the header)."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(tmp_path / "synth_nvdec.mkv", n_frames=12)

    for use_nvdec in (False, None):
        with NVDECVideoReader(clip, use_nvdec=use_nvdec) as reader:
            assert reader.num_frames == 12
            assert reader.read_batch([11]).shape == (1, 64, 80, 1)


def test_nvdec_reader_high_bit_depth_falls_back(tmp_path):
    """10-bit video is never decoded with NVDEC (its planes are 16-bit on the GPU)."""
    pytest.importorskip("av")
    # HEVC, because NVDEC decodes 10-bit HEVC (but no 10-bit H.264 at all).
    clip = _make_synthetic_mp4(
        tmp_path / "synth_10bit.mp4",
        n_frames=8,
        h=160,
        w=160,
        pix_fmt="yuv420p10le",
        codec="libx265",
    )

    with NVDECVideoReader(clip, grayscale=True) as reader:
        assert reader.using_nvdec is False
        ref_v = sio.load_video(clip, plugin="pyav", grayscale=True)
        try:
            inds = [0, 3, 7]
            np.testing.assert_array_equal(
                reader.read_batch(inds), ref_v.read_batch(inds)
            )
        finally:
            ref_v.close()


@pytest.mark.parametrize("method", ["get_frames", "read_batch_into"])
@pytest.mark.parametrize("keep_open", [True, False])
def test_pyav_first_grayscale_read_matches_later_reads(tmp_path, method, keep_open):
    """With grayscale=None, pyav reads the first frame like every later read."""
    pytest.importorskip("av")
    # 10-bit video: its red channel after RGB conversion differs from its luminance.
    clip = _make_synthetic_mp4(
        tmp_path / "synth_first.mp4",
        n_frames=6,
        h=160,
        w=160,
        pix_fmt="yuv420p10le",
        codec="libx265",
    )
    inds = [0, 1, 2]

    known = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        ref = known.get_frames(inds)
    finally:
        known.close()

    backend = MediaVideo(
        clip.as_posix(), plugin="pyav", grayscale=None, keep_open=keep_open
    )
    try:
        if method == "get_frames":
            first_read = backend.get_frames(inds)
        else:
            buf = np.empty((3, 160, 160, 1), dtype=np.uint8)
            first_read = backend.read_batch_into(inds, buf)
        assert backend.grayscale is True
        np.testing.assert_array_equal(first_read, ref)
        np.testing.assert_array_equal(backend.get_frames(inds), ref)

        # A single frame is read the same way.
        np.testing.assert_array_equal(backend.get_frames([0]), ref[:1])
    finally:
        backend.close()

    single = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=None)
    try:
        buf = np.empty((1, 160, 160, 1), dtype=np.uint8)
        np.testing.assert_array_equal(single.read_batch_into([0], buf), ref[:1])
    finally:
        single.close()


@pytest.mark.parametrize(
    "h, w, pix_fmt",
    [(64, 80, "yuv420p"), (64, 80, "yuvj420p"), (720, 1280, "yuv420p")],
)
def test_nvdec_reader_color_matches_pyav(tmp_path, h, w, pix_fmt):
    """Color frames from NVDECVideoReader are the ones the pyav backend reads.

    With a GPU this checks the NV12 -> RGB conversion of the reader, including for
    HD video, where NVDEC's own conversion would use another matrix (BT.709).
    """
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_color.mp4", n_frames=6, h=h, w=w, color=True, pix_fmt=pix_fmt
    )
    inds = [0, 2, 5]

    ref_backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=False)
    try:
        ref = ref_backend.get_frames(inds)
    finally:
        ref_backend.close()

    with NVDECVideoReader(clip, grayscale=False) as reader:
        assert reader.shape == (6, h, w, 3)
        np.testing.assert_array_equal(reader.read_batch(inds), ref)


def test_nvdec_reader_color_odd_size_falls_back(tmp_path):
    """Color video with an odd frame size is read with pyav, never with NVDEC."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(
        tmp_path / "synth_odd.mp4",
        n_frames=6,
        h=50,
        w=65,
        color=True,
        pix_fmt="yuv444p",
    )

    with NVDECVideoReader(clip, grayscale=False) as reader:
        assert reader.using_nvdec is False
        assert "even frame dimensions" in reader.fallback_reason
        ref_backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=False)
        try:
            np.testing.assert_array_equal(
                reader.read_batch([0, 5]), ref_backend.get_frames([0, 5])
            )
        finally:
            ref_backend.close()


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
@pytest.mark.parametrize("color", [False, True])
def test_nvdec_reader_random_access(tmp_path, codec, color):
    """NVDECVideoReader returns the right frames when reads jump back and ahead.

    With a GPU this checks seeking to keyframes, with B-frames and (for HEVC) the
    open GOPs that x265 writes by default.
    """
    pytest.importorskip("av")
    n = 400
    options = (
        {"crf": "20", "preset": "veryfast", "g": "12", "bf": "3"}
        if codec == "libx264"
        else {"crf": "20", "preset": "ultrafast", "x265-params": "keyint=12:bframes=3"}
    )
    clip = _make_synthetic_mp4(
        tmp_path / "synth_seek.mp4",
        n_frames=n,
        h=160,
        w=160,
        color=color,
        codec=codec,
        options=options,
    )

    ref_backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=not color)
    try:
        ref = ref_backend.get_frames(list(range(n)))
    finally:
        ref_backend.close()

    with NVDECVideoReader(clip, grayscale=not color) as reader:
        batches = [
            [0, 1, 2],
            [n - 1],  # Far ahead.
            [5, 4],  # Back, and out of order.
            [11, 12, 13],  # Around a keyframe.
            [350, 35, 350, 36],  # Ahead and back in one batch, with a repeat.
            [n - 2, n - 1],
            [0],
        ]
        for inds in batches:
            np.testing.assert_array_equal(reader.read_batch(inds), ref[inds])

        with pytest.raises(IndexError):
            reader.read_batch([n])
        # The reader still works after a failed read.
        np.testing.assert_array_equal(reader.read_batch([7, 300]), ref[[7, 300]])


def test_pyav_random_access_open_gop(tmp_path):
    """The pyav backend reads the frames just before each keyframe of an open GOP.

    x265 writes open GOPs by default: the B-frames shown just before a keyframe
    are stored after it. A seek for one of them lands on that keyframe, whose
    decoder drops them, so the keyframe used to be returned in their place.
    """
    pytest.importorskip("av")
    n = 60
    clip = _make_synthetic_mp4(
        tmp_path / "synth_open_gop.mp4",
        n_frames=n,
        h=160,
        w=160,
        codec="libx265",
        options={
            "crf": "20",
            "preset": "ultrafast",
            "x265-params": "keyint=12:bframes=3",
        },
    )

    in_order = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        ref = in_order.get_frames(list(range(n)))
    finally:
        in_order.close()
    # Every frame is different, so a wrong frame cannot pass for the right one.
    assert all(not np.array_equal(ref[i], ref[i + 1]) for i in range(n - 1))

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        for frame_idx in reversed(range(n)):
            np.testing.assert_array_equal(backend.get_frame(frame_idx), ref[frame_idx])
        inds = [35, 11, 47, 23]
        buf = np.empty((4, 160, 160, 1), dtype=np.uint8)
        np.testing.assert_array_equal(backend.read_batch_into(inds, buf), ref[inds])
    finally:
        backend.close()


def _write_numbered_video(path, n_frames, *, codec="libx264", rate=30, gop=15) -> None:
    """Write a video without B-frames whose frames show their own index."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=rate)
        stream.width, stream.height = 8 * VFR_MARKER_BLOCK, 32
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(gop), "bf": "0"}
        for i in range(n_frames):
            bits = np.unpackbits(np.uint8(i), bitorder="little")
            img = np.tile(np.repeat(bits * 255, VFR_MARKER_BLOCK), (32, 1))
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    with av.open(str(path)) as container:
        ref = [
            vfr_marker(f.to_ndarray(format="gray")) for f in container.decode(video=0)
        ]
    assert ref == list(range(n_frames))


def _assert_random_access(path, inds) -> None:
    """Check that the pyav backend reads the frames at `inds`, singly and batched."""
    backend = MediaVideo(str(path), plugin="pyav", grayscale=True)
    try:
        assert [vfr_marker(backend.get_frame(i)) for i in inds] == inds
        buf = np.empty((len(inds), 32, 8 * VFR_MARKER_BLOCK, 1), dtype=np.uint8)
        assert [vfr_marker(f) for f in backend.read_batch_into(inds, buf)] == inds
    finally:
        backend.close()


@pytest.mark.parametrize(
    "codec, rate", [("libx264", 30), ("mpeg4", Fraction(30001, 1000))]
)
def test_pyav_random_access_avi_without_b_frames(tmp_path, codec, rate):
    """AVI seeks match a sequential decode despite a PTS offset or rounded rate."""
    path = tmp_path / "numbered.avi"
    _write_numbered_video(path, 48, codec=codec, rate=rate)
    _assert_random_access(path, [35, 17, 35, 0, 47, 3])


def test_pyav_random_access_avi_all_marked_keyframes(tmp_path):
    """AVI seeks are right when the index marks every frame as a keyframe.

    A seek then lands on a frame that cannot be decoded by itself. The decoder skips
    to the next real keyframe, or to the end of the file if there is none.
    """
    path = tmp_path / "numbered.avi"
    _write_numbered_video(path, 48)
    data = bytearray(path.read_bytes())
    index = data.rindex(b"idx1")
    size = int.from_bytes(data[index + 4 : index + 8], "little")
    # Entries are (chunk id, flags, offset, size), 4 bytes each; 0x10 is a keyframe.
    flags = range(index + 12, index + 8 + size, 16)
    assert len(flags) == 48 and not all(data[i] & 0x10 for i in flags)
    for i in flags:
        data[i] |= 0x10
    path.write_bytes(data)
    _assert_random_access(path, [35, 17, 47, 0, 46, 15, 3])


@pytest.mark.parametrize("rate", [30, 60, Fraction(30000, 1001)])
def test_pyav_random_access_mkv_rounded_timestamps(tmp_path, rate):
    """MKV seeks are right when a keyframe's timestamp was rounded down.

    MKV stores milliseconds. At 30 fps, frame 31 is at 1033 ms, which is less than 31
    frame durations, so the keyframe used to be taken for frame 30.
    """
    path = tmp_path / "numbered.mkv"
    _write_numbered_video(path, 160, rate=rate, gop=31)
    _assert_random_access(path, [32, 31, 159, 70, 0, 100, 130, 62, 30])


def test_pyav_random_access_avi_with_b_frames(tmp_path):
    """The pyav backend reads the right frames from an AVI that has B-frames.

    AVI stores no presentation timestamps, so the frame a seek lands on cannot be
    told from its timestamp; such videos are read by decoding from the start.
    """
    pytest.importorskip("av")
    n = 40
    clip = _make_synthetic_mp4(
        tmp_path / "synth_b_frames.avi",
        n_frames=n,
        options={"crf": "18", "preset": "medium", "bf": "3"},
    )

    in_order = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        ref = in_order.get_frames(list(range(n)))
    finally:
        in_order.close()
    assert all(not np.array_equal(ref[i], ref[i + 1]) for i in range(n - 1))

    backend = MediaVideo(clip.as_posix(), plugin="pyav", grayscale=True)
    try:
        for frame_idx in reversed(range(n)):
            np.testing.assert_array_equal(backend.get_frame(frame_idx), ref[frame_idx])
        inds = [30, 3, 17, 3]
        buf = np.empty((4, 64, 80, 1), dtype=np.uint8)
        np.testing.assert_array_equal(backend.read_batch_into(inds, buf), ref[inds])
    finally:
        backend.close()


@pytest.mark.parametrize("color", [False, True])
def test_nvdec_reader_vfr(vfr_video_path, color):
    """NVDECVideoReader finds frames of a variable frame rate video exactly.

    With a GPU this checks seeking by the timestamp of every frame: after the
    dropped frame, the frames are evenly spaced again but one frame later than a
    constant frame rate puts them, which a check of the timestamps right after a
    seek does not notice.
    """
    n = VFR_VIDEO_FRAMES
    with NVDECVideoReader(
        vfr_video_path, grayscale=not color, frame_timestamps="scan"
    ) as reader:
        assert reader.num_frames == n
        for inds in ([n - 1, 60, 30], [5, 4], [21, 20, 19], [70, 71, 45, 44], [0]):
            assert [vfr_marker(f) for f in reader.read_batch(inds)] == inds
        frames = reader.read_batch(list(range(n)))
        assert [vfr_marker(f) for f in frames] == list(range(n))


@pytest.mark.parametrize("use_nvdec", [False, None])
def test_nvdec_reader_out_of_range(tmp_path, use_nvdec):
    """An index out of range raises before the output is written to."""
    clip = _make_synthetic_mp4(tmp_path / "clip.mp4", n_frames=10)
    with NVDECVideoReader(clip, use_nvdec=use_nvdec) as reader:
        out = np.full((3, *reader.shape[1:]), 7, dtype=np.uint8)
        for bad in (-1, 10):
            with pytest.raises(IndexError, match=f"^Frame index {bad} out of range"):
                reader.read_batch_into([0, 1, bad], out)
            assert (out == 7).all()


def test_nvdec_reader_cpu_fallback_position(tmp_path):
    """On the CPU fallback, sequential reads go on after the last batch read."""
    clip = _make_synthetic_mp4(tmp_path / "clip.mp4", n_frames=10)
    with NVDECVideoReader(clip, use_nvdec=False) as reader:
        reader.read_batch([4, 2, 5, 3])
        assert reader._fallback_next_idx == 6
        # A read that fails leaves the position where it was.
        with pytest.raises(IndexError):
            reader.read_batch([0, 10])
        assert reader._fallback_next_idx == 6
        reader.reset()
        assert reader._fallback_next_idx == 0
