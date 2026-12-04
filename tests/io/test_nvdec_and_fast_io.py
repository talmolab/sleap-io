"""Tests for fast PyAV default I/O, zero-alloc `read_batch_into`, and NVDEC reader."""

from __future__ import annotations

import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

import sleap_io as sio
from sleap_io.io.nvdec import NVDECVideoReader, probe_nvdec
from sleap_io.io.video_reading import MediaVideo


def _make_synthetic_mp4(
    path: Path,
    n_frames: int = 24,
    h: int = 64,
    w: int = 80,
    color: bool = False,
    pix_fmt: str = "yuv420p",
) -> Path:
    """Create a deterministic H.264 mp4 clip using PyAV."""
    av = pytest.importorskip("av")
    with av.open(path.as_posix(), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = w
        stream.height = h
        stream.pix_fmt = pix_fmt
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


def test_default_plugin_prioritizes_pyav_over_opencv(tmp_path, monkeypatch):
    """When av is installed, default plugin selection chooses pyav over opencv."""
    pytest.importorskip("av")
    clip = _make_synthetic_mp4(tmp_path / "synth_gray.mp4", n_frames=8)

    sio.set_default_video_plugin(None)
    video = sio.load_video(clip)
    try:
        assert isinstance(video.backend, MediaVideo)
        assert video.backend.plugin == "pyav"
    finally:
        video.close()

    # Fallback to opencv when av is absent.
    if "cv2" in sys.modules:
        monkeypatch.delitem(sys.modules, "av", raising=False)
        backend = MediaVideo(clip.as_posix())
        try:
            assert backend.plugin == "opencv"
        finally:
            backend.close()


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
