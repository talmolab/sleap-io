"""Optional NVIDIA NVDEC hardware video reader with crash-safe PyAV fallback.

Uses ``PyNvVideoCodec`` synchronous main-thread ``CreateDemuxer`` + ``CreateDecoder``
gated by ``GetDecoderCaps`` and a synchronous 1-frame pre-flight decode probe.

Important stability note:
    ``PyNvVideoCodec.ThreadedDecoder`` runs sequence-header callbacks on a C++
    background thread where unsupported streams (e.g., H.264 4:0:0 Monochrome or
    MPEG-4 Part 2 streams exceeding NVDEC's 8,192 macroblock limit) throw an
    uncaught C++ exception and call ``std::terminate()`` (``SIGABRT``). This
    module intentionally NEVER uses ``ThreadedDecoder``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from sleap_io.io import _remote

# Coverage: CI has no GPU, PyNvVideoCodec or PyTorch, so the code that needs them
# is excluded with "pragma: no cover" and is tested on GPU hardware instead (run
# `pytest tests/io/test_nvdec_and_fast_io.py` in an environment that has them).
try:
    import PyNvVideoCodec as _nvc
except ImportError:
    _nvc = None

try:
    import av as _av
except ImportError:  # pragma: no cover - pyav is installed in the test environment
    _av = None


# Exact 256-entry LUT matching FFmpeg swscale's 13-bit fixed-point BT.601 MPEG
# limited-range [16, 235] -> full-range [0, 255] luminance expansion.
_YUV_MPEG_TO_FULL_LUT = np.clip(
    ((np.arange(256, dtype=np.int32) - 16) * 9539) >> 13, 0, 255
).astype(np.uint8)

_FULL_RANGE_PIX_FMTS = frozenset(
    {
        "gray",
        "gray8",
        "yuvj420p",
        "yuvj422p",
        "yuvj444p",
        "yuvj440p",
    }
)

# Integer arithmetic of FFmpeg swscale's yuv420p -> rgb24 conversion with the
# BT.601 matrix, as sleap-io's PyAV backend runs it on x86 (frames of even height).
# Each term is floored on its own, `(value * 8 * coefficient) >> 16`, then the terms
# are summed and clipped to [0, 255]; chroma is repeated over each 2x2 block.
# Keys are the luminance range. Values are the luminance offset and the coefficients
# of Y, V in R, U in G, V in G and U in B.
_BT601_COEFFS = {
    "mpeg": (16, 9539, 13075, -3209, -6660, 16525),
    "jpeg": (0, 8192, 11485, -2820, -5851, 14516),
}

# A read this many frames ahead of the decoder seeks instead of decoding every
# frame in between (longer than the usual 250-frame keyframe interval).
_SEEK_MIN_GAP = 256

_GPU_LUT_CACHE: dict[int, Any] = {}


def _import_torch():  # pragma: no cover - only called when PyNvVideoCodec exists
    """Import torch lazily so non-NVDEC callers do not pay PyTorch import cost."""
    try:
        import torch
    except ImportError:
        return None
    return torch


def _get_gpu_lut_u8(gpu_id: int):  # pragma: no cover - needs GPU
    """Return the cached CUDA uint8 MPEG->full LUT tensor on `cuda:{gpu_id}`."""
    torch = _import_torch()
    if torch is None:
        raise ImportError("PyTorch is required for NVDEC GPU decoding.")
    lut = _GPU_LUT_CACHE.get(gpu_id)
    if lut is None:
        lut = torch.tensor(
            _YUV_MPEG_TO_FULL_LUT,
            dtype=torch.uint8,
            device=torch.device(f"cuda:{gpu_id}"),
        )
        _GPU_LUT_CACHE[gpu_id] = lut
    return lut


def is_nvdec_available(gpu_id: int = 0) -> bool:
    """Return True if `PyNvVideoCodec` and a CUDA device are available."""
    if _nvc is None:
        return False
    torch = _import_torch()  # pragma: no cover - needs GPU
    if torch is None:  # pragma: no cover
        return False
    try:  # pragma: no cover
        return bool(
            torch.cuda.is_available() and 0 <= gpu_id < torch.cuda.device_count()
        )
    except Exception:  # pragma: no cover
        return False


def probe_nvdec(
    filename: str | Path,
    gpu_id: int = 0,
) -> tuple[bool, str, dict[str, Any]]:
    """Run a crash-safe main-thread NVDEC pre-flight check on a local video file.

    Checks in order:
      1. ``PyNvVideoCodec`` and CUDA availability on ``gpu_id``.
      2. Container demuxing via ``CreateDemuxer`` (main thread).
      3. Hardware capabilities via ``GetDecoderCaps`` (codec, chroma, bit depth,
         min/max resolution, and max macroblock count).
      4. Synchronous 1-frame decode probe via ``CreateDecoder`` inside Python
         ``try/except``, catching SPS-level rejections such as H.264 4:0:0
         Monochrome without invoking background C++ threads.

    Args:
        filename: Path to a local video file.
        gpu_id: CUDA device index (in the current visible-device space).

    Returns:
        Tuple ``(supported, reason, info)`` where ``supported`` is ``True`` if
        NVDEC cleanly decoded a test frame, ``reason`` is ``"OK"`` or a concise
        diagnostic string, and ``info`` holds probed stream/caps metadata.
    """
    path_str = (
        Path(filename).as_posix() if isinstance(filename, Path) else str(filename)
    )
    info: dict[str, Any] = {}

    if _remote._is_url(path_str):
        return False, "NVDEC only supports local files", info
    if not Path(path_str).is_file():
        return False, f"File not found: {path_str}", info
    if _nvc is None:
        return False, "PyNvVideoCodec is not installed", info
    return _probe_nvdec_cuda(path_str, gpu_id)  # pragma: no cover - needs GPU


def _probe_nvdec_cuda(  # pragma: no cover - needs GPU
    path_str: str,
    gpu_id: int,
) -> tuple[bool, str, dict[str, Any]]:
    """Run the CUDA part of `probe_nvdec` (caps check and 1-frame decode)."""
    info: dict[str, Any] = {}
    torch = _import_torch()
    if torch is None:
        return False, "PyTorch is not installed", info
    if not torch.cuda.is_available():
        return False, "CUDA is not available", info
    if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
        return (
            False,
            f"Invalid gpu_id={gpu_id} (device_count={torch.cuda.device_count()})",
            info,
        )

    dmx = None
    dec = None
    try:
        # Ensure CUDA context is initialized on the target device before CreateDecoder.
        with torch.cuda.device(gpu_id):
            torch.cuda.current_stream(gpu_id)
            dmx = _nvc.CreateDemuxer(path_str)
            codec = dmx.GetNvCodecId()
            width = int(dmx.Width())
            height = int(dmx.Height())
            chroma = dmx.ChromaFormat()
            bit_depth = int(dmx.BitDepth())
            mb_count = ((width + 15) // 16) * ((height + 15) // 16)
            caps = _nvc.GetDecoderCaps(
                gpuid=gpu_id,
                codec=codec,
                chromaformat=chroma,
                bitdepth=bit_depth,
            )
            info = {
                "codec": str(codec),
                "width": width,
                "height": height,
                "chroma_format": str(chroma),
                "bit_depth": bit_depth,
                "mb_count": mb_count,
                "caps": dict(caps),
            }

            if not caps.get("supported", 0):
                return (
                    False,
                    f"NVDEC unsupported codec/chroma ({codec}, {chroma}, {bit_depth}b)",
                    info,
                )
            if (
                width > caps["width_max"]
                or height > caps["height_max"]
                or width < caps["width_min"]
                or height < caps["height_min"]
            ):
                return (
                    False,
                    (
                        f"NVDEC resolution {width}x{height} outside "
                        f"[{caps['width_min']}..{caps['width_max']}]x"
                        f"[{caps['height_min']}..{caps['height_max']}]"
                    ),
                    info,
                )
            if mb_count > caps["mb_num_max"]:
                return (
                    False,
                    (
                        f"NVDEC macroblock count {mb_count} > max "
                        f"{caps['mb_num_max']} for {codec}"
                    ),
                    info,
                )

            dec = _nvc.CreateDecoder(
                gpuid=gpu_id,
                codec=codec,
                cudacontext=0,
                cudastream=0,
                usedevicememory=True,
                outputColorType=_nvc.OutputColorType.NATIVE,
            )
            frame_dtype = None
            for pkt in dmx:
                frames = dec.Decode(pkt)
                if frames:
                    frame_dtype = torch.from_dlpack(frames[0]).dtype
                    info["pixel_format"] = str(frames[0].format)
                    del frames
                    break
            if frame_dtype is None and hasattr(_nvc, "PacketData"):
                try:
                    flushed = dec.Decode(_nvc.PacketData())
                    if flushed:
                        frame_dtype = torch.from_dlpack(flushed[0]).dtype
                        info["pixel_format"] = str(flushed[0].format)
                        del flushed
                except Exception:
                    pass
            if frame_dtype is None:
                return False, "NVDEC synchronous probe yielded 0 frames", info
            # The reader copies 8-bit planes and maps luminance through a
            # 256-entry LUT. A 10/12-bit stream decodes to 16-bit planes, which
            # would index the LUT out of bounds: a device-side assert that leaves
            # the CUDA context unusable. The decoded frame is checked because the
            # demuxer reports a bit depth of 8 for such streams (PyNvVideoCodec
            # 2.2.4).
            if frame_dtype != torch.uint8:
                return (
                    False,
                    f"NVDEC reader only supports 8-bit video (decoded {frame_dtype})",
                    info,
                )
            return True, "OK", info
    except Exception as exc:
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        reason = (
            f"{type(exc).__name__}: {first_line}" if first_line else type(exc).__name__
        )
        return False, reason, info
    finally:
        del dec
        del dmx


def _inspect_stream_properties(
    filename: str,
    grayscale: bool | None,
) -> tuple[int, int, bool, str, int | None, tuple[int, float] | None]:
    """Inspect frame size, grayscale flag, color range, frame count and timing.

    The last item is `(first_pts, frames_per_pts)`, with which a frame's index is
    `(pts - first_pts) * frames_per_pts` for a constant frame rate, or None if the
    stream has no timestamps or frame rate.
    """
    if _av is not None:
        with _av.open(filename) as container:
            stream = container.streams.video[0]
            height = int(stream.height)
            width = int(stream.width)
            n_frames = (
                int(stream.frames) if stream.frames and stream.frames > 0 else None
            )
            first = next(container.decode(stream))
            rate = stream.average_rate or stream.guessed_rate
            timing = None
            if first.pts is not None and rate and stream.time_base:
                timing = (int(first.pts), float(stream.time_base * rate))
            fmt_name = first.format.name
            # Same rule as the PyAV backend: the pixel format decides the range and
            # the stream's color tags are ignored, so that both paths agree.
            color_range = "jpeg" if fmt_name in _FULL_RANGE_PIX_FMTS else "mpeg"
            if grayscale is None:
                if fmt_name in ("gray", "gray8"):
                    detected_gray = True
                else:
                    rgb = first.to_ndarray(format="rgb24")
                    detected_gray = bool(np.array_equal(rgb[..., 0], rgb[..., -1]))
            else:
                detected_gray = bool(grayscale)
            return height, width, detected_gray, color_range, n_frames, timing

    # Fallback when av is not installed (uses MediaVideo with available plugin).
    from sleap_io.io.video_reading import MediaVideo  # pragma: no cover

    backend = MediaVideo(  # pragma: no cover
        filename, grayscale=grayscale, keep_open=False
    )
    t, h, w, c = backend.shape  # pragma: no cover
    detected_gray = (  # pragma: no cover
        (c == 1) if grayscale is None else bool(grayscale)
    )
    return int(h), int(w), detected_gray, "mpeg", int(t), None  # pragma: no cover


class NVDECVideoReader:
    """Hardware-accelerated NVDEC video reader with transparent CPU PyAV fallback.

    Decodes supported bitstreams directly to CUDA device memory using synchronous
    main-thread ``PyNvVideoCodec.CreateDemuxer`` + ``CreateDecoder`` (avoiding
    ``ThreadedDecoder`` C++ background-thread crashes). Unsupported streams,
    missing ``PyNvVideoCodec``, or CPU-only environments fall back seamlessly to
    ``MediaVideo(..., plugin="pyav")`` using the zero-allocation
    ``read_batch_into`` path.

    Frames decode via ``OutputColorType.NATIVE`` (NV12). Grayscale reads take
    the Y plane with an exact 13-bit FFmpeg MPEG-to-full GPU LUT. Color reads
    convert NV12 to RGB on the GPU with the same BT.601 integer arithmetic as
    the PyAV backend (FFmpeg swscale on x86). Both are bit-identical to CPU PyAV
    for codecs with bit-exact decoding such as H.264, HEVC and VP9, except color
    on other CPUs (aarch64), where swscale's conversion can differ slightly.

    Only 8-bit streams are decoded with NVDEC, and color only for 4:2:0 video
    with even frame dimensions; other streams fall back to PyAV.

    Frames are decoded in order. A read behind the decoder, or more than a few
    hundred frames ahead of it, seeks to the keyframe before the frame. Seeking
    finds frame indices from timestamps: from the timestamp of every frame when
    ``frame_timestamps`` reads them (variable frame rate MP4 and MOV by default,
    MKV with ``"scan"``), else from the first timestamp and the frame rate.
    Videos with no timestamps to seek by, or without a container index, are
    decoded from the start instead.

    Args:
        filename: Path to a local video file.
        grayscale: Force grayscale (``True``), color (``False``), or auto-detect
            from frame 0 (``None``, matching :class:`VideoBackend`).
        gpu_id: CUDA device index in visible-device space.
        use_nvdec: ``None`` or ``True`` enables NVDEC after pre-flight probe
            (falling back to PyAV on rejection unless ``strict=True``).
            ``False`` forces the CPU PyAV path directly.
        strict: If ``True`` and NVDEC cannot decode the video, raise
            ``RuntimeError`` instead of falling back to CPU PyAV.
        cuda_stream: Optional raw CUDA stream pointer (``int``) to bind to the
            NVDEC decoder. Defaults to PyTorch's current stream on ``gpu_id``.
        frame_timestamps: When to read the timestamp of every frame, to find
            frames exactly in variable frame rate video: ``"auto"``, ``"scan"`` or
            ``"off"``, as for :class:`~sleap_io.io.video_reading.MediaVideo`.
            ``None`` uses the process-wide default.
    """

    def __init__(
        self,
        filename: str | Path,
        *,
        grayscale: bool | None = None,
        gpu_id: int = 0,
        use_nvdec: bool | None = None,
        strict: bool = False,
        cuda_stream: int | None = None,
        frame_timestamps: str | None = None,
    ) -> None:
        """Initialize the video reader with optional hardware NVDEC decoding."""
        self.filename: str = (
            filename.as_posix() if isinstance(filename, Path) else str(filename)
        )
        self.gpu_id: int = int(gpu_id)
        self._explicit_cuda_stream: int | None = cuda_stream
        self._closed: bool = False

        (
            self.height,
            self.width,
            self.grayscale,
            self.color_range,
            self._num_frames_hint,
            self._pts_timing,
        ) = _inspect_stream_properties(self.filename, grayscale)
        self.channels: int = 1 if self.grayscale else 3
        # Timestamps of every frame, for videos whose frames may not be evenly
        # spaced in time (and MKV, whose header has no frame count).
        from sleap_io.io._video_index import frame_timestamps as read_timestamps
        from sleap_io.io.video_reading import _resolve_frame_timestamps

        self.frame_timestamps: str = _resolve_frame_timestamps(frame_timestamps)
        self._timestamps = read_timestamps(self.filename, mode=self.frame_timestamps)
        if self._timestamps is not None:
            self._num_frames_hint = len(self._timestamps)
        # The container stores a frame count (it is not an estimate).
        self._num_frames_exact: bool = self._num_frames_hint is not None

        self.using_nvdec: bool = False
        self.fallback_reason: str | None = None
        self.probe_info: dict[str, Any] = {}

        # NVDEC runtime state (only active when using_nvdec is True)
        self._demuxer: Any = None
        self._decoder: Any = None
        self._pkt_iter: Any = None
        self._pending_frames: deque[Any] = deque()
        self._next_idx: int = 0
        self._flushed: bool = False
        self._eof: bool = False
        self._gpu_stage: Any = None
        self._pinned_stage: Any = None
        # Seeking finds frame indices from timestamps: from the list of every
        # frame's timestamp if read, else from the first one and the frame rate.
        # It is turned off when neither applies.
        self._seek_supported: bool = (
            self._timestamps is not None or self._pts_timing is not None
        )
        self._seek_forward: bool = True
        self._position_from_seek: bool = False
        self._skip_pts_check: bool = False

        # CPU fallback backend (MediaVideo with plugin="pyav" when av available)
        self._fallback_backend: Any = None
        self._fallback_next_idx: int = 0

        if use_nvdec is False:
            self.fallback_reason = "NVDEC disabled by caller"
        elif not self.grayscale and (self.height % 2 or self.width % 2):
            # The CPU backends convert such frames to RGB with interpolated chroma,
            # which the GPU conversion does not reproduce.
            self.fallback_reason = "NVDEC color decoding needs even frame dimensions"
        else:
            ok, reason, info = probe_nvdec(self.filename, gpu_id=self.gpu_id)
            self.probe_info = info
            if (  # pragma: no cover - needs GPU
                ok
                and not self.grayscale
                and not info.get("pixel_format", "").endswith("NV12")
            ):
                ok = False
                reason = (
                    "NVDEC color decoding needs 4:2:0 video "
                    f"(decoded {info.get('pixel_format')})"
                )
            if ok:  # pragma: no cover - needs GPU
                try:
                    self._open_nvdec()
                    self.using_nvdec = True
                except Exception as exc:
                    self._close_nvdec()
                    self.fallback_reason = (
                        f"NVDEC init failed ({type(exc).__name__}: {exc})"
                    )
            else:
                self.fallback_reason = reason

        if not self.using_nvdec:  # pragma: no branch - CPU-only CI
            if strict:
                raise RuntimeError(
                    f"NVDEC unavailable for '{self.filename}': {self.fallback_reason}"
                )
            self._open_fallback()

    @property
    def backend_name(self) -> str:
        """Active decode backend name: ``'nvdec'`` or ``'pyav'`` (fallback)."""
        if self.using_nvdec:  # pragma: no cover - needs GPU
            return "nvdec"
        return str(self._fallback_backend.plugin)

    @property
    def num_frames(self) -> int:
        """Total number of frames in the video."""
        if self._num_frames_hint is not None:
            return self._num_frames_hint
        if self._fallback_backend is not None:
            self._num_frames_hint = int(self._fallback_backend.num_frames)
            return self._num_frames_hint
        # NVDEC is active and the container stores no frame count (MKV, WebM).
        from sleap_io.io.video_reading import MediaVideo  # pragma: no cover

        plugin = "pyav" if _av is not None else None  # pragma: no cover
        mv = MediaVideo(  # pragma: no cover
            self.filename,
            grayscale=self.grayscale,
            keep_open=False,
            frame_timestamps=self.frame_timestamps,
            **({"plugin": plugin} if plugin is not None else {}),
        )
        self._num_frames_hint = int(mv.num_frames)  # pragma: no cover
        mv.close()  # pragma: no cover
        return self._num_frames_hint  # pragma: no cover

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """Video shape as ``(num_frames, height, width, channels)``."""
        return (self.num_frames, self.height, self.width, self.channels)

    def __len__(self) -> int:
        """Return total number of frames in the video."""
        return self.num_frames

    def __enter__(self) -> "NVDECVideoReader":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager and release decoder resources."""
        self.close()

    def _open_nvdec(self) -> None:  # pragma: no cover - needs GPU
        """Initialize main-thread synchronous CreateDemuxer + CreateDecoder."""
        torch = _import_torch()
        with torch.cuda.device(self.gpu_id):
            dmx = _nvc.CreateDemuxer(self.filename)
            dec = self._create_decoder(dmx)
            self._demuxer = dmx
            self._decoder = dec
            self._pkt_iter = iter(dmx)
            self._pending_frames.clear()
            self._next_idx = 0
            self._flushed = False
            self._eof = False
            self._position_from_seek = False
            self._skip_pts_check = False

    def _create_decoder(self, demuxer: Any) -> Any:  # pragma: no cover - needs GPU
        """Create a decoder for `demuxer` (call with the CUDA device selected).

        Frames are decoded in their native format (NV12): the reader takes the
        luminance plane for grayscale and converts to RGB itself for color.
        """
        torch = _import_torch()
        stream_ptr = (
            int(self._explicit_cuda_stream)
            if self._explicit_cuda_stream is not None
            else int(torch.cuda.current_stream(self.gpu_id).cuda_stream)
        )
        return _nvc.CreateDecoder(
            gpuid=self.gpu_id,
            codec=demuxer.GetNvCodecId(),
            cudacontext=0,
            cudastream=stream_ptr,
            usedevicememory=True,
            outputColorType=_nvc.OutputColorType.NATIVE,
        )

    def _close_nvdec(self) -> None:
        """Release NVDEC demuxer and decoder handles."""
        self._pending_frames.clear()
        self._pkt_iter = None
        self._decoder = None
        self._demuxer = None

    def _open_fallback(self) -> None:
        """Open CPU PyAV MediaVideo fallback backend."""
        from sleap_io.io.video_reading import MediaVideo

        kwargs: dict[str, Any] = {
            "grayscale": self.grayscale,
            "keep_open": True,
            "frame_timestamps": self.frame_timestamps,
        }
        if _av is not None:  # pragma: no branch - pyav is installed in tests
            kwargs["plugin"] = "pyav"
        self._fallback_backend = MediaVideo(self.filename, **kwargs)
        self._fallback_next_idx = 0

    def reset(self) -> None:
        """Reset sequential read position back to frame 0."""
        self._closed = False
        if self.using_nvdec:  # pragma: no cover - needs GPU
            self._close_nvdec()
            self._open_nvdec()
        else:
            self._fallback_backend.close()
            self._fallback_next_idx = 0

    def close(self) -> None:
        """Release underlying NVDEC / PyAV handles (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._close_nvdec()
        if self._fallback_backend is not None:  # pragma: no branch - CPU-only CI
            self._fallback_backend.close()
        self._gpu_stage = None
        self._pinned_stage = None

    def _fill_pending(self, count: int = 1) -> bool:  # pragma: no cover - needs GPU
        """Decode packets until `count` frames are pending.

        The decoder reuses the memory of the frames it returned once it decodes
        the next packet. With `count=1`, a packet is only decoded when no frame
        is pending, so pending frames stay valid. With a larger `count` (looking
        ahead after a seek), every frame is copied to memory of its own.

        Returns:
            True if at least one frame is pending, False at the end of the video.
        """
        torch = _import_torch()
        clone = count > 1

        def keep(frames) -> None:
            for frame in frames:
                data = torch.from_dlpack(frame).clone() if clone else frame
                self._pending_frames.append((frame.getPTS(), data))

        while len(self._pending_frames) < count:
            if self._eof:
                break
            try:
                pkt = next(self._pkt_iter)
            except StopIteration:
                if not self._flushed:
                    self._flushed = True
                    if hasattr(_nvc, "PacketData"):
                        try:
                            flushed = self._decoder.Decode(_nvc.PacketData())
                            if flushed:
                                keep(flushed)
                                continue
                        except Exception:
                            pass
                self._eof = True
                break
            frames = self._decoder.Decode(pkt)
            if frames:
                keep(frames)
        return len(self._pending_frames) > 0

    def _pts_position(self, pts: int) -> float | None:  # pragma: no cover - needs GPU
        """Return the frame index that the timestamp `pts` stands for, if any.

        With the timestamp of every frame, this is the index of the frame that has
        `pts`, or None if no frame has it. Otherwise it is computed from the first
        timestamp and the frame rate, and may not be a whole number.
        """
        if self._timestamps is not None:
            index = self._timestamps.index_of_pts(pts)
            return None if index is None else float(index)
        first_pts, frames_per_pts = self._pts_timing
        return (pts - first_pts) * frames_per_pts

    def _is_position(
        self, pts: int, index: int
    ) -> bool:  # pragma: no cover - needs GPU
        """Whether the frame with timestamp `pts` is the frame at `index`."""
        position = self._pts_position(pts)
        return position is not None and abs(position - index) <= 0.25

    def _demuxer_seek_target(
        self, demuxer: Any, index: int
    ) -> int:  # pragma: no cover - needs GPU
        """Return the argument for `demuxer.Seek` to land at or before `index`.

        The demuxer seeks to a frame number at its average frame rate. With the
        timestamp of every frame, that is the number of the frame's time, rounded
        down, so frames that are not evenly spaced in time are found too.
        """
        if self._timestamps is None:
            return int(index)
        fps = float(demuxer.FrameRate())
        if not fps > 0:
            raise RuntimeError("The demuxer reports no frame rate.")
        return max(0, int(self._timestamps.seconds(index) * fps))

    def _decode_next_nvdec_raw(self):  # pragma: no cover - needs GPU
        """Return the next decoded frame, or None at EOF.

        The frame is a PyNvVideoCodec frame, or a CUDA tensor holding a copy of
        one (after a seek); `_copy_nvdec_frame_into` takes both.
        """
        if not self._fill_pending():
            return None
        pts, frame = self._pending_frames.popleft()
        if self._seek_supported and not self._skip_pts_check:
            if not self._is_position(pts, self._next_idx):
                # Timestamps are not evenly spaced (variable frame rate, or none
                # in this container), or do not match the decoded frames, so frame
                # indices cannot be found from them.
                self._seek_supported = False
                if self._position_from_seek:
                    # The position came from a seek and can no longer be trusted:
                    # count frames from the start of the video instead.
                    return self._decode_from_start(self._next_idx)
        self._skip_pts_check = False
        self._next_idx += 1
        return frame

    def _decode_from_start(self, index: int):  # pragma: no cover - needs GPU
        """Restart decoding and return the frame at `index`, or None at EOF."""
        self.reset()
        while True:
            cur_idx = self._next_idx
            frame = self._decode_next_nvdec_raw()
            if frame is None or cur_idx == index:
                return frame

    def _seek_nvdec(self, target: int) -> bool:  # pragma: no cover - needs GPU
        """Jump to the keyframe at or before frame `target`.

        The index of the first frame after the seek is found from the timestamps
        of the frames that follow it. Its own timestamp is not used: when frames
        that are shown before a keyframe but stored after it are dropped (open
        GOP), the decoder reports one of their timestamps for the keyframe.

        Returns:
            True if the next decoded frame is now at or before `target`, with
            `_next_idx` set to its index. False if seeking is not available for
            this video; a seek that fails also restarts decoding from frame 0.
        """
        if not self._seek_supported:
            return False
        try:
            index = self._seek_once(target)
            step = 32
            while index > target and step <= 1024:
                # The demuxer picks the keyframe by where frames are stored, so
                # a frame shown just before a keyframe but stored after it (open
                # GOP) lands on that keyframe; and with frames that are not evenly
                # spaced, its frame number can be after the frame. Start from an
                # earlier one.
                index = self._seek_once(max(0, target - step))
                step *= 2
            if not 0 <= index <= target:
                raise RuntimeError("The seek landed after the requested frame.")
        except Exception:
            # No index in this container, or timestamps that do not map to frame
            # indices: decode from the start instead, from now on.
            self._seek_supported = False
            self.reset()
            return False
        self._next_idx = index
        self._position_from_seek = True
        self._skip_pts_check = True
        return True

    def _seek_once(self, target: int) -> int:  # pragma: no cover - needs GPU
        """Seek the demuxer to `target` and return the index of the next frame."""
        torch = _import_torch()
        # A new demuxer, because one that has reached the end of the file yields
        # no more packets after a seek.
        demuxer = _nvc.CreateDemuxer(self.filename)
        pkt = demuxer.Seek(self._demuxer_seek_target(demuxer, target))
        self._decoder = self._create_decoder(demuxer)
        self._demuxer = demuxer
        self._pkt_iter = iter(demuxer)
        self._pending_frames.clear()
        self._flushed = False
        self._eof = False
        for frame in self._decoder.Decode(pkt) or ():
            self._pending_frames.append(
                (frame.getPTS(), torch.from_dlpack(frame).clone())
            )
        self._fill_pending(4)
        if len(self._pending_frames) < 2:
            raise RuntimeError("Too few frames after the seek to locate it.")
        positions = [self._pts_position(pts) for pts, _ in self._pending_frames]
        following = positions[1:4]
        if any(position is None for position in following):
            raise RuntimeError("A frame after the seek has an unknown timestamp.")
        index = round(following[0]) - 1
        for k, position in enumerate(following):
            if abs(position - (index + 1 + k)) > 0.25:
                raise RuntimeError("Timestamps after the seek are not regular.")
        if positions[0] is not None and not (
            index - 16 <= round(positions[0]) <= index
        ):
            raise RuntimeError("The seek did not land on a known frame.")
        return index

    def _copy_nvdec_frame_into(  # pragma: no cover - needs GPU
        self,
        raw_frame: Any,
        dst: Any,
        *,
        layout: str,
    ) -> None:
        """Copy one NVDEC decoded frame into `dst` on GPU (zero host copy)."""
        torch = _import_torch()
        t = raw_frame if torch.is_tensor(raw_frame) else torch.from_dlpack(raw_frame)
        H, W = self.height, self.width
        if self.grayscale:
            y = t[:H, :W]
            if self.color_range == "mpeg":
                lut = _get_gpu_lut_u8(self.gpu_id)
                y = lut[y.to(torch.int64)]
            if layout == "NCHW":
                dst[0].copy_(y)
            else:
                dst[:, :, 0].copy_(y)
        else:
            # NV12 -> RGB with the arithmetic of the CPU backends (see
            # `_BT601_COEFFS`), so that color frames are the same on GPU and CPU.
            y_offset, cy, crv, cgu, cgv, cbu = _BT601_COEFFS[self.color_range]
            y = ((t[:H, :W].to(torch.int32) - y_offset) * (8 * cy)) >> 16
            uv = t[H : H + H // 2, :W].reshape(H // 2, W // 2, 2).to(torch.int32)
            u = uv[..., 0] - 128
            v = uv[..., 1] - 128
            chroma = torch.stack(
                (
                    (v * (8 * crv)) >> 16,
                    ((u * (8 * cgu)) >> 16) + ((v * (8 * cgv)) >> 16),
                    (u * (8 * cbu)) >> 16,
                )
            )
            chroma = chroma.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            rgb = (y.unsqueeze(0) + chroma).clamp_(0, 255).to(torch.uint8)
            if layout == "NCHW":
                dst.copy_(rgb)
            else:
                dst.copy_(rgb.permute(1, 2, 0))
        del t

    def read_next_batch_gpu(  # pragma: no cover - needs PyTorch
        self,
        batch_size: int,
        *,
        layout: str = "NCHW",
        out: Any = None,
    ) -> tuple[list[int], Any]:
        """Read up to `batch_size` sequential frames into a CUDA `uint8` tensor.

        When NVDEC is active, frames remain entirely in GPU memory (zero PCIe
        transfers). When running on the CPU PyAV fallback, frames are decoded
        into a reusable pinned host buffer via ``read_batch_into`` and copied
        to GPU before returning.

        Args:
            batch_size: Maximum number of frames to decode.
            layout: ``"NCHW"`` (returns ``(N, C, H, W)``) or ``"NHWC"``
                (returns ``(N, H, W, C)``).
            out: Optional preallocated CUDA ``uint8`` tensor of shape
                ``(>=batch_size, C, H, W)`` or ``(>=batch_size, H, W, C)``.

        Returns:
            Tuple ``(frame_inds, batch_tensor)``. At EOF, returns an empty index
            list and a zero-length tensor with the requested layout.
        """
        if layout not in ("NCHW", "NHWC"):
            raise ValueError(f"layout must be 'NCHW' or 'NHWC', got {layout!r}.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        torch = _import_torch()
        if torch is None:
            raise ImportError("PyTorch is required for read_next_batch_gpu().")

        H, W, C = self.height, self.width, self.channels
        target_shape = (
            (batch_size, C, H, W) if layout == "NCHW" else (batch_size, H, W, C)
        )
        device = (
            torch.device(f"cuda:{self.gpu_id}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        if out is not None:
            if tuple(out.shape[1:]) != target_shape[1:] or out.shape[0] < batch_size:
                raise ValueError(
                    f"out shape {tuple(out.shape)} incompatible with "
                    f"(>={batch_size}, {target_shape[1:]})"
                )
            if out.dtype != torch.uint8:
                raise ValueError(f"out dtype must be torch.uint8, got {out.dtype}.")
            buf = out
        else:
            buf = torch.empty(target_shape, dtype=torch.uint8, device=device)

        if self.using_nvdec:
            inds: list[int] = []
            with torch.cuda.device(self.gpu_id):
                for k in range(batch_size):
                    cur_idx = self._next_idx
                    raw = self._decode_next_nvdec_raw()
                    if raw is None:
                        break
                    self._copy_nvdec_frame_into(raw, buf[k], layout=layout)
                    del raw
                    inds.append(cur_idx)
            return inds, buf[: len(inds)]

        # CPU PyAV fallback -> reusable pinned host buffer -> async H2D
        total = self.num_frames
        start = self._fallback_next_idx
        if start >= total:
            return [], buf[:0]
        stop = min(total, start + batch_size)
        inds = list(range(start, stop))
        n = len(inds)

        use_pin = device.type == "cuda"
        if (
            self._pinned_stage is None
            or self._pinned_stage.shape[0] < n
            or self._pinned_stage.shape[1:] != (H, W, C)
        ):
            self._pinned_stage = torch.empty(
                (max(batch_size, n), H, W, C),
                dtype=torch.uint8,
                pin_memory=use_pin,
            )
        host_np = self._pinned_stage.numpy()
        self._fallback_backend.read_batch_into(inds, host_np[:n])
        self._fallback_next_idx = stop
        # Blocking host-to-device copies: the pinned buffer is reused by the next
        # call, so an asynchronous copy still queued behind other GPU work would
        # read frames of the next batch.
        host_t = self._pinned_stage[:n]
        if layout == "NCHW":
            buf[:n].copy_(host_t.to(device).permute(0, 3, 1, 2))
        else:
            buf[:n].copy_(host_t)
        return inds, buf[:n]

    def iter_batches_gpu(  # pragma: no cover - needs PyTorch
        self,
        batch_size: int,
        *,
        max_frames: int | None = None,
        layout: str = "NCHW",
    ) -> Iterator[tuple[list[int], Any]]:
        """Yield ``(frame_inds, gpu_tensor)`` sequentially across the video."""
        yielded = 0
        while max_frames is None or yielded < max_frames:
            want = (
                batch_size
                if max_frames is None
                else min(batch_size, max_frames - yielded)
            )
            inds, batch = self.read_next_batch_gpu(want, layout=layout)
            if not inds:
                break
            yielded += len(inds)
            yield inds, batch

    def _validate_out_numpy(self, n: int, out: np.ndarray) -> None:
        if not isinstance(out, np.ndarray):
            raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}.")
        if out.ndim != 4:
            raise ValueError(f"out must be 4D (N, H, W, C), got shape {out.shape}.")
        if out.shape[0] < n:
            raise ValueError(
                f"out batch dimension {out.shape[0]} is smaller than "
                f"requested {n} frames."
            )
        expected = (self.height, self.width, self.channels)
        if tuple(out.shape[1:]) != expected:
            raise ValueError(
                f"out frame shape {out.shape[1:]} does not match "
                f"video shape {expected}."
            )
        if out.dtype != np.uint8:
            raise ValueError(f"out dtype must be uint8, got {out.dtype}.")

    def read_batch_into(
        self,
        frame_inds: Sequence[int],
        out: np.ndarray,
    ) -> np.ndarray:
        """Read `frame_inds` directly into preallocated `(>=N, H, W, C)` array `out`.

        Returns a zero-copy view ``out[:len(frame_inds)]``.

        Raises:
            ValueError: If ``out`` has the wrong shape, or a dtype other than
                ``uint8``, before anything is written to ``out``.
            IndexError: If any index is negative or past the last frame, before
                anything is written to ``out``. When the container stores no frame
                count (MKV), an index past the end is only found when it is read.
        """
        inds = [int(i) for i in frame_inds]
        n = len(inds)
        self._validate_out_numpy(n, out)
        if n == 0:
            return out[:0]
        for frame_idx in inds:
            if frame_idx < 0 or (
                self._num_frames_exact and frame_idx >= self._num_frames_hint
            ):
                raise IndexError(f"Frame index {frame_idx} out of range.")

        if not self.using_nvdec:
            frames = self._fallback_backend.read_batch_into(inds, out)
            # Sequential reads go on after these frames, as with NVDEC.
            self._fallback_next_idx = max(inds) + 1
            return frames
        return self._read_batch_into_nvdec(inds, out)  # pragma: no cover - needs GPU

    def _read_batch_into_nvdec(  # pragma: no cover - needs GPU
        self,
        inds: list[int],
        out: np.ndarray,
    ) -> np.ndarray:
        """Decode `inds` with NVDEC into `out` (sequential decode, bulk D2H copy)."""
        n = len(inds)
        torch = _import_torch()
        unique_sorted = sorted(set(inds))

        H, W, C = self.height, self.width, self.channels
        n_unique = len(unique_sorted)

        with torch.cuda.device(self.gpu_id):
            if (
                self._gpu_stage is None
                or self._gpu_stage.shape[0] < n_unique
                or tuple(self._gpu_stage.shape[1:]) != (H, W, C)
            ):
                self._gpu_stage = torch.empty(
                    (n_unique, H, W, C),
                    dtype=torch.uint8,
                    device=torch.device(f"cuda:{self.gpu_id}"),
                )

            slot_map: dict[int, int] = {}
            for slot, target in enumerate(unique_sorted):
                # Frames are decoded in order. A frame behind the decoder, or far
                # ahead of it, is reached from the keyframe before it.
                before = self._next_idx
                gap = target - before
                if gap < 0 or (gap > _SEEK_MIN_GAP and self._seek_forward):
                    if self._seek_nvdec(target):
                        if gap > 0 and self._next_idx <= before:
                            # No keyframe in between: seeking ahead only costs.
                            self._seek_forward = False
                    elif target < self._next_idx:
                        self.reset()
                while True:
                    cur_idx = self._next_idx
                    raw = self._decode_next_nvdec_raw()
                    if raw is None:
                        raise IndexError(
                            f"Frame index {target} out of range "
                            f"(decoded {cur_idx} frames)."
                        )
                    if cur_idx == target:
                        self._copy_nvdec_frame_into(
                            raw, self._gpu_stage[slot], layout="NHWC"
                        )
                        slot_map[target] = slot
                        del raw
                        break
                    del raw

            # Bulk D2H copy
            if inds == unique_sorted:
                # Fast contiguous sequential/monotonic path: copy straight into out[:n]
                cpu_arr = self._gpu_stage[:n].cpu().numpy()
                np.copyto(out[:n], cpu_arr)
            else:
                cpu_arr = self._gpu_stage[:n_unique].cpu().numpy()
                for k, idx in enumerate(inds):
                    np.copyto(out[k], cpu_arr[slot_map[idx]])

        return out[:n]

    def read_batch(self, frame_inds: Sequence[int]) -> np.ndarray:
        """Read `frame_inds` into a newly allocated `(N, H, W, C)` uint8 array."""
        inds = [int(i) for i in frame_inds]
        out = np.empty(
            (len(inds), self.height, self.width, self.channels),
            dtype=np.uint8,
        )
        return self.read_batch_into(inds, out)
