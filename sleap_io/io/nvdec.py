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

_GPU_LUT_CACHE: dict[int, Any] = {}


def _import_torch():  # pragma: no cover - only called when PyNvVideoCodec exists
    """Import torch lazily so non-NVDEC callers do not pay PyTorch import cost."""
    try:
        import torch
    except ImportError:
        return None
    return torch


def _get_gpu_lut_u8(gpu_id: int):  # pragma: no cover - needs CUDA + PyNvVideoCodec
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
    torch = _import_torch()  # pragma: no cover - needs CUDA + PyNvVideoCodec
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


def _probe_nvdec_cuda(  # pragma: no cover - needs CUDA + PyNvVideoCodec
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
                    del frames
                    break
            if frame_dtype is None and hasattr(_nvc, "PacketData"):
                try:
                    flushed = dec.Decode(_nvc.PacketData())
                    if flushed:
                        frame_dtype = torch.from_dlpack(flushed[0]).dtype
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
) -> tuple[int, int, bool, str, int | None]:
    """Inspect frame dimensions, grayscale flag, color range, and frame count hint."""
    if _av is not None:
        with _av.open(filename) as container:
            stream = container.streams.video[0]
            height = int(stream.height)
            width = int(stream.width)
            n_frames = (
                int(stream.frames) if stream.frames and stream.frames > 0 else None
            )
            first = next(container.decode(stream))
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
            return height, width, detected_gray, color_range, n_frames

    # Fallback when av is not installed (uses MediaVideo with available plugin).
    from sleap_io.io.video_reading import MediaVideo  # pragma: no cover

    backend = MediaVideo(  # pragma: no cover
        filename, grayscale=grayscale, keep_open=False
    )
    t, h, w, c = backend.shape  # pragma: no cover
    detected_gray = (  # pragma: no cover
        (c == 1) if grayscale is None else bool(grayscale)
    )
    return int(h), int(w), detected_gray, "mpeg", int(t)  # pragma: no cover


class NVDECVideoReader:
    """Hardware-accelerated NVDEC video reader with transparent CPU PyAV fallback.

    Decodes supported bitstreams directly to CUDA device memory using synchronous
    main-thread ``PyNvVideoCodec.CreateDemuxer`` + ``CreateDecoder`` (avoiding
    ``ThreadedDecoder`` C++ background-thread crashes). Unsupported streams,
    missing ``PyNvVideoCodec``, or CPU-only environments fall back seamlessly to
    ``MediaVideo(..., plugin="pyav")`` using the zero-allocation
    ``read_batch_into`` path.

    Grayscale videos decode via ``OutputColorType.NATIVE`` (NV12 Y-plane) with
    an exact 13-bit FFmpeg MPEG-to-full GPU LUT (0 LSB diff vs CPU PyAV for
    codecs with bit-exact decoding such as H.264 and HEVC).
    Color videos decode via ``OutputColorType.RGBP`` (preserving full/limited
    range automatically).

    Only 8-bit streams are decoded with NVDEC; 10/12-bit streams fall back to
    PyAV.

    Note:
        Color frames are converted to RGB by NVDEC, not by sleap-io, so they are
        not bit-identical to the CPU backends. For standard-definition videos
        (measured up to 720x576) the difference is rounding (up to 2 levels).
        For HD videos (measured from 1280x720) NVDEC converts with the BT.709
        matrix, while sleap-io's CPU backends always use BT.601, so saturated
        colors differ by up to ~40 levels. Grayscale reads are not affected.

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
        ) = _inspect_stream_properties(self.filename, grayscale)
        self.channels: int = 1 if self.grayscale else 3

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

        # CPU fallback backend (MediaVideo with plugin="pyav" when av available)
        self._fallback_backend: Any = None
        self._fallback_next_idx: int = 0

        if use_nvdec is False:
            self.fallback_reason = "NVDEC disabled by caller"
        else:
            ok, reason, info = probe_nvdec(self.filename, gpu_id=self.gpu_id)
            self.probe_info = info
            if ok:  # pragma: no cover - needs CUDA + PyNvVideoCodec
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
        if self.using_nvdec:  # pragma: no cover - needs CUDA + PyNvVideoCodec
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

    def _open_nvdec(self) -> None:  # pragma: no cover - needs CUDA + PyNvVideoCodec
        """Initialize main-thread synchronous CreateDemuxer + CreateDecoder."""
        torch = _import_torch()
        with torch.cuda.device(self.gpu_id):
            stream_ptr = (
                int(self._explicit_cuda_stream)
                if self._explicit_cuda_stream is not None
                else int(torch.cuda.current_stream(self.gpu_id).cuda_stream)
            )
            dmx = _nvc.CreateDemuxer(self.filename)
            out_color = (
                _nvc.OutputColorType.NATIVE
                if self.grayscale
                else _nvc.OutputColorType.RGBP
            )
            dec = _nvc.CreateDecoder(
                gpuid=self.gpu_id,
                codec=dmx.GetNvCodecId(),
                cudacontext=0,
                cudastream=stream_ptr,
                usedevicememory=True,
                outputColorType=out_color,
            )
            self._demuxer = dmx
            self._decoder = dec
            self._pkt_iter = iter(dmx)
            self._pending_frames.clear()
            self._next_idx = 0
            self._flushed = False
            self._eof = False

    def _close_nvdec(self) -> None:
        """Release NVDEC demuxer and decoder handles."""
        self._pending_frames.clear()
        self._pkt_iter = None
        self._decoder = None
        self._demuxer = None
        self._gpu_stage = None

    def _open_fallback(self) -> None:
        """Open CPU PyAV MediaVideo fallback backend."""
        from sleap_io.io.video_reading import MediaVideo

        kwargs: dict[str, Any] = {"grayscale": self.grayscale, "keep_open": True}
        if _av is not None:  # pragma: no branch - pyav is installed in tests
            kwargs["plugin"] = "pyav"
        self._fallback_backend = MediaVideo(self.filename, **kwargs)
        self._fallback_next_idx = 0

    def reset(self) -> None:
        """Reset sequential read position back to frame 0."""
        self._closed = False
        if self.using_nvdec:  # pragma: no cover - needs CUDA + PyNvVideoCodec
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
        self._pinned_stage = None

    def _decode_next_nvdec_raw(self):  # pragma: no cover - needs CUDA + PyNvVideoCodec
        """Return the next raw decoded PyNvVideoCodec frame, or None at EOF."""
        while not self._pending_frames:
            if self._eof:
                return None
            try:
                pkt = next(self._pkt_iter)
            except StopIteration:
                if not self._flushed:
                    self._flushed = True
                    if hasattr(_nvc, "PacketData"):
                        try:
                            flushed = self._decoder.Decode(_nvc.PacketData())
                            if flushed:
                                self._pending_frames.extend(flushed)
                                continue
                        except Exception:
                            pass
                self._eof = True
                return None
            frames = self._decoder.Decode(pkt)
            if frames:
                self._pending_frames.extend(frames)
        frame = self._pending_frames.popleft()
        self._next_idx += 1
        return frame

    def _copy_nvdec_frame_into(  # pragma: no cover - needs CUDA + PyNvVideoCodec
        self,
        raw_frame: Any,
        dst: Any,
        *,
        layout: str,
    ) -> None:
        """Copy one NVDEC decoded frame into `dst` on GPU (zero host copy)."""
        torch = _import_torch()
        t = torch.from_dlpack(raw_frame)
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
            rgbp = t.view(3, H, W)
            if layout == "NCHW":
                dst.copy_(rgbp)
            else:
                dst.copy_(rgbp.permute(1, 2, 0))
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
        self._fallback_next_idx = stop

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
        """
        inds = [int(i) for i in frame_inds]
        n = len(inds)
        self._validate_out_numpy(n, out)
        if n == 0:
            return out[:0]

        if not self.using_nvdec:
            return self._fallback_backend.read_batch_into(inds, out)
        return self._read_batch_into_nvdec(inds, out)  # pragma: no cover - needs GPU

    def _read_batch_into_nvdec(  # pragma: no cover - needs CUDA + PyNvVideoCodec
        self,
        inds: list[int],
        out: np.ndarray,
    ) -> np.ndarray:
        """Decode `inds` with NVDEC into `out` (sequential decode, bulk D2H copy)."""
        n = len(inds)
        torch = _import_torch()
        # Normalize negative indices if any
        if any(i < 0 for i in inds):
            total = self.num_frames
            inds = [total + i if i < 0 else i for i in inds]
        if any(i < 0 for i in inds):
            raise IndexError(f"Negative frame index out of range in {inds}.")

        unique_sorted = sorted(set(inds))
        if unique_sorted[0] < self._next_idx:
            self.reset()

        H, W, C = self.height, self.width, self.channels
        n_unique = len(unique_sorted)
        target_set = set(unique_sorted)
        max_target = unique_sorted[-1]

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
            next_slot = 0
            while self._next_idx <= max_target:
                cur_idx = self._next_idx
                raw = self._decode_next_nvdec_raw()
                if raw is None:
                    raise IndexError(
                        f"Frame index {max_target} out of range "
                        f"(decoded {cur_idx} frames)."
                    )
                if cur_idx in target_set:
                    self._copy_nvdec_frame_into(
                        raw, self._gpu_stage[next_slot], layout="NHWC"
                    )
                    slot_map[cur_idx] = next_slot
                    next_slot += 1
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
