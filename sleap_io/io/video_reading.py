"""Backends for reading videos."""

from __future__ import annotations

import functools
import itertools
import os
import re
import sys
import threading
import urllib.parse
import warnings
from io import BytesIO
from pathlib import Path

import attrs
import h5py
import imageio.v3 as iio
import numpy as np
import simplejson as json
import tifffile
from PIL import Image

from sleap_io.io import _remote
from sleap_io.io._video_index import FRAME_TIMESTAMP_MODES
from sleap_io.io._video_index import FrameTimestamps as _FrameTimestamps
from sleap_io.io._video_index import frame_timestamps as _frame_timestamps
from sleap_io.transform.frame import crop_frame
from sleap_io.transform.points import crop_points, uncrop_points

try:
    import cv2
except ImportError:
    pass

try:
    import imageio_ffmpeg  # noqa: F401
except ImportError:
    pass

try:
    import av  # noqa: F401
except ImportError:
    pass

if "av" in sys.modules:  # pragma: no branch - pyav is an optional extra
    from av.video.reformatter import VideoReformatter
    from imageio.plugins.pyav import PyAVPlugin

    # PyAV 17.0 started converting with the frame's own color tags, and 18.1.1 with
    # a shared per-thread reformatter that keeps a worker thread pool (which hangs
    # forked children, e.g. torch.compile / DataLoader workers when decoding in a
    # background thread); `_PyAVPlugin` keeps PyAV 15's BT.601 conversion on a
    # per-reader, per-thread single-threaded (`threads=1`) reformatter while bypassing
    # swscale altogether via direct Y-plane extraction for grayscale reads.
    _PYAV_TAGGED_COLOR = int(sys.modules["av"].__version__.split(".")[0]) >= 17

    # 8-bit pixel formats whose plane 0 is a full-range [0, 255] luminance plane.
    _PYAV_Y_PLANE_FULL_RANGE = frozenset(
        {
            "gray",
            "gray8",
            "yuvj420p",
            "yuvj422p",
            "yuvj444p",
            "yuvj440p",
        }
    )

    # 8-bit YUV pixel formats whose plane 0 is a luminance plane in MPEG limited
    # range [16, 235] (matching PyAV 15 / #612 color-range behavior).
    _PYAV_Y_PLANE_LIMITED_RANGE = frozenset(
        {
            "yuv420p",
            "yuv422p",
            "yuv444p",
            "nv12",
            "nv21",
        }
    )

    # Exact 256-entry LUT matching FFmpeg swscale's 13-bit fixed-point BT.601 MPEG
    # limited-range [16, 235] -> full-range [0, 255] luminance expansion (c=9539 >> 13;
    # bit-identical across FFmpeg 7 / PyAV 15 and FFmpeg 8 / PyAV 18).
    _YUV_MPEG_TO_FULL_LUT = np.clip(
        ((np.arange(256, dtype=np.int32) - 16) * 9539) >> 13, 0, 255
    ).astype(np.uint8)

    class _PyAVPlugin(PyAVPlugin):
        """imageio's pyav plugin with fixed seek, old color conversion, and fast unpack.

        imageio (2.38.1 and its master as of 2026-10-22) finds the keyframe before
        the requested frame by decoding it, seeks back to it, and then keeps
        decoding with the same frame iterator. A decoder that holds frames back
        (FFmpeg's frame threading, or libdav1d for AV1) only gives the keyframe up
        once it has read to the end of the file, if the keyframe is that close to
        the end. The iterator is then draining the decoder's last frames, so the
        seek back is ignored: the read returns the frame after the one asked for,
        or raises `StopIteration` for the last frame. A one-frame video can only
        be read once per reader.

        This restarts the frame iterator after the seek back, applies codec
        multi-threading (`thread_type="AUTO"`) safely when supported, preserves
        PyAV 15's BT.601 color conversion with fork-safe per-thread single-threaded
        (`threads=1`) swscale reformatting, and speeds up frame unpacking by
        extracting the luminance Y plane directly for grayscale reads and returning
        C-contiguous uint8 arrays with exact row-stride handling.
        """

        def close(self) -> None:
            """Close the video, once.

            imageio closes a reader again when it is collected, and every close
            runs a full garbage collection, which takes tens of milliseconds in a
            large process.
            """
            if self.__dict__.get("_closed", False):
                return
            self.__dict__["_closed"] = True
            if not self._close_without_collecting():
                super().close()

        def _close_without_collecting(self) -> bool:
            """Close a reader that built no filter graph, without `gc.collect()`.

            imageio's `close` collects garbage to free the reference cycle of a
            PyAV filter graph on this thread. Without a graph there is nothing to
            free, and a metadata read closes the reader it opened, so the collection
            would run for every `video.shape`. Everything else imageio's `close`
            does (2.38.2) is kept. Returns False, closing nothing, if this reader
            builds a filter graph, writes, or lacks the attributes relied on here,
            so that imageio closes it.
            """
            request = getattr(self, "request", None)
            mode = getattr(getattr(request, "mode", None), "io_mode", None)
            if (
                any(
                    name not in self.__dict__
                    for name in ("_video_filter", "_video_stream", "_container")
                )
                or self._video_filter is not None
                or getattr(mode, "value", None) != "r"
            ):
                return False
            self._video_stream = None
            if self._container is not None:
                self._container.close()
            # PyAV keeps a swscale worker pool on a thread-local, as imageio's
            # `close` works around too: dropping the reformatter joins its workers.
            thread_local = getattr(av.video.frame, "_thread_local", None)
            if getattr(thread_local, "reformatter", None) is not None:
                del thread_local.reformatter
            request.finish()
            return True

        def read(self, *, thread_type: str | None = None, **kwargs) -> np.ndarray:
            """Read frame(s), applying `thread_type` safely when supported."""
            if thread_type is not None and kwargs.get("index", ...) is not ...:
                stream = self._video_stream
                if stream is not None and not (
                    stream.thread_type == thread_type
                    or getattr(stream.thread_type, "name", None) == thread_type
                ):
                    if not stream.codec_context.is_open:
                        try:
                            stream.thread_type = thread_type
                        except (ValueError, av.FFmpegError):
                            pass
                thread_type = None
            if kwargs.get("constant_framerate") is None and self._unreliable_pts():
                kwargs["constant_framerate"] = False
            return super().read(thread_type=thread_type, **kwargs)

        def _timestamps(self) -> _FrameTimestamps | None:
            """Timestamps of every frame, to seek by (set by `MediaVideo`).

            None for videos that are sought from the frame rate.
            """
            return self.__dict__.get("_timestamps_cache")

        def _unreliable_pts(self) -> bool:
            """Whether frame timestamps cannot be used to seek in this video.

            AVI stores no presentation timestamps. With B-frames, FFmpeg hands out
            the timestamps in the order the frames are stored, not shown, so the
            index of a keyframe cannot be told from its timestamp after a seek.
            Such videos are read by decoding from the start instead.
            """
            unreliable = self.__dict__.get("_unreliable_pts_cache")
            if unreliable is None:
                unreliable = bool(
                    self._container.format.name == "avi"
                    and self._video_stream.codec_context.has_b_frames
                )
                self._unreliable_pts_cache = unreliable
            return unreliable

        def _reformat(self, frame, *, format: str):
            """Reformat `frame` to `format` with PyAV 15 color tags and fork safety."""
            if _PYAV_TAGGED_COLOR:
                local = self.__dict__.setdefault("_reformatters", threading.local())
                if getattr(local, "reformatter", None) is None:
                    local.reformatter = VideoReformatter()
                return local.reformatter.reformat(
                    frame,
                    format=format,
                    src_colorspace="ITU601",
                    src_color_range=(
                        "JPEG" if frame.format.name.startswith("yuvj") else "MPEG"
                    ),
                    threads=1,
                )
            return frame.reformat(format=format)

        def _extract_y_plane(self, frame) -> np.ndarray:
            """Extract an 8-bit C-contiguous `(H, W)` grayscale frame from `frame`.

            For 8-bit YUV/grayscale formats, slices plane 0 directly with exact
            row-stride handling (and applies the MPEG-to-full-range LUT when needed)
            instead of converting YUV -> RGB24 via swscale and discarding 2 channels.
            Falls back to swscale `"gray"` reformatting for 10-bit, RGB-native, or
            other pixel formats.
            """
            fmt_name = frame.format.name
            if (
                fmt_name in _PYAV_Y_PLANE_FULL_RANGE
                or fmt_name in _PYAV_Y_PLANE_LIMITED_RANGE
            ):
                plane = frame.planes[0]
                h, w, ls = frame.height, frame.width, plane.line_size
                buf = np.frombuffer(plane, dtype=np.uint8)
                if ls >= w and len(buf) >= h * ls:
                    y = (
                        buf[: h * w].reshape(h, w)
                        if ls == w
                        else buf[: h * ls].reshape(h, ls)[:, :w]
                    )
                    if fmt_name in _PYAV_Y_PLANE_FULL_RANGE:
                        return y.copy() if ls == w else np.ascontiguousarray(y)
                    if "cv2" in sys.modules:
                        return cv2.LUT(y, _YUV_MPEG_TO_FULL_LUT)
                    return _YUV_MPEG_TO_FULL_LUT.take(y)

            # Fallback for 10-bit, RGB-native, or exotic pixel formats.
            gray_frame = self._reformat(frame, format="gray")
            plane = gray_frame.planes[0]
            h, w, ls = gray_frame.height, gray_frame.width, plane.line_size
            buf = np.frombuffer(plane, dtype=np.uint8)
            if ls == w and len(buf) >= h * w:
                return buf[: h * w].reshape(h, w)
            if ls > w and len(buf) >= h * ls:
                return np.ascontiguousarray(buf[: h * ls].reshape(h, ls)[:, :w])
            return np.ascontiguousarray(super()._unpack_frame(gray_frame, format=None))

        def _unpack_frame(self, frame, *, format: str | None = None) -> np.ndarray:
            """Unpack a decoded `av.VideoFrame` into a C-contiguous numpy array.

            Uses direct Y-plane extraction when `format` is `"gray"`/`"gray8"`, and
            direct stride-aware plane unpacking for `"rgb24"` with fork-safe BT.601
            swscale, returning C-contiguous arrays even for padded row strides.
            """
            self._last_frame = frame
            if format in ("gray", "gray8"):
                return self._extract_y_plane(frame)

            if format == "rgb24":
                reformatted = frame.format.name != "rgb24"
                if reformatted:
                    frame = self._reformat(frame, format="rgb24")
                plane = frame.planes[0]
                h, w, ls = frame.height, frame.width, plane.line_size
                row_bytes = w * 3
                buf = np.frombuffer(plane, dtype=np.uint8)
                if ls == row_bytes and len(buf) >= h * row_bytes:
                    arr = buf[: h * row_bytes].reshape(h, w, 3)
                    return arr if reformatted else arr.copy()
                if ls > row_bytes and len(buf) >= h * ls:
                    return np.ascontiguousarray(
                        buf[: h * ls].reshape(h, ls)[:, :row_bytes]
                    ).reshape(h, w, 3)
                return np.ascontiguousarray(super()._unpack_frame(frame, format=None))

            if (
                _PYAV_TAGGED_COLOR
                and format is not None
                and frame.format.name != format
            ):
                frame = self._reformat(frame, format=format)
                format = None
            return super()._unpack_frame(frame, format=format)

        def last_frame_gray(self) -> np.ndarray:
            """Return the frame that `read` returned last as `(H, W)` grayscale.

            The frame is not decoded again and the reader does not seek, so this
            is safe in files where seeking is not (H.264 with B-frames in AVI).
            """
            return self._extract_y_plane(self._last_frame)

        def _extract_y_plane_into(self, frame, dst_2d: np.ndarray) -> None:
            """Extract an 8-bit grayscale frame directly into preallocated `dst_2d`."""
            h, w = frame.height, frame.width
            if dst_2d.shape != (h, w):
                raise ValueError(
                    f"Output buffer spatial shape {dst_2d.shape} does not match "
                    f"frame shape {(h, w)}."
                )
            fmt_name = frame.format.name
            if (
                fmt_name in _PYAV_Y_PLANE_FULL_RANGE
                or fmt_name in _PYAV_Y_PLANE_LIMITED_RANGE
            ):
                plane = frame.planes[0]
                ls = plane.line_size
                buf = np.frombuffer(plane, dtype=np.uint8)
                if ls >= w and len(buf) >= h * ls:
                    y = (
                        buf[: h * w].reshape(h, w)
                        if ls == w
                        else buf[: h * ls].reshape(h, ls)[:, :w]
                    )
                    if fmt_name in _PYAV_Y_PLANE_FULL_RANGE:
                        np.copyto(dst_2d, y)
                        return
                    if dst_2d.dtype != np.uint8:
                        # `np.take(..., out=)` would first cast the (uninitialized)
                        # buffer to uint8.
                        np.copyto(dst_2d, _YUV_MPEG_TO_FULL_LUT.take(y))
                        return
                    if "cv2" in sys.modules and dst_2d.flags["C_CONTIGUOUS"]:
                        cv2.LUT(y, _YUV_MPEG_TO_FULL_LUT, dst=dst_2d)
                        return
                    np.take(_YUV_MPEG_TO_FULL_LUT, y, out=dst_2d)
                    return

            # Fallback for 10-bit, RGB-native, or exotic pixel formats.
            gray_frame = self._reformat(frame, format="gray")
            plane = gray_frame.planes[0]
            gh, gw, ls = gray_frame.height, gray_frame.width, plane.line_size
            buf = np.frombuffer(plane, dtype=np.uint8)
            if ls == gw and len(buf) >= gh * gw:
                np.copyto(dst_2d, buf[: gh * gw].reshape(gh, gw))
            elif ls > gw and len(buf) >= gh * ls:
                np.copyto(dst_2d, buf[: gh * ls].reshape(gh, ls)[:, :gw])
            else:
                np.copyto(dst_2d, super()._unpack_frame(gray_frame, format=None))

        def _unpack_frame_into(
            self, frame, dst: np.ndarray, *, format: str | None = None
        ) -> None:
            """Unpack a decoded `av.VideoFrame` directly into preallocated `dst`."""
            if format in ("gray", "gray8"):
                dst_2d = dst[:, :, 0] if dst.ndim == 3 else dst
                self._extract_y_plane_into(frame, dst_2d)
                return

            if format == "rgb24":
                if frame.format.name != "rgb24":
                    frame = self._reformat(frame, format="rgb24")
                plane = frame.planes[0]
                h, w, ls = frame.height, frame.width, plane.line_size
                if dst.shape != (h, w, 3):
                    raise ValueError(
                        f"Output buffer shape {dst.shape} does not match "
                        f"RGB frame shape {(h, w, 3)}."
                    )
                row_bytes = w * 3
                buf = np.frombuffer(plane, dtype=np.uint8)
                if ls == row_bytes and len(buf) >= h * row_bytes:
                    np.copyto(dst, buf[: h * row_bytes].reshape(h, w, 3))
                    return
                if ls > row_bytes and len(buf) >= h * ls:
                    if dst.flags["C_CONTIGUOUS"]:
                        np.copyto(
                            dst.reshape(h, row_bytes),
                            buf[: h * ls].reshape(h, ls)[:, :row_bytes],
                        )
                    else:
                        np.copyto(
                            dst,
                            np.ascontiguousarray(
                                buf[: h * ls].reshape(h, ls)[:, :row_bytes]
                            ).reshape(h, w, 3),
                        )
                    return
                np.copyto(dst, super()._unpack_frame(frame, format=None))
                return

            arr = self._unpack_frame(frame, format=format)
            _check_out_dtype(arr.dtype, dst)
            np.copyto(dst, arr)

        def read_batch_into(
            self,
            frame_inds,
            out: np.ndarray,
            *,
            format: str = "rgb24",
            thread_type: str | None = None,
            constant_framerate: bool | None = None,
        ) -> np.ndarray:
            """Decode `frame_inds` directly into preallocated `(>=N, H, W, C)` `out`.

            Eliminates per-batch and per-frame allocations (preventing 4 KB mmap
            page-fault stalls under ``NUMPY_MADVISE_HUGEPAGE=0``) and bypasses
            per-frame imageio dispatch overhead on sequential reads.

            Raises:
                TypeError: If the dtype of ``out`` cannot hold every value of the
                    frames' dtype, before anything is written to ``out``.
            """
            inds = [int(i) for i in frame_inds]
            n = len(inds)
            if n == 0:
                return out[:0]
            if format in ("gray", "gray8", "rgb24"):
                # Other formats are checked once a frame is decoded.
                _check_out_dtype(np.uint8, out)

            if thread_type is not None:
                stream = self._video_stream
                if stream is not None and not (
                    stream.thread_type == thread_type
                    or getattr(stream.thread_type, "name", None) == thread_type
                ):
                    if not stream.codec_context.is_open:
                        try:
                            stream.thread_type = thread_type
                        except (ValueError, av.FFmpegError):
                            pass

            if constant_framerate is None:
                variable_fps = bool(self._container.format.flags & 0x400)
                constant_framerate = not variable_fps and not self._unreliable_pts()

            for k, idx in enumerate(inds):
                if idx < 0:
                    raise IndexError(f"Frame index {idx} out of range.")
                try:
                    if idx != self._next_idx:
                        self._seek(idx, constant_framerate=constant_framerate)
                    frame = next(self._decoder)
                except StopIteration as exc:
                    raise IndexError(f"Failed to read frame index {idx}.") from exc
                self._next_idx += 1
                self._unpack_frame_into(frame, out[k], format=format)

            return out[:n]

        def _seek(self, index: int, *, constant_framerate: bool = True) -> None:
            """Seek so that the next decoded frame is the one at `index`."""
            timestamps = self._timestamps()
            if timestamps is not None and index != self._next_idx:
                self._seek_to_timestamp(index, timestamps)
                return
            if not constant_framerate:
                # imageio decodes forward or restarts from frame 0 here, which
                # starts a new iterator, so there is nothing stale to read from.
                super()._seek(index, constant_framerate=False)
                return
            if index == self._next_idx:
                return
            if self._next_idx == 0:
                # As imageio does: decode once before the first seek, or the frames
                # come out corrupt.
                next(self._decoder)
                self._next_idx += 1
                if index == self._next_idx:
                    return

            stream = self._video_stream
            avi = self._container.format.name == "avi"
            pts_delta = 1 if avi else (1 / stream.guessed_rate) / stream.time_base

            # Find the keyframe at or before the requested frame, and its index.
            seek_index = index
            while True:
                index_pts = int(seek_index * pts_delta)
                self._container.seek(index_pts, stream=stream)
                # The first frame that decodes, not the first packet: some AVI files
                # mark every frame as a keyframe, and the decoder then skips ahead to
                # a real one, or to the end of the file.
                keyframe = next(self._container.decode(video=0), None)
                if keyframe is None:
                    keyframe_index = index + 1  # Too far ahead.
                elif avi:
                    # FFmpeg sets AVI video packet DTS to the frame offset.
                    # Without B-frames this is the display index, even when
                    # the guessed rate is rounded or H.264 PTS starts at 1.
                    keyframe_index = keyframe.dts
                    if keyframe_index is None:
                        index_pts = keyframe_index = 0
                else:
                    # Rounded to the nearest frame, as containers round timestamps:
                    # MKV stores milliseconds, so at 30 fps frame 31 is at 1033, just
                    # under 31 frame durations.
                    keyframe_pts = int(
                        keyframe.pts * keyframe.time_base / stream.time_base
                    )
                    keyframe_index = round(keyframe_pts / pts_delta)
                if keyframe_index <= index or seek_index == 0:
                    break
                # The seek goes by where frames are stored, so a frame that is
                # shown just before a keyframe but stored after it (the leading
                # frames of an open GOP, which x265 writes by default) lands on
                # that keyframe, and the decoder then drops the frame asked for.
                # Start from an earlier keyframe, which decodes it.
                seek_index = max(0, seek_index - 32)

            # Seek back to it with a new iterator, then decode up to the frame.
            self._container.seek(index_pts, stream=stream)
            self._decoder = self._container.decode(video=0)
            self._next_idx = keyframe_index
            for _ in range(index - keyframe_index):
                next(self._decoder)
                self._next_idx += 1

        def _seek_to_timestamp(self, index: int, timestamps: _FrameTimestamps) -> None:
            """Seek to the frame at `index` by its timestamp (variable frame rate).

            Seeks to the last keyframe at or before the frame, by timestamp, and
            decodes until a frame has the frame's timestamp, so no frame rate is
            assumed. Frames shown after a keyframe in display order are decoded
            from it, so the frame is always reached from that keyframe.

            Raises:
                IndexError: If `index` is past the last frame, or no decoded frame
                    has the frame's timestamp.
            """
            if index >= len(timestamps):
                raise IndexError(f"Frame index {index} out of range.")
            if self._next_idx == 0:
                # As imageio does: decode once before the first seek, or the frames
                # come out corrupt.
                next(self._decoder)
                self._next_idx = 1
                if index == 1:
                    return
            target = int(timestamps.pts[index])
            self._container.seek(
                timestamps.keyframe_at_or_before(target), stream=self._video_stream
            )
            decoder = self._container.decode(video=0)
            frame = next(decoder, None)
            while frame is not None and frame.pts < target:
                frame = next(decoder, None)
            if frame is None or frame.pts != target:  # pragma: no cover
                # Defensive: the timestamps come from this file's packets, and the
                # frames before the first one decoded are left out of them.
                raise IndexError(
                    f"Frame index {index} could not be decoded at its timestamp."
                )
            self._decoder = itertools.chain([frame], decoder)
            self._next_idx = index


# Track available backends (populated on module import)
_AVAILABLE_VIDEO_BACKENDS = {
    "opencv": "cv2" in sys.modules,
    "FFMPEG": "imageio_ffmpeg" in sys.modules,
    "pyav": "av" in sys.modules,
}

_AVAILABLE_IMAGE_BACKENDS = {
    "opencv": "cv2" in sys.modules,
    "imageio": True,  # Always available (core dependency)
}


# Global default video plugin
_default_video_plugin: str | None = None


def normalize_plugin_name(plugin: str) -> str:
    """Normalize plugin names to standard format.

    Args:
        plugin: Plugin name or alias (case-insensitive).

    Returns:
        Normalized plugin name ("opencv", "FFMPEG", or "pyav").

    Raises:
        ValueError: If plugin name is not recognized.
    """
    plugin_lower = plugin.lower()

    # Map aliases to standard names
    aliases = {
        "cv": "opencv",
        "cv2": "opencv",
        "opencv": "opencv",
        "ocv": "opencv",
        "ffmpeg": "FFMPEG",
        "imageio-ffmpeg": "FFMPEG",
        "imageio_ffmpeg": "FFMPEG",
        "pyav": "pyav",
        "av": "pyav",
    }

    if plugin_lower not in aliases:
        raise ValueError(
            f"Unknown plugin: {plugin}. Valid options: opencv, FFMPEG, pyav"
        )

    return aliases[plugin_lower]


def set_default_video_plugin(plugin: str | None) -> None:
    """Set the default video plugin for all subsequently loaded videos.

    Args:
        plugin: Video plugin name. One of "opencv", "FFMPEG", or "pyav".
            Also accepts aliases: "cv", "cv2", "ocv" for opencv;
            "imageio-ffmpeg", "imageio_ffmpeg" for FFMPEG; "av" for pyav.
            Case-insensitive. If None, clears the default preference.

    Examples:
        >>> import sleap_io as sio
        >>> sio.set_default_video_plugin("opencv")
        >>> sio.set_default_video_plugin("cv2")  # Same as "opencv"
        >>> sio.set_default_video_plugin(None)  # Clear preference
    """
    global _default_video_plugin
    if plugin is not None:
        plugin = normalize_plugin_name(plugin)
    _default_video_plugin = plugin


def get_default_video_plugin() -> str | None:
    """Get the current default video plugin.

    Returns:
        The current default video plugin name, or None if not set.

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_default_video_plugin()
        None
        >>> sio.set_default_video_plugin("opencv")
        >>> sio.get_default_video_plugin()
        'opencv'
    """
    return _default_video_plugin


# Global default for when to read the timestamp of every frame
_default_frame_timestamps: str | None = None


def set_default_frame_timestamps(mode: str | None) -> None:
    """Set the default `frame_timestamps` for all subsequently opened videos.

    This decides how frames are found in videos whose frames are not evenly spaced
    in time (variable frame rate). It applies to this process only, and to videos
    for which no `frame_timestamps` was chosen: one passed to `load_video`,
    `Video.from_filename`, `Video.open` or a backend always wins. A video that is
    already open keeps reading as it does until it is opened again. A pickled `Video`
    takes the current default with it, so it reads the same frames in other processes.

    Args:
        mode: One of "auto", "scan" or "off" (see `MediaVideo`). "off" finds frames
            from the frame rate, as sleap-io did before 0.10.0a2. If None, clears
            the preference, which restores "auto".

    Raises:
        ValueError: If `mode` is not one of the above.

    Examples:
        >>> import sleap_io as sio
        >>> sio.set_default_frame_timestamps("off")
        >>> sio.set_default_frame_timestamps(None)  # Clear preference
    """
    global _default_frame_timestamps
    if mode is not None and mode not in FRAME_TIMESTAMP_MODES:
        raise ValueError(
            f"frame_timestamps must be one of {FRAME_TIMESTAMP_MODES}, got {mode!r}."
        )
    _default_frame_timestamps = mode


def get_default_frame_timestamps() -> str | None:
    """Get the current default `frame_timestamps`.

    Returns:
        The current default ("auto", "scan" or "off"), or None if not set, in which
        case videos are opened with "auto".

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_default_frame_timestamps()
        None
        >>> sio.set_default_frame_timestamps("off")
        >>> sio.get_default_frame_timestamps()
        'off'
    """
    return _default_frame_timestamps


def _resolve_frame_timestamps(mode: str | None) -> str:
    """Return `mode`, or the process-wide default if it is None."""
    if mode is not None:
        return mode
    return _default_frame_timestamps or "auto"


# Global default for the number of threads each open media video decodes with
_default_decoder_threads: int | None = None


def _check_decoder_threads(n: int | None) -> int | None:
    """Return `n` as a thread count (an int of 0 or more), or None.

    Raises:
        ValueError: If `n` is neither None nor a whole number of 0 or more.
    """
    if n is None:
        return None
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError(
            f"decoder_threads must be None or a whole number of 0 or more, got {n!r}."
        )
    return int(n)


def set_default_decoder_threads(n: int | None) -> None:
    """Set how many threads each open media video is decoded with by default.

    OpenCV and PyAV start a pool of decoder threads for every video they have open,
    one thread per CPU core (up to 16) unless told otherwise. Each pool takes memory
    for as long as the video stays open, so with many videos open at once a smaller
    number saves memory, at the cost of slower decoding of each video.

    This applies to this process only, to the "opencv" and "pyav" plugins (the
    "FFMPEG" plugin decodes in a separate process and ignores it), and to videos
    for which no `decoder_threads` was chosen: one passed to `load_video`,
    `Video.from_filename` or a backend wins for as long as that backend is used
    (until the video is closed and opened again). A reader that is already open
    keeps its threads until it is closed (see `Labels.close_videos`). A pickled
    video takes the current default with it, so it decodes with the same number of
    threads in a worker process that has no default of its own.

    Args:
        n: Number of decoder threads per open video. 0 lets the decoder choose (one
            per CPU core, up to 16). If None, clears the preference, which leaves
            each library to its own default: the same as before this was set.

    Raises:
        ValueError: If `n` is neither None nor a whole number of 0 or more.

    Examples:
        >>> import sleap_io as sio
        >>> sio.set_default_decoder_threads(2)
        >>> sio.set_default_decoder_threads(None)  # Clear preference
    """
    global _default_decoder_threads
    _default_decoder_threads = _check_decoder_threads(n)


def get_default_decoder_threads() -> int | None:
    """Get the current default number of decoder threads per open media video.

    Returns:
        The current default, or None if not set, in which case OpenCV and PyAV
        choose the number themselves.

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_default_decoder_threads()
        None
        >>> sio.set_default_decoder_threads(2)
        >>> sio.get_default_decoder_threads()
        2
    """
    return _default_decoder_threads


# Global default image plugin for encoding/decoding embedded images
_default_image_plugin: str | None = None


def normalize_image_plugin_name(plugin: str) -> str:
    """Normalize image plugin names to standard format.

    Args:
        plugin: Plugin name or alias (case-insensitive).

    Returns:
        Normalized plugin name ("opencv" or "imageio").

    Raises:
        ValueError: If plugin name is not recognized.
    """
    plugin_lower = plugin.lower()

    # Map aliases to standard names (only opencv and imageio for images)
    aliases = {
        "cv": "opencv",
        "cv2": "opencv",
        "opencv": "opencv",
        "ocv": "opencv",
        "imageio": "imageio",
        "iio": "imageio",
    }

    if plugin_lower not in aliases:
        raise ValueError(
            f"Unknown image plugin: {plugin}. Valid options: opencv, imageio"
        )

    return aliases[plugin_lower]


def set_default_image_plugin(plugin: str | None) -> None:
    """Set the default image plugin for encoding/decoding embedded images.

    Args:
        plugin: Image plugin name. One of "opencv" or "imageio".
            Also accepts aliases: "cv", "cv2", "ocv" for opencv;
            "iio" for imageio. Case-insensitive.
            If None, clears the default preference.

    Examples:
        >>> import sleap_io as sio
        >>> sio.set_default_image_plugin("opencv")
        >>> sio.set_default_image_plugin("imageio")
        >>> sio.set_default_image_plugin(None)  # Clear preference
    """
    global _default_image_plugin
    if plugin is not None:
        plugin = normalize_image_plugin_name(plugin)
    _default_image_plugin = plugin


def get_default_image_plugin() -> str | None:
    """Get the current default image plugin.

    Returns:
        The current default image plugin name ("opencv" or "imageio"), or None.

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_default_image_plugin()
        None
        >>> sio.set_default_image_plugin("opencv")
        >>> sio.get_default_image_plugin()
        'opencv'
    """
    return _default_image_plugin


def get_available_video_backends() -> list[str]:
    """Get list of available video backend plugins.

    Returns:
        List of plugin names that are currently available. Possible values include
        "opencv", "FFMPEG", and "pyav".

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_available_video_backends()
        ['FFMPEG', 'pyav']
        >>> 'opencv' in sio.get_available_video_backends()
        False
    """
    return [k for k, v in _AVAILABLE_VIDEO_BACKENDS.items() if v]


def get_available_image_backends() -> list[str]:
    """Get list of available image backend plugins.

    Returns:
        List of plugin names that are currently available. Will always include
        "imageio" (core dependency), and may include "opencv" if installed.

    Examples:
        >>> import sleap_io as sio
        >>> sio.get_available_image_backends()
        ['imageio']
        >>> 'opencv' in sio.get_available_image_backends()
        False
    """
    return [k for k, v in _AVAILABLE_IMAGE_BACKENDS.items() if v]


def get_installation_instructions(
    plugin: str | None = None, backend_type: str = "video"
) -> str:
    """Get installation instructions for backend plugins.

    Args:
        plugin: Specific plugin name (e.g., "opencv", "FFMPEG", "pyav"), or None to
            get instructions for all plugins. Case-insensitive, accepts aliases.
        backend_type: Either "video" or "image". Determines which backend type to
            provide instructions for.

    Returns:
        Installation instructions as a formatted string.

    Examples:
        >>> import sleap_io as sio
        >>> print(sio.get_installation_instructions("opencv"))
        pip install sleap-io[opencv]

        >>> print(sio.get_installation_instructions())
        Video backend installation options:
          FFMPEG (bundled):        Included by default
          opencv (fastest):        pip install sleap-io[opencv]
          pyav (balanced):         pip install sleap-io[pyav]
    """
    if backend_type == "video":
        instructions = {
            "opencv": "pip install sleap-io[opencv]",
            "FFMPEG": "Included by default (imageio-ffmpeg)",
            "pyav": "pip install sleap-io[pyav]",
        }

        if plugin is not None:
            plugin = normalize_plugin_name(plugin)
            return instructions.get(plugin, "pip install sleap-io[all]")
        else:
            return (
                "Video backend installation options:\n"
                "  FFMPEG (bundled):        Included by default\n"
                "  opencv (fastest):        pip install sleap-io[opencv]\n"
                "  pyav (balanced):         pip install sleap-io[pyav]"
            )
    else:
        instructions = {
            "opencv": "pip install sleap-io[opencv]",
            "imageio": "Already installed (core dependency)",
        }

        if plugin is not None:
            plugin = normalize_image_plugin_name(plugin)
            return instructions.get(plugin, "pip install sleap-io[all]")
        else:
            return (
                "Image backend installation options:\n"
                "  opencv: pip install sleap-io[opencv]\n"
                "  imageio: Already installed (core dependency)"
            )


def _get_valid_kwargs(cls, kwargs: dict) -> dict:
    """Filter a list of kwargs to the ones that are valid for a class."""
    valid_fields = [a.name for a in attrs.fields(cls)]
    return {k: v for k, v in kwargs.items() if k in valid_fields}


def _extension_token(filename: str) -> str:
    """Return the lowercased path portion used for extension matching.

    For local paths this is just the lowercased filename. For URLs it is the
    lowercased URL *path* (with any ``?query`` / ``#fragment`` stripped) so that
    a query-stringed URL such as ``https://h/v.mp4?token=x`` still matches the
    ``mp4`` extension via ``str.endswith``.

    Args:
        filename: A local path or remote URL.

    Returns:
        A lowercased string whose suffix is the resource's file extension.
    """
    if _remote._is_url(filename):
        return urllib.parse.urlparse(filename).path.lower()
    return filename.lower()


def _has_tiff_orientation(filename: str) -> bool:
    """Return whether a file is a TIFF with a non-default `Orientation` tag.

    OpenCV's TIFF decoder applies the `Orientation` tag even with
    `cv2.IMREAD_UNCHANGED` (and `cv2.IMREAD_IGNORE_ORIENTATION`): orientations 2-4
    come back flipped or rotated, and 5-8 fail to decode. Such files must be read
    with another decoder to get the stored pixels.

    Args:
        filename: Path to an image file.

    Returns:
        `True` if `filename` has a `.tif`/`.tiff` extension and its first page has an
        `Orientation` tag other than 1 (top-left), otherwise `False`.
    """
    if Path(filename).suffix.lower() not in (".tif", ".tiff"):
        return False
    with tifffile.TiffFile(filename) as tif:
        tag = tif.pages[0].tags.get("Orientation")
    return tag is not None and tag.value != 1


def _is_pyav_available() -> bool:
    """Return True if the ``av`` (pyav) package can be imported.

    Used to gate remote (URL) video loading, which relies on pyav. Checks the
    already-imported module first (the module attempts a top-level ``import av``)
    and otherwise attempts a fresh import so availability is detected even if the
    top-level import was skipped.

    Returns:
        True if ``av`` is importable, else False.
    """
    if "av" in sys.modules:
        return True
    # Defensive: the module attempts a top-level ``import av``, so in any
    # environment with the ``[pyav]`` extra (including CI) ``av`` is already in
    # ``sys.modules`` and the lines below are not reached.
    import importlib.util  # pragma: no cover

    return importlib.util.find_spec("av") is not None  # pragma: no cover


# Video codecs that `MediaVideo` reads with pyav instead of OpenCV when no plugin was
# requested. OpenCV's pip wheels decode AV1 badly: the Windows wheels' bundled FFmpeg
# uses libaom, which is 4-6x slower than the libdav1d that pyav's wheels ship (and
# makes every seek 4-6x slower too), and the Linux wheels before opencv-python
# 4.14.0.94 (including 5.0.0.93) have no software AV1 decoder at all.
PYAV_PREFERRED_CODECS = frozenset({"av1"})


def _probe_video_codec(filename: str) -> str | None:
    """Return the codec name of the first video stream of a local media file.

    Only the container header is read; no frames are decoded.

    Args:
        filename: Path to a local media video.

    Returns:
        The FFmpeg codec name (e.g. `"h264"`, `"hevc"`, `"av1"`), or None if pyav is
        not available, the file cannot be opened, or it has no video stream.
    """
    # Same availability rule as `MediaVideo`'s plugin auto-detection (a module that
    # imported at load time), so probing never imports pyav as a side effect.
    if "av" not in sys.modules:
        return None
    import av

    try:
        with av.open(filename) as container:
            if not container.streams.video:
                return None
            return container.streams.video[0].codec_context.codec.canonical_name
    except (av.FFmpegError, OSError):
        return None


def _fps_from_av_container(filename: str) -> float | None:
    """Read the frame rate of a (possibly remote) media video via pyav.

    ``av.open`` natively supports ``http(s)://`` URIs, so this works for both
    local paths and remote URLs without requiring ``imageio-ffmpeg``.

    Args:
        filename: A local path or remote URL of a media video.

    Returns:
        The average frame rate as a float, falling back to the stream base rate,
        or None if no usable rate is present on the video stream.
    """
    import av

    container = av.open(filename)
    try:
        stream = container.streams.video[0]
        rate = stream.average_rate
        if rate is None:  # pragma: no cover - defensive: VFR/odd containers
            rate = stream.base_rate
        return float(rate) if rate is not None else None
    finally:
        container.close()


def _num_frames_from_av_container(filename: str) -> int:
    """Read the number of frames of a (possibly remote) media video via pyav.

    Only the container header is read; no frames are decoded.

    Containers such as MP4, MOV and AVI store the frame count of each stream.
    Matroska (MKV) and WebM do not, so for those the count is estimated as
    `round(duration * frame rate)`, which is the estimate OpenCV reports as
    `CAP_PROP_FRAME_COUNT` for the same files.

    Args:
        filename: A local path or remote URL of a media video.

    Returns:
        The number of frames, or 0 if the container has neither a frame count nor
        a duration and frame rate to estimate it from.
    """
    import av

    with av.open(filename) as container:
        stream = container.streams.video[0]
        n_frames = int(stream.frames)
        if n_frames > 0:
            return n_frames

        rate = stream.average_rate or stream.guessed_rate
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base
        else:  # pragma: no cover - defensive: raw streams with no duration
            return 0
        if not rate:  # pragma: no cover - defensive: no frame rate in the stream
            return 0
        return int(np.floor(duration * float(rate) + 0.5))


def _to_single_channel(arr: np.ndarray) -> np.ndarray:
    """Return channel 0 as a C-contiguous single-channel array.

    Matches `arr[..., [0]]` semantics while avoiding slow fancy indexing and
    guaranteeing C-contiguity.
    """
    if arr.shape[-1] == 1:
        return arr if arr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(arr)
    if "cv2" in sys.modules and arr.dtype == np.uint8 and arr.shape[-1] >= 3:
        if arr.ndim == 3:
            return cv2.extractChannel(arr, 0)[..., None]
        if arr.ndim == 4 and arr.flags["C_CONTIGUOUS"]:
            n, h, w, c = arr.shape
            return cv2.extractChannel(arr.reshape(n * h, w, c), 0).reshape(n, h, w, 1)
    return np.ascontiguousarray(arr[..., 0:1])


def _check_out_dtype(frame_dtype: np.dtype, out: np.ndarray) -> None:
    """Raise if frames of `frame_dtype` cannot be copied into `out` without loss.

    Args:
        frame_dtype: The dtype of the frames.
        out: The array that the frames are to be copied into.

    Raises:
        TypeError: If the dtype of `out` cannot hold every value of `frame_dtype`.
    """
    if not np.can_cast(frame_dtype, out.dtype, casting="safe"):
        raise TypeError(
            f"out dtype {out.dtype} cannot hold frames of dtype "
            f"{np.dtype(frame_dtype)} without loss."
        )


def _opencv_bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR frame to a C-contiguous RGB array."""
    if img.ndim == 2:
        return np.ascontiguousarray(img[..., None])
    if img.shape[-1] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[-1] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return np.ascontiguousarray(img)


def _opencv_bgr_to_gray(img: np.ndarray) -> np.ndarray:
    """Extract a C-contiguous single-channel frame from an OpenCV BGR frame.

    Channel 2 in BGR is the Red channel, matching sleap-io's `rgb[..., [0]]`
    semantics bit-for-bit on both grayscale (B == G == R) and color videos while
    avoiding full BGR -> RGB conversion and fancy indexing.
    """
    if img.ndim == 2:
        return np.ascontiguousarray(img[..., None])
    if img.shape[-1] >= 3:
        return cv2.extractChannel(img, 2)[..., None]
    return np.ascontiguousarray(img[..., 0:1])


def _restore_fields(instance: object, state: dict) -> None:
    """Set the fields of a slotted attrs object from its pickled state.

    Fields missing from `state`, because the version that pickled it did not have
    them, get their defaults. Validators are skipped, which is safe since the state
    came from a valid object.

    Args:
        instance: The object to restore, created without calling `__init__`.
        state: The values of its fields by name.
    """
    fields = attrs.fields(type(instance))
    for field in fields:
        if field.name in state:
            object.__setattr__(instance, field.name, state[field.name])
    # Defaults come second, because some are made from the other fields.
    for field in fields:
        if field.name in state or field.default is attrs.NOTHING:
            continue
        default = field.default
        if isinstance(default, attrs.Factory):
            factory = default.factory
            default = factory(instance) if default.takes_self else factory()
        object.__setattr__(instance, field.name, default)


def _make_reader_locks() -> tuple[threading.Lock, ...]:
    """Make the locks that guard the reader bookkeeping of backends."""
    return tuple(threading.Lock() for _ in range(64))


# A backend cannot hold a lock of its own: backends are pickled and copied field by
# field, and a lock can be neither. So backends share these, each always using the
# same one (see `_reader_lock`).
_READER_LOCKS = _make_reader_locks()


def _reset_reader_locks() -> None:
    """Replace the reader locks, which a forked process may have copied locked."""
    global _READER_LOCKS
    _READER_LOCKS = _make_reader_locks()


if hasattr(os, "register_at_fork"):  # pragma: no branch - not on Windows
    os.register_at_fork(after_in_child=_reset_reader_locks)


def _reader_lock(owner: VideoBackend) -> threading.Lock:
    """Return the lock for the reader bookkeeping of the backend that owns a reader.

    It guards `_reader_holds` and `_close_reader_when_idle`, and the closing of the
    reader that they decide on, against frame and metadata reads on other threads.
    """
    return _READER_LOCKS[(id(owner) >> 4) % len(_READER_LOCKS)]


def _keeps_reader(method):
    """Make a method that reads frames keep the reader it opens.

    While the method runs, what it calls to learn about the video (the shape, the
    number of frames) leaves the reader open for the frames that are read next,
    instead of closing it as `_closes_new_reader` otherwise would. That also holds
    for a metadata read under way on another thread: the reader it opened is now
    used for frames, so it is kept.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        owner = self._reader_owner()
        with _reader_lock(owner):
            owner._reader_holds += 1
            owner._close_reader_when_idle = False
        try:
            return method(self, *args, **kwargs)
        finally:
            with _reader_lock(owner):
                owner._reader_holds -= 1

    return wrapper


def _closes_new_reader(method):
    """Make a method that reads metadata close the reader it had to open.

    A kept-open reader (a decoder with its own threads and buffers, or an open
    file) is only worth its memory while frames are read. So when the method opens
    one just to answer a question about the video, it is closed again once no read
    of the backend is under way any more. A reader that was open before the call
    is left open, as is one that frames were read with in the meantime, on this
    thread or another (see `_keeps_reader`), and one that is slow to open again
    (see `VideoBackend._reopens_cheaply`).

    The bookkeeping is locked, so a reader is never closed while another thread
    is in a frame or metadata read of the same backend. The reader itself is no
    safer than before: threads that read frames from one backend at the same
    time share it.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        owner = self._reader_owner()
        with _reader_lock(owner):
            if owner._reader_holds == 0 and owner._open_reader is None:
                owner._close_reader_when_idle = owner._reopens_cheaply()
            owner._reader_holds += 1
        try:
            return method(self, *args, **kwargs)
        finally:
            with _reader_lock(owner):
                owner._reader_holds -= 1
                if owner._reader_holds == 0 and owner._close_reader_when_idle:
                    owner._close_reader_when_idle = False
                    owner._close_reader()

    return wrapper


@attrs.define
class VideoBackend:
    """Base class for video backends.

    This class is not meant to be used directly. Instead, use the `from_filename`
    constructor to create a backend instance.

    Attributes:
        filename: Path to video file(s).
        grayscale: Whether to force grayscale. If None, autodetect on first frame load.
        keep_open: Whether to keep the video reader open between calls to read frames.
            If False, will close the reader after each call. If True (the default), it
            will keep the reader open and cache it for subsequent calls which may
            enhance the performance of reading multiple frames.
        fps: Frames per second of the video. For MediaVideo, this is read from container
            metadata. For other backends (ImageVideo, HDF5Video, TiffVideo), this must
            be set explicitly or will be None.
    """

    filename: str | Path | list[str] | list[Path] = attrs.field(
        repr=lambda value: repr(_remote._redact_names(value))
    )
    grayscale: bool | None = None
    keep_open: bool = True
    _cached_shape: tuple[int, int, int, int] | None = None
    _open_reader: object | None = None
    _fps: float | None = None
    # How many frame and metadata reads are under way, on any thread, and whether
    # to close the reader when the last of them ends: set by a metadata read that
    # starts with no reader open, cleared by a frame read (see `_closes_new_reader`).
    _reader_holds: int = attrs.field(default=0, init=False, repr=False, eq=False)
    _close_reader_when_idle: bool = attrs.field(
        default=False, init=False, repr=False, eq=False
    )

    @property
    def fps(self) -> float | None:
        """Frames per second of the video.

        Returns:
            The FPS if known, or None if unavailable/unknown.

        Notes:
            For MediaVideo, this is read from container metadata.
            For ImageVideo, HDF5Video, and TiffVideo, this must be set explicitly
            or inherited from source_video.
        """
        return self._fps

    @fps.setter
    def fps(self, value: float | None) -> None:
        """Set the FPS.

        Args:
            value: Frames per second. Must be positive if not None.

        Raises:
            ValueError: If value is not positive.
        """
        if value is not None and value <= 0:
            raise ValueError(f"FPS must be positive, got {value}")
        self._fps = value

    def __getstate__(self) -> dict:
        """Return state for pickling/deepcopy, dropping the open reader handle.

        The cached ``_open_reader`` (e.g. an ``h5py.File`` or video container) is
        not picklable and is reopened lazily on next access, so it is excluded.
        """
        import attr

        state = {a.name: getattr(self, a.name) for a in attr.fields(type(self))}
        state["_open_reader"] = None
        state["_reader_holds"] = 0
        state["_close_reader_when_idle"] = False
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state from pickling/deepcopy, also of an earlier version."""
        _restore_fields(self, state)

    def close(self) -> None:
        """Release the cached open reader handle, if any.

        Closes (``.close()``) or releases (``.release()`` for an OpenCV
        ``VideoCapture``) the cached ``_open_reader`` and drops the reference so
        a long-lived backend does not leak the underlying file/container handle.
        The reader is lazily reopened on the next read, so this is safe to call
        between reads. A no-op when nothing is cached. Subclasses that hold
        additional handles (e.g. :class:`HDF5Video`'s URL file-like) override
        this and call ``super().close()``.
        """
        self._close_reader()

    def _reader_owner(self) -> VideoBackend:
        """Return the backend whose reader this one reads frames with (itself)."""
        return self

    def _reopens_cheaply(self) -> bool:
        """Whether a reader opened for a metadata read is closed again after it.

        Subclasses say no when opening the reader a second time, for the frames
        that are usually read next, costs more than keeping it open.
        """
        return True

    def _close_reader(self) -> None:
        """Close the cached open reader, if any, and nothing else."""
        reader = self._open_reader
        self._open_reader = None
        if reader is None:
            return
        # Every real reader is an h5py.File / imageio reader (``.close()``) or an
        # OpenCV VideoCapture (``.release()``); the None case is purely defensive.
        closer = getattr(reader, "close", None) or getattr(reader, "release", None)
        if closer is None:  # pragma: no cover - defensive: reader always closeable
            return
        try:
            closer()
        except Exception:  # pragma: no cover - defensive: close should not raise
            pass

    @classmethod
    @_remote._redacting_errors()
    def from_filename(
        cls,
        filename: str | list[str],
        dataset: str | None = None,
        grayscale: bool | None = None,
        keep_open: bool = True,
        url_headers: dict[str, str] | None = None,
        url_stream_mode: str = "blockcache",
        **kwargs,
    ) -> "VideoBackend":
        """Create a VideoBackend from a filename.

        Args:
            filename: Path to video file(s).
            dataset: Name of dataset in HDF5 file.
            grayscale: Whether to force grayscale. If None, autodetect on first frame
                load.
            keep_open: Whether to keep the video reader open between calls to read
                frames. If False, will close the reader after each call. If True (the
                default), it will keep the reader open and cache it for subsequent calls
                which may enhance the performance of reading multiple frames.
            url_headers: HTTP headers forwarded to the remote backend when
                ``filename`` is a URL (HDF5Video only). Set at construction so the
                metadata probe is authenticated; ignored for local files and other
                backends.
            url_stream_mode: Remote streaming strategy for a URL-backed HDF5Video
                (one of ``"blockcache"``/``"cache"``/``"filecache"``/``"download"``).
                Ignored for local files and other backends.
            **kwargs: Additional backend-specific arguments. These are filtered to only
                include parameters that are valid for the specific backend being
                created:
                - For ImageVideo: plugin (str): Image plugin to use. One of "opencv"
                  or "imageio". Also accepts aliases (case-insensitive).
                  If None, uses global default if set, otherwise auto-detects.
                - For MediaVideo: plugin (str): Video plugin to use. One of "opencv",
                  "FFMPEG", or "pyav". Also accepts aliases (case-insensitive).
                  If None, uses global default if set, otherwise auto-detects.
                  frame_timestamps (str): When to read the timestamp of every frame.
                  One of "auto", "scan" or "off". If None, uses the default set with
                  `set_default_frame_timestamps`, otherwise "auto".
                - For TiffVideo: format (str): Layout of the stack. One of
                  "multi_page", "THW", "HWT", "THWC" or "CHWT". If None, detected
                  from the pages and shape of the file, which cannot tell "THW" from
                  "HWT" when the frames are not square.
                - For HDF5Video: input_format (str), frame_map (dict),
                  source_filename (str),
                  source_inds (np.ndarray), image_format (str). See HDF5Video for
                  details.

        Returns:
            VideoBackend subclass instance.
        """
        if isinstance(filename, Path):
            filename = filename.as_posix()

        is_url = type(filename) is str and _remote._is_url(filename)

        if is_url:
            from sleap_io.io._gdrive import _is_gdrive_url

            if _is_gdrive_url(filename):
                # Drive download URLs carry no extension and Drive rejects the
                # range/HEAD requests video decoding relies on, so streaming a
                # Drive video is not supported. Drive *labels* (.slp) loading is
                # supported via load_slp/load_file.
                raise NotImplementedError(
                    "Loading videos directly from Google Drive URLs is not "
                    "supported (Drive download links carry no file extension and "
                    "reject the range requests video decoding needs). Download "
                    "the video file first, or load Drive .slp label files with "
                    f"load_slp/load_file. (URL: {_remote._redact_url(filename)})"
                )

        # Skip local-filesystem dir detection for URLs (``Path.is_dir`` on a URL
        # is meaningless and would just return False, but avoid the syscall).
        if type(filename) is str and not is_url and Path(filename).is_dir():
            filename = ImageVideo.find_images(filename)

        # Match extensions against the URL *path* (query/fragment stripped) for
        # URLs, and the lowercased filename otherwise.
        ext_token = _extension_token(filename) if type(filename) is str else ""

        if type(filename) is list:
            filename = [Path(f).as_posix() for f in filename]
            return ImageVideo(
                filename, grayscale=grayscale, **_get_valid_kwargs(ImageVideo, kwargs)
            )
        elif ext_token.endswith(("tif", "tiff")):
            tiff_kwargs = _get_valid_kwargs(TiffVideo, kwargs)
            if tiff_kwargs.get("format") is not None:
                # The caller knows the layout, which the shape alone may not tell.
                if tiff_kwargs["format"] not in TiffVideo.FORMATS:
                    raise ValueError(
                        f"TIFF format must be one of {TiffVideo.FORMATS}, got "
                        f"{tiff_kwargs['format']!r}."
                    )
                format_type, metadata = "explicit", {}
            else:
                # Detect TIFF format
                format_type, metadata = TiffVideo.detect_format(filename)

            if format_type in ("explicit", "multi_page", "rank3_video", "rank4_video"):
                # Use TiffVideo for multi-page or multi-dimensional TIFFs
                # Add format if detected
                if format_type in ("rank3_video", "rank4_video"):
                    tiff_kwargs["format"] = metadata.get("format")
                return TiffVideo(
                    filename,
                    grayscale=grayscale,
                    keep_open=keep_open,
                    **tiff_kwargs,
                )
            else:
                # Single-page TIFF, treat as regular image
                return ImageVideo(
                    [filename],
                    grayscale=grayscale,
                    **_get_valid_kwargs(ImageVideo, kwargs),
                )
        elif ext_token.endswith(tuple(ext.lower() for ext in ImageVideo.EXTS)):
            return ImageVideo(
                [filename], grayscale=grayscale, **_get_valid_kwargs(ImageVideo, kwargs)
            )
        elif ext_token.endswith(".seq"):
            from sleap_io.io.seq import SeqVideo

            return SeqVideo(
                filename,
                grayscale=grayscale,
                keep_open=keep_open,
                **_get_valid_kwargs(SeqVideo, kwargs),
            )
        elif ext_token.endswith(tuple(ext.lower() for ext in MediaVideo.EXTS)):
            media_kwargs = _get_valid_kwargs(MediaVideo, kwargs)
            if is_url:
                # Remote media videos are read via pyav (imageio's pyav plugin
                # forwards http(s) URIs to ``av.open`` natively). Enforce the
                # documented contract that only http/https URLs are supported:
                # cloud schemes (s3/gs/gcs/az/abfs) are recognized as remote by
                # ``_is_url`` but are not safe to hand to ``av.open``, so reject
                # them cleanly here rather than letting the raw URL reach the
                # decoder.
                scheme = urllib.parse.urlparse(filename).scheme.lower()
                if scheme not in ("http", "https"):
                    raise NotImplementedError(
                        "Remote video loading only supports http/https URLs; "
                        f"got scheme '{scheme}' for "
                        f"{_remote._redact_url(filename)}. Download the file "
                        "locally first."
                    )
                # Remote media video is decoded by handing the raw URL to
                # ``av.open`` (via imageio's pyav plugin), which has no hook for
                # forwarding HTTP request headers or selecting an fsspec stream
                # mode. Auth/streaming kwargs that work for remote .slp/.pkg.slp
                # (HDF5Video) therefore cannot be honored here. Rather than
                # silently drop them and return an unauthenticated backend,
                # reject them with an actionable error. ``url_headers`` /
                # ``url_stream_mode`` are the explicit ``from_filename``
                # parameters; ``headers`` / ``stream_mode`` arrive via
                # ``**kwargs`` (e.g. from ``load_video(url, headers=...)``).
                if (
                    url_headers is not None
                    or url_stream_mode != "blockcache"
                    or kwargs.get("headers") is not None
                    or kwargs.get("stream_mode") not in (None, "auto")
                ):
                    raise ValueError(
                        "Remote media video cannot be authenticated with "
                        "'headers'/'url_headers' or configured with a stream "
                        "mode: it is decoded by handing the URL directly to "
                        "FFmpeg (via pyav), which does not support custom HTTP "
                        "headers or fsspec streaming. Use a pre-signed URL that "
                        "embeds credentials in the query string, or download "
                        "the file locally first. (These options do work for "
                        "remote .slp/.pkg.slp labels.) (URL: "
                        f"{_remote._redact_url(filename)})"
                    )
                # Default to pyav when the caller did not request a specific
                # plugin, and require the ``av`` package up front for a clear
                # error.
                if media_kwargs.get("plugin") is None:
                    media_kwargs["plugin"] = "pyav"
                if (
                    normalize_plugin_name(media_kwargs["plugin"]) == "pyav"
                    and not _is_pyav_available()
                ):
                    # Defensive: ``av`` is required for remote loading and is
                    # always present in the test/CI environment, so this guard
                    # only fires for an install lacking the ``[pyav]`` extra.
                    raise ImportError(  # pragma: no cover
                        "Loading videos from URLs requires the 'av' package "
                        "(pyav). Install with: pip install 'sleap-io[pyav]'. "
                        f"(URL: {_remote._redact_url(filename)})"
                    )
            return MediaVideo(
                filename,
                grayscale=grayscale,
                keep_open=keep_open,
                **media_kwargs,
            )
        elif ext_token.endswith(tuple(ext.lower() for ext in HDF5Video.EXTS)):
            # Pass ``url_headers`` / ``url_stream_mode`` explicitly (not via
            # ``_get_valid_kwargs``, which keys on the underscored field *name*
            # and would drop the alias) so the construction-time probe in
            # ``HDF5Video.__attrs_post_init__`` is authenticated for remote URLs.
            return HDF5Video(
                filename,
                dataset=dataset,
                grayscale=grayscale,
                keep_open=keep_open,
                url_headers=url_headers,
                url_stream_mode=url_stream_mode,
                **_get_valid_kwargs(HDF5Video, kwargs),
            )
        else:
            raise ValueError(f"Unknown video file type: {filename}")

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single frame from the video. Must be implemented in subclasses."""
        raise NotImplementedError

    def _read_frames(self, frame_inds: list) -> np.ndarray:
        """Read a list of frames from the video."""
        return np.stack([self.get_frame(i) for i in frame_inds], axis=0)

    @_remote._redacting_errors()
    @_closes_new_reader
    def read_test_frame(self) -> np.ndarray:
        """Read a single frame from the video to test for grayscale.

        Note:
            This reads the frame at index 0. This may not be appropriate if the first
            frame is not available in a given backend.
        """
        return self._read_frame(0)

    @_closes_new_reader
    def detect_grayscale(self, test_img: np.ndarray | None = None) -> bool:
        """Detect whether the video is grayscale.

        This works by reading in a test frame and comparing the first and last channel
        for equality. It may fail in cases where, due to compression, the first and
        last channels are not exactly the same.

        Args:
            test_img: Optional test image to use. If not provided, a test image will be
                loaded via the `read_test_frame` method.

        Returns:
            Whether the video is grayscale. This value is also cached in the `grayscale`
            attribute of the class.
        """
        if test_img is None:
            test_img = self.read_test_frame()
        is_grayscale = np.array_equal(test_img[..., 0], test_img[..., -1])
        self.grayscale = is_grayscale
        return is_grayscale

    @property
    def num_frames(self) -> int:
        """Number of frames in the video. Must be implemented in subclasses."""
        raise NotImplementedError

    @property
    @_closes_new_reader
    def img_shape(self) -> tuple[int, int, int]:
        """Shape of a single frame in the video."""
        test_img = self.read_test_frame()
        height, width, channels = test_img.shape
        if self.grayscale is None:
            self.detect_grayscale(test_img)
        if self.grayscale is False:
            channels = 3
        elif self.grayscale is True:
            channels = 1
        return int(height), int(width), int(channels)

    @property
    @_remote._redacting_errors()
    def shape(self) -> tuple[int, int, int, int]:
        """Shape of the video as a tuple of `(frames, height, width, channels)`.

        On first call, this will defer to `num_frames` and `img_shape` to determine the
        full shape. This call may be expensive for some subclasses, so the result is
        cached and returned on subsequent calls.

        If the video reader has to be opened for this (to read a frame, say), it is
        closed again afterwards, unless it was open before, frames are being read,
        or the video is at a URL (where opening it again means fetching it again).
        """
        if self._cached_shape is not None:
            return self._cached_shape
        return self._read_shape()

    @_closes_new_reader
    def _read_shape(self) -> tuple[int, int, int, int]:
        """Work out the shape of the video and cache it."""
        shape = (self.num_frames,) + self.img_shape
        self._cached_shape = shape
        return shape

    @property
    def frames(self) -> int:
        """Number of frames in the video."""
        return self.shape[0]

    def __len__(self) -> int:
        """Return number of frames in the video."""
        return self.shape[0]

    def has_frame(self, frame_idx: int) -> bool:
        """Check if a frame index is contained in the video.

        Args:
            frame_idx: Index of frame to check.

        Returns:
            `True` if the index is contained in the video, otherwise `False`.
        """
        return frame_idx < len(self)

    def _read_frame_reduced(self, frame_idx: int, downscale: int) -> np.ndarray:
        """Read a single frame decoded at reduced size, if the backend supports it.

        Backends that cannot decode at reduced size return the full frame. Override
        in subclasses that can.

        Args:
            frame_idx: Index of frame to read.
            downscale: Requested downscale factor (2, 4 or 8).

        Returns:
            The frame as a numpy array of shape `(height, width, channels)`, either
            at reduced size or at full size.
        """
        return self._read_frame(frame_idx)

    @_remote._redacting_errors()
    def get_frame_size(self, frame_idx: int) -> tuple[int, int]:
        """Return the stored `(height, width)` of a single frame without decoding it.

        The base implementation returns the (cached) video shape. Backends whose
        frames can differ in size (e.g., `ImageVideo`) read it from the file header.

        Args:
            frame_idx: Index of frame to query.

        Returns:
            The full-resolution `(height, width)` of the frame.

        Raises:
            IndexError: If the frame index is out of range.
        """
        if not self.has_frame(frame_idx):
            raise IndexError(f"Frame index {frame_idx} out of range.")
        _, height, width, _ = self.shape
        return int(height), int(width)

    @_remote._redacting_errors()
    @_keeps_reader
    def get_frame(self, frame_idx: int, downscale: int = 1) -> np.ndarray:
        """Read a single frame from the video.

        Args:
            frame_idx: Index of frame to read.
            downscale: Optional downscale factor (1, 2, 4 or 8). When greater than 1,
                backends that support it decode the frame at reduced size inside the
                decoder (currently JPEG files in `ImageVideo`, via libjpeg DCT
                scaling), giving a frame of `ceil(height / downscale)` by
                `ceil(width / downscale)`. Backends or formats that cannot do this
                (PNG, TIFF, BMP, media videos, HDF5, crops, ...) return the full
                frame, so infer the scale you got from the returned shape. The
                default of 1 always reads the full frame.

        Returns:
            Frame as a numpy array of shape `(height, width, channels)` where the
            `channels` dimension is 1 for grayscale videos and 3 for color videos.

        Raises:
            IndexError: If the frame index is out of range.
            ValueError: If `downscale` is not one of 1, 2, 4 or 8.

        Notes:
            If the `grayscale` attribute is set to `True`, the `channels` dimension will
            be reduced to 1 if an RGB frame is loaded from the backend.

            If the `grayscale` attribute is set to `None`, the `grayscale` attribute
            will be automatically set based on the first frame read.

        See also: `get_frames`, `get_frame_size`
        """
        if downscale not in (1, 2, 4, 8):
            raise ValueError(f"downscale must be 1, 2, 4 or 8, got {downscale!r}.")
        downscale = int(downscale)

        if not self.has_frame(frame_idx):
            raise IndexError(f"Frame index {frame_idx} out of range.")

        if downscale == 1:
            img = self._read_frame(frame_idx)
        else:
            img = self._read_frame_reduced(frame_idx, downscale)

        if self.grayscale is None:
            self.detect_grayscale(img)

        if self.grayscale:
            img = _to_single_channel(img)

        return img

    @_remote._redacting_errors()
    @_keeps_reader
    def get_frames(self, frame_inds: list[int]) -> np.ndarray:
        """Read a list of frames from the video.

        Depending on the backend implementation, this may be faster than reading frames
        individually using `get_frame`.

        Args:
            frame_inds: List of frame indices to read.

        Returns:
            Frames as a numpy array of shape `(frames, height, width, channels)` where
            `channels` dimension is 1 for grayscale videos and 3 for color videos.

        Notes:
            If the `grayscale` attribute is set to `True`, the `channels` dimension will
            be reduced to 1 if an RGB frame is loaded from the backend.

            If the `grayscale` attribute is set to `None`, the `grayscale` attribute
            will be automatically set based on the first frame read.

        See also: `get_frame`
        """
        imgs = self._read_frames(frame_inds)

        if self.grayscale is None:
            self.detect_grayscale(imgs[0])

        if self.grayscale:
            imgs = _to_single_channel(imgs)

        return imgs

    def _check_frame_inds(self, frame_inds: list) -> None:
        """Raise if any of `frame_inds` is not a frame of the video.

        No frame is read, unless the backend needs to in order to count them.

        Args:
            frame_inds: Frame indices to check.

        Raises:
            IndexError: If any index is negative, or past the last frame when the
                number of frames is known exactly.
        """
        n_frames = self._exact_num_frames()
        for frame_idx in frame_inds:
            if frame_idx < 0 or (n_frames is not None and frame_idx >= n_frames):
                raise IndexError(f"Frame index {frame_idx} out of range.")

    def _exact_num_frames(self) -> int | None:
        """Return the number of frames, or None if it can only be estimated."""
        if self._cached_shape is not None:
            return self._cached_shape[0]
        return self.num_frames

    def read_batch(self, frame_inds) -> np.ndarray:
        """Read a batch of frames into a newly allocated `(N, H, W, C)` array.

        Convenience alias for :meth:`get_frames` matching :meth:`read_batch_into`.
        """
        return self.get_frames(list(frame_inds))

    @_remote._redacting_errors()
    @_keeps_reader
    def read_batch_into(self, frame_inds, out: np.ndarray) -> np.ndarray:
        """Read `frame_inds` into a preallocated `(>=N, H, W, C)` array `out`.

        Subclasses (such as :class:`MediaVideo` with ``plugin="pyav"``) override
        this to decode directly into ``out`` without per-batch allocations.

        Args:
            frame_inds: Sequence of frame indices to read.
            out: Preallocated writable numpy array of shape ``(>=N, H, W, C)``.

        Returns:
            Zero-copy view ``out[:len(frame_inds)]`` populated with the frames.

        Raises:
            IndexError: If any index is negative or not a frame of the video, before
                anything is written to ``out``.
            TypeError: If the dtype of ``out`` cannot hold every value of the frames'
                dtype (such as 16-bit frames and a ``uint8`` array), before anything
                is written to ``out``.
        """
        inds = list(frame_inds)
        n = len(inds)
        if not isinstance(out, np.ndarray):
            raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}.")
        if out.ndim != 4:
            raise ValueError(f"out must be 4D (N, H, W, C), got shape {out.shape}.")
        if out.shape[0] < n:
            raise ValueError(
                f"out batch dimension {out.shape[0]} is smaller than "
                f"requested {n} frames."
            )
        if n == 0:
            return out[:0]
        self._check_frame_inds(inds)

        imgs = self.get_frames(inds)
        if out.shape[1:] != imgs.shape[1:]:
            raise ValueError(
                f"out frame shape {out.shape[1:]} does not match "
                f"video shape {imgs.shape[1:]}."
            )
        _check_out_dtype(imgs.dtype, out)
        np.copyto(out[:n], imgs)
        return out[:n]

    @_keeps_reader
    def __getitem__(self, ind: int | list[int] | slice) -> np.ndarray:
        """Return a single frame or a list of frames from the video.

        Args:
            ind: Index or list of indices of frames to read.

        Returns:
            Frame or frames as a numpy array of shape `(height, width, channels)` if a
            scalar index is provided, or `(frames, height, width, channels)` if a list
            of indices is provided.

        See also: get_frame, get_frames
        """
        if np.isscalar(ind):
            return self.get_frame(ind)
        else:
            if type(ind) is slice:
                start = (ind.start or 0) % len(self)
                stop = ind.stop or len(self)
                if stop < 0:
                    stop = len(self) + stop
                step = ind.step or 1
                ind = range(start, stop, step)
            return self.get_frames(ind)


@attrs.define
class MediaVideo(VideoBackend):
    """Video backend for reading videos stored as common media files.

    This backend supports reading through FFMPEG (the default), pyav, or OpenCV. Here
    are their trade-offs:

        - "opencv": Fastest video reader, but only supports a limited number of codecs
            and may not be able to read some videos. It requires `opencv-python` to be
            installed. It is the fastest because it uses the OpenCV C++ library to read
            videos, but is limited by the version of FFMPEG that was linked into it at
            build time as well as the OpenCV version used.
        - "FFMPEG": Slowest, but most reliable. This is the default backend. It requires
            `imageio-ffmpeg` and a `ffmpeg` executable on the system path (which can be
            installed via conda). The `imageio` plugin for FFMPEG reads frames into raw
            bytes which are communicated to Python through STDOUT on a subprocess pipe,
            which can be slow. However, it is the most reliable and feature-complete. If
            you install the conda-forge version of ffmpeg, it will be compiled with
            support for many codecs, including GPU-accelerated codecs like NVDEC for
            H264 and others.
        - "pyav": Supports most codecs that FFMPEG does, but not as complete or reliable
            of an implementation in `imageio` as FFMPEG for some video types. It is
            faster than FFMPEG because it uses the `av` package to read frames directly
            into numpy arrays in memory without the need for a subprocess pipe. These
            are Python bindings for the C library libav, which is the same library that
            FFMPEG uses under the hood.

    Attributes:
        filename: Path to video file.
        grayscale: Whether to force grayscale. If None, autodetect on first frame load.
        keep_open: Whether to keep the video reader open between calls to read frames.
            If False, will close the reader after each call. If True (the default), it
            will keep the reader open and cache it for subsequent calls which may
            enhance the performance of reading multiple frames.
        plugin: Video plugin to use. One of "opencv", "FFMPEG", or "pyav". If `None`,
            will use the first available plugin in the order listed above, except
            that a video whose codec is in `PYAV_PREFERRED_CODECS` (AV1) is read with
            "pyav" whenever it is installed: OpenCV's wheels decode AV1 slowly on
            Windows and, before opencv-python 4.14.0.94, not at all on Linux, and
            the FFMPEG plugin is slow at random access. A plugin passed here or set
            with `set_default_video_plugin` always wins. "pyav" is the fastest
            plugin for reading frames in order, but it is opt-in: pass
            `plugin="pyav"` or call `set_default_video_plugin("pyav")`.
        frame_timestamps: When to read the timestamp of every frame, to find
            frames exactly in videos whose frames are not evenly spaced in time
            (variable frame rate); needs pyav. `"auto"` (the default) reads them
            from the index of MP4 and MOV files whose header does not show
            evenly spaced frames, which takes milliseconds. `"scan"` also reads
            them for MKV and WebM, which have no such index: the header of every
            frame is read (about 1% of a large file, about 2 s per hour of video
            on an SSD), which also makes their frame counts exact. `"off"` never
            reads them: frames are found from the frame rate. If `None`, uses the
            default set with `set_default_frame_timestamps`, else `"auto"`.
        decoder_threads: Number of threads the video is decoded with by the
            "opencv" and "pyav" plugins (the "FFMPEG" plugin ignores it). 0 lets the
            decoder choose: one per CPU core, up to 16. If `None` (the default),
            uses the default set with `set_default_decoder_threads` at the time the
            reader is opened, else leaves it to the library, which also chooses by
            itself. Fewer threads take less memory per open video and decode more
            slowly. A change takes effect when the reader is next opened. This
            belongs to the backend: a `Video` that is closed and opened again
            gets a new backend, which uses the default.
    """

    plugin: str = attrs.field()
    frame_timestamps: str | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.in_(FRAME_TIMESTAMP_MODES)
        ),
    )
    decoder_threads: int | None = attrs.field(
        default=None, converter=_check_decoder_threads
    )
    # Whether `frame_timestamps` was chosen for this video (not the default), so that
    # `Video` keeps it when it opens the video again.
    _frame_timestamps_chosen: bool = attrs.field(
        default=False, init=False, repr=False, eq=False
    )
    _frame_ts: _FrameTimestamps | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )
    _frame_ts_checked: bool = attrs.field(
        default=False, init=False, repr=False, eq=False
    )
    # The number of frames, or -1 if it can only be estimated (see `_exact_num_frames`).
    _cached_num_frames: int | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )
    # Set when the times OpenCV reports turn out not to be those of the frames.
    _opencv_in_order: bool = attrs.field(
        default=False, init=False, repr=False, eq=False
    )
    # The default number of decoder threads in use when the backend was pickled,
    # and the process that pickled it, as `(pid, n)`. Not part of `decoder_threads`,
    # so that a copy still equals the original and follows the default here.
    _pickled_decoder_threads: tuple[int, int] | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )
    # What `num_frames` found, kept because finding it can open the video.
    _num_frames: int | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )

    @plugin.validator
    def _validate_plugin(self, attribute, value):
        # Normalize the plugin name
        normalized = normalize_plugin_name(value)
        # Update the actual value to the normalized version
        object.__setattr__(self, attribute.name, normalized)

    EXTS = ("mp4", "avi", "mov", "mj2", "mkv")

    def __attrs_post_init__(self) -> None:
        """Settle `frame_timestamps`, so a later change of default does not alter it."""
        self._frame_timestamps_chosen = self.frame_timestamps is not None
        self.frame_timestamps = _resolve_frame_timestamps(self.frame_timestamps)

    def __getstate__(self) -> dict:
        """Return state for pickling/deepcopy, with the default decoder threads.

        The process-wide default of `decoder_threads` may differ where the video is
        unpickled (a worker process starts without it), so the one in use here goes
        with the video, for processes other than this one (see `_decoder_threads`).
        """
        state = super(MediaVideo, self).__getstate__()
        if _default_decoder_threads is not None:
            state["_pickled_decoder_threads"] = (os.getpid(), _default_decoder_threads)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state from pickling/deepcopy, also of an earlier version."""
        super(MediaVideo, self).__setstate__(state)
        if "_frame_timestamps_chosen" not in state:
            self._frame_timestamps_chosen = self.frame_timestamps not in (None, "auto")
        self.frame_timestamps = _resolve_frame_timestamps(self.frame_timestamps)

    def _timestamps(self) -> _FrameTimestamps | None:
        """Timestamps of every frame, if `frame_timestamps` calls for them.

        Read once per backend (and cached per file) when pyav is installed, for
        the "opencv" and "pyav" plugins. The "FFMPEG" plugin resamples variable
        frame rate video to a constant one, so its frames do not correspond to
        these timestamps.
        """
        if not self._frame_ts_checked:
            self._frame_ts = (
                _frame_timestamps(self.filename, mode=self.frame_timestamps)
                if self.plugin in ("opencv", "pyav")
                else None
            )
            self._frame_ts_checked = True
        return self._frame_ts

    def _reopens_cheaply(self) -> bool:
        """Whether the video is a local file, which takes milliseconds to open.

        A video at a URL is fetched again each time it is opened, so its reader
        is kept after a metadata read. Close it with `close` when it is not needed.
        """
        return not _remote._is_url(self.filename)

    def _decoder_threads(self) -> int | None:
        """Number of threads to decode with, or None to leave it to the library.

        The number chosen for this backend, else the default of this process, else
        the default that came with the backend from the process that pickled it.
        """
        if self.decoder_threads is not None:
            return self.decoder_threads
        if _default_decoder_threads is not None:
            return _default_decoder_threads
        pickled = self._pickled_decoder_threads
        if pickled is not None and pickled[0] != os.getpid():
            return pickled[1]
        return None

    def _imopen(self):
        """Open the video with imageio, passing the pyav plugin the timestamps."""
        reader = iio.imopen(self.filename, "r", plugin=self._imageio_plugin)
        if self.plugin == "pyav":
            reader._timestamps_cache = self._timestamps()
            n_threads = self._decoder_threads()
            if n_threads is not None:
                # Only possible before the first frame is decoded.
                reader._video_stream.codec_context.thread_count = n_threads
        return reader

    def _open_capture(self) -> cv2.VideoCapture:
        """Open the video with OpenCV, with the chosen number of decoder threads."""
        n_threads = self._decoder_threads()
        if n_threads is not None and not hasattr(cv2, "CAP_PROP_N_THREADS"):
            warnings.warn(
                "This version of OpenCV cannot set the number of decoder threads "
                "(it has no CAP_PROP_N_THREADS), so `decoder_threads` is ignored by "
                "the opencv plugin. Update opencv-python, or use the pyav plugin."
            )
            n_threads = None
        if n_threads is None:
            return cv2.VideoCapture(self.filename)
        # The thread count can only be given when the capture is opened.
        capture = cv2.VideoCapture(
            self.filename, cv2.CAP_ANY, [cv2.CAP_PROP_N_THREADS, n_threads]
        )
        if capture.isOpened():
            return capture
        # Only OpenCV's FFmpeg backend takes a thread count: let it try the others.
        capture.release()
        return cv2.VideoCapture(self.filename)

    @plugin.default
    def _default_plugin(self) -> str:
        # Check global default first
        if _default_video_plugin is not None:
            # Warn if preferred plugin not available
            if not _AVAILABLE_VIDEO_BACKENDS.get(_default_video_plugin, False):
                import warnings

                available = get_available_video_backends()
                install_cmd = get_installation_instructions(_default_video_plugin)
                warnings.warn(
                    f"Preferred video plugin '{_default_video_plugin}' is not "
                    f"available. Available plugins: {available}\n"
                    f"Install with: {install_cmd}"
                )
                # Fall through to auto-detection
            else:
                return _default_video_plugin

        # Auto-detect based on what's available. pyav is opt-in (apart from the
        # codecs OpenCV reads badly): it is faster at reading frames in order, but
        # OpenCV stays the default so that existing pipelines read the same pixels
        # and frame counts as before.
        if (
            not _remote._is_url(self.filename)
            and _probe_video_codec(self.filename) in PYAV_PREFERRED_CODECS
        ):
            return "pyav"
        if "cv2" in sys.modules:
            return "opencv"
        elif "imageio_ffmpeg" in sys.modules:
            return "FFMPEG"
        elif "av" in sys.modules:
            return "pyav"
        else:
            # Enhanced error message with installation instructions
            raise ImportError(
                "No video backend plugins are available.\n\n"
                "The bundled imageio-ffmpeg should be available by default.\n"
                "If you see this error, try reinstalling sleap-io:\n"
                "  pip install --force-reinstall sleap-io\n\n"
                "Alternative backends:\n"
                "  opencv (fastest):  pip install sleap-io[opencv]\n"
                "  pyav (balanced):   pip install sleap-io[pyav]\n\n"
                "For more information, see: https://io.sleap.ai"
            )

    @property
    def _imageio_read_kwargs(self) -> dict:
        """Keyword arguments for imageio's `read` with the current plugin.

        pyav otherwise decodes H.264/HEVC on a single thread (FFmpeg's slice
        threading, which most camera streams cannot use). Frame threading reads
        them 3-5x faster with seeks no slower. libdav1d (AV1) threads by itself.
        """
        return {"thread_type": "AUTO"} if self.plugin == "pyav" else {}

    @property
    def _imageio_plugin(self) -> str | type:
        """The plugin to open the video with in imageio.

        "pyav" is opened with `_PyAVPlugin`, which fixes imageio's seek near the end
        of a video. Without pyav installed, imageio reports the missing package.
        """
        if self.plugin == "pyav" and "av" in sys.modules:
            return _PyAVPlugin
        return self.plugin

    @property
    @_remote._redacting_errors()
    def reader(self) -> object:
        """Return the reader object for the video, caching if necessary."""
        if self.keep_open:
            if self._open_reader is None:
                if self.plugin == "opencv":
                    self._open_reader = self._open_capture()
                elif self.plugin == "pyav" or self.plugin == "FFMPEG":
                    self._open_reader = self._imopen()
            return self._open_reader
        else:
            if self.plugin == "opencv":
                return self._open_capture()
            elif self.plugin == "pyav" or self.plugin == "FFMPEG":
                return self._imopen()

    @property
    @_remote._redacting_errors()
    def num_frames(self) -> int:
        """Number of frames in the video.

        For videos whose header has no frame count (MKV) or whose frames may not
        be evenly spaced in time, this is the number of timestamps in the file when
        pyav is installed, which reading every frame confirms. Otherwise it is the
        count in the header, or an estimate from the duration and frame rate.

        It is found once and kept. A reader opened to find it is closed again,
        unless it was open before or frames are being read.
        """
        if self._num_frames is None:
            self._num_frames = self._read_num_frames()
        return self._num_frames

    @_closes_new_reader
    def _read_num_frames(self) -> int:
        """Find the number of frames in the video (see `num_frames`)."""
        timestamps = self._timestamps()
        if timestamps is not None:
            return len(timestamps)
        if self.plugin == "opencv":
            reader, should_release = self._opencv_get_reader()
            try:
                if self._fps is None:
                    # While the video is open: `fps` would open it again.
                    fps = reader.get(cv2.CAP_PROP_FPS)
                    self._fps = fps if fps > 0 else None
                return int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                if should_release:
                    reader.release()
        if self.plugin == "pyav" and "av" in sys.modules:
            # Read the container header directly: imageio's `improps` reports 0
            # frames for containers without a frame count (MKV, WebM) and collects
            # garbage when it closes the container. A file pyav cannot open falls
            # through to imageio, which reports the error.
            try:
                n_frames = _num_frames_from_av_container(self.filename)
            except (av.FFmpegError, OSError, IndexError):
                n_frames = 0
            if n_frames > 0:
                return n_frames
        props = iio.improps(self.filename, plugin=self.plugin)
        n_frames = props.n_images
        if np.isinf(n_frames):
            # Note: This might be super slow for some videos, so maybe we should
            # defer evaluation of this or give the user control over it.
            if self.keep_open:
                n_frames = self.reader.legacy_get_reader().count_frames()
            else:
                with self._imopen() as reader:
                    n_frames = reader.legacy_get_reader().count_frames()
        return n_frames

    def _exact_num_frames(self) -> int | None:
        """Return the number of frames, or None if it can only be estimated.

        The count is kept, since finding it can open the file again.
        """
        if self._cached_num_frames is None:
            self._cached_num_frames = (
                super(MediaVideo, self)._exact_num_frames()
                if self._num_frames_is_exact()
                else -1
            )
        return None if self._cached_num_frames < 0 else self._cached_num_frames

    def _num_frames_is_exact(self) -> bool:
        """Whether `num_frames` is a count, not an estimate from the duration."""
        if self.plugin == "FFMPEG" or self._timestamps() is not None:
            return True
        if "av" in sys.modules:
            try:
                with av.open(self.filename) as container:
                    return container.streams.video[0].frames > 0
            except (av.FFmpegError, OSError, IndexError):
                pass
        return not _extension_token(self.filename).endswith("mkv")

    @property
    def fps(self) -> float | None:
        """Frames per second from video container metadata.

        Returns:
            The FPS from the video container, or None if it cannot be determined.

        Notes:
            This reads the FPS from the video file metadata using the appropriate
            method for the current plugin:
            - OpenCV: cv2.CAP_PROP_FPS
            - FFMPEG/pyav: imageio metadata

            For remote (URL) filenames the FPS is read directly from the pyav
            container via ``av.open(url)``. imageio's v2 FFMPEG reader (used for
            local files) requires the ``imageio-ffmpeg`` package and an ffmpeg
            executable, which are not guaranteed in a pyav-only install, whereas
            ``av`` is already required for remote loading.
        """
        # Return cached/explicit value if set
        if self._fps is not None:
            return self._fps
        return self._read_fps()

    @_closes_new_reader
    def _read_fps(self) -> float | None:
        """Read the frame rate from the video container and cache it (see `fps`)."""
        # Read from container metadata and cache the result so repeated access
        # is O(1). This matters most for the remote (URL) path: ``av.open`` over
        # http does not use Range requests, so each uncached read re-streams the
        # entire video. Public helpers such as ``Video.frame_to_seconds`` read
        # ``fps`` multiple times per call, which would otherwise re-download the
        # whole video each time. Container fps is immutable for a given file, and
        # the cache slot is cleared when the filename changes (see
        # ``Video.replace_filename``), so caching is safe.
        try:
            if self.plugin == "opencv":
                reader, should_release = self._opencv_get_reader()
                try:
                    fps = reader.get(cv2.CAP_PROP_FPS)
                finally:
                    if should_release:
                        reader.release()
                rate = fps if fps > 0 else None
            elif (self.plugin == "pyav" and "av" in sys.modules) or _remote._is_url(
                self.filename
            ):
                rate = _fps_from_av_container(self.filename)
            else:
                # Use imageio v2 API to get metadata (v3 improps doesn't include fps)
                import imageio.v2 as iio_v2

                reader = iio_v2.get_reader(self.filename, format="FFMPEG")
                meta = reader.get_meta_data()
                reader.close()
                fps = meta.get("fps")
                rate = float(fps) if fps is not None else None
        except Exception:
            return None
        self._fps = rate
        return rate

    @fps.setter
    def fps(self, value: float | None) -> None:
        """Set an explicit FPS override.

        Args:
            value: Frames per second. Must be positive if not None.

        Raises:
            ValueError: If value is not positive.

        Notes:
            Setting FPS on MediaVideo overrides the value from container metadata.
            This can be useful when the container metadata is incorrect or missing.
        """
        if value is not None and value <= 0:
            raise ValueError(f"FPS must be positive, got {value}")
        self._fps = value

    def _opencv_read(
        self, reader: cv2.VideoCapture, frame_idx: int
    ) -> tuple[cv2.VideoCapture, np.ndarray | None]:
        """Read one frame with an OpenCV capture, seeking to it if needed.

        OpenCV (seen with opencv-python 4.10, 4.12 and 5.0) cannot seek back to the
        frame of a one-frame video once it has read it. If a read after a seek fails,
        the frame is read from a new capture, which replaces `reader` (and the cached
        reader, if `keep_open` is True).

        Args:
            reader: The OpenCV capture to read with.
            frame_idx: Index of frame to read.

        Returns:
            A tuple of `(reader, img)`: the capture to keep reading with, and the frame
            in BGR order, or None if it could not be read.
        """
        timestamps = self._timestamps()
        if timestamps is not None:
            return self._opencv_read_by_timestamp(reader, frame_idx, timestamps)
        if reader.get(cv2.CAP_PROP_POS_FRAMES) == frame_idx:
            success, img = reader.read()
            return reader, (img if success else None)

        reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, img = reader.read()
        if not success:
            reader.release()
            reader = self._open_capture()
            if self.keep_open:
                self._open_reader = reader
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, img = reader.read()
        return reader, (img if success else None)

    def _opencv_read_by_timestamp(
        self,
        reader: cv2.VideoCapture,
        frame_idx: int,
        timestamps: _FrameTimestamps,
    ) -> tuple[cv2.VideoCapture, np.ndarray | None]:
        """Read one frame with OpenCV, finding it by its timestamp.

        OpenCV numbers frames by their time and its frame rate when it seeks, so in
        a video whose frames are not evenly spaced it lands on another frame than
        the one asked for. Here the frame OpenCV landed on is identified from the
        time it reports (`CAP_PROP_POS_MSEC`), and reading continues from there.

        Args:
            reader: The OpenCV capture to read with.
            frame_idx: Index of frame to read.
            timestamps: Timestamps of every frame of the video.

        Returns:
            A tuple of `(reader, img)`, as `_opencv_read` returns.
        """
        if not 0 <= frame_idx < len(timestamps):
            return reader, None
        if self._opencv_in_order:
            return self._opencv_read_in_order(reader, frame_idx)

        def _position_after_read() -> int | None:
            return timestamps.index_of_msec(reader.get(cv2.CAP_PROP_POS_MSEC))

        def _next_index() -> int | None:
            if reader.get(cv2.CAP_PROP_POS_FRAMES) == 0:
                return 0
            last = _position_after_read()
            return None if last is None else last + 1

        def _read_forward(position: int) -> np.ndarray | None:
            # A failed grab makes the read fail too.
            for _ in range(frame_idx - position):
                reader.grab()
            success, img = reader.read()
            return img if success and _position_after_read() == frame_idx else None

        # Frames just ahead of the current position are read without seeking.
        position = _next_index()
        if position is not None and 0 <= frame_idx - position <= 16:
            img = _read_forward(position)
            if img is not None:
                return reader, img

        # Seek to (or before) the frame's time, find where OpenCV landed, and read
        # on from there. Seek earlier if it landed after the frame.
        margin_ms = 0.0
        for _ in range(8):
            seek_ms = max(0.0, float(timestamps.msec[frame_idx]) - margin_ms)
            reader.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
            if reader.grab():
                landed = _position_after_read()
                if landed is not None and landed <= frame_idx:
                    img = _read_forward(landed + 1) if landed < frame_idx else None
                    if landed == frame_idx:
                        success, img = reader.retrieve()
                        img = img if success else None
                    if img is not None:
                        return reader, img
            else:
                # OpenCV cannot read again after some seeks (a one-frame video):
                # continue with a new capture.
                reader.release()
                reader = self._open_capture()
                if self.keep_open:
                    self._open_reader = reader
            if seek_ms == 0.0:
                break
            margin_ms = margin_ms * 2 + 1000.0

        # Last resort: read every frame from the start, which needs no times. If they
        # are not the times OpenCV reports, read like this from now on.
        reader.release()
        reader = self._open_capture()
        if self.keep_open:
            self._open_reader = reader
        reader, img = self._opencv_read_in_order(reader, frame_idx)
        if img is not None and _position_after_read() != frame_idx:
            self._opencv_in_order = True
        return reader, img

    def _opencv_read_in_order(
        self, reader: cv2.VideoCapture, frame_idx: int
    ) -> tuple[cv2.VideoCapture, np.ndarray | None]:
        """Read one frame with an OpenCV capture that never seeks.

        Frames are counted as they are read, starting over for an earlier frame.

        Args:
            reader: The OpenCV capture to read with, which has not been sought.
            frame_idx: Index of frame to read.

        Returns:
            A tuple of `(reader, img)`, as `_opencv_read` returns.
        """
        position = int(reader.get(cv2.CAP_PROP_POS_FRAMES))
        if position > frame_idx:
            reader.release()
            reader = self._open_capture()
            if self.keep_open:
                self._open_reader = reader
            position = 0
        for _ in range(frame_idx - position):
            reader.grab()
        success, img = reader.read()
        return reader, (img if success else None)

    def _opencv_get_reader(self) -> tuple[cv2.VideoCapture, bool]:
        """Return `(reader, should_release)` for an OpenCV read."""
        if self.keep_open:
            if self._open_reader is None:
                self._open_reader = self._open_capture()
            return self._open_reader, False
        return self._open_capture(), True

    def _read_frame_opencv_gray(self, frame_idx: int) -> np.ndarray:
        """Read a single C-contiguous `(H, W, 1)` frame directly via OpenCV."""
        reader, should_release = self._opencv_get_reader()
        try:
            reader, img = self._opencv_read(reader, frame_idx)
        finally:
            if should_release:
                reader.release()
        if img is None:
            raise IndexError(f"Failed to read frame index {frame_idx}.")
        return _opencv_bgr_to_gray(img)

    def _read_frame_pyav_rgb_and_gray(
        self, frame_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read a frame via PyAV as `(H, W, 3)` RGB and `(H, W, 1)` grayscale.

        The frame is decoded once. The grayscale array is the one grayscale reads
        return (the luminance plane), which can differ by a level or two from the
        red channel of the RGB array (chroma noise, full-range and 10-bit video).
        """

        def _read_from(reader) -> tuple[np.ndarray, np.ndarray]:
            try:
                rgb = reader.read(index=frame_idx, **self._imageio_read_kwargs)
            except StopIteration as exc:
                raise IndexError(f"Failed to read frame index {frame_idx}.") from exc
            gray = np.ascontiguousarray(reader.last_frame_gray()[..., None])
            return rgb, gray

        if self.keep_open:
            return _read_from(self.reader)
        with self._imopen() as reader:
            return _read_from(reader)

    def _read_frame_pyav_gray(self, frame_idx: int) -> np.ndarray:
        """Read a single C-contiguous `(H, W, 1)` frame via PyAV direct Y-plane."""
        kwargs = {**self._imageio_read_kwargs, "format": "gray"}
        if self.keep_open:
            img = self.reader.read(index=frame_idx, **kwargs)
        else:
            with self._imopen() as reader:
                img = reader.read(index=frame_idx, **kwargs)
        if img is None:
            raise IndexError(f"Failed to read frame index {frame_idx}.")
        if img.ndim == 2:
            img = img[..., None]
        if not img.flags["C_CONTIGUOUS"]:
            img = np.ascontiguousarray(img)
        return img

    def _read_frames_gray(self, frame_inds: list) -> np.ndarray:
        """Read multiple C-contiguous `(N, H, W, 1)` grayscale frames directly."""
        n = len(frame_inds)
        if self.plugin == "opencv":
            reader, should_release = self._opencv_get_reader()
            try:
                imgs = []
                for idx in frame_inds:
                    reader, img = self._opencv_read(reader, idx)
                    if img is None:
                        raise IndexError(f"Failed to read frame index {idx}.")
                    imgs.append(_opencv_bgr_to_gray(img))
                return np.stack(imgs, axis=0)
            finally:
                if should_release:
                    reader.release()

        # PyAV direct Y-plane batch read
        kwargs = {**self._imageio_read_kwargs, "format": "gray"}

        def _read_from(reader) -> np.ndarray:
            first = reader.read(index=frame_inds[0], **kwargs)
            if first is None:
                raise IndexError(f"Failed to read frame index {frame_inds[0]}.")
            first_2d = first[..., 0] if first.ndim == 3 else first
            out = np.empty(
                (n, first_2d.shape[0], first_2d.shape[1], 1), dtype=first_2d.dtype
            )
            out[0, :, :, 0] = first_2d
            if n > 1:
                if hasattr(reader, "read_batch_into"):
                    reader.read_batch_into(frame_inds[1:], out[1:], **kwargs)
                else:
                    for k in range(1, n):
                        idx = frame_inds[k]
                        img = reader.read(index=idx, **kwargs)
                        if img is None:
                            raise IndexError(f"Failed to read frame index {idx}.")
                        out[k, :, :, 0] = img[..., 0] if img.ndim == 3 else img
            return out

        if self.keep_open:
            if self._open_reader is None:
                self._open_reader = self._imopen()
            return _read_from(self._open_reader)
        with self._imopen() as reader:
            return _read_from(reader)

    @_remote._redacting_errors()
    @_keeps_reader
    def read_batch_into(self, frame_inds, out: np.ndarray) -> np.ndarray:
        """Decode `frame_inds` directly into preallocated `(>=N, H, W, C)` `out`.

        On the ``"pyav"`` backend this performs zero per-batch or per-frame numpy
        allocations (eliminating 4 KB ``mmap`` page-fault overhead when
        ``NUMPY_MADVISE_HUGEPAGE=0`` and accepting CUDA-pinned host buffers from
        PyTorch).

        Args:
            frame_inds: Sequence of frame indices to read.
            out: Preallocated writable 4D numpy array of shape ``(>=N, H, W, C)``.

        Returns:
            Zero-copy view ``out[:len(frame_inds)]``.

        Raises:
            IndexError: If any index is negative or past the last frame, before
                anything is written to ``out``. When the number of frames is only an
                estimate (MKV without `frame_timestamps="scan"`), an index past the
                end is only found when it is read, after earlier frames were
                written, and OpenCV may return another frame for it.
            TypeError: If the dtype of ``out`` cannot hold every ``uint8`` value (such
                as ``int8``), before anything is written to ``out``.
        """
        inds = list(frame_inds)
        n = len(inds)
        if not isinstance(out, np.ndarray):
            raise TypeError(f"out must be a numpy.ndarray, got {type(out).__name__}.")
        if out.ndim != 4:
            raise ValueError(f"out must be 4D (N, H, W, C), got shape {out.shape}.")
        if out.shape[0] < n:
            raise ValueError(
                f"out batch dimension {out.shape[0]} is smaller than "
                f"requested {n} frames."
            )
        if n == 0:
            return out[:0]
        self._check_frame_inds(inds)
        # Every plugin decodes to uint8.
        _check_out_dtype(np.uint8, out)

        # Auto-detect grayscale on first call without losing sequential position.
        start_k = 0
        if self.grayscale is None:
            if self.plugin == "pyav":
                # pyav reads grayscale from the luminance plane, so take the first
                # frame from it too, not from the red channel like OpenCV.
                first_rgb, first_gray = self._read_frame_pyav_rgb_and_gray(inds[0])
            else:
                first_rgb = self._read_frame(inds[0])
                first_gray = _to_single_channel(first_rgb)
            self.detect_grayscale(first_rgb)
            first = first_gray if self.grayscale else first_rgb
            if out.shape[1:] != first.shape:
                raise ValueError(
                    f"out frame shape {out.shape[1:]} does not match "
                    f"video shape {first.shape}."
                )
            np.copyto(out[0], first)
            if n == 1:
                return out[:1]
            start_k = 1

        rem_inds = inds[start_k:]
        rem_out = out[start_k:n]
        expected_c = 1 if self.grayscale else 3
        if out.shape[3] != expected_c:
            raise ValueError(
                f"out channel count {out.shape[3]} does not match "
                f"expected {expected_c} (grayscale={self.grayscale})."
            )

        if self.plugin == "pyav":
            fmt = "gray" if self.grayscale else "rgb24"
            kwargs = {**self._imageio_read_kwargs, "format": fmt}

            if self.keep_open:
                if self._open_reader is None:
                    self._open_reader = self._imopen()
                self._open_reader.read_batch_into(rem_inds, rem_out, **kwargs)
            else:
                with self._imopen() as reader:
                    reader.read_batch_into(rem_inds, rem_out, **kwargs)
            return out[:n]

        if self.plugin == "opencv":
            reader, should_release = self._opencv_get_reader()
            try:
                for k, idx in enumerate(rem_inds):
                    reader, img = self._opencv_read(reader, idx)
                    if img is None:
                        raise IndexError(f"Failed to read frame index {idx}.")
                    # OpenCV allocates a new array instead of writing into a `dst`
                    # of another size, which would leave `out` untouched.
                    if img.shape[:2] != rem_out.shape[1:3]:
                        raise ValueError(
                            f"out frame shape {rem_out.shape[1:]} does not match "
                            f"video shape {(*img.shape[:2], expected_c)}."
                        )
                    if self.grayscale:
                        if img.ndim == 2:
                            np.copyto(rem_out[k, :, :, 0], img)
                        elif (
                            img.shape[-1] >= 3
                            and rem_out[k, :, :, 0].flags["C_CONTIGUOUS"]
                            and rem_out.dtype == np.uint8
                        ):
                            cv2.extractChannel(img, 2, dst=rem_out[k, :, :, 0])
                        else:
                            np.copyto(rem_out[k], _opencv_bgr_to_gray(img))
                    else:
                        if (
                            img.ndim == 3
                            and img.shape[-1] == 3
                            and rem_out[k].flags["C_CONTIGUOUS"]
                            and rem_out.dtype == np.uint8
                        ):
                            cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=rem_out[k])
                        else:
                            np.copyto(rem_out[k], _opencv_bgr_to_rgb(img))
            finally:
                if should_release:
                    reader.release()
            return out[:n]

        # FFMPEG or other plugins: copy from standard get_frames
        imgs = self.get_frames(rem_inds)
        if rem_out.shape[1:] != imgs.shape[1:]:
            raise ValueError(
                f"out frame shape {rem_out.shape[1:]} does not match "
                f"video shape {imgs.shape[1:]}."
            )
        np.copyto(rem_out, imgs)
        return out[:n]

    @_remote._redacting_errors()
    @_keeps_reader
    def get_frame(self, frame_idx: int, downscale: int = 1) -> np.ndarray:
        """Read a single frame, using fast grayscale paths when `grayscale=True`."""
        if downscale not in (1, 2, 4, 8):
            raise ValueError(f"downscale must be 1, 2, 4 or 8, got {downscale!r}.")

        if not self.has_frame(frame_idx):
            raise IndexError(f"Frame index {frame_idx} out of range.")

        if self.grayscale is True:
            if self.plugin == "opencv":
                return self._read_frame_opencv_gray(frame_idx)
            if self.plugin == "pyav":
                return self._read_frame_pyav_gray(frame_idx)

        return super(MediaVideo, self).get_frame(frame_idx, downscale=downscale)

    @_remote._redacting_errors()
    @_keeps_reader
    def get_frames(self, frame_inds: list[int]) -> np.ndarray:
        """Read a list of frames, using fast grayscale paths when `grayscale=True`."""
        frame_inds = list(frame_inds)
        if not frame_inds:
            return super(MediaVideo, self).get_frames(frame_inds)

        if self.grayscale is None and self.plugin in ("opencv", "pyav"):
            if self.plugin == "pyav":
                # pyav reads grayscale from the luminance plane, so take the first
                # frame from it too, not from the red channel like OpenCV.
                first_rgb, first = self._read_frame_pyav_rgb_and_gray(frame_inds[0])
            else:
                first_rgb = self._read_frame(frame_inds[0])
                first = _to_single_channel(first_rgb)
            self.detect_grayscale(first_rgb)
            if self.grayscale:
                if len(frame_inds) == 1:
                    return np.ascontiguousarray(first[None, ...])
                rest = self._read_frames_gray(frame_inds[1:])
                out = np.empty((len(frame_inds), *first.shape), dtype=first.dtype)
                out[0] = first
                out[1:] = rest
                return out
            if len(frame_inds) == 1:
                return np.ascontiguousarray(first_rgb[None, ...])
            rest = self._read_frames(frame_inds[1:])
            out = np.empty((len(frame_inds), *first_rgb.shape), dtype=first_rgb.dtype)
            out[0] = first_rgb
            out[1:] = rest
            return out

        if self.grayscale is True and self.plugin in ("opencv", "pyav"):
            return self._read_frames_gray(frame_inds)

        return super(MediaVideo, self).get_frames(frame_inds)

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single frame from the video.

        Args:
            frame_idx: Index of frame to read.

        Returns:
            The frame as a C-contiguous numpy array of shape
            `(height, width, channels)`.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frame` method of the `VideoBackend` class instead.
        """
        if self.plugin == "opencv":
            reader, should_release = self._opencv_get_reader()
            try:
                reader, img = self._opencv_read(reader, frame_idx)
            finally:
                if should_release:
                    reader.release()
            success = img is not None

            if success:
                img = _opencv_bgr_to_rgb(img)

        elif self.plugin == "pyav" or self.plugin == "FFMPEG":
            if self.keep_open:
                img = self.reader.read(index=frame_idx, **self._imageio_read_kwargs)
            else:
                with self._imopen() as reader:
                    img = reader.read(index=frame_idx, **self._imageio_read_kwargs)
            success = img is not None

        if not success:
            raise IndexError(f"Failed to read frame index {frame_idx}.")

        return img

    def _read_frames(self, frame_inds: list) -> np.ndarray:
        """Read a list of frames from the video.

        Args:
            frame_inds: List of indices of frames to read.

        Returns:
            The frames as a C-contiguous numpy array of shape
            `(frames, height, width, channels)`.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frames` method of the `VideoBackend` class instead.
        """
        frame_inds = list(frame_inds)
        if not frame_inds:
            return np.stack([], axis=0)

        n = len(frame_inds)
        if self.plugin == "opencv":
            reader, should_release = self._opencv_get_reader()
            try:
                imgs = []
                for idx in frame_inds:
                    reader, img = self._opencv_read(reader, idx)
                    if img is None:
                        raise IndexError(f"Failed to read frame index {idx}.")
                    imgs.append(_opencv_bgr_to_rgb(img))
                return np.stack(imgs, axis=0)
            finally:
                if should_release:
                    reader.release()

        elif self.plugin == "pyav" or self.plugin == "FFMPEG":
            kwargs = self._imageio_read_kwargs

            def _read_from(reader) -> np.ndarray:
                first = reader.read(index=frame_inds[0], **kwargs)
                if n == 1:
                    return np.ascontiguousarray(first[None, ...])
                out = np.empty((n, *first.shape), dtype=first.dtype)
                out[0] = first
                if hasattr(reader, "read_batch_into"):
                    reader.read_batch_into(frame_inds[1:], out[1:], **kwargs)
                else:
                    for k in range(1, n):
                        out[k] = reader.read(index=frame_inds[k], **kwargs)
                return out

            if self.keep_open:
                if self._open_reader is None:
                    self._open_reader = self._imopen()
                return _read_from(self._open_reader)
            else:
                with self._imopen() as reader:
                    return _read_from(reader)
        raise ValueError(f"Unknown plugin: {self.plugin}")


@attrs.define
class HDF5Video(VideoBackend):
    """Video backend for reading videos stored in HDF5 files.

    This backend supports reading videos stored in HDF5 files, both in rank-4 datasets
    as well as in datasets with lists of binary-encoded images.

    Embedded image datasets are used in SLEAP when exporting package files (`.pkg.slp`)
    with videos embedded in them. This is useful for bundling training or inference data
    without having to worry about the videos (or frame images) being moved or deleted.
    It is expected that these types of datasets will be in a `Group` with a `int8`
    variable length dataset called `"video"`. This dataset must also contain an
    attribute called "format" with a string describing the image format (e.g., "png" or
    "jpg") which will be used to decode it appropriately.

    If a `frame_numbers` dataset is present in the group, it will be used to map from
    source video frames to the frames in the dataset. This is useful to preserve frame
    indexing when exporting a subset of frames in the video. It will also be used to
    populate `frame_map` and `source_inds` attributes.

    Attributes:
        filename: Path to HDF5 file (.h5, .hdf5 or .slp).
        grayscale: Whether to force grayscale. If None, autodetect on first frame load.
        keep_open: Whether to keep the video reader open between calls to read frames.
            If False, will close the reader after each call. If True (the default), it
            will keep the reader open and cache it for subsequent calls which may
            enhance the performance of reading multiple frames.
        dataset: Name of dataset to read from. If `None`, will try to find a rank-4
            dataset by iterating through datasets in the file. If specifying an embedded
            dataset, this can be the group containing a "video" dataset or the dataset
            itself (e.g., "video0" or "video0/video").
        input_format: Format of the data in the dataset. One of "channels_last" (the
            default) in `(frames, height, width, channels)` order or "channels_first" in
            `(frames, channels, width, height)` order. Embedded datasets should use the
            "channels_last" format.
        frame_map: Mapping from frame indices to indices in the dataset. This is used to
            translate between the frame indices of the images within their source video
            and the indices of the images in the dataset. This is only used when reading
            embedded image datasets.
        source_filename: Path to the source video file. This is metadata and only used
            when reading embedded image datasets.
        source_inds: Indices of the frames in the source video file. This is metadata
            and only used when reading embedded image datasets.
        image_format: Format of the images in the embedded dataset. This is metadata and
            only used when reading embedded image datasets.
        channel_order: Channel order of embedded images, either "RGB" or "BGR". This is
            used to ensure consistent color channel ordering when decoding embedded
            images. If the encoding and decoding plugins have different channel orders,
            the channels will be automatically flipped during decoding.
        plugin: Plugin to use for decoding embedded images. One of "opencv" or
            "FFMPEG". If None, uses the global default or auto-detects based on
            available packages. Note that "pyav" is automatically mapped to "FFMPEG"
            since PyAV doesn't support image decoding.

    Notes:
        Concurrent reads of a single remote (URL-backed) `HDF5Video` from
        multiple threads are safe: although all reads share one cached fsspec
        file-like (a single byte position), h5py serializes every HDF5 C-library
        call under a global recursive lock (`h5py._objects.phil`), so the
        seek+read pair a frame read performs is never interleaved across threads.
        For true read *parallelism* (rather than just safety), construct
        independent `Video`/`HDF5Video` instances per worker; each gets its own
        fsspec file and block cache.
    """

    dataset: str | None = None
    input_format: str = attrs.field(
        default="channels_last",
        validator=attrs.validators.in_(["channels_last", "channels_first"]),
    )
    frame_map: dict[int, int] = attrs.field(init=False, default=attrs.Factory(dict))
    _can_push_crop_cached: bool | None = attrs.field(
        init=False, default=None, repr=False, eq=False
    )
    _stored_channels: int | None = attrs.field(
        init=False, default=None, repr=False, eq=False
    )
    source_filename: str | None = None
    source_inds: np.ndarray | None = None
    image_format: str = "hdf5"
    channel_order: str = "RGB"
    plugin: str | None = None
    _url_file: object | None = attrs.field(
        init=False, default=None, repr=False, eq=False
    )
    # ``_url_headers`` / ``_url_stream_mode`` are ``init=True`` (attrs derives the
    # constructor aliases ``url_headers`` / ``url_stream_mode`` by stripping the
    # leading underscore) so the metadata probe in ``__attrs_post_init__`` runs
    # *authenticated*: an embedded ``pkg.slp`` over an auth-gated URL would
    # otherwise probe with no headers and silently lose the embedded-image
    # metadata. They remain ``repr=False, eq=False`` and, because the attribute
    # names keep the leading underscore, the name-based ``__getstate__`` pickle
    # contract is unchanged.
    _url_headers: dict[str, str] | None = attrs.field(
        default=None, repr=False, eq=False
    )
    _url_stream_mode: str = attrs.field(default="blockcache", repr=False, eq=False)
    # The dataset of the kept-open reader, so that HDF5's chunk cache, which
    # belongs to an open dataset, lasts across frame reads.
    _open_dataset: object | None = attrs.field(
        init=False, default=None, repr=False, eq=False
    )

    EXTS = ("h5", "hdf5", "slp")

    def _open_h5(self, **kwargs) -> h5py.File:
        """Open the backing HDF5 file as an ``h5py.File`` in read mode.

        For local paths this opens ``self.filename`` directly. For URLs it lazily
        opens (and caches on ``self._url_file``) an fsspec-backed file-like object
        via :func:`sleap_io.io._remote.open_url` and wraps it with ``h5py``.

        Args:
            **kwargs: Further arguments of ``h5py.File``, such as ``rdcc_nbytes``.

        Returns:
            An open ``h5py.File`` handle. The caller owns closing the returned
            handle; the cached ``self._url_file`` is reused across reads and
            dropped on pickling.
        """
        from sleap_io.io import _remote

        if _remote._is_url(self.filename):
            if self._url_file is None:
                self._url_file = _remote.open_url(
                    self.filename,
                    headers=self._url_headers,
                    stream_mode=self._url_stream_mode,
                )
            return h5py.File(self._url_file, "r", **kwargs)
        return h5py.File(self.filename, "r", **kwargs)

    def _close_url_file(self) -> None:
        """Close and drop the cached fsspec URL file-like, if any (idempotent).

        A no-op for local files (where ``_url_file`` is never set) and when it
        has already been closed/dropped.
        """
        if self._url_file is None:
            return
        try:
            self._url_file.close()
        except Exception:  # pragma: no cover - defensive: close() should not raise
            pass
        self._url_file = None

    def _release_probe_url_file(self, preexisting: bool) -> None:
        """Close and drop ``self._url_file`` if a probe opened it.

        Used by :meth:`__attrs_post_init__` so that a remote handle opened just
        to sniff the dataset/frame-map does not leak and is not reused by later
        (possibly authenticated) reads. A no-op for local files and when the
        cached file-like already existed before the probe.

        Args:
            preexisting: Whether ``self._url_file`` was already set before the
                probe opened the file (in which case it is left untouched).
        """
        if preexisting:
            return
        self._close_url_file()

    def close(self) -> None:
        """Release the cached HDF5 reader and the cached fsspec URL file-like.

        Extends :meth:`VideoBackend.close` (which drops the cached ``h5py.File``
        reader) by also closing the fsspec-backed ``_url_file`` shared across
        reads, which ``h5py.File.close()`` does not close on its own. Both are
        lazily reopened on the next read, so this is safe to call between reads.
        """
        self._close_reader()
        self._close_url_file()

    def _close_reader(self) -> None:
        """Close the cached HDF5 reader and its dataset, but not the URL file."""
        self._open_dataset = None
        super()._close_reader()

    def __getstate__(self) -> dict:
        """Return state for pickling/deepcopy, dropping unpicklable handles.

        Extends :meth:`VideoBackend.__getstate__` to also drop the cached
        fsspec-backed ``_url_file`` (reopened lazily by :meth:`_open_h5`) and the
        cached dataset of the open reader.
        """
        state = super().__getstate__()
        state["_url_file"] = None
        state["_open_dataset"] = None
        return state

    # Chunk cache of the kept-open frame dataset: room for a few chunks, within
    # bounds. HDF5's default (1 MB) can hold less than one chunk of an embedded
    # frame dataset, so each frame read would inflate a whole chunk again.
    _CHUNK_CACHE_CHUNKS = 4
    _CHUNK_CACHE_MIN_BYTES = 1 << 20
    _CHUNK_CACHE_MAX_BYTES = 64 << 20

    def _open_cached_dataset(self, f: h5py.File) -> h5py.Dataset:
        """Open the frame dataset with a chunk cache sized for a few of its chunks.

        The cache is set on the dataset, not the file, so it holds whether or not
        the file is open elsewhere in the process, and costs memory only for
        chunked datasets: `_CHUNK_CACHE_CHUNKS` chunks, between 1 and 64 MB.
        """
        ds = f[self.dataset]
        if ds.chunks is None:
            return ds
        chunk_bytes = int(np.prod(ds.chunks)) * ds.dtype.itemsize
        name = ds.name
        # HDF5 shares one open dataset between handles, cache included, so the
        # handle used to read the chunk shape must be closed before reopening.
        del ds
        nbytes = min(
            max(self._CHUNK_CACHE_CHUNKS * chunk_bytes, self._CHUNK_CACHE_MIN_BYTES),
            self._CHUNK_CACHE_MAX_BYTES,
        )
        dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        dapl.set_chunk_cache(521, nbytes, 0.75)
        return h5py.Dataset(h5py.h5d.open(f.id, name.encode(), dapl=dapl))

    def _frame_dataset(self) -> tuple[h5py.Dataset, h5py.File | None]:
        """Return the frame dataset to read from, and a file the caller must close.

        With `keep_open`, the file and its dataset stay open between reads, so
        HDF5's chunk cache (per open dataset, see `_open_cached_dataset`) is
        reused: reading consecutive frames of a chunked, compressed dataset then
        inflates each chunk once instead of once per frame. Otherwise the file is
        opened for this read and returned for the caller to close.
        """
        if not self.keep_open:
            f = self._open_h5()
            return f[self.dataset], f
        if self._open_reader is None:
            self._open_dataset = None
            self._open_reader = self._open_h5()
        ds = self._open_dataset
        if (
            ds is None
            or not ds.id.valid
            or ds.name.lstrip("/") != str(self.dataset).lstrip("/")
        ):
            ds = self._open_dataset = self._open_cached_dataset(self._open_reader)
        return ds, None

    def __attrs_post_init__(self):
        """Auto-detect dataset and frame map heuristically."""
        # Check if the file accessible before applying heuristics.
        # For URLs, track whether this probe opened the cached fsspec file-like
        # so it can be released afterwards (it would otherwise leak the handle on
        # an early return / exception, and a probe-time open may predate the
        # final auth headers being applied).
        url_file_preexisting = self._url_file is not None
        try:
            f = self._open_h5()
        except OSError:
            self._release_probe_url_file(url_file_preexisting)
            return

        try:
            if self.dataset is None:
                # Iterate through datasets to find a rank 4 array.
                def find_movies(name, obj):
                    if isinstance(obj, h5py.Dataset) and obj.ndim == 4:
                        self.dataset = name
                        return True

                f.visititems(find_movies)

            if self.dataset is None:
                # Iterate through datasets to find an embedded video dataset.
                def find_embedded(name, obj):
                    if isinstance(obj, h5py.Dataset) and name.endswith("/video"):
                        self.dataset = name
                        return True

                f.visititems(find_embedded)

            if self.dataset is None:
                # Couldn't find video datasets.
                return

            if isinstance(f[self.dataset], h5py.Group):
                # If this is a group, assume it's an embedded video dataset.
                if "video" in f[self.dataset]:
                    self.dataset = f"{self.dataset}/video"

            if self.dataset.split("/")[-1] == "video":
                # This may be an embedded video dataset. Check for frame map.
                ds = f[self.dataset]

                if "format" in ds.attrs:
                    self.image_format = ds.attrs["format"]

                if "channels" in ds.attrs:
                    self._stored_channels = int(ds.attrs["channels"])

                # Read channel_order, with backwards compatibility
                if "channel_order" in ds.attrs:
                    self.channel_order = ds.attrs["channel_order"]
                else:
                    # Backwards compatibility: Check format_id for older files
                    # Prior to format 1.4, embedded images were primarily encoded
                    # with OpenCV which uses BGR, so default to BGR for older
                    # formats
                    if "metadata" in f and "format_id" in f["metadata"].attrs:
                        format_id = f["metadata"].attrs["format_id"]
                        if format_id < 1.4:
                            self.channel_order = "BGR"  # Legacy default
                    # If no format_id found, assume BGR (safest legacy default)
                    # since most embedded images before this change used OpenCV

                if "frame_numbers" in ds.parent:
                    frame_numbers = ds.parent["frame_numbers"][:].astype(int)
                    self.frame_map = {
                        frame: idx for idx, frame in enumerate(frame_numbers)
                    }
                    self.source_inds = frame_numbers

                if "source_video" in ds.parent:
                    source_grp = ds.parent["source_video"]
                    # Source metadata is normally in the "json" attribute, but
                    # oversized metadata (e.g. an image-sequence source with many
                    # thousands of filenames, exceeding HDF5's 64 KB attribute limit)
                    # is stored in a "json" *dataset* instead (see
                    # ``slp._write_source_video_json``). Read whichever is present so
                    # such packages remain openable -- otherwise the backend fails to
                    # open, ``Video.backend`` is left ``None``, and embedded frames
                    # cannot be read.
                    if "json" in source_grp:
                        source_json = source_grp["json"][()]
                    else:
                        source_json = source_grp.attrs["json"]
                    self.source_filename = json.loads(source_json)["backend"][
                        "filename"
                    ]

                # Read FPS from attributes if present
                if "fps" in ds.attrs:
                    self._fps = float(ds.attrs["fps"])
                elif "fps" in ds.parent.attrs:
                    self._fps = float(ds.parent.attrs["fps"])
        finally:
            f.close()
            self._release_probe_url_file(url_file_preexisting)

        # Set default plugin if not specified (use image plugin, not video plugin)
        if self.plugin is None:
            # Check image plugin default first (for embedded images)
            if _default_image_plugin is not None:
                self.plugin = _default_image_plugin
            # Otherwise auto-detect (for embedded image decoding)
            elif "cv2" in sys.modules:
                self.plugin = "opencv"
            else:
                self.plugin = "imageio"  # imageio fallback

    @property
    @_remote._redacting_errors()
    def num_frames(self) -> int:
        """Number of frames in the video."""
        with self._open_h5() as f:
            return f[self.dataset].shape[0]

    @property
    @_closes_new_reader
    def img_shape(self) -> tuple[int, int, int]:
        """Shape of a single frame in the video as `(height, width, channels)`."""
        with self._open_h5() as f:
            ds = f[self.dataset]

            img_shape = None
            if "height" in ds.attrs:
                # Try to get shape from the attributes.
                img_shape = (
                    ds.attrs["height"],
                    ds.attrs["width"],
                    ds.attrs["channels"],
                )

                if img_shape[0] == 0 or img_shape[1] == 0:
                    # Invalidate the shape if the attributes are zero.
                    img_shape = None

            if img_shape is None and self.image_format == "hdf5" and ds.ndim == 4:
                # Use the dataset shape if just stored as a rank-4 array.
                img_shape = ds.shape[1:]

                if self.input_format == "channels_first":
                    img_shape = img_shape[::-1]

        if img_shape is None:
            # Fall back to reading a test frame.
            return super().img_shape

        height, width, channels = (int(x) for x in img_shape)
        if self.grayscale is True:
            # get_frame() keeps only the first channel when grayscale is forced on,
            # so report 1 channel to match the frames that are returned.
            channels = 1
        return height, width, channels

    @property
    def stored_channels(self) -> int | None:
        """Channel count of the stored frames, ignoring the `grayscale` setting.

        This is the channel count recorded in the dataset attributes, i.e. what the
        embedded bytes actually decode to. `img_shape` reports 1 channel instead when
        `grayscale` is set, so this is the value to consult when deciding whether those
        bytes can be copied verbatim. `None` if the dataset records no channel count.
        """
        return self._stored_channels

    @_remote._redacting_errors()
    @_closes_new_reader
    def read_test_frame(self) -> np.ndarray:
        """Read a single frame from the video to test for grayscale."""
        if self.frame_map:
            frame_idx = list(self.frame_map.keys())[0]
        else:
            frame_idx = 0
        return self._read_frame(frame_idx)

    @property
    def has_embedded_images(self) -> bool:
        """Return True if the dataset contains embedded images."""
        return self.image_format is not None and self.image_format != "hdf5"

    @property
    def embedded_frame_inds(self) -> list[int]:
        """Return the frame indices of the embedded images."""
        return list(self.frame_map.keys())

    @_remote._redacting_errors()
    def decode_embedded(self, img_string: np.ndarray) -> np.ndarray:
        """Decode an embedded image string into a numpy array.

        Args:
            img_string: Binary string of the image as a `int8` numpy vector with the
                bytes as values corresponding to the format-encoded image.

        Returns:
            The decoded image as a numpy array of shape `(height, width, channels)`. If
            a rank-2 image is decoded, it will be expanded such that channels will be 1.

            This method does not apply grayscale conversion as per the `grayscale`
            attribute. Use the `get_frame` or `get_frames` methods of the `VideoBackend`
            to apply grayscale conversion rather than calling this function directly.
        """
        # Decode based on plugin
        if self.plugin == "opencv":
            img = cv2.imdecode(img_string, cv2.IMREAD_UNCHANGED)
            decoder_order = "BGR"  # OpenCV decodes to BGR
        else:
            # Use imageio for FFMPEG or any other plugin
            img = iio.imread(BytesIO(img_string), extension=f".{self.image_format}")
            decoder_order = "RGB"  # imageio decodes to RGB

        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)

        # Convert channel order if needed
        # If the stored order doesn't match the decoder order, flip channels
        if img.shape[-1] == 3 and self.channel_order != decoder_order:
            if "cv2" in sys.modules and img.dtype in (np.uint8, np.uint16, np.float32):
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img = np.ascontiguousarray(img[..., ::-1])  # Flip RGB <-> BGR

        return img

    def has_frame(self, frame_idx: int) -> bool:
        """Check if a frame index is contained in the video.

        Args:
            frame_idx: Index of frame to check.

        Returns:
            `True` if the index is contained in the video, otherwise `False`.
        """
        if self.frame_map:
            return frame_idx in self.frame_map
        else:
            return frame_idx < len(self)

    def _check_frame_inds(self, frame_inds: list) -> None:
        """Raise if any of `frame_inds` is not a frame (or embedded frame)."""
        if not self.frame_map:
            super(HDF5Video, self)._check_frame_inds(frame_inds)
            return
        for frame_idx in frame_inds:
            if frame_idx not in self.frame_map:
                raise IndexError(f"Frame index {frame_idx} out of range.")

    @_remote._redacting_errors()
    @_keeps_reader
    def get_frame_raw_bytes(self, frame_idx: int) -> np.ndarray | None:
        """Get raw encoded bytes for a frame without decoding.

        This method reads the raw compressed image data (PNG/JPEG bytes) directly
        from the HDF5 dataset without decoding it. This is useful for fast copying
        of embedded images when the target format matches the source format.

        Args:
            frame_idx: Index of the frame to read.

        Returns:
            Raw encoded bytes as int8 numpy array, or None if:
            - The backend doesn't have embedded images (including "hdf5" format which
              stores raw numpy arrays, not encoded images)
            - The frame index is not available

        Notes:
            For variable-length datasets, returns the raw bytes directly.
            For fixed-length datasets, returns bytes with trailing zeros stripped.
        """
        if not self.has_embedded_images:
            return None

        if not self.has_frame(frame_idx):
            return None

        # Get the internal index (handle frame_map)
        internal_idx = (
            self.frame_map.get(frame_idx, frame_idx) if self.frame_map else frame_idx
        )

        # Read directly from dataset
        ds, f = self._frame_dataset()
        raw_bytes = ds[internal_idx]

        # Handle fixed-length padding (strip trailing zeros)
        is_vlen = h5py.check_vlen_dtype(ds.dtype) is not None
        if not is_vlen:
            # Find last non-zero byte
            non_zero_mask = raw_bytes != 0
            if non_zero_mask.any():
                last_non_zero = np.where(non_zero_mask)[0][-1]
                raw_bytes = raw_bytes[: last_non_zero + 1]

        if f is not None:
            f.close()

        return raw_bytes

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single frame from the video.

        Args:
            frame_idx: Index of frame to read.

        Returns:
            The frame as a numpy array of shape `(height, width, channels)`.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frame` method of the `VideoBackend` class instead.
        """
        ds, f = self._frame_dataset()

        if self.frame_map:
            frame_idx = self.frame_map[frame_idx]

        img = ds[frame_idx]

        if self.has_embedded_images:
            img = self.decode_embedded(img)

        if self.input_format == "channels_first":
            img = np.transpose(img, (2, 1, 0))

        if f is not None:
            f.close()
        return img

    def _read_frames(self, frame_inds: list) -> np.ndarray:
        """Read a list of frames from the video.

        Args:
            frame_inds: List of indices of frames to read.

        Returns:
            The frame as a numpy array of shape `(frames, height, width, channels)`.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frames` method of the `VideoBackend` class instead.
        """
        ds, f = self._frame_dataset()

        if self.frame_map:
            frame_inds = [self.frame_map[idx] for idx in frame_inds]

        imgs = ds[frame_inds]

        if "format" in ds.attrs:
            imgs = np.stack(
                [self.decode_embedded(img) for img in imgs],
                axis=0,
            )

        if self.input_format == "channels_first":
            imgs = np.transpose(imgs, (0, 3, 2, 1))

        if f is not None:
            f.close()

        return imgs

    @property
    def _can_push_crop(self) -> bool:
        """Whether this dataset supports HDF5 crop pushdown (dataset-level gate).

        Pushdown reads only a spatial hyperslab of a frame instead of decoding the
        whole frame, but it is only valid (and beneficial) for raw rank-4 chunked
        datasets with sub-frame spatial chunking and no embedded/frame-mapped
        subset. This is the dataset-level gate only (the per-call "crop smaller than
        the chunk span" predicate is evaluated in :meth:`read_crop`/:meth:`read_crops`).
        The probe reflects the immutable on-disk layout, so the result is cached
        after the first call (no file open per read).

        Returns:
            ``True`` if the dataset is a raw (``image_format == "hdf5"``) rank-4
            chunked array with sub-frame spatial chunking and an empty
            ``frame_map``; ``False`` otherwise (including any error while probing,
            so a non-applicable dataset never raises).
        """
        # Cheap short-circuit (no file open) for embedded/frame-mapped datasets.
        if self.image_format != "hdf5" or self.frame_map:
            return False
        if self._can_push_crop_cached is None:
            self._can_push_crop_cached = self._probe_can_push_crop()
        return self._can_push_crop_cached

    def _probe_can_push_crop(self) -> bool:
        """Probe the on-disk layout for pushdown eligibility (opens the file once)."""
        try:
            with self._open_h5() as f:
                ds = f[self.dataset]
                if ds.ndim != 4 or ds.chunks is None:
                    return False
                chunks = ds.chunks
                if self.input_format == "channels_first":
                    # On-disk layout is (F, C, W, H).
                    disk_w, disk_h = ds.shape[2], ds.shape[3]
                    return chunks[2] < disk_w or chunks[3] < disk_h
                # channels_last on-disk layout is (F, H, W, C).
                height, width = ds.shape[1], ds.shape[2]
                return chunks[1] < height or chunks[2] < width
        except (OSError, KeyError, TypeError):  # pragma: no cover - defensive
            return False

    @_remote._redacting_errors()
    @_keeps_reader
    def read_crop(
        self,
        frame_idx: int,
        crop: tuple[int, int, int, int],
        fill: int | tuple[int, ...] = 0,
    ) -> np.ndarray | None:
        """Read a spatial hyperslab of a frame, padded to the crop shape.

        This is the single-frame HDF5 crop pushdown hook consumed by
        :class:`CropVideoBackend`. When applicable, it reads only the spatial
        region of the frame that overlaps ``crop`` directly from the chunked
        dataset (avoiding a full-frame decode) and pads out-of-bounds regions
        exactly as :func:`sleap_io.transform.frame.crop_frame` would.

        Args:
            frame_idx: Index of the frame to read (source-video index; mapped
                through ``frame_map`` if present, though pushdown is gated off when
                a ``frame_map`` exists).
            crop: Crop region ``(x1, y1, x2, y2)`` with ``x2``/``y2`` exclusive.
                May be negative or exceed the frame bounds (padded with ``fill``).
            fill: Fill value for out-of-bounds regions.

        Returns:
            A ``(y2 - y1, x2 - x1, C)`` array (pre-grayscale, ``dtype == ds.dtype``)
            byte-identical to ``crop_frame(self._read_frame(frame_idx), crop,
            fill)`` when pushdown is applicable; otherwise ``None`` to signal the
            caller should fall back to a full-frame decode plus ``crop_frame``.
            Never raises for out-of-bounds crops.
        """
        if not self._can_push_crop:
            return None
        try:
            if self.keep_open:
                ds, _ = self._frame_dataset()
                return self._read_crop_from_ds(ds, frame_idx, crop, fill)
            else:
                with self._open_h5() as f:
                    ds = f[self.dataset]
                    return self._read_crop_from_ds(ds, frame_idx, crop, fill)
        except (OSError, KeyError, IndexError):  # pragma: no cover - defensive
            return None

    @_remote._redacting_errors()
    @_keeps_reader
    def read_crops(
        self,
        frame_inds: list,
        crop: tuple[int, int, int, int],
        fill: int | tuple[int, ...] = 0,
    ) -> np.ndarray | None:
        """Batched :meth:`read_crop`.

        Args:
            frame_inds: List of source-video frame indices to read.
            crop: Crop region ``(x1, y1, x2, y2)`` with ``x2``/``y2`` exclusive.
            fill: Fill value for out-of-bounds regions.

        Returns:
            A ``(N, y2 - y1, x2 - x1, C)`` array byte-identical to stacking
            per-frame ``crop_frame`` results, or ``None`` to fall back to a
            full-frame decode plus ``crop_frame``.
        """
        if not self._can_push_crop:
            return None
        try:
            if self.keep_open:
                ds, _ = self._frame_dataset()
                return self._stack_crops(ds, frame_inds, crop, fill)
            else:
                with self._open_h5() as f:
                    ds = f[self.dataset]
                    return self._stack_crops(ds, frame_inds, crop, fill)
        except (OSError, KeyError, IndexError):  # pragma: no cover - defensive
            return None

    def _stack_crops(
        self,
        ds: h5py.Dataset,
        frame_inds: list,
        crop: tuple[int, int, int, int],
        fill: int | tuple[int, ...],
    ) -> np.ndarray | None:
        """Stack per-frame crop reads, falling back to ``None`` if the gate declines.

        The per-call gate in :meth:`_read_crop_from_ds` is frame-index independent, so
        a batch is uniformly all-arrays or all-``None``; returning ``None`` on any
        ``None`` keeps batched reads byte-for-byte consistent with the scalar path
        (the caller then decodes the full frames and crops them).

        Args:
            ds: The open ``h5py.Dataset`` (raw rank-4).
            frame_inds: Frame indices to read.
            crop: Crop region ``(x1, y1, x2, y2)``.
            fill: Fill value for out-of-bounds regions.

        Returns:
            A ``(N, y2 - y1, x2 - x1, C)`` array, or ``None`` to signal fallback.
        """
        parts = [self._read_crop_from_ds(ds, i, crop, fill) for i in frame_inds]
        if any(p is None for p in parts):
            return None
        return np.stack(parts, axis=0)

    def _read_crop_from_ds(
        self,
        ds: h5py.Dataset,
        frame_idx: int,
        crop: tuple[int, int, int, int],
        fill: int | tuple[int, ...],
    ) -> np.ndarray | None:
        """Read and pad one frame's crop region from an open dataset.

        Performs the per-call gate (crop must be smaller than the chunk span on at
        least one spatial axis) and the clamp+pad hyperslab read. Axis ordering is
        derived from ``ds.shape`` rather than assumed. Pushdown is structurally gated
        off for frame-mapped/embedded datasets (see :attr:`_can_push_crop`), so
        ``frame_idx`` is always a raw source index here.

        Args:
            ds: The open ``h5py.Dataset`` (raw rank-4).
            frame_idx: Frame index (raw source index; no ``frame_map`` remap needed).
            crop: Crop region ``(x1, y1, x2, y2)``.
            fill: Fill value for out-of-bounds regions.

        Returns:
            The ``(y2 - y1, x2 - x1, C)`` cropped/padded frame, or ``None`` if the
            per-call gate decides a full read is at least as good.
        """
        x1, y1, x2, y2 = crop
        chunks = ds.chunks

        if self.input_format == "channels_first":
            # On-disk layout (F, C, W, H): x maps to axis 2 (W), y to axis 3 (H).
            channels = ds.shape[1]
            disk_w, disk_h = ds.shape[2], ds.shape[3]
            width, height = disk_w, disk_h
            chunk_w, chunk_h = chunks[2], chunks[3]
        else:
            # channels_last (F, H, W, C).
            height, width, channels = ds.shape[1], ds.shape[2], ds.shape[3]
            chunk_h, chunk_w = chunks[1], chunks[2]

        # Per-call gate: only push down when the crop touches fewer spatial chunks
        # than the full frame does on at least one axis. If the (in-bounds) crop
        # already touches every chunk on both spatial axes, a hyperslab read buys
        # nothing over a full read, so fall back.
        crop_w, crop_h = x2 - x1, y2 - y1
        in_sx1, in_sy1 = max(0, x1), max(0, y1)
        in_sx2, in_sy2 = min(width, x2), min(height, y2)
        if in_sx2 <= in_sx1 or in_sy2 <= in_sy1:
            # Fully outside on at least one axis: no valid source pixels to read,
            # so the hyperslab touches no chunks; pushdown is trivially beneficial.
            n_chunks_w = n_chunks_h = 0
        else:
            n_chunks_w = (in_sx2 - 1) // chunk_w - in_sx1 // chunk_w + 1
            n_chunks_h = (in_sy2 - 1) // chunk_h - in_sy1 // chunk_h + 1
        frame_chunks_w = -(-width // chunk_w)
        frame_chunks_h = -(-height // chunk_h)
        if n_chunks_w >= frame_chunks_w and n_chunks_h >= frame_chunks_h:
            return None

        # frame_map is always empty here: _can_push_crop gates pushdown off for
        # frame-mapped/embedded datasets, so frame_idx is a raw source index.
        out = np.full((crop_h, crop_w, channels), fill, dtype=ds.dtype)

        # Clamp the requested rect to the valid frame bounds.
        sx1, sy1 = max(0, x1), max(0, y1)
        sx2, sy2 = min(width, x2), min(height, y2)
        if sx2 > sx1 and sy2 > sy1:
            if self.input_format == "channels_first":
                region = np.transpose(ds[frame_idx, :, sx1:sx2, sy1:sy2], (2, 1, 0))
            else:
                region = ds[frame_idx, sy1:sy2, sx1:sx2, :]
            out[
                sy1 - y1 : sy1 - y1 + (sy2 - sy1),
                sx1 - x1 : sx1 - x1 + (sx2 - sx1),
            ] = region
        return out


@attrs.define
class ImageVideo(VideoBackend):
    """Video backend for reading videos stored as image files.

    This backend supports reading videos stored as a list of images.

    Attributes:
        filename: Path to image files.
        grayscale: Whether to force grayscale. If None, autodetect on first frame load.
        plugin: Image plugin to use for reading. One of "opencv" or "imageio".
            If None, uses global default from get_default_image_plugin(), or
            auto-detects.

    Notes:
        Frame reads look up paths in a compact copy of `filename` (one encoded
        `bytes` buffer plus offsets) built at construction, never in the `filename`
        list itself. Indexing a list of `str` writes each item's reference count,
        which, in forked worker processes (e.g., a PyTorch `DataLoader`), copies the
        memory page holding that string out of the copy-on-write parent heap. Over
        a long image list this adds up to a private copy of every path per worker.
        Reassigning `filename` rebuilds the copy on the next read; modifying the
        list in place is not supported.
    """

    EXTS = ("png", "jpg", "jpeg", "tif", "tiff", "bmp")

    plugin: str = attrs.field()
    _path_bytes: bytes | None = attrs.field(
        init=False, default=None, eq=False, repr=False
    )
    _path_offsets: np.ndarray | None = attrs.field(
        init=False, default=None, eq=False, repr=False
    )
    _path_source: list | None = attrs.field(
        init=False, default=None, eq=False, repr=False
    )

    @plugin.validator
    def _validate_plugin(self, attribute, value):
        """Validate and normalize plugin name."""
        normalized = normalize_image_plugin_name(value)
        object.__setattr__(self, attribute.name, normalized)

    @plugin.default
    def _default_plugin(self) -> str:
        """Get default plugin, checking global default first."""
        # Check global default first
        if _default_image_plugin is not None:
            # Warn if preferred plugin not available
            if not _AVAILABLE_IMAGE_BACKENDS.get(_default_image_plugin, False):
                import warnings

                available = get_available_image_backends()
                install_cmd = get_installation_instructions(
                    _default_image_plugin, "image"
                )
                warnings.warn(
                    f"Preferred image plugin '{_default_image_plugin}' is not "
                    f"available. Available plugins: {available}\n"
                    f"Install with: {install_cmd}"
                )
                # Fall through to auto-detection
            else:
                return _default_image_plugin

        # Otherwise auto-detect
        if "cv2" in sys.modules:
            return "opencv"
        else:
            return "imageio"

    def __attrs_post_init__(self) -> None:
        """Build the compact path lookup used by frame reads."""
        self._build_path_lookup()

    def __getstate__(self) -> dict:
        """Return state for pickling/deepcopy, without the derived path lookup."""
        state = super().__getstate__()
        state["_path_bytes"] = None
        state["_path_offsets"] = None
        state["_path_source"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state from pickling/deepcopy and rebuild the path lookup."""
        super().__setstate__(state)
        self._build_path_lookup()

    def _build_path_lookup(self) -> None:
        """Pack `filename` into one encoded buffer with per-path offsets.

        A single path (`str` or `os.PathLike`) is treated as a one-item list.
        """
        paths = self.filename
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        encoded = [os.fsencode(f) for f in paths]
        offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(b) for b in encoded], out=offsets[1:])
        self._path_bytes = b"".join(encoded)
        self._path_offsets = offsets
        self._path_source = self.filename

    def _frame_path(self, frame_idx: int) -> str:
        """Return the path of a frame without indexing the `filename` list.

        Args:
            frame_idx: Index of the frame. Negative indices count from the end.

        Returns:
            The frame's image path as a new `str`.

        Raises:
            IndexError: If the frame index is out of range.
        """
        if self._path_source is not self.filename:
            self._build_path_lookup()
        offsets = self._path_offsets
        i = range(len(offsets) - 1)[frame_idx]
        return os.fsdecode(self._path_bytes[offsets[i] : offsets[i + 1]])

    @staticmethod
    def find_images(folder: str) -> list[str]:
        """Find images in a folder and return a list of filenames."""
        folder = Path(folder)
        return sorted(
            [f.as_posix() for f in folder.glob("*") if f.suffix[1:] in ImageVideo.EXTS]
        )

    @property
    def num_frames(self) -> int:
        """Number of frames in the video."""
        return len(self.filename)

    @_remote._redacting_errors()
    def get_frame_raw_bytes(self, frame_idx: int) -> np.ndarray | None:
        """Return the raw encoded bytes of the source image file for a frame.

        Reads the on-disk image file verbatim (no decode/re-encode), enabling a
        direct byte-for-byte embed of already-compressed sources. This avoids both
        the cost of a decode/re-encode cycle and any additional compression
        artifacts (important for lossy JPEG sources).

        Only PNG/JPEG sources are supported here -- these are already entropy-coded
        and are decodable by the embedded-image reader (`HDF5Video.decode_embedded`).
        Other extensions (e.g. TIFF/BMP) return `None` so the caller falls back to
        decoding and re-encoding to the requested format.

        Args:
            frame_idx: Index of the frame to read.

        Returns:
            The raw file bytes as an `int8` numpy vector, or `None` if the source
            file is not a directly-storable compressed image (PNG/JPEG) or cannot
            be read.

        Notes:
            Bytes copied this way decode back to RGB (matching `_read_frame`), so
            the embedded dataset should record `channel_order="RGB"`.
        """
        filename = self._frame_path(frame_idx)
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in ("png", "jpg", "jpeg"):
            return None
        try:
            with open(filename, "rb") as f:
                data = f.read()
        except OSError:
            return None
        return np.frombuffer(data, dtype="int8")

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single frame from the video.

        Args:
            frame_idx: Index of frame to read.

        Returns:
            The frame as a numpy array of shape `(height, width, channels)` in RGB
            order.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frame` method of the `VideoBackend` class instead.

            Images are always returned in RGB order regardless of plugin:
            - imageio: Returns RGB natively
            - opencv: Returns BGR, automatically flipped to RGB

            Pixels are returned as stored, without applying any EXIF/TIFF
            orientation tag. TIFFs with an orientation tag are read with imageio
            even with the opencv plugin, since OpenCV always applies the tag for
            TIFFs.
        """
        filename = self._frame_path(frame_idx)
        if self.plugin == "opencv" and not _has_tiff_orientation(filename):
            # OpenCV reads as BGR, flip to RGB
            img = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Failed to read image: {filename}")
            if img.ndim == 3 and img.shape[-1] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:  # imageio
            # imageio reads as RGB natively
            img = iio.imread(filename)

        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)

        return img

    def _read_frame_reduced(self, frame_idx: int, downscale: int) -> np.ndarray:
        """Read a single frame decoded at reduced size (JPEG only).

        JPEG files are decoded at `1 / downscale` size inside libjpeg (DCT scaling),
        which is much faster than a full decode for large photos. The result has
        `ceil(height / downscale)` rows and `ceil(width / downscale)` columns, and
        the same channels, channel order and dtype as `_read_frame`. Pixels are
        returned as stored, without applying the EXIF orientation tag. Other
        formats (PNG, TIFF, BMP) are read at full size via `_read_frame`.

        Args:
            frame_idx: Index of frame to read.
            downscale: Requested downscale factor (2, 4 or 8).

        Returns:
            The frame as a numpy array of shape `(height, width, channels)` in RGB
            order, at reduced size for JPEG files and full size otherwise.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frame` method of the `VideoBackend` class instead.
        """
        filename = self._frame_path(frame_idx)
        with Image.open(filename) as im:
            if im.format != "JPEG":
                img = None
            elif self.plugin == "opencv":
                # Match the channels `cv2.IMREAD_UNCHANGED` gives in `_read_frame`:
                # one for grayscale JPEGs, BGR for color (including CMYK) ones.
                color = "GRAYSCALE" if im.mode == "L" else "COLOR"
                flags = getattr(cv2, f"IMREAD_REDUCED_{color}_{downscale}")
                # The REDUCED flags apply EXIF orientation unless told not to.
                img = cv2.imread(filename, flags | cv2.IMREAD_IGNORE_ORIENTATION)
                if img is None:
                    raise ValueError(f"Failed to read image: {filename}")
                if img.ndim == 3 and img.shape[-1] == 3:
                    img = img[..., ::-1]  # BGR -> RGB
            else:  # imageio
                # Pillow picks the largest DCT scale s in (1, 2, 4, 8) with
                # s <= min(width // w, height // h) for a requested size (w, h), so
                # ask for the floored size to get exactly `downscale` (or less for
                # images narrower than `downscale` pixels). imageio's Pillow plugin
                # reads JPEGs as a writeable `np.asarray(image)`, so this matches
                # `_read_frame`.
                width, height = im.size
                im.draft(
                    im.mode, (max(1, width // downscale), max(1, height // downscale))
                )
                img = np.array(im)

        if img is None:
            return self._read_frame(frame_idx)

        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)

        return img

    @_remote._redacting_errors()
    def get_frame_size(self, frame_idx: int) -> tuple[int, int]:
        """Return the stored `(height, width)` of a single image from its header.

        Only the file header is read; the image is not decoded. The size is the
        stored size, without applying any EXIF/TIFF orientation tag, matching the
        frames returned by `get_frame`.

        Args:
            frame_idx: Index of frame to query.

        Returns:
            The full-resolution `(height, width)` of the image.

        Raises:
            IndexError: If the frame index is out of range.
        """
        if frame_idx >= self.num_frames:
            raise IndexError(f"Frame index {frame_idx} out of range.")
        with Image.open(self._frame_path(frame_idx)) as im:
            width, height = im.size
        return int(height), int(width)


@attrs.define(getstate_setstate=False)
class TiffVideo(VideoBackend):
    """Video backend for reading multi-page TIFF stacks.

    This backend supports reading multi-page TIFF files as video sequences.
    Each page in the TIFF is treated as a frame.

    Attributes:
        filename: Path to the multi-page TIFF file.
        grayscale: Whether to force grayscale. If None, autodetect on first frame load.
        keep_open: Whether to keep the reader open between calls to read frames.
        format: Format of the TIFF file ("multi_page", "THW", "HWT", "THWC", "CHWT").
    """

    EXTS = ("tif", "tiff")
    FORMATS = ("multi_page", "THW", "HWT", "THWC", "CHWT")
    format: str | None = None
    _cached_num_frames: int | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )
    _cached_num_pages: int | None = attrs.field(
        default=None, init=False, repr=False, eq=False
    )
    _is_one_array: bool = attrs.field(default=False, init=False, repr=False, eq=False)

    @staticmethod
    def is_multipage(filename: str) -> bool:
        """Check if a TIFF file contains multiple pages.

        Args:
            filename: Path to the TIFF file.

        Returns:
            True if the TIFF contains multiple pages, False otherwise.
        """
        try:
            # Try to read the second frame
            iio.imread(filename, index=1)
            return True
        except (IndexError, ValueError):
            return False
        except Exception:
            # For any other error, assume it's not multi-page
            return False

    @staticmethod
    def detect_format(filename: str) -> tuple[str, dict]:
        """Detect TIFF format and shape for single files.

        Args:
            filename: Path to the TIFF file.

        Returns:
            Tuple of (format_type, metadata) where:
            - format_type: "single_frame", "multi_page", "rank3_video", or "rank4_video"
            - metadata: dict with shape info and inferred format
        """
        try:
            # Read first frame to check shape
            img = iio.imread(filename, index=0)
            shape = img.shape

            # Check if multi-page first
            is_multi = TiffVideo.is_multipage(filename)

            if is_multi and not TiffVideo._is_array_and_extras(filename):
                return "multi_page", {"shape": shape}

            format_type, metadata = TiffVideo._detect_array_format(filename, shape)
            if is_multi and format_type == "single_frame":
                return "multi_page", {"shape": shape}
            return format_type, metadata

        except Exception:
            return "single_frame", {"shape": None}

    @staticmethod
    def _is_array_and_extras(filename: str) -> bool:
        """Check if a TIFF file is an array that tifffile saved, then unlike pages.

        Args:
            filename: Path to a TIFF file that holds several arrays or images.

        Returns:
            True if the page after the first array is not shaped like its pages (it may
            be a thumbnail), so that it can't be another frame.
        """
        try:
            with tifffile.TiffFile(filename) as tif:
                first, series = tif.pages[0], tif.series[0]
                if series.kind != "shaped":
                    return False
                after = tif.pages[series.size // first.size]
                return (after.shape, after.dtype) != (first.shape, first.dtype)
        except Exception:
            return False

    @staticmethod
    def _detect_array_format(filename: str, shape: tuple) -> tuple[str, dict]:
        """Detect the format of the first array of a TIFF file.

        Args:
            filename: Path to the TIFF file.
            shape: Shape of the array.

        Returns:
            Tuple of (format_type, metadata), as for `detect_format`.
        """
        ndim = len(shape)

        # What the file says comes before what its shape suggests
        layout = TiffVideo._detect_from_axes(filename) if ndim > 2 else None
        if layout in ("single_frame", "multi_page"):
            return layout, {"shape": shape}
        elif layout is not None and len(layout) == ndim:
            return f"rank{ndim}_video", {"shape": shape, "format": layout}

        if ndim == 3:
            # Rank-3: could be HWC (single frame) or THW/HWT (video)
            page = TiffVideo._first_page_shape(filename)
            return TiffVideo._detect_rank3_format(shape, page)
        elif ndim == 4:
            # Rank-4: video with channels
            page = TiffVideo._first_page_shape(filename)
            return TiffVideo._detect_rank4_format(shape, page)
        else:
            # Rank-2 is a single channel image
            return "single_frame", {"shape": shape}

    @staticmethod
    def _detect_from_axes(filename: str) -> str | None:
        """Detect the layout of a TIFF file that holds one array, from its axes.

        sleap-io.js decides the same way, so that both read the same frames.

        Args:
            filename: Path to the TIFF file.

        Returns:
            "THW" or "THWC" for a stack of frames, "multi_page" for pages to be read one
            by one (several axes make up the pages, or the only page is a color image
            that `ImageVideo` may not read whole), "single_frame" for other images, or
            None if the file does not say, which includes axes that tifffile guessed.
        """
        try:
            with tifffile.TiffFile(filename) as tif:
                page = tif.series[0].keyframe
                kind, axes = tif.series[0].kind, tif.series[0].axes
                if kind == "shaped":
                    # Written by tifffile, maybe with axes
                    axes = tif.shaped_metadata[0].get("axes") or ""
        except Exception:
            return None

        match = re.fullmatch("([^QS]*)(S?)YX(S?)", axes.upper())
        if match is None:
            return None
        pages, planes, samples = match.groups()
        is_described = kind in ("imagej", "ome", "shaped")
        if not is_described and not (
            kind in ("generic", "uniform") and pages in ("", "I")
        ):
            return None
        if pages == "":
            # An image if its samples are colors, else they may be frames
            is_color = page.photometric == tifffile.PHOTOMETRIC.RGB or (
                planes and is_described
            )
            if not (is_color and page.samplesperpixel in (3, 4)):
                return None
            is_rgb = not planes and page.samplesperpixel == 3
            return "single_frame" if is_rgb else "multi_page"
        if planes:
            return None
        if len(pages) > 1 or (kind in ("imagej", "ome") and pages in "ZC"):
            return "multi_page"
        return "THWC" if samples else "THW"

    @staticmethod
    def _first_page_shape(filename: str) -> tuple[int, int, int] | None:
        """Return the size of the first page of a TIFF file, from its tags.

        Args:
            filename: Path to the TIFF file.

        Returns:
            Tuple of (height, width, samples per pixel), or None if they can't be read.
        """
        try:
            with tifffile.TiffFile(filename) as tif:
                page = tif.series[0].keyframe
                return page.imagelength, page.imagewidth, page.samplesperpixel
        except Exception:
            return None

    @staticmethod
    def _detect_rank3_format(
        shape: tuple, page: tuple[int, int, int] | None = None
    ) -> tuple[str, dict]:
        """Detect format for rank-3 TIFF files.

        Args:
            shape: Shape tuple (dim1, dim2, dim3)
            page: Height, width and samples per pixel of the first page, if known.

        Returns:
            Tuple of (format_type, metadata)
        """
        dim1, dim2, dim3 = shape

        # If last dimension is 1 or 3, likely HWC (single frame)
        if dim3 in (1, 3):
            return "single_frame", {"shape": shape, "format": "HWC"}

        # If first two dims are equal, it's likely HWT format
        # (most common case for square frames stored as H x W x T)
        if dim1 == dim2:
            # Default to HWT format for square frames
            return "rank3_video", {
                "shape": shape,
                "format": "HWT",
                "height": dim1,
                "width": dim2,
                "n_frames": dim3,
            }
        else:
            # For non-square frames, check if it could be THW
            # This is less common but possible
            if dim2 == dim3:
                # Could be THW format
                return "rank3_video", {
                    "shape": shape,
                    "format": "THW",
                    "n_frames": dim1,
                    "height": dim2,
                    "width": dim3,
                }
            elif page is not None and shape[:2] == page[:2]:
                # One page that holds the frames as samples
                return "rank3_video", {
                    "shape": shape,
                    "format": "HWT",
                    "height": dim1,
                    "width": dim2,
                    "n_frames": dim3,
                }
            else:
                # Each page is a frame
                return "rank3_video", {
                    "shape": shape,
                    "format": "THW",
                    "n_frames": dim1,
                    "height": dim2,
                    "width": dim3,
                }

    @staticmethod
    def _detect_rank4_format(
        shape: tuple, page: tuple[int, int, int] | None = None
    ) -> tuple[str, dict]:
        """Detect format for rank-4 TIFF files.

        Args:
            shape: Shape tuple (dim1, dim2, dim3, dim4)
            page: Height, width and samples per pixel of the first page, if known.

        Returns:
            Tuple of (format_type, metadata)
        """
        dim1, dim2, dim3, dim4 = shape

        # Check if first or last dimension is 1 or 3 (channels). A first dimension of 1
        # or 3 counts frames instead if each page is a whole frame.
        if dim1 in (1, 3) and shape[1:] != page:
            # CHWT format
            return "rank4_video", {
                "shape": shape,
                "format": "CHWT",
                "channels": dim1,
                "height": dim2,
                "width": dim3,
                "n_frames": dim4,
            }
        elif dim4 in (1, 3):
            # THWC format
            return "rank4_video", {
                "shape": shape,
                "format": "THWC",
                "n_frames": dim1,
                "height": dim2,
                "width": dim3,
                "channels": dim4,
            }
        else:
            # Default to THWC
            return "rank4_video", {
                "shape": shape,
                "format": "THWC",
                "n_frames": dim1,
                "height": dim2,
                "width": dim3,
                "channels": dim4,
            }

    def __attrs_post_init__(self):
        """Initialize format if not provided."""
        if self.format is None:
            # Auto-detect format
            format_type, metadata = TiffVideo.detect_format(self.filename)
            if format_type == "multi_page":
                self.format = "multi_page"
            elif format_type in ("rank3_video", "rank4_video"):
                self.format = metadata.get("format", "multi_page")
            else:
                self.format = "multi_page"

    def _num_pages(self) -> int:
        """Return the number of pages shaped like the first, up to one that is not.

        Returns 0 if tifffile can't read the file.
        """
        if self._cached_num_pages is None:
            try:
                with tifffile.TiffFile(self.filename) as tif:
                    first = tif.pages[0]
                    self._is_one_array = len(tif.series) == 1
                    if self._is_one_array:
                        # Not all of its pages may be listed
                        num_pages = tif.series[0].size // first.size
                    else:
                        num_pages = 0
                        for page in tif.pages:
                            if (page.shape, page.dtype) != (first.shape, first.dtype):
                                break
                            num_pages += 1
                self._cached_num_pages = num_pages
            except Exception:
                self._cached_num_pages = 0
        return self._cached_num_pages

    def _read_pages(self, page_inds: list) -> np.ndarray:
        """Read pages as `(pages, height, width, channels)`."""
        with tifffile.TiffFile(self.filename) as tif:
            first = tif.pages[0]
            if self._is_one_array:
                pages = tif.series[0].asarray().reshape((-1, *first.shape))[page_inds]
            else:
                pages = np.stack([tif.pages[i].asarray() for i in page_inds])
        if pages.ndim == 3:
            return np.expand_dims(pages, axis=-1)
        return np.moveaxis(pages, 1, -1) if first.axes.startswith("S") else pages

    @property
    def img_shape(self) -> tuple[int, int, int]:
        """Shape of a single frame in the video, with the channels the frames have."""
        test_img = self.read_test_frame()
        height, width, channels = test_img.shape
        if self.grayscale is None:
            self.detect_grayscale(test_img)
        return int(height), int(width), 1 if self.grayscale else int(channels)

    @property
    @_remote._redacting_errors()
    def num_frames(self) -> int:
        """Number of frames in the TIFF stack."""
        if self.format == "multi_page" and self._num_pages() > 0:
            return self._num_pages()
        elif self.format == "multi_page":
            # Count frames by trying to read each one until we get an error
            frame_count = 0
            while True:
                try:
                    iio.imread(self.filename, index=frame_count)
                    frame_count += 1
                except (IndexError, ValueError):
                    break
            return frame_count
        else:
            # For rank3/rank4 formats, the length of the time axis
            shape = iio.imread(self.filename).shape
            if len(shape) != len(self.format):
                raise ValueError(
                    f"TIFF of shape {shape} cannot be read with format {self.format}."
                )
            return int(shape[self.format.index("T")])

    def _exact_num_frames(self) -> int:
        """Return the number of frames, kept since counting them reads the file."""
        if self._cached_num_frames is None:
            self._cached_num_frames = super(TiffVideo, self)._exact_num_frames()
        return self._cached_num_frames

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single frame from the TIFF stack.

        Args:
            frame_idx: Index of frame to read.

        Returns:
            The frame as a numpy array of shape `(height, width, channels)`.

        Notes:
            This does not apply grayscale conversion. It is recommended to use the
            `get_frame` method of the `VideoBackend` class instead.
        """
        return self._read_frames([frame_idx])[0]

    def _read_frames(self, frame_inds: list) -> np.ndarray:
        """Read multiple frames from the TIFF stack.

        Args:
            frame_inds: List of frame indices to read.

        Returns:
            Frames as a numpy array of shape `(frames, height, width, channels)`.
        """
        if self.format == "multi_page" and self._num_pages() > 0:
            return self._read_pages(frame_inds)
        elif self.format == "multi_page":
            imgs = []
            for idx in frame_inds:
                img = iio.imread(self.filename, index=idx)
                imgs.append(np.expand_dims(img, axis=-1) if img.ndim == 2 else img)
            return np.stack(imgs, axis=0)
        else:
            # For rank3/rank4, read all at once and extract
            img = iio.imread(self.filename)

            if self.format == "THW":
                frames = img[frame_inds, :, :]
                return np.expand_dims(frames, axis=-1)
            elif self.format == "HWT":
                frames = img[:, :, frame_inds]
                frames = np.moveaxis(frames, -1, 0)  # HWT -> THW
                return np.expand_dims(frames, axis=-1)
            elif self.format == "THWC":
                return img[frame_inds, :, :, :]
            elif self.format == "CHWT":
                frames = img[:, :, :, frame_inds]
                frames = np.moveaxis(frames, -1, 0)  # CHWT -> TCHW
                frames = np.moveaxis(frames, 1, -1)  # TCHW -> THWC
                return frames
            else:
                raise ValueError(f"Unknown format: {self.format}")


@attrs.define(eq=False)
class CropVideoBackend(VideoBackend):
    """Virtual, axis-aligned, on-read crop of an inner :class:`VideoBackend`.

    Wraps an inner backend and reports a cropped ``(F, h, w, c)`` view. Frames are
    decoded by the inner backend, then cropped/padded by
    :func:`sleap_io.transform.frame.crop_frame` (byte-identical), so no pixels are
    copied or re-encoded on disk. Frame count is unchanged (a crop is spatial, not
    temporal). Reports the cropped shape/grayscale and is a drop-in substitute
    anywhere a ``VideoBackend`` is accepted.

    Equality is by object identity (``eq=False``): inherited cache fields
    (``_cached_shape``, ``_open_reader``, ...) would otherwise pollute value
    equality, and dedup never relies on backend ``==`` (it uses an explicit crop
    key). Always construct via :meth:`wrap` (never the raw constructor) so the
    "inner is never a crop" invariant and fill-aware flatten hold by construction.

    Attributes:
        inner: The wrapped source backend. Decodes full frames; this wrapper crops
            its output. Invariant: ``inner`` is never itself a ``CropVideoBackend``
            (enforced by :meth:`wrap`).
        crop: Crop region ``(x1, y1, x2, y2)``, ``x2``/``y2`` exclusive. May be
            negative or exceed source bounds; out-of-bounds regions are pad-filled.
            Stored as a tuple of ints.
        fill: Fill value for out-of-bounds regions, forwarded to ``crop_frame``.
        owns_inner: Whether this wrapper owns the inner backend's decode handle. If
            ``True`` (the default), :meth:`close` cascades to ``inner.close()``; if
            ``False`` (a shared-decode mosaic tile), it does not, so closing one
            tile does not tear down siblings sharing the inner.
        filename: Derived from ``inner.filename`` in post-init; NOT a constructor
            argument.
    """

    filename: str | Path | list[str] | list[Path] = attrs.field(
        init=False, default=None, repr=lambda value: repr(_remote._redact_names(value))
    )
    inner: VideoBackend = attrs.field(kw_only=True)
    crop: tuple[int, int, int, int] = attrs.field(
        kw_only=True, converter=lambda c: tuple(int(v) for v in c)
    )
    fill: int | tuple[int, ...] = attrs.field(
        default=0,
        kw_only=True,
        converter=lambda f: (
            tuple(int(v) for v in f) if isinstance(f, (list, tuple)) else f
        ),
    )
    owns_inner: bool = attrs.field(default=True, kw_only=True)

    def __attrs_post_init__(self) -> None:
        """Derive ``filename`` from the inner; inherit resolved grayscale/fps lazily."""
        object.__setattr__(self, "filename", getattr(self.inner, "filename", None))
        # Inherit only an ALREADY-resolved inner grayscale; never force a decode at
        # construction (keeps crop construction lazy). When unresolved, grayscale is
        # resolved on first real access via the overridden ``detect_grayscale`` /
        # ``img_shape``, always on the inner's FULL frame (so a degenerate crop never
        # skews detection).
        if self.grayscale is None and self.inner.grayscale is not None:
            object.__setattr__(self, "grayscale", self.inner.grayscale)
        # Carry fps so a closed/non-MediaVideo inner still reports fps.
        if self._fps is None:
            object.__setattr__(self, "_fps", getattr(self.inner, "_fps", None))

    @classmethod
    def wrap(
        cls,
        inner: VideoBackend,
        crop: tuple[int, int, int, int],
        fill: int | tuple[int, ...] = 0,
        owns_inner: bool = True,
    ) -> "CropVideoBackend":
        """Wrap ``inner`` in a crop view, flattening crop-of-crop when safe.

        Flattens (composes into a single wrapper) only when ``inner`` is itself a
        ``CropVideoBackend``, the fills agree, AND the outer crop lies fully within
        the inner cropped frame ``[0, iw] x [0, ih]`` (``iw = ix2 - ix1``,
        ``ih = iy2 - iy1``). Otherwise it nests, preserving byte-parity:

        - Different fills: the inner crop's materialized pad of value ``inner.fill``
          would be silently replaced after a flatten.
        - Outer crop exceeds the inner frame: a flatten would read real source
          pixels where the nested view pads with ``fill``.

        The flatten composition law expresses the outer rect in source coordinates:
        ``(ix1 + ox1, iy1 + oy1, ix1 + ox2, iy1 + oy2)``. A flattened ``inner`` is
        always unwrapped to ``inner.inner`` so the "inner is never a crop"
        invariant holds.

        Args:
            inner: The backend to wrap (may itself be a ``CropVideoBackend``).
            crop: Outer crop region ``(x1, y1, x2, y2)``, expressed in the inner
                (possibly already-cropped) frame.
            fill: Fill value for out-of-bounds regions.
            owns_inner: Whether the returned wrapper owns the inner's decode handle
                (see the class ``owns_inner`` attribute).

        Returns:
            A ``CropVideoBackend`` whose ``inner`` is never a crop.
        """

        # Normalize fills (a list and the equivalent tuple must compare equal so a
        # crop reloaded from /video_crops still flattens against its tuple fill).
        def _norm(f):
            return tuple(int(v) for v in f) if isinstance(f, (list, tuple)) else f

        if isinstance(inner, CropVideoBackend) and _norm(inner.fill) == _norm(fill):
            ix1, iy1, ix2, iy2 = inner.crop
            ox1, oy1, ox2, oy2 = (int(v) for v in crop)
            iw, ih = ix2 - ix1, iy2 - iy1
            if 0 <= ox1 and 0 <= oy1 and ox2 <= iw and oy2 <= ih:
                crop = (ix1 + ox1, iy1 + oy1, ix1 + ox2, iy1 + oy2)
                inner = inner.inner  # invariant: inner.inner is never a crop
        return cls(inner=inner, crop=crop, fill=fill, owns_inner=owns_inner)

    @property
    def num_frames(self) -> int:
        """Number of frames in the video (identity: a crop is spatial)."""
        return self.inner.num_frames

    @property
    def img_shape(self) -> tuple[int, int, int]:
        """Shape of a single cropped frame as ``(height, width, channels)``.

        Mirrors the inner's channel policy without forcing a decode here: when the
        wrapper's grayscale is unresolved (``None``), inherit the inner's channel
        count (``inner.img_shape`` resolves it from HDF5 attrs or a single detect),
        so the cropped channels equal the source and stay stable across an SLP
        round-trip. An explicit ``grayscale=True`` still collapses to 1 channel.
        """
        x1, y1, x2, y2 = self.crop
        c = 1 if self.grayscale else self.inner.img_shape[2]
        return int(y2 - y1), int(x2 - x1), int(c)

    @property
    def dataset(self) -> object | None:
        """Inner backend's dataset name (delegated; ``None`` if absent)."""
        return getattr(self.inner, "dataset", None)

    @property
    def input_format(self) -> object | None:
        """Inner backend's input format (delegated; ``None`` if absent)."""
        return getattr(self.inner, "input_format", None)

    def has_frame(self, frame_idx: int) -> bool:
        """Check if a frame index is contained in the video (delegates to inner).

        Args:
            frame_idx: Index of frame to check.

        Returns:
            ``True`` if the inner backend contains the index, else ``False``.
        """
        return self.inner.has_frame(frame_idx)

    def _check_frame_inds(self, frame_inds: list) -> None:
        """Raise if any of `frame_inds` is not a frame (delegates to inner)."""
        self.inner._check_frame_inds(frame_inds)

    @_remote._redacting_errors()
    def read_test_frame(self) -> np.ndarray:
        """Read the inner backend's UNCROPPED test frame (frame_map-safe)."""
        return self.inner.read_test_frame()

    def detect_grayscale(self, test_img: np.ndarray | None = None) -> bool:
        """Resolve grayscale from the inner, ignoring any passed cropped image.

        Args:
            test_img: Ignored; grayscale is always resolved on the inner's full
                frame so a degenerate (e.g. 1px-wide) crop never breaks detection.

        Returns:
            Whether the video is grayscale (also cached on ``self.grayscale``).
        """
        gs = self.inner.grayscale
        if gs is None:
            gs = self.inner.detect_grayscale()
        self.grayscale = gs
        self._cached_shape = None
        return gs

    def _reader_owner(self) -> VideoBackend:
        """Return the inner backend, whose reader the frames are read with."""
        return self.inner

    def close(self) -> None:
        """Release this wrapper's handle and the inner's, if owned.

        Always releases the wrapper's own (unused) cached reader via
        :meth:`VideoBackend.close`, then cascades to ``inner.close()`` only when
        ``owns_inner`` (a shared-decode mosaic tile leaves the shared inner open).
        """
        super().close()
        if self.owns_inner:
            self.inner.close()

    def _source_frame(self, frame_idx: int) -> tuple[np.ndarray, bool]:
        """Return ``(frame, already_cropped)`` for a single frame.

        Tries the inner's HDF5 crop pushdown first (returns the final cropped
        frame); otherwise delegates to ``inner._read_frame`` (NOT ``get_frame``, so
        the base ``get_frame`` applies the grayscale slice exactly once to our
        cropped result).

        Args:
            frame_idx: Index of frame to read.

        Returns:
            A tuple of the frame and a flag indicating whether it is already
            cropped (pushdown) or still a full source frame.
        """
        read_crop = getattr(self.inner, "read_crop", None)
        if read_crop is not None:
            out = read_crop(frame_idx, self.crop, self.fill)
            if out is not None:
                return out, True
        return self.inner._read_frame(frame_idx), False

    def _apply_view(self, frame: np.ndarray, frame_idx: int) -> np.ndarray:
        """Crop/pad a full source frame into the cropped view.

        Args:
            frame: A full source frame ``(H, W, C)``.
            frame_idx: Reserved for a future per-frame-varying window; unused.

        Returns:
            The cropped frame, materialized as a contiguous owned array.
        """
        return np.ascontiguousarray(crop_frame(frame, self.crop, fill=self.fill))

    def _read_frame(self, frame_idx: int) -> np.ndarray:
        """Read a single cropped frame.

        Args:
            frame_idx: Index of frame to read.

        Returns:
            The cropped frame ``(crop_h, crop_w, C)``.
        """
        src, already_cropped = self._source_frame(frame_idx)
        return src if already_cropped else self._apply_view(src, frame_idx)

    def _read_frames(self, frame_inds: list) -> np.ndarray:
        """Read a list of cropped frames.

        Tries the inner's batched HDF5 crop pushdown first; otherwise reads full
        frames from the inner and crops them. The fully-in-bounds case uses a basic
        slice then ``.copy()`` to defuse aliasing into the inner's reused decode
        buffer; otherwise it pads per-frame via ``crop_frame``.

        Args:
            frame_inds: List of frame indices to read.

        Returns:
            Cropped frames ``(N, crop_h, crop_w, C)``.
        """
        read_crops = getattr(self.inner, "read_crops", None)
        if read_crops is not None:
            out = read_crops(frame_inds, self.crop, self.fill)
            if out is not None:
                return out
        imgs = self.inner._read_frames(frame_inds)
        x1, y1, x2, y2 = self.crop
        h, w = imgs.shape[1], imgs.shape[2]
        if 0 <= x1 and 0 <= y1 and x2 <= w and y2 <= h:
            return imgs[:, y1:y2, x1:x2].copy()
        return np.stack(
            [crop_frame(im, self.crop, fill=self.fill) for im in imgs], axis=0
        )

    def to_crop_coords(self, points: np.ndarray) -> np.ndarray:
        """Map source-frame ``(x, y)`` coordinates into the cropped frame.

        Args:
            points: Coordinate array of shape ``(..., 2)``. NaN values are
                preserved.

        Returns:
            Coordinates translated by ``-(x1, y1)`` (copy-based, NaN-preserving).
        """
        return crop_points(points, self.crop)

    def to_source_coords(self, points: np.ndarray) -> np.ndarray:
        """Map cropped-frame ``(x, y)`` coordinates back to source coordinates.

        Inverse of :meth:`to_crop_coords`.

        Args:
            points: Coordinate array of shape ``(..., 2)``. NaN values are
                preserved.

        Returns:
            Coordinates translated by ``+(x1, y1)`` (copy-based, NaN-preserving).
        """
        return uncrop_points(points, self.crop)
