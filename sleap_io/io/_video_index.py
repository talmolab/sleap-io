"""Timestamps of every frame of a media video, read from its container index.

Frame `k` of a video is the `k`-th frame shown, which is what reading the video from
the start returns. In a video whose frames are not evenly spaced in time (variable
frame rate), frame `k` cannot be found from `k` and the frame rate: its timestamp
is needed. This module reads those timestamps without reading the frames:

- MP4 and MOV keep a table of every frame (sample) in the `moov` box: durations
  (`stts`), display offsets (`ctts`), keyframes (`stss`) and the edit list
  (`elst`). Fragmented MP4 keeps them in a small `moof` box per fragment. Only
  these boxes are read, a few MB at most for hours of video.
- MKV and WebM have no such table. The header of every frame (block) is read and
  its data skipped, which reads a small part of a large file but still touches
  the whole file, so it is only done when asked for (`mode="scan"`).

The timestamps are checked against what FFmpeg (through pyav) reports for the
first frames and frames near the middle and end of the video, and are not used
if they differ.
"""

from __future__ import annotations

import functools
import itertools
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from sleap_io.io import _remote

# MP4 `moov` boxes larger than this are not read (a few MB is typical).
_MAX_MOOV_BYTES = 256 * 1024 * 1024


class FrameTimestamps:
    """Presentation timestamps of every frame of a media video.

    Frame `k` of the video is the `k`-th frame in display order, which is what
    reading a video from the start returns. Its timestamp is `pts[k]`. Backends use
    this to land exactly on a frame in videos whose frames are not evenly spaced in
    time (variable frame rate), where a frame cannot be found from its index and
    the frame rate.

    Attributes:
        pts: Timestamps of the frames in stream time base units, in display order
            (increasing).
        keyframe_pts: Timestamps of the keyframes, increasing. These include
            keyframes before the first frame shown (cut by an edit list), from
            which the first frames are decoded.
        time_base: The time base of the stream, in seconds.
        start_time: The start time of the stream, in stream time base units.
        msec: Time of each frame in milliseconds from `start_time`, which is how
            OpenCV reports the position of the frame it read last.
    """

    def __init__(
        self,
        pts: np.ndarray,
        keyframe_pts: np.ndarray,
        time_base,
        start_time: int,
    ) -> None:
        """Store the timestamps and derive the time of each frame."""
        self.pts = pts
        self.keyframe_pts = keyframe_pts
        self.time_base = time_base
        self.start_time = start_time
        self.msec = (pts - start_time).astype(np.float64) * (float(time_base) * 1000.0)

    def __len__(self) -> int:
        """Return the number of frames."""
        return len(self.pts)

    def index_of_pts(self, pts: int) -> int | None:
        """Return the index of the frame with timestamp `pts`, if any."""
        k = int(np.searchsorted(self.pts, pts))
        return k if k < len(self.pts) and self.pts[k] == pts else None

    def seconds(self, index: int) -> float:
        """Return the time of frame `index` in seconds from the stream start."""
        return float(self.msec[index]) / 1000.0

    def keyframe_at_or_before(self, pts: int) -> int | None:
        """Return the timestamp of the last keyframe at or before `pts`, if any."""
        k = int(np.searchsorted(self.keyframe_pts, pts, side="right")) - 1
        return int(self.keyframe_pts[k]) if k >= 0 else None

    def index_of_msec(self, msec: float) -> int | None:
        """Return the frame shown at `msec` milliseconds, as OpenCV reports it.

        Returns:
            The index of the frame whose time is within a quarter of a frame of
            `msec`, or None if there is no such frame.
        """
        k = int(np.searchsorted(self.msec, msec))
        candidates = [j for j in (k - 1, k) if 0 <= j < len(self.msec)]
        best = min(candidates, key=lambda j: abs(self.msec[j] - msec))
        neighbors = [
            abs(self.msec[j] - self.msec[best])
            for j in (best - 1, best + 1)
            if 0 <= j < len(self.msec)
        ]
        tolerance = 0.25 * min(neighbors) if neighbors else 0.5
        return best if abs(self.msec[best] - msec) <= tolerance else None


class _Samples:
    """Frames (samples) of a video track in decode order, as FFmpeg reports them.

    Attributes:
        pts: Presentation timestamps (int64), in `time_base` units.
        keyframe: Whether each sample is a keyframe.
        discard: Whether each sample is cut by an edit list (decoded, not shown).
        time_base: Time base of `pts`, in seconds.
    """

    def __init__(self, pts, keyframe, discard, time_base: Fraction) -> None:
        """Store the per-sample arrays."""
        self.pts = np.asarray(pts, dtype=np.int64)
        self.keyframe = np.asarray(keyframe, dtype=bool)
        self.discard = np.asarray(discard, dtype=bool)
        self.time_base = time_base


class _FileReader:
    """Reads small byte ranges of a file, hinting the OS not to read ahead."""

    def __init__(self, path: str) -> None:
        """Open `path` for random access reads."""
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_RANDOM", 0)
        self._fd = os.open(path, flags)
        if hasattr(os, "posix_fadvise"):  # pragma: no cover - Linux and macOS
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.size = os.fstat(self._fd).st_size

    def read_at(self, offset: int, n: int) -> bytes:
        """Return up to `n` bytes at `offset` (fewer at the end of the file)."""
        os.lseek(self._fd, offset, os.SEEK_SET)
        return os.read(self._fd, n)

    def close(self) -> None:
        """Close the file."""
        os.close(self._fd)


# --------------------------------------------------------------------------- MP4


def _iter_boxes(read, start: int, end: int):
    """Yield `(type, payload_start, box_end)` for the ISO BMFF boxes in a range.

    Args:
        read: A function `read(offset, n) -> bytes`.
        start: Offset of the first box.
        end: Offset after the last box.
    """
    pos = start
    while pos + 8 <= end:
        head = read(pos, 16)
        size = int.from_bytes(head[0:4], "big")
        kind = bytes(head[4:8])
        header = 8
        if size == 1:
            if len(head) < 16:
                return
            size = int.from_bytes(head[8:16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, min(pos + size, end)
        pos += size


def _children(buf: bytes, start: int = 0, end: int | None = None) -> dict:
    """Return the first child box of each type in `buf[start:end]`, as ranges."""
    found: dict[bytes, tuple[int, int]] = {}
    for kind, payload, box_end in _iter_boxes(
        lambda o, n: buf[o : o + n], start, len(buf) if end is None else end
    ):
        found.setdefault(kind, (payload, box_end))
    return found


def _all_children(buf: bytes, kind: bytes, start: int, end: int) -> list:
    """Return the ranges of every child box of type `kind` in `buf[start:end]`."""
    return [
        (payload, box_end)
        for k, payload, box_end in _iter_boxes(lambda o, n: buf[o : o + n], start, end)
        if k == kind
    ]


def _u32(buf: bytes, pos: int) -> int:
    return int.from_bytes(buf[pos : pos + 4], "big")


def _u64(buf: bytes, pos: int) -> int:
    return int.from_bytes(buf[pos : pos + 8], "big")


def _s32(buf: bytes, pos: int) -> int:
    return int.from_bytes(buf[pos : pos + 4], "big", signed=True)


def _s64(buf: bytes, pos: int) -> int:
    return int.from_bytes(buf[pos : pos + 8], "big", signed=True)


def _table(buf: bytes, pos: int, count: int, columns: int, dtype: str) -> np.ndarray:
    """Return `count` rows of `columns` big-endian 32-bit values at `pos`."""
    n = count * columns
    arr = np.frombuffer(buf, dtype=dtype, count=n, offset=pos)
    return arr.reshape(count, columns).astype(np.int64)


def _mp4_video_track(moov: bytes):
    """Return `(trak range, track_ID, timescale)` of the first video track."""
    for trak_start, trak_end in _all_children(moov, b"trak", 0, len(moov)):
        trak = _children(moov, trak_start, trak_end)
        if b"mdia" not in trak or b"tkhd" not in trak:
            continue
        mdia = _children(moov, *trak[b"mdia"])
        hdlr = mdia.get(b"hdlr")
        if hdlr is None or moov[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
            continue
        tkhd = trak[b"tkhd"][0]
        track_id = _u32(moov, tkhd + (20 if moov[tkhd] == 1 else 12))
        mdhd = mdia[b"mdhd"][0]
        timescale = _u32(moov, mdhd + (20 if moov[mdhd] == 1 else 12))
        return (trak_start, trak_end), track_id, timescale
    return None


def _mp4_edit(moov: bytes, trak: dict, movie_timescale: int, timescale: int):
    """Return `(media_time, duration, offset)` of the track's edit list.

    `media_time` is where the shown part starts in the track (media timescale),
    `duration` how long it is (None for no limit), and `offset` how long empty
    edits delay it. None if the edit list has more than one media edit.
    """
    if b"edts" not in trak:
        return 0, None, 0
    elst = _children(moov, *trak[b"edts"]).get(b"elst")
    if elst is None:
        return 0, None, 0
    pos = elst[0]
    version = moov[pos]
    count = _u32(moov, pos + 4)
    pos += 8
    offset = 0
    media = []
    if count * (20 if version == 1 else 12) > elst[1] - pos:
        # Damaged: more entries than the box holds.
        return None
    for _ in range(count):
        if version == 1:
            duration, media_time = _u64(moov, pos), _s64(moov, pos + 8)
            pos += 20
        else:
            duration, media_time = _u32(moov, pos), _s32(moov, pos + 4)
            pos += 12
        duration = duration * timescale // movie_timescale
        if media_time == -1:
            if media:
                return None
            offset += duration
        else:
            media.append((media_time, duration))
    if len(media) > 1:
        return None
    if not media:
        return 0, None, offset
    media_time, duration = media[0]
    return media_time, (duration or None), offset


def _mp4_samples(path: str) -> _Samples | None:
    """Read the samples of the first video track of an MP4 or MOV file.

    Only the `moov` box (and the `moof` boxes of a fragmented file) are read.

    Returns:
        The samples, or None if the file is not an ISO BMFF file with a video
        track, or uses features not handled here (several media edits).
    """
    reader = _FileReader(path)
    try:
        top = list(_iter_boxes(reader.read_at, 0, reader.size))
        moov_box = next(((p, e) for k, p, e in top if k == b"moov"), None)
        if moov_box is None or moov_box[1] - moov_box[0] > _MAX_MOOV_BYTES:
            return None
        moov = reader.read_at(moov_box[0], moov_box[1] - moov_box[0])
        moof_boxes = [(p, e) for k, p, e in top if k == b"moof"]
        moofs = [reader.read_at(p, e - p) for p, e in moof_boxes]
    finally:
        reader.close()

    mvhd = _children(moov).get(b"mvhd")
    track = _mp4_video_track(moov)
    if mvhd is None or track is None:
        return None
    movie_timescale = _u32(moov, mvhd[0] + (20 if moov[mvhd[0]] == 1 else 12))
    (trak_start, trak_end), track_id, timescale = track
    trak = _children(moov, trak_start, trak_end)
    edit = _mp4_edit(moov, trak, movie_timescale, timescale)
    if edit is None:
        return None
    media_time, edit_duration, edit_offset = edit

    stbl = _children(
        moov,
        *_children(moov, *_children(moov, *trak[b"mdia"])[b"minf"])[b"stbl"],
    )
    stts = stbl[b"stts"][0]
    entries = _table(moov, stts + 8, _u32(moov, stts + 4), 2, ">u4")
    durations = np.repeat(entries[:, 1], entries[:, 0])
    dts = (np.cumsum(durations) - durations).astype(np.int64)
    if b"ctts" in stbl:
        ctts = stbl[b"ctts"][0]
        entries = _table(moov, ctts + 8, _u32(moov, ctts + 4), 2, ">i4")
        offsets = np.repeat(entries[:, 1], entries[:, 0].astype(np.uint32))
    else:
        offsets = np.zeros(len(dts), dtype=np.int64)
    if b"stss" in stbl:
        stss = stbl[b"stss"][0]
        sync = _table(moov, stss + 8, _u32(moov, stss + 4), 1, ">u4")[:, 0] - 1
        keyframe = np.zeros(len(dts), dtype=bool)
        keyframe[sync[(sync >= 0) & (sync < len(dts))]] = True
    else:
        keyframe = np.ones(len(dts), dtype=bool)
    if len(offsets) != len(dts):
        return None

    if moofs:
        end_dts = int(dts[-1] + durations[-1]) if len(dts) else 0
        frag = _mp4_fragment_samples(moov, moofs, track_id, end_dts)
        dts = np.concatenate([dts, frag[0]])
        offsets = np.concatenate([offsets, frag[1]])
        keyframe = np.concatenate([keyframe, frag[2]])

    cts = dts + offsets
    pts = cts - media_time
    discard = cts < media_time
    if edit_duration is not None:
        discard |= cts >= media_time + edit_duration
    if b"edts" in trak and np.any(~discard):
        # As FFmpeg does with an edit list: when the first frame shown starts
        # after the edit (the edit starts within a frame), shift the timestamps so
        # that it starts at 0.
        first_shown = int(pts[~discard].min())
        if first_shown > 0:
            pts = pts - first_shown
    return _Samples(pts + edit_offset, keyframe, discard, Fraction(1, timescale))


def _mp4_fragment_samples(moov: bytes, moofs: list, track_id: int, next_dts: int):
    """Return `(dts, offsets, keyframe)` of a track's samples in `moof` boxes."""
    default_duration = 0
    default_flags = 0
    mvex = _children(moov).get(b"mvex")
    if mvex is not None:
        for start, _ in _all_children(moov, b"trex", *mvex):
            if _u32(moov, start + 4) == track_id:
                default_duration = _u32(moov, start + 12)
                default_flags = _u32(moov, start + 20)
    dts_list, offset_list, key_list = [], [], []
    for moof in moofs:
        for traf_start, traf_end in _all_children(moof, b"traf", 0, len(moof)):
            traf = _children(moof, traf_start, traf_end)
            tfhd = traf[b"tfhd"][0]
            flags = int.from_bytes(moof[tfhd + 1 : tfhd + 4], "big")
            if _u32(moof, tfhd + 4) != track_id:
                continue
            pos = tfhd + 8
            duration, sample_flags = default_duration, default_flags
            if flags & 0x1:
                pos += 8
            if flags & 0x2:
                pos += 4
            if flags & 0x8:
                duration = _u32(moof, pos)
                pos += 4
            if flags & 0x10:
                pos += 4
            if flags & 0x20:
                sample_flags = _u32(moof, pos)
            if b"tfdt" in traf:
                tfdt = traf[b"tfdt"][0]
                next_dts = (
                    _u64(moof, tfdt + 4) if moof[tfdt] == 1 else _u32(moof, tfdt + 4)
                )
            for trun_start, _ in _all_children(moof, b"trun", traf_start, traf_end):
                trun_flags = int.from_bytes(
                    moof[trun_start + 1 : trun_start + 4], "big"
                )
                count = _u32(moof, trun_start + 4)
                pos = trun_start + 8
                first_flags = None
                if trun_flags & 0x1:
                    pos += 4
                if trun_flags & 0x4:
                    first_flags = _u32(moof, pos)
                    pos += 4
                for i in range(count):
                    d, f, o = duration, sample_flags, 0
                    if trun_flags & 0x100:
                        d = _u32(moof, pos)
                        pos += 4
                    if trun_flags & 0x200:
                        pos += 4
                    if trun_flags & 0x400:
                        f = _u32(moof, pos)
                        pos += 4
                    if trun_flags & 0x800:
                        o = _s32(moof, pos)
                        pos += 4
                    if i == 0 and first_flags is not None:
                        f = first_flags
                    dts_list.append(next_dts)
                    offset_list.append(o)
                    key_list.append(not f & 0x01010000)
                    next_dts += d
    return (
        np.asarray(dts_list, dtype=np.int64),
        np.asarray(offset_list, dtype=np.int64),
        np.asarray(key_list, dtype=bool),
    )


# --------------------------------------------------------------------------- MKV

_EBML_UNKNOWN = -1
_MKV_SEGMENT = 0x18538067
_MKV_INFO = 0x1549A966
_MKV_TIMESTAMP_SCALE = 0x2AD7B1
_MKV_TRACKS = 0x1654AE6B
_MKV_TRACK_ENTRY = 0xAE
_MKV_TRACK_NUMBER = 0xD7
_MKV_TRACK_TYPE = 0x83
_MKV_CLUSTER = 0x1F43B675
_MKV_CLUSTER_TIMESTAMP = 0xE7
_MKV_SIMPLE_BLOCK = 0xA3
_MKV_BLOCK_GROUP = 0xA0
_MKV_BLOCK = 0xA1
_MKV_REFERENCE_BLOCK = 0xFB
_MKV_SEEK_HEAD = 0x114D9B74
_MKV_SEEK = 0x4DBB
_MKV_SEEK_ID = 0x53AB
_MKV_SEEK_POSITION = 0x53AC
_MKV_CUES = 0x1C53BB6B
_MKV_CUE_POINT = 0xBB
_MKV_CUE_TRACK_POSITIONS = 0xB7
_MKV_CUE_CLUSTER_POSITION = 0xF1
# Elements that end a cluster of unknown size.
_MKV_TOP_LEVEL = {
    _MKV_CLUSTER,
    0x1C53BB6B,  # Cues
    0x1254C367,  # Tags
    0x1941A469,  # Attachments
    0x1043A770,  # Chapters
    0x114D9B74,  # SeekHead
    _MKV_INFO,
    _MKV_TRACKS,
}


def _vint(buf: bytes, pos: int, keep_marker: bool):
    """Read an EBML variable-size integer. Returns `(value, length)` or None."""
    if pos >= len(buf):
        return None
    first = buf[pos]
    length = 1
    mask = 0x80
    while length <= 8 and not first & mask:
        mask >>= 1
        length += 1
    if length > 8 or pos + length > len(buf):
        return None
    value = first if keep_marker else first & (mask - 1)
    for b in buf[pos + 1 : pos + length]:
        value = (value << 8) | b
    if not keep_marker and value == (1 << (7 * length)) - 1:
        value = _EBML_UNKNOWN
    return value, length


class _EbmlReader:
    """Reads EBML element headers from a file through a small window."""

    def __init__(self, reader: _FileReader, window: int = 4096) -> None:
        """Wrap `reader`, reading `window` bytes at a time."""
        self._reader = reader
        self.size = reader.size
        self._window = window
        self._start = 0
        self._buf = b""

    def bytes_at(self, pos: int, n: int) -> bytes:
        """Return `n` bytes at `pos`, from the window if it holds them."""
        if not (self._start <= pos and pos + n <= self._start + len(self._buf)):
            self._start = pos
            self._buf = self._reader.read_at(pos, max(n, self._window))
        return self._buf[pos - self._start : pos - self._start + n]

    def header(self, pos: int):
        """Return `(id, size, data_start)` of the element at `pos`, or None."""
        head = self.bytes_at(pos, 12)
        element = _vint(head, 0, keep_marker=True)
        if element is None:
            return None
        size = _vint(head, element[1], keep_marker=False)
        if size is None:
            return None
        return element[0], size[0], pos + element[1] + size[1]


def _mkv_uint(data: bytes) -> int:
    return int.from_bytes(data, "big")


def _mkv_samples(path: str, workers: int = 16) -> _Samples | None:
    """Read the frames (blocks) of the first video track of an MKV or WebM file.

    Reads the header of every element and skips the frame data. Each block header
    is a separate small read, and on SSDs and network storage many reads at once
    take about as long as one, so the file is split into parts that `workers`
    threads walk at once: at the clusters (groups of blocks) the file's index
    (Cues) lists, or, without one, at every cluster, found one read each.

    Args:
        path: Path to the file.
        workers: Number of parts read at once.

    Returns:
        The samples, or None if the file is not Matroska, has no video track, or
        stores several frames per block (lacing), or has no video frames.
    """
    reader = _FileReader(path)
    try:
        layout = _mkv_layout(_EbmlReader(reader), reader.size)
    finally:
        reader.close()
    if layout is None:
        return None
    timestamp_scale, video_track, parts = layout

    local = threading.local()
    readers: list[_FileReader] = []
    lock = threading.Lock()

    def walk(part):
        if not isinstance(part[0], int):
            return part  # Walked while finding the clusters (unknown size).
        ebml = getattr(local, "ebml", None)
        if ebml is None:
            file_reader = _FileReader(path)
            with lock:
                readers.append(file_reader)
            ebml = local.ebml = _EbmlReader(file_reader)
        pts: list[int] = []
        keyframe: list[bool] = []
        if not _walk_clusters(ebml, *part, video_track, pts, keyframe):
            return None
        return pts, keyframe

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            walked = list(pool.map(walk, parts))
    finally:
        for file_reader in readers:
            file_reader.close()
    if any(result is None for result in walked):
        return None
    pts = [t for result in walked for t in result[0]]
    keyframe = [k for result in walked for k in result[1]]
    if not pts:
        return None
    return _Samples(
        pts,
        keyframe,
        np.zeros(len(pts), dtype=bool),
        Fraction(timestamp_scale, 1_000_000_000),
    )


def _walk_clusters(ebml, start, stop, video_track, pts, keyframe) -> bool:
    """Collect the video blocks of the clusters in `[start, stop)`.

    Returns:
        False if the range does not start and end at element boundaries or holds
        blocks that cannot be read (lacing).
    """
    pos = start
    while pos < stop:
        element = ebml.header(pos)
        if element is None:
            break  # The end of a truncated file.
        element_id, size, data = element
        if element_id == _MKV_CLUSTER:
            cluster_end = stop if size == _EBML_UNKNOWN else data + size
            pos = _walk_cluster(
                ebml, data, min(cluster_end, stop), video_track, pts, keyframe
            )
            if pos is None:
                return False
        elif size == _EBML_UNKNOWN or element_id not in _MKV_TOP_LEVEL:
            return False
        else:
            pos = data + size
    return pos == stop or stop >= ebml.size


def _mkv_layout(ebml: _EbmlReader, file_size: int):
    """Find an MKV file's timestamp scale, video track, and parts to walk.

    Returns:
        `(timestamp_scale, video_track, parts)`. Each part is a `(start, stop)`
        range of clusters, or, for a cluster of unknown size (written live) found
        without an index, its `(pts, keyframe)` lists, walked here to find its end.
        None if the file is not Matroska or has no video track.
    """
    head = ebml.header(0)
    if head is None or head[0] != 0x1A45DFA3:  # EBML header
        return None
    pos = head[2] + max(head[1], 0)
    segment = ebml.header(pos)
    if segment is None or segment[0] != _MKV_SEGMENT:
        return None
    segment_start = pos = segment[2]
    end = file_size if segment[1] == _EBML_UNKNOWN else segment[2] + segment[1]
    end = min(end, file_size)

    timestamp_scale = 1_000_000
    video_track = None
    cues_pos = None
    parts: list = []
    first_cluster = None
    while pos < end:
        element = ebml.header(pos)
        if element is None:
            break
        element_id, size, data = element
        if element_id == _MKV_CLUSTER:
            if first_cluster is None:
                first_cluster = pos
                if video_track is None:
                    return None  # Tracks come before the clusters.
                index = _mkv_cluster_positions(ebml, segment_start, cues_pos, end)
                if index is not None:
                    starts = sorted({first_cluster, *index})
                    starts = [p for p in starts if first_cluster <= p < end]
                    bounds = starts + [end]
                    return timestamp_scale, video_track, list(zip(bounds, bounds[1:]))
            if size != _EBML_UNKNOWN:
                parts.append((pos, min(data + size, end)))
                pos = data + size
                continue
            pts: list[int] = []
            keyframe: list[bool] = []
            pos = _walk_cluster(ebml, data, end, video_track, pts, keyframe)
            if pos is None:
                return None
            parts.append((pts, keyframe))
            continue
        if size == _EBML_UNKNOWN:
            return None
        if element_id == _MKV_SEEK_HEAD:
            for child_id, seek in _mkv_children(ebml.bytes_at(data, size)):
                fields = dict(_mkv_children(seek)) if child_id == _MKV_SEEK else {}
                if _mkv_uint(fields.get(_MKV_SEEK_ID, b"")) == _MKV_CUES:
                    cues_pos = segment_start + _mkv_uint(fields[_MKV_SEEK_POSITION])
        elif element_id == _MKV_INFO:
            info = ebml.bytes_at(data, size)
            for child_id, child_data in _mkv_children(info):
                if child_id == _MKV_TIMESTAMP_SCALE:
                    timestamp_scale = _mkv_uint(child_data)
        elif element_id == _MKV_TRACKS:
            tracks = ebml.bytes_at(data, size)
            for child_id, entry in _mkv_children(tracks):
                if child_id != _MKV_TRACK_ENTRY or video_track is not None:
                    continue
                fields = dict(_mkv_children(entry))
                if _mkv_uint(fields.get(_MKV_TRACK_TYPE, b"")) == 1:
                    video_track = _mkv_uint(fields.get(_MKV_TRACK_NUMBER, b""))
        pos = data + size
    if video_track is None:
        return None
    return timestamp_scale, video_track, parts


def _mkv_cluster_positions(ebml, segment_start, cues_pos, end) -> list | None:
    """Return the file offsets of the clusters listed in the Cues, if readable."""
    if cues_pos is None or cues_pos >= end:
        return None
    cues = ebml.header(cues_pos)
    if cues is None or cues[0] != _MKV_CUES or cues[1] == _EBML_UNKNOWN:
        return None
    if cues[2] + cues[1] > end:
        return None
    positions = []
    for child_id, point in _mkv_children(ebml.bytes_at(cues[2], cues[1])):
        if child_id != _MKV_CUE_POINT:
            continue
        for field_id, track_positions in _mkv_children(point):
            if field_id != _MKV_CUE_TRACK_POSITIONS:
                continue
            fields = dict(_mkv_children(track_positions))
            if _MKV_CUE_CLUSTER_POSITION in fields:
                positions.append(
                    segment_start + _mkv_uint(fields[_MKV_CUE_CLUSTER_POSITION])
                )
    return positions or None


def _mkv_children(buf: bytes):
    """Yield `(id, data)` for the elements in an in-memory EBML master element."""
    pos = 0
    while pos < len(buf):
        element = _vint(buf, pos, keep_marker=True)
        if element is None:
            return
        size = _vint(buf, pos + element[1], keep_marker=False)
        if size is None or size[0] == _EBML_UNKNOWN:
            return
        data = pos + element[1] + size[1]
        yield element[0], buf[data : data + size[0]]
        pos = data + size[0]


def _walk_cluster(ebml, pos, end, video_track, pts, keyframe) -> int | None:
    """Collect the video blocks of a cluster. Returns where the cluster ends."""
    cluster_time = 0
    while pos < end:
        element = ebml.header(pos)
        if element is None:
            return end
        element_id, size, data = element
        if element_id in _MKV_TOP_LEVEL:
            return pos  # A cluster of unknown size ends at the next one.
        if size == _EBML_UNKNOWN:
            return None
        if data + size > end:
            return end  # Truncated: the block's data is not all in the file.
        if element_id == _MKV_CLUSTER_TIMESTAMP:
            cluster_time = _mkv_uint(ebml.bytes_at(data, size))
        elif element_id in (_MKV_SIMPLE_BLOCK, _MKV_BLOCK_GROUP):
            if element_id == _MKV_SIMPLE_BLOCK:
                block = _block_header(ebml, data)
                is_key = block is not None and bool(block[2] & 0x80)
            else:
                block, is_key = None, True
                child = data
                while child < data + size:
                    sub = ebml.header(child)
                    if sub is None or sub[1] == _EBML_UNKNOWN:
                        return None
                    if sub[0] == _MKV_BLOCK:
                        block = _block_header(ebml, sub[2])
                    elif sub[0] == _MKV_REFERENCE_BLOCK:
                        is_key = False
                    child = sub[2] + sub[1]
            if block is None:
                return None
            track, timecode, flags = block
            if track == video_track:
                if flags & 0x06:  # Lacing: several frames share one timestamp.
                    return None
                pts.append(cluster_time + timecode)
                keyframe.append(is_key)
        pos = data + size
    return pos


def _block_header(ebml, pos: int):
    """Return `(track, relative timecode, flags)` of a Block or SimpleBlock."""
    head = ebml.bytes_at(pos, 12)
    track = _vint(head, 0, keep_marker=False)
    if track is None or len(head) < track[1] + 3:
        return None
    timecode = int.from_bytes(head[track[1] : track[1] + 2], "big", signed=True)
    return track[0], timecode, head[track[1] + 2]


# ------------------------------------------------------------------- entry point

FRAME_TIMESTAMP_MODES = ("auto", "scan", "off")


def _container_kind(format_name: str) -> str | None:
    """Return "mp4" or "mkv" for the formats read here, else None."""
    names = format_name.split(",")
    if "mov" in names or "mp4" in names:
        return "mp4"
    if "matroska" in names or "webm" in names:
        return "mkv"
    return None


def timestamps_may_be_irregular(stream) -> bool:
    """Whether the frames of a pyav video stream may not be evenly spaced in time.

    Only the stream header is read. A stream is taken to be evenly spaced when the
    header has a frame count (MP4, MOV) that matches its duration times its frame
    rate, and its average frame rate matches its nominal one.

    Args:
        stream: A pyav video stream.

    Returns:
        True if the header does not show evenly spaced frames, or has no frame
        count (MKV).
    """
    n_frames = int(stream.frames)
    average_rate, base_rate = stream.average_rate, stream.base_rate
    if n_frames <= 0 or not average_rate or not base_rate:
        return True
    duration = stream.duration
    if (
        duration is not None
        and abs(float(duration * stream.time_base * base_rate) - n_frames) >= 0.5
    ):
        return True
    return abs(float(average_rate / base_rate) - 1.0) > 1e-3


def frame_timestamps(
    filename, mode: str = "auto", stream=None
) -> FrameTimestamps | None:
    """Return the timestamp of every frame of a video, when the mode calls for it.

    Args:
        filename: Path to a media video.
        mode: When to read the timestamps:

            - `"auto"`: for MP4 and MOV files whose header does not show evenly
              spaced frames. Only the file's index is read (milliseconds, even for
              very large files).
            - `"scan"`: for every MP4, MOV, MKV and WebM file. MKV and WebM have no
              index of their frames, so the header of every frame is read (about
              1% of a large file; about 2 s per hour of video on an SSD).
            - `"off"`: never.
        stream: The video stream of `filename` opened with pyav, if at hand, to
            read its header from instead of opening the file again.

    Returns:
        The timestamps (cached per file), or None when the mode does not call for
        them, pyav is not installed, `filename` is a URL or not an MP4, MOV, MKV
        or WebM file, or the timestamps cannot be read or do not match what FFmpeg
        reports.
    """
    if mode not in FRAME_TIMESTAMP_MODES:
        raise ValueError(
            f"frame_timestamps must be one of {FRAME_TIMESTAMP_MODES}, got {mode!r}."
        )
    if mode == "off" or "av" not in sys.modules:
        return None
    if not isinstance(filename, (str, Path)):
        return None
    filename = str(filename)
    if _remote._is_url(filename):
        return None
    import av

    try:
        stat = os.stat(filename)
        if stream is None:
            with av.open(filename) as container:
                if not container.streams.video:
                    return None
                kind = _container_kind(container.format.name)
                irregular = timestamps_may_be_irregular(container.streams.video[0])
        else:
            kind = _container_kind(stream.container.format.name)
            irregular = timestamps_may_be_irregular(stream)
        if kind is None or (mode == "auto" and (kind == "mkv" or not irregular)):
            return None
        return _read_timestamps(
            os.path.abspath(filename), stat.st_size, stat.st_mtime_ns, kind
        )
    except Exception:
        # A file this module cannot parse (a damaged or unusual index) may still be
        # one the video plugins can read without the timestamps.
        return None


@functools.lru_cache(maxsize=32)
def _read_timestamps(
    path: str, size: int, mtime_ns: int, kind: str
) -> FrameTimestamps | None:
    """Read and check the frame timestamps of a file (cached by path and stat)."""
    samples = _mp4_samples(path) if kind == "mp4" else _mkv_samples(path)
    if samples is None or not np.any(~samples.discard):
        return None
    return _checked_timestamps(path, samples)


def _checked_timestamps(path: str, samples: _Samples) -> FrameTimestamps | None:
    """Build the timestamps of the frames shown, if FFmpeg reports the same.

    The samples are compared with the packets pyav (FFmpeg) reads at the start,
    middle and end of the video. Frames before the first one decoded (frames of
    an open GOP that a stream cut at a keyframe cannot decode) are left out.
    """
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        if stream.time_base != samples.time_base or not _matches_demuxer(
            container, stream, samples
        ):
            return None
        start_time = int(stream.start_time or 0)
    with av.open(path) as container:
        first = next(container.decode(video=0))
    pts = np.sort(samples.pts[~samples.discard])
    if np.any(np.diff(pts) <= 0):
        return None
    pts = pts[pts >= first.pts]
    if len(pts) == 0 or pts[0] != first.pts:  # pragma: no cover
        # Defensive: the first frame decoded comes from one of the packets.
        return None
    keyframe_pts = np.sort(samples.pts[samples.keyframe])
    return FrameTimestamps(pts, keyframe_pts, samples.time_base, start_time)


def _matches_demuxer(container, stream, samples: _Samples, count: int = 12) -> bool:
    """Whether pyav reads the same packets as `samples` at the start, middle, end.

    Compares timestamp, keyframe and discard flags of `count` packets at the start
    of the video and after seeks to keyframes near the middle and the end.
    """
    rows = list(
        zip(
            samples.pts.tolist(),
            samples.keyframe.tolist(),
            samples.discard.tolist(),
        )
    )

    def packets():
        return [
            (p.pts, bool(p.is_keyframe), bool(p.is_discard))
            for p in itertools.islice(
                (p for p in container.demux(stream) if p.size), count
            )
        ]

    if packets() != rows[:count]:
        return False
    keyframes = np.flatnonzero(samples.keyframe)
    for fraction in (0.5, 0.97):
        before = keyframes[keyframes <= int(fraction * (len(rows) - 1))]
        container.seek(rows[int(before[-1]) if len(before) else 0][0], stream=stream)
        got = packets()
        # The seek lands on a keyframe at or before the one asked for (MP4 seeks by
        # decode time): compare from that keyframe.
        landed = [k for k in keyframes if rows[k] == got[0]] if got else []
        if len(landed) != 1:
            return False
        start = int(landed[0])
        if got != rows[start : start + len(got)]:
            return False
    return True
