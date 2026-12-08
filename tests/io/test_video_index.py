"""Tests for reading frame timestamps from container indices (`_video_index`)."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sleap_io.io._video_index import (
    FrameTimestamps,
    _checked_timestamps,
    _mkv_samples,
    _mp4_samples,
    _read_timestamps,
    _Samples,
    frame_timestamps,
    timestamps_may_be_irregular,
)
from tests.fixtures.videos import (
    VFR_VIDEO_FRAMES,
    vfr_pts_ms,
    write_marker_video,
)


def _demuxed(path: str) -> list[tuple[int, bool, bool]]:
    """`(pts, keyframe, discard)` of every video packet, as FFmpeg (pyav) reads."""
    av = pytest.importorskip("av")
    with av.open(path) as container:
        return [
            (p.pts, bool(p.is_keyframe), bool(p.is_discard))
            for p in container.demux(video=0)
            if p.size
        ]


def _rows(samples: _Samples) -> list[tuple[int, bool, bool]]:
    return list(
        zip(
            samples.pts.tolist(),
            samples.keyframe.tolist(),
            samples.discard.tolist(),
        )
    )


def _ffmpeg(*args) -> None:
    import imageio_ffmpeg

    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *map(str, args)],
        check=True,
    )


def _samples(path: str) -> _Samples | None:
    return (
        _mkv_samples(path) if path.endswith((".mkv", ".webm")) else _mp4_samples(path)
    )


# ------------------------------------------------------------- real files


@pytest.mark.parametrize("ext", ["mp4", "mov", "mkv"])
@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_samples_match_ffmpeg(tmp_path, ext, codec):
    """Every frame's timestamp, keyframe and discard flag, as FFmpeg reads them."""
    path = write_marker_video(
        tmp_path / f"vfr.{ext}", vfr_pts_ms(), codec=codec, height=160, width=160
    )
    samples = _samples(path)
    assert _rows(samples) == _demuxed(path)
    assert len(samples.pts) == VFR_VIDEO_FRAMES


@pytest.mark.parametrize(
    "args",
    [
        ["-ss", "1.0", "-i", "{src}", "-c", "copy"],  # Edit list cuts the start.
        ["-ss", "1.0", "-t", "1.5", "-i", "{src}", "-c", "copy"],  # And the end.
        ["-itsoffset", "1.5", "-i", "{src}", "-c", "copy"],  # Empty edit.
        ["-i", "{src}", "-c", "copy", "-use_editlist", "0"],
        ["-i", "{src}", "-c", "copy", "-movflags", "+faststart"],
        ["-i", "{src}", "-c", "copy", "-movflags", "frag_keyframe+empty_moov"],
        [
            "-i",
            "{src}",
            "-c",
            "copy",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof",
        ],
        ["-i", "{src}", "-c", "copy", "-movflags", "frag_keyframe"],
    ],
)
@pytest.mark.parametrize("codec", ["libx264", "libx265"])
def test_mp4_samples_match_ffmpeg_remuxed(tmp_path, args, codec):
    """MP4 cut, delayed, rearranged or fragmented by FFmpeg without re-encoding."""
    src = write_marker_video(
        tmp_path / "src.mp4", vfr_pts_ms(), codec=codec, height=160, width=160
    )
    out = tmp_path / "out.mp4"
    _ffmpeg(*[a.format(src=src) for a in args], out)
    assert _rows(_mp4_samples(out.as_posix())) == _demuxed(out.as_posix())


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["-live", "1"],  # Clusters of unknown size, no index (Cues).
        ["-cluster_time_limit", "200"],
        ["-reserve_index_space", "50000"],  # Index (Cues) before the clusters.
    ],
)
def test_mkv_samples_match_ffmpeg_remuxed(tmp_path, args):
    """MKV written by FFmpeg in several layouts, whole and truncated."""
    src = write_marker_video(tmp_path / "src.mp4", vfr_pts_ms())
    out = tmp_path / "out.mkv"
    _ffmpeg("-i", src, "-c", "copy", *args, out)
    assert _rows(_mkv_samples(out.as_posix())) == _demuxed(out.as_posix())

    # A recording cut off while it was written (no index at the end).
    data = out.read_bytes()
    truncated = tmp_path / "truncated.mkv"
    truncated.write_bytes(data[: int(len(data) * 0.6)])
    samples = _mkv_samples(truncated.as_posix())
    assert _rows(samples) == _demuxed(truncated.as_posix())
    assert 0 < len(samples.pts) < VFR_VIDEO_FRAMES


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_samples_with_audio_track_first(tmp_path, ext):
    """The video track is found after an audio track, and its packets alone read."""
    src = write_marker_video(tmp_path / "src.mp4", vfr_pts_ms())
    out = tmp_path / f"av.{ext}"
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4",
        "-i",
        src,
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:v",
        "copy",
        out,
    )
    assert _rows(_samples(out.as_posix())) == _demuxed(out.as_posix())


def test_samples_of_other_files(tmp_path, centered_pair_frame_paths):
    """Files that are not MP4 or MKV, or have no video track, have no samples."""
    jpeg = centered_pair_frame_paths[0]
    assert _mp4_samples(jpeg) is None
    assert _mkv_samples(jpeg) is None

    audio = tmp_path / "audio.mkv"
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", audio)
    assert _mkv_samples(audio.as_posix()) is None
    audio = tmp_path / "audio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", audio)
    assert _mp4_samples(audio.as_posix()) is None


# ------------------------------------------------------ synthetic MP4 boxes


def _box(kind: bytes, *children: bytes) -> bytes:
    payload = b"".join(children)
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def _full_box(kind: bytes, version: int, flags: int, payload: bytes) -> bytes:
    return _box(kind, bytes([version]) + flags.to_bytes(3, "big") + payload)


def _u(value: int, size: int = 4) -> bytes:
    return value.to_bytes(size, "big", signed=value < 0)


def _trak(track_id, timescale, handler, stbl, edts=b"", version=1) -> bytes:
    if version == 1:
        tkhd = _full_box(b"tkhd", 1, 0, _u(0, 8) * 2 + _u(track_id) + bytes(64))
        mdhd = _full_box(b"mdhd", 1, 0, _u(0, 8) * 2 + _u(timescale) + _u(0, 8))
    else:
        tkhd = _full_box(b"tkhd", 0, 0, _u(0) * 2 + _u(track_id) + bytes(64))
        mdhd = _full_box(b"mdhd", 0, 0, _u(0) * 2 + _u(timescale) + _u(0))
    hdlr = _full_box(b"hdlr", 0, 0, _u(0) + handler + bytes(12))
    minf = _box(b"minf", _box(b"stbl", *stbl))
    return _box(b"trak", tkhd, edts, _box(b"mdia", mdhd, hdlr, minf))


def _stbl(stts, ctts=None, stss=None) -> list[bytes]:
    boxes = [
        _full_box(
            b"stts",
            0,
            0,
            _u(len(stts)) + b"".join(_u(c) + _u(d) for c, d in stts),
        )
    ]
    if ctts is not None:
        boxes.append(
            _full_box(
                b"ctts",
                1,
                0,
                _u(len(ctts)) + b"".join(_u(c) + _u(o) for c, o in ctts),
            )
        )
    if stss is not None:
        boxes.append(
            _full_box(b"stss", 0, 0, _u(len(stss)) + b"".join(_u(n) for n in stss))
        )
    return boxes


def _elst(*entries) -> bytes:
    """Version 1 edit list: `(segment_duration, media_time)` entries."""
    payload = _u(len(entries)) + b"".join(
        _u(d, 8) + _u(m, 8) + _u(1 << 16) for d, m in entries
    )
    return _box(b"edts", _full_box(b"elst", 1, 0, payload))


def _mvhd(timescale: int) -> bytes:
    return _full_box(b"mvhd", 1, 0, _u(0, 8) * 2 + _u(timescale) + bytes(88))


def test_mp4_samples_version_1_boxes_and_edits(tmp_path):
    """Version 1 boxes, an empty edit, and an edit that cuts the start and end.

    Samples: decode times 0, 100, 200, 300, 350 and display offset 100, so
    display times 100, 200, 300, 400, 450 (media timescale 1000). The edits: 300
    empty (movie timescale 600, so 500 in the media timescale), then media from
    150 for 180 (300). The first sample shows before 150 and the last after 450,
    so both are cut (discarded); the first one shown (at 200) starts 50 after the
    edit, so every timestamp moves 50 earlier (as FFmpeg does), then 500 later.
    """
    stbl = _stbl([(3, 100), (2, 50)], ctts=[(5, 100)], stss=[1, 4])
    sound = _trak(1, 48000, b"soun", _stbl([(1, 1024)]))
    no_media = _box(b"trak", _full_box(b"tkhd", 0, 0, bytes(80)))
    video = _trak(2, 1000, b"vide", stbl, edts=_elst((300, -1), (180, 150)))
    path = tmp_path / "v1.mp4"
    path.write_bytes(
        _box(b"ftyp", b"isom")
        + _box(b"moov", _mvhd(600), sound, no_media, video)
        + _box(b"mdat")
    )
    samples = _mp4_samples(path.as_posix())
    assert samples.time_base == Fraction(1, 1000)
    assert samples.pts.tolist() == [400, 500, 600, 700, 750]
    assert samples.keyframe.tolist() == [True, False, False, True, False]
    assert samples.discard.tolist() == [True, False, False, False, True]


def test_mp4_samples_edit_lists_not_handled(tmp_path):
    """Several media edits, or an empty edit after media, are not read."""
    stbl = _stbl([(4, 100)])
    for edits in [((100, 0), (100, 200)), ((100, 0), (100, -1))]:
        path = tmp_path / "edits.mp4"
        path.write_bytes(
            _box(b"moov", _mvhd(1000), _trak(1, 1000, b"vide", stbl, _elst(*edits)))
        )
        assert _mp4_samples(path.as_posix()) is None
        assert _read_timestamps(path.as_posix(), 0, len(edits), "mp4") is None

    # Only empty edits, and an edit box without an edit list.
    path = tmp_path / "empty_edits.mp4"
    path.write_bytes(
        _box(b"moov", _mvhd(1000), _trak(1, 1000, b"vide", stbl, _elst((50, -1))))
    )
    assert _mp4_samples(path.as_posix()).pts.tolist() == [50, 150, 250, 350]
    path.write_bytes(
        _box(b"moov", _mvhd(1000), _trak(1, 1000, b"vide", stbl, _box(b"edts"), 0))
    )
    samples = _mp4_samples(path.as_posix())
    assert samples.pts.tolist() == [0, 100, 200, 300]
    assert samples.keyframe.all()


def test_mp4_samples_fragments(tmp_path):
    """Samples of a fragmented MP4, with every optional field of its boxes."""
    trex = _full_box(b"trex", 0, 0, _u(1) + _u(1) + _u(40) + _u(10) + _u(0x10000))
    other_trex = _full_box(b"trex", 0, 0, _u(2) + _u(1) + _u(99) + _u(10) + _u(0))
    moov = _box(
        b"moov",
        _mvhd(1000),
        _trak(1, 1000, b"vide", _stbl([]), version=0),
        _box(b"mvex", other_trex, trex),
    )
    tfhd = _full_box(
        b"tfhd",
        0,
        0x1 | 0x2 | 0x8 | 0x10 | 0x20,
        _u(1) + _u(0, 8) + _u(1) + _u(33) + _u(10) + _u(0x10000),
    )
    trun = _full_box(
        b"trun",
        1,
        0x1 | 0x4 | 0x100 | 0x200 | 0x400 | 0x800,
        _u(3)
        + _u(0)
        + _u(0)  # First sample: sync.
        + _u(33)
        + _u(10)
        + _u(0x10000)
        + _u(33)
        + _u(33)
        + _u(10)
        + _u(0x10000)
        + _u(-33)
        + _u(34)
        + _u(10)
        + _u(0x1000000)
        + _u(0),
    )
    other_track = _box(b"traf", _full_box(b"tfhd", 0, 0, _u(2)))
    moof1 = _box(
        b"moof",
        _box(
            b"traf",
            tfhd,
            _full_box(b"tfdt", 1, 0, _u(1000, 8)),
            trun,
        ),
        other_track,
    )
    # Defaults from `trex`, decode time continued from the first fragment.
    moof2 = _box(
        b"moof",
        _box(b"traf", _full_box(b"tfhd", 0, 0, _u(1)), _full_box(b"trun", 0, 0, _u(2))),
    )
    # The first fragment again, with a 32-bit decode time.
    moof3 = _box(
        b"moof",
        _box(
            b"traf",
            _full_box(b"tfhd", 0, 0, _u(1)),
            _full_box(b"tfdt", 0, 0, _u(5000)),
            _full_box(b"trun", 0, 0, _u(1)),
        ),
    )
    path = tmp_path / "fragments.mp4"
    large_free = _u(1) + b"free" + _u(24, 8) + bytes(8)  # 64-bit box size.
    path.write_bytes(
        moov
        + moof1
        + _box(b"mdat")
        + large_free
        + moof2
        + moof3
        + _u(0)
        + b"mdat"
        + bytes(5)  # Size 0: to the end of the file.
    )
    samples = _mp4_samples(path.as_posix())
    assert samples.pts.tolist() == [1033, 1000, 1066, 1100, 1140, 5000]
    assert samples.keyframe.tolist() == [True, False, False, False, False, False]
    assert not samples.discard.any()

    # Without defaults (no `mvex`): every sample is a keyframe.
    moov = _box(b"moov", _mvhd(1000), _trak(1, 1000, b"vide", _stbl([]), version=0))
    moof = _box(
        b"moof",
        _box(
            b"traf",
            _full_box(b"tfhd", 0, 0x8, _u(1) + _u(25)),
            _full_box(b"trun", 0, 0, _u(2)),
        ),
    )
    path.write_bytes(moov + moof)
    samples = _mp4_samples(path.as_posix())
    assert samples.pts.tolist() == [0, 25]
    assert samples.keyframe.all()


def test_mp4_samples_malformed(tmp_path):
    """Files whose boxes cannot be read have no samples."""
    path = tmp_path / "bad.mp4"
    for data in [
        b"",
        _u(4) + b"moov",  # Size smaller than the header.
        _u(1) + b"moov" + _u(4),  # Truncated 64-bit size.
        _box(b"moov", _mvhd(1000)),  # No track.
        _box(b"moov", _trak(1, 1000, b"vide", _stbl([(2, 10)]))),  # No mvhd.
        # More display offsets than samples.
        _box(
            b"moov",
            _mvhd(1000),
            _trak(1, 1000, b"vide", _stbl([(2, 10)], ctts=[(3, 0)])),
        ),
    ]:
        path.write_bytes(data)
        assert _mp4_samples(path.as_posix()) is None


# ------------------------------------------------------ synthetic MKV elements


def _el(element_id: int, *children: bytes, unknown_size: bool = False) -> bytes:
    payload = b"".join(children)
    size = (
        b"\x01\xff\xff\xff\xff\xff\xff\xff"
        if unknown_size
        else b"\x01" + len(payload).to_bytes(7, "big")
    )
    return (
        element_id.to_bytes((element_id.bit_length() + 7) // 8, "big") + size + payload
    )


def _uint_el(element_id: int, value: int) -> bytes:
    return _el(element_id, value.to_bytes(4, "big"))


def _block(track: int, timecode: int, flags: int) -> bytes:
    return (
        bytes([0x80 | track])
        + timecode.to_bytes(2, "big", signed=True)
        + bytes([flags])
        + b"frame"
    )


EBML = _el(0x1A45DFA3, _el(0x4282, b"matroska"))
INFO = _el(0x1549A966, _uint_el(0x2AD7B1, 1_000_000))
VIDEO_TRACK = _el(0xAE, _uint_el(0xD7, 1), _uint_el(0x83, 1))
AUDIO_TRACK = _el(0xAE, _uint_el(0xD7, 2), _uint_el(0x83, 2))
TRACKS = _el(0x1654AE6B, AUDIO_TRACK, VIDEO_TRACK, _el(0xBF, b"\x00"))


def _segment(*children: bytes, unknown_size: bool = False) -> bytes:
    return EBML + _el(0x18538067, *children, unknown_size=unknown_size)


def _cluster(timestamp: int, *blocks: bytes, unknown_size: bool = False) -> bytes:
    return _el(
        0x1F43B675, _uint_el(0xE7, timestamp), *blocks, unknown_size=unknown_size
    )


def test_mkv_samples_block_groups(tmp_path):
    """Blocks in groups are keyframes unless they reference another block."""
    cluster = _cluster(
        1000,
        _el(0xA3, _block(1, 0, 0x80)),
        _el(0xA0, _el(0xA1, _block(1, 33, 0)), _el(0xFB, b"\xdf")),
        _el(0xA0, _el(0xA1, _block(1, 66, 0)), _el(0x9B, b"\x21")),
        _el(0xA3, _block(2, 10, 0x80)),  # Audio.
        _el(0xBF, b"\x00"),  # CRC-32, skipped.
    )
    path = tmp_path / "groups.mkv"
    path.write_bytes(_segment(INFO, TRACKS, cluster))
    samples = _mkv_samples(path.as_posix())
    assert samples.pts.tolist() == [1000, 1033, 1066]
    assert samples.keyframe.tolist() == [True, False, True]
    assert samples.time_base == Fraction(1, 1000)

    # Live: a segment and clusters of unknown size, and a timestamp scale.
    info = _el(0x1549A966, _uint_el(0x2AD7B1, 100_000))
    path.write_bytes(
        _segment(
            info,
            TRACKS,
            _cluster(0, _el(0xA3, _block(1, 0, 0x80)), unknown_size=True),
            _cluster(5, _el(0xA3, _block(1, 0, 0)), unknown_size=True),
            unknown_size=True,
        )
    )
    samples = _mkv_samples(path.as_posix())
    assert samples.pts.tolist() == [0, 5]
    assert samples.time_base == Fraction(1, 10_000)


def _seek_head(element_id: bytes, offset: int) -> bytes:
    seek = _el(0x4DBB, _el(0x53AB, element_id), _uint_el(0x53AC, offset))
    return _el(0x114D9B74, seek)


CUES_ID = b"\x1c\x53\xbb\x6b"


def _cues(*positions: int, extra: bytes = b"") -> bytes:
    points = [
        _el(0xBB, _uint_el(0xB3, 0), _el(0xB7, _uint_el(0xF7, 1), _uint_el(0xF1, p)))
        for p in positions
    ]
    return _el(0x1C53BB6B, *points, extra)


def _indexed_mkv(n_clusters: int = 4) -> tuple[bytes, list[int]]:
    """Segment children of an MKV whose Cues, before the clusters, list every other one.

    Returns the children and the offsets of the clusters in the segment.
    """
    clusters = [
        _cluster(i * 100, _el(0xA3, _block(1, 0, 0x80)), _el(0xA3, _block(1, 33, 0)))
        for i in range(n_clusters)
    ]
    # A cue point with a track position but no cluster position.
    extra = _el(0xBB, _uint_el(0xB3, 0), _el(0xB7, _uint_el(0xF7, 1)))
    n_cued = len(range(1, n_clusters, 2))
    head = len(_seek_head(CUES_ID, 0) + INFO + TRACKS)
    pos = head + len(_cues(*[0] * n_cued, extra=extra))
    starts = []
    for cluster in clusters:
        starts.append(pos)
        pos += len(cluster)
    body = (
        _seek_head(CUES_ID, head)
        + INFO
        + TRACKS
        + _cues(*starts[1::2], extra=extra)
        + b"".join(clusters)
    )
    return body, starts


def test_mkv_samples_with_index(tmp_path):
    """Clusters listed in the index (Cues) are read in parts, one per cue."""
    body, starts = _indexed_mkv()
    data = _segment(body)
    segment_data = len(data) - len(body)
    clusters = data[segment_data + starts[0] :]
    path = tmp_path / "cues.mkv"
    path.write_bytes(data)
    samples = _mkv_samples(path.as_posix(), workers=2)
    assert samples.pts.tolist() == [0, 33, 100, 133, 200, 233, 300, 333]
    assert samples.keyframe.tolist() == [True, False] * 4

    # Cut off in the header of the third cluster: the clusters before it.
    path.write_bytes(data[: segment_data + starts[2] + 3])
    assert _mkv_samples(path.as_posix()).pts.tolist() == [0, 33, 100, 133]

    # The SeekHead points past the end, at something else than Cues, at Cues of
    # unknown size, or at Cues that run past the end of the file: the clusters
    # are found one by one instead.
    head = INFO + TRACKS
    for seek_head, cues in [
        (_seek_head(CUES_ID, 10_000), b""),
        (_seek_head(CUES_ID, 5), b""),
    ]:
        path.write_bytes(_segment(seek_head + head + cues + clusters))
        assert len(_mkv_samples(path.as_posix()).pts) == 8
    offset = len(_seek_head(CUES_ID, 0) + head)
    path.write_bytes(
        _segment(
            _seek_head(CUES_ID, offset)
            + head
            + _el(0x1C53BB6B, unknown_size=True)
            + clusters
        )
    )
    assert _mkv_samples(path.as_posix()) is None  # Unknown size at the top level.
    path.write_bytes(_segment(_seek_head(CUES_ID, offset) + head + _cues(0)[:-2]))
    assert _mkv_samples(path.as_posix()) is None  # No clusters at all.
    after = offset + len(clusters)  # Cues after the clusters, cut off.
    path.write_bytes(
        _segment(_seek_head(CUES_ID, after) + head + clusters + _cues(0)[:-2])
    )
    assert len(_mkv_samples(path.as_posix()).pts) == 8

    # An index that points inside a cluster is not followed.
    bad = body.replace(_uint_el(0xF1, starts[1]), _uint_el(0xF1, starts[1] + 12))
    path.write_bytes(_segment(bad))
    assert _mkv_samples(path.as_posix()) is None


def test_mkv_samples_malformed(tmp_path):
    """Files whose elements cannot be read, or laced blocks, have no samples."""
    block = _el(0xA3, _block(1, 0, 0x80))
    path = tmp_path / "bad.mkv"
    for data in [
        b"",
        b"not matroska",
        EBML + _el(0x1549A966),  # No segment.
        _segment(INFO, _el(0x1654AE6B, AUDIO_TRACK), _cluster(0, block)),
        _segment(INFO, _cluster(0, block, unknown_size=True)),  # Before tracks.
        _segment(INFO, TRACKS, _cluster(0, _el(0xA3, _block(1, 0, 0x82)))),  # Laced.
        _segment(INFO, TRACKS, _el(0x1254C367, unknown_size=True)),
        _segment(INFO, TRACKS, _cluster(0, _el(0xA0, _el(0xA1, unknown_size=True)))),
        _segment(INFO, TRACKS, _cluster(0, _el(0xA3, unknown_size=True))),
        _segment(INFO, TRACKS, _cluster(0, _el(0xA3, b"\x81"))),  # Short block.
        _segment(INFO, TRACKS, _cluster(0, _el(0xA0, _el(0xFB, b"\x01")))),
        _segment(INFO, TRACKS, b"\x00"),  # Not an element ID.
        _segment(INFO, TRACKS, b"\x1f\x43\xb6\x75\x00"),  # Not an element size.
        _segment(INFO, _el(0x1654AE6B, AUDIO_TRACK)),  # No clusters, no video.
        # A laced block in a cluster of unknown size.
        _segment(
            INFO,
            TRACKS,
            _cluster(0, _el(0xA3, _block(1, 0, 0x82)), unknown_size=True),
        ),
    ]:
        path.write_bytes(data)
        assert _mkv_samples(path.as_posix()) is None, data

    # Unreadable or unknown-size children of Info are skipped.
    for info in [
        _el(0x1549A966, b"\x00"),
        _el(0x1549A966, _el(0x2AD7B1, unknown_size=True)),
    ]:
        path.write_bytes(_segment(info, TRACKS, _cluster(0, block)))
        assert _mkv_samples(path.as_posix()).pts.tolist() == [0]

    # A cluster cut off in a block header, and a cluster cut off in its size.
    path.write_bytes(_segment(INFO, TRACKS, _cluster(0, block, block))[:-12])
    assert _mkv_samples(path.as_posix()).pts.tolist() == [0]
    path.write_bytes(_segment(INFO, TRACKS, _cluster(0, block)) + b"\x1f\x43\xb6\x75")
    assert _mkv_samples(path.as_posix()).pts.tolist() == [0]


# --------------------------------------------------- timestamps of frames shown


def test_frame_timestamps_modes(vfr_video_path, centered_pair_low_quality_path):
    """When the timestamps are read: "auto", "scan" and "off"."""
    pytest.importorskip("av")
    is_mkv = vfr_video_path.endswith(".mkv")
    auto = frame_timestamps(vfr_video_path)
    assert (auto is None) == is_mkv  # MKV has no index to read them from.
    scan = frame_timestamps(vfr_video_path, mode="scan")
    assert len(scan) == VFR_VIDEO_FRAMES
    assert frame_timestamps(vfr_video_path, mode="off") is None

    # Constant frame rate MP4: only when asked for.
    assert frame_timestamps(centered_pair_low_quality_path) is None
    assert len(frame_timestamps(centered_pair_low_quality_path, mode="scan")) == 1100

    with pytest.raises(ValueError, match="frame_timestamps"):
        frame_timestamps(vfr_video_path, mode="always")


def test_frame_timestamps_not_read(tmp_path, centered_pair_frame_paths):
    """URLs, missing files, AVI, images and audio have no frame timestamps."""
    av = pytest.importorskip("av")
    assert frame_timestamps("https://example.com/video.mp4", mode="scan") is None
    assert frame_timestamps((tmp_path / "missing.mp4").as_posix(), "scan") is None
    assert frame_timestamps(["a.mp4"], mode="scan") is None
    avi = write_marker_video(tmp_path / "vfr.avi", vfr_pts_ms())
    assert frame_timestamps(avi, mode="scan") is None
    audio = tmp_path / "audio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=duration=1", audio)
    assert frame_timestamps(audio.as_posix(), mode="scan") is None

    # With the stream at hand, its header is read from it.
    mp4 = write_marker_video(tmp_path / "vfr.mp4", vfr_pts_ms())
    with av.open(mp4) as container:
        stream = container.streams.video[0]
        assert timestamps_may_be_irregular(stream)
        assert len(frame_timestamps(mp4, stream=stream)) == VFR_VIDEO_FRAMES
    with av.open(avi) as container:
        assert frame_timestamps(avi, "scan", container.streams.video[0]) is None


def test_frame_timestamps_cached(vfr_video_path):
    """The timestamps of a file are read once, until the file changes."""
    first = frame_timestamps(vfr_video_path, mode="scan")
    assert frame_timestamps(vfr_video_path, mode="scan") is first


def test_frame_timestamps_shared_timestamp(tmp_path):
    """Frames that share a timestamp cannot be told apart by it."""
    av = pytest.importorskip("av")
    source = write_marker_video(tmp_path / "source.mkv", vfr_pts_ms(30))
    path = tmp_path / "shared.mkv"
    with av.open(source) as src, av.open(path.as_posix(), "w") as dst:
        in_stream = src.streams.video[0]
        out_stream = dst.add_stream_from_template(in_stream)
        for packet in src.demux(in_stream):
            if packet.size == 0:
                continue
            if packet.pts == vfr_pts_ms(30)[11]:
                packet.pts = vfr_pts_ms(30)[10]
            packet.stream = out_stream
            dst.mux(packet)
    assert _mkv_samples(path.as_posix()) is not None
    assert frame_timestamps(path.as_posix(), mode="scan") is None


def test_checked_timestamps_must_match_ffmpeg(vfr_video_path):
    """Timestamps that differ from what FFmpeg reads are not used."""
    samples = _samples(vfr_video_path)
    assert len(_checked_timestamps(vfr_video_path, samples)) == VFR_VIDEO_FRAMES

    def changed(**fields):
        values = dict(
            pts=samples.pts.copy(),
            keyframe=samples.keyframe.copy(),
            discard=samples.discard.copy(),
            time_base=samples.time_base,
        )
        values.update(fields)
        return _Samples(**values)

    wrong_start = samples.pts.copy()
    wrong_start[0] += 1
    wrong_end = samples.pts.copy()
    wrong_end[-1] += 1
    # Keyframes that are not the real ones: FFmpeg's seek lands on a keyframe
    # that is not in the list.
    only_fake = np.zeros_like(samples.keyframe)
    only_fake[[0, 44]] = True
    for wrong in [
        changed(time_base=Fraction(1, 7)),
        changed(pts=wrong_start),
        changed(pts=wrong_end),
        changed(keyframe=only_fake),
    ]:
        assert _checked_timestamps(vfr_video_path, wrong) is None


def test_frame_timestamps_lookups(vfr_video_path):
    """Lookups by timestamp, by time in ms, and of keyframes."""
    timestamps = frame_timestamps(vfr_video_path, mode="scan")
    assert isinstance(timestamps, FrameTimestamps)
    assert np.all(np.diff(timestamps.pts) > 0)
    np.testing.assert_allclose(timestamps.msec, vfr_pts_ms(), atol=0.5)
    assert set(timestamps.keyframe_pts) <= set(timestamps.pts)
    assert timestamps.keyframe_pts[0] == timestamps.pts[0]

    for index in (0, 19, 20, 50, VFR_VIDEO_FRAMES - 1):
        pts = int(timestamps.pts[index])
        assert timestamps.index_of_pts(pts) == index
        assert timestamps.index_of_msec(float(timestamps.msec[index])) == index
        assert timestamps.seconds(index) == pytest.approx(vfr_pts_ms()[index] / 1000)
        keyframe = timestamps.keyframe_at_or_before(pts)
        assert keyframe is not None and keyframe <= pts
    assert timestamps.index_of_pts(int(timestamps.pts[1]) - 1) is None
    assert timestamps.index_of_pts(int(timestamps.pts[-1]) + 1) is None
    # Between two frames (the dropped one), and far outside the video.
    assert timestamps.index_of_msec(float(timestamps.msec[19]) + 33.0) is None
    assert timestamps.index_of_msec(-1000.0) is None
    assert timestamps.keyframe_at_or_before(int(timestamps.pts[0]) - 1) is None

    one = FrameTimestamps(np.array([5]), np.array([5]), Fraction(1, 1000), 0)
    assert one.index_of_msec(5.0) == 0
    assert one.index_of_msec(6.0) is None


def test_frame_timestamps_unparsable_index(tmp_path):
    """A damaged index that FFmpeg tolerates falls back to no timestamps."""
    av = pytest.importorskip("av")
    data = bytearray(
        Path(write_marker_video(tmp_path / "source.mp4", vfr_pts_ms(30))).read_bytes()
    )
    # The time scale of the movie header, which edit list times are divided by.
    pos = data.index(b"mvhd") + 16
    data[pos : pos + 4] = bytes(4)
    path = tmp_path / "bad.mp4"
    path.write_bytes(data)
    with av.open(path.as_posix()) as container:
        assert next(container.decode(video=0)) is not None
    assert frame_timestamps(path.as_posix(), mode="scan") is None


def test_mp4_samples_edit_list_count_too_large(tmp_path):
    """An edit list that claims more entries than it holds is not read."""
    elst = _full_box(b"elst", 0, 0, _u(0x7FFFFFFF) + _u(100) + _u(0) + _u(0x10000))
    path = tmp_path / "bad.mp4"
    path.write_bytes(
        _box(
            b"moov",
            _mvhd(1000),
            _trak(1, 1000, b"vide", _stbl([(2, 10)]), edts=_box(b"edts", elst)),
        )
    )
    assert _mp4_samples(path.as_posix()) is None
