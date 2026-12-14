"""Fixtures for video and media files."""

import numpy as np
import pytest

import sleap_io
from sleap_io.io import video_reading

# Frames of the synthetic AV1 video: a 24 px bright square on a dark background,
# moving right by this many pixels per frame.
AV1_VIDEO_FRAMES = 16
AV1_SQUARE_STEP = 6
AV1_SQUARE_SIZE = 24


@pytest.fixture
def centered_pair_low_quality_path():
    """Path to a video with two flies in the center."""
    return "tests/data/videos/centered_pair_low_quality.mp4"


@pytest.fixture
def centered_pair_low_quality_video(centered_pair_low_quality_path):
    """Video with two flies in the center."""
    return sleap_io.Video.from_filename(centered_pair_low_quality_path)


@pytest.fixture
def centered_pair_frame_paths():
    """Paths to three frames of a video with two flies in the center."""
    return [
        "tests/data/videos/imgs/img.00.jpg",
        "tests/data/videos/imgs/img.01.jpg",
        "tests/data/videos/imgs/img.02.jpg",
    ]


@pytest.fixture
def single_page_tiff_path():
    """Path to a single-page TIFF file.

    Returns path to a 128x128 grayscale TIFF containing a single frame
    with a white square on black background.
    """
    return "tests/data/tiff/single_page.tif"


@pytest.fixture
def multipage_tiff_path():
    """Path to a multi-page TIFF file.

    Returns path to an 8-page TIFF where each page is 128x128 grayscale.
    Each frame contains a white square that moves diagonally across frames,
    and a frame indicator in the top-left corner.
    """
    return "tests/data/tiff/multipage.tif"


@pytest.fixture
def stacked_tiff_path():
    """Path to a stacked TIFF file with frames as channels.

    Returns path to a TIFF with shape (128, 128, 8) where the 8 frames
    are stored as channels in a single image. Each channel contains the
    same moving square pattern as the multi-page variant.
    """
    return "tests/data/tiff/stacked_as_channels.tif"


@pytest.fixture
def tiff_image_sequence_path():
    """Path to a directory containing a sequence of TIFF files.

    Returns path to a directory with 8 individual TIFF files named
    frame_000.tif through frame_007.tif. Each file is 128x128 grayscale
    with the same moving square pattern as other TIFF fixtures.
    """
    return "tests/data/tiff/image_sequence"


@pytest.fixture
def small_robot_path():
    """Path to a small 3-frame robot video for testing RGB/BGR consistency."""
    return "tests/data/videos/small_robot_3_frame.mp4"


@pytest.fixture
def small_robot_video(small_robot_path):
    """Small 3-frame robot video for testing RGB/BGR consistency."""
    return sleap_io.Video.from_filename(small_robot_path)


def _write_av1_video(path, n_frames: int, gop_size: int) -> str:
    """Write the synthetic AV1 video (128x128, 10 fps) with pyav and return its path.

    Frame `i` shows a bright 24 px square whose left edge is at x = 4 + 6 * i. The
    video is encoded with pyav's AV1 encoder (SVT-AV1 or libaom), so the calling test
    is skipped when pyav or both encoders are missing.
    """
    av = pytest.importorskip("av")
    encoder = None
    for name in ("libsvtav1", "libaom-av1"):
        try:
            av.codec.Codec(name, "w")
        except Exception:
            continue
        encoder = name
        break
    if encoder is None:
        pytest.skip("pyav has no AV1 encoder")

    with av.open(str(path), "w") as container:
        stream = container.add_stream(encoder, rate=10)
        stream.width = 128
        stream.height = 128
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = gop_size
        for i in range(n_frames):
            img = np.full((128, 128), 16, dtype=np.uint8)
            x0 = 4 + AV1_SQUARE_STEP * i
            img[52 : 52 + AV1_SQUARE_SIZE, x0 : x0 + AV1_SQUARE_SIZE] = 235
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.as_posix()


@pytest.fixture
def av1_video_path(tmp_path):
    """Path to a small synthetic AV1 video (128x128, 16 frames, keyframe every 8).

    Frame `i` shows a bright 24 px square whose left edge is at x = 4 + 6 * i. The
    test is skipped when pyav or an AV1 encoder is missing.
    """
    return _write_av1_video(tmp_path / "av1.mp4", AV1_VIDEO_FRAMES, gop_size=8)


@pytest.fixture
def av1_one_frame_video_path(tmp_path):
    """Path to a synthetic AV1 video holding a single frame (128x128).

    The frame shows a bright 24 px square whose left edge is at x = 4. The test is
    skipped when pyav or an AV1 encoder is missing.
    """
    return _write_av1_video(tmp_path / "av1_one_frame.mp4", 1, gop_size=1)


# Frames of the synthetic variable-frame-rate videos show their own index in binary,
# as VFR_MARKER_BITS blocks of VFR_MARKER_BLOCK px along the top edge (bright = 1).
VFR_MARKER_BITS = 8
VFR_MARKER_BLOCK = 12
VFR_VIDEO_FRAMES = 90


def vfr_marker(frame: np.ndarray) -> int:
    """Return the index a synthetic variable-frame-rate video frame shows.

    Args:
        frame: A frame of `(height, width)` or `(height, width, channels)`.
    """
    plane = frame[..., 0] if frame.ndim == 3 else frame
    index = 0
    for bit in range(VFR_MARKER_BITS):
        x0 = bit * VFR_MARKER_BLOCK
        block = plane[3 : VFR_MARKER_BLOCK - 3, x0 + 3 : x0 + VFR_MARKER_BLOCK - 3]
        if block.mean() > 128:
            index |= 1 << bit
    return index


def vfr_pts_ms(n_frames: int = VFR_VIDEO_FRAMES) -> list[int]:
    """Timestamps in ms: 30 fps with one dropped frame (after frame 19), then 15 fps.

    The dropped frame shifts every later frame by one from where a constant frame
    rate puts it, and the change of rate halfway spaces the frames unevenly.
    """
    half = n_frames // 2
    first = [round((i if i < 20 else i + 1) * 1000 / 30) for i in range(half)]
    second = [first[-1] + round((k + 1) * 1000 / 15) for k in range(n_frames - half)]
    return first + second


def write_marker_video(
    path,
    pts_ms: list[int],
    *,
    codec: str = "libx264",
    height: int = 96,
    width: int = 128,
    gop_size: int = 15,
) -> str:
    """Write a video whose frame `i` shows index `i` at timestamp `pts_ms[i]` ms.

    Uses B-frames (3) and a keyframe every `gop_size` frames. The calling test is
    skipped when pyav is missing.
    """
    from fractions import Fraction

    av = pytest.importorskip("av")
    texture = np.random.default_rng(1234).integers(40, 120, (height, width + 64))
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=30)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)
        if codec == "libx265":
            stream.options = {
                "crf": "18",
                "preset": "ultrafast",
                "x265-params": f"keyint={gop_size}:bframes=3:log-level=error",
            }
        else:
            stream.options = {"crf": "18", "g": str(gop_size), "bf": "3"}
        for i, pts in enumerate(pts_ms):
            img = texture[:, (i * 3) % 64 : (i * 3) % 64 + width].astype(np.uint8)
            for bit in range(VFR_MARKER_BITS):
                x0 = bit * VFR_MARKER_BLOCK
                img[:VFR_MARKER_BLOCK, x0 : x0 + VFR_MARKER_BLOCK] = (
                    235 if (i >> bit) & 1 else 16
                )
            frame = av.VideoFrame.from_ndarray(img, format="gray")
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.as_posix()


@pytest.fixture(params=["mp4", "mkv"])
def vfr_video_path(request, tmp_path):
    """Path to a variable-frame-rate H.264 video (128x96, 90 frames), MP4 and MKV.

    Frame `i` shows index `i` (see `vfr_marker`), at the timestamps of `vfr_pts_ms`.
    The test is skipped when pyav is missing.
    """
    return write_marker_video(tmp_path / f"vfr.{request.param}", vfr_pts_ms())


class ReaderCounter:
    """Count of the video readers opened and closed (see `reader_counter`).

    Attributes:
        captures: Every OpenCV capture that was opened, in order.
        pyav_opened: Number of PyAV readers that were opened.
        pyav_closed: Number of PyAV readers that were closed.
    """

    def __init__(self) -> None:
        """Start with nothing opened."""
        self.captures = []
        self.pyav_opened = 0
        self.pyav_closed = 0

    @property
    def n_opened(self) -> int:
        """Number of readers opened so far, closed or not."""
        return len(self.captures) + self.pyav_opened

    @property
    def n_open(self) -> int:
        """Number of readers that are open now."""
        n_captures = sum(capture.isOpened() for capture in self.captures)
        return n_captures + self.pyav_opened - self.pyav_closed


@pytest.fixture
def reader_counter(monkeypatch):
    """Count the OpenCV captures and PyAV readers that sleap-io opens and closes.

    The readers are the real ones and read as usual: they are only recorded as they
    are opened. Captures are kept referenced, so one that is dropped without being
    released counts as open.
    """
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("av")
    counter = ReaderCounter()
    video_capture = cv2.VideoCapture

    def counted_capture(*args, **kwargs):
        capture = video_capture(*args, **kwargs)
        counter.captures.append(capture)
        return capture

    class CountedPyAVPlugin(video_reading._PyAVPlugin):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            counter.pyav_opened += 1
            self._counted = True

        def close(self):
            if getattr(self, "_counted", False):
                self._counted = False
                counter.pyav_closed += 1
            super().close()

    monkeypatch.setattr(cv2, "VideoCapture", counted_capture)
    monkeypatch.setattr(video_reading, "_PyAVPlugin", CountedPyAVPlugin)
    return counter
