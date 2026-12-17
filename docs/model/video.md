# Video

The [`Video`][sleap_io.Video] class provides a lazy, array-like interface to video data. It wraps various backends (MP4, AVI, HDF5, image sequences, Norpix .seq) behind a unified API, enabling frame access with NumPy-style indexing regardless of the underlying storage format.

- **Unified interface**: `Video` wraps different backends (MP4/AVI via ffmpeg, HDF5, image sequences, Norpix .seq) behind a single numpy-like indexing API, with the backend auto-detected from the file extension.
- **Lazy access**: Frames are only read from disk when you index into the video — creating a `Video` object does not load any pixel data.
- **Label integration**: Each [`LabeledFrame`](labels.md) references a `Video` and a frame index, linking pose annotations back to the underlying footage.

## Creating videos

The most common way to create a video is from a filename. The backend is automatically selected based on the file extension:

```python
video = sio.load_video("test.mp4")
# or
video = sio.Video.from_filename("test.mp4")
```

A media video can also be loaded from an `http`/`https` URL with
[`load_video`][sleap_io.load_video] (requires the `pyav` extra; cloud schemes
and Google Drive are not supported for video — see [Remote video](../remote.md#remote-video)):

```python
video = sio.load_video("https://example.com/clip.mp4")
```

You can also create a minimal `Video` object without opening a backend. This is useful when you need to reference a video file that may not be available on the current system:

```pycon
>>> import sleap_io as sio
>>> video = sio.Video("experiment.mp4", open_backend=False)
>>> print(video.filename)
```

For image sequences, pass a list of filenames:

```python
video = sio.Video(filename=["frame_000.png", "frame_001.png", "frame_002.png"])
```

You can also point to a directory of images, which will be automatically expanded:

```python
video = sio.Video.from_filename("path/to/frames/")
```

## Accessing frames

`Video` supports array-like indexing to read frames as NumPy arrays:

```python
frame = video[0]          # First frame as numpy array
frame.shape               # (height, width, channels)

frames = video[0:10]      # Slice of frames
frames.shape              # (10, height, width, channels)

video.shape               # (n_frames, height, width, channels)
len(video)                # Number of frames
```

If the backend is not yet open (e.g., when `open_backend=False`), accessing a frame will automatically open the backend if the file exists:

```python
video = sio.Video("test.mp4", open_backend=False)
frame = video[0]  # Backend opens automatically on first access
```

### Reading batches into a buffer

`read_batch` reads a list of frames into a new `(N, H, W, C)` array, and `read_batch_into` reads them into an array you already have, which avoids allocating one per batch. This helps most when you read a long video batch by batch:

```python
import numpy as np

n, height, width, channels = video.shape
buffer = np.empty((32, height, width, channels), dtype=np.uint8)

for start in range(0, n, 32):
    frame_inds = range(start, min(start + 32, n))
    batch = video.read_batch_into(frame_inds, buffer)  # A view of `buffer`
    ...  # Use `batch` before the next call overwrites it
```

The buffer needs at least as many rows as there are frame indices, and the height, width and channels of the video. Its dtype must be able to hold every value of the frames' dtype, or a `TypeError` is raised: 8-bit frames can be read into a `float32` buffer, but 16-bit frames can't be read into a `uint8` one. The returned array is a view of the first `len(frame_inds)` rows. Media videos read with PyAV or OpenCV are decoded straight into the buffer; other backends read the frames first and copy them in. PyAV (`plugin="pyav"`) is the fastest for this.

### Reduced-size reads

For very large photos, `get_frame` can decode a frame at 1/2, 1/4 or 1/8 size inside the JPEG decoder, which is much faster than decoding the full image and resizing it. `get_frame_size` returns a frame's full `(height, width)` from the file header without decoding it, so you can pick the largest factor that still covers the size you need:

```python
video = sio.Video.from_filename(["photo_0.jpg", "photo_1.jpg"])

height, width = video.get_frame_size(0)        # Header only, no decode
frame = video.get_frame(0, downscale=4)        # ~(height / 4, width / 4, channels)
scale = width / frame.shape[1]                 # Scale actually used
```

The reduced decode applies to JPEG files in image sequences, with either image plugin (`opencv` or `imageio`). Each side is `ceil(side / downscale)` pixels, and channels and grayscale handling are the same as `video[idx]`. Other formats and backends (PNG, TIFF, BMP, media videos, HDF5, cropped videos) return the full frame, so check the returned shape for the scale you got. `downscale=1` (the default) is the same as `video[idx]`. Like full reads, reduced reads and `get_frame_size` ignore EXIF orientation tags.

## Video properties

| Property | Type | Description |
|----------|------|-------------|
| `filename` | `str \| list[str]` | Path to the video file, or list of image paths for image sequences |
| `shape` | `tuple[int, int, int, int] \| None` | `(n_frames, height, width, channels)`, or `None` if unavailable |
| `backend` | `VideoBackend \| None` | The underlying reader object |
| `is_open` | `bool` | Whether the backend is open and the file exists |
| `fps` | `float \| None` | Frames per second (from container metadata for media files) |
| `grayscale` | `bool \| None` | Whether the video has a single channel |
| `source_video` | `Video \| None` | The source video for embedded/proxy videos |

The `fps` property can also be set, which is useful for backends that do not store frame rate information (e.g., image sequences):

```python
video.fps = 30.0
```

Time conversion helpers are available when FPS is known:

```python
video.fps = 30.0
video.frame_to_seconds(150)   # 5.0
video.seconds_to_frame(5.0)   # 150
```

## Backends

The `Video` class delegates frame reading to a backend that matches the file type:

| Backend | Formats | Description |
|---------|---------|-------------|
| `MediaVideo` | MP4, AVI, MOV, MJ2, MKV | Standard video files via imageio/ffmpeg, OpenCV, or PyAV |
| `HDF5Video` | H5, HDF5, SLP | Frames stored as datasets in HDF5 files |
| `ImageVideo` | PNG, JPG, JPEG, TIF, TIFF, BMP | Ordered sequences of image files |
| `TiffVideo` | TIF, TIFF | Stacks of frames in one TIFF file (see [TIFF stacks](#tiff-stacks)) |
| `SeqVideo` | SEQ | Norpix .seq high-speed video files (StreamPix) |

The full list of supported extensions is available via `Video.EXTS`:

```pycon
>>> import sleap_io as sio
>>> print(sio.Video.EXTS)
```

!!! note "Image orientation"
    `ImageVideo` returns pixels as they are stored in the file. EXIF (JPEG/PNG) and TIFF `Orientation` tags are **not** applied, so a photo tagged as rotated is read unrotated, and `video.shape` reports the stored height and width. Frame reads, shape probes and embedding into `.pkg.slp` all follow this rule with either image plugin (`opencv` or `imageio`).

!!! info "Norpix `.seq` extras"
    The `SeqVideo` backend exposes per-frame timestamps and an auto-computed FPS derived from the timestamp stream (handy when the header FPS is wrong, as is common for high-speed recordings):

    ```python
    video = sio.load_video("recording.seq")
    seq = video.backend   # SeqVideo
    print(seq.fps)                  # auto-computed from timestamps
    ts = seq.get_timestamps()       # seconds-since-epoch, shape (num_frames,)
    ```

    `sio show recording.seq` surfaces the Norpix header (codec, bit depth, description, FPS), and `sio reencode recording.seq -o recording.mp4` uses the Python path to transcode.

For media videos, you can choose which reading plugin to use:

```python
# Set when loading
video = sio.Video.from_filename("video.mp4", plugin="pyav")

# Or change it on an existing video
video.set_video_plugin("opencv")

# Or set a global default
sio.set_default_video_plugin("FFMPEG")
```

A plugin chosen per video (including `plugin="opencv"` or `"imageio"` for image sequences) is kept when the video is copied, reopened, or decoded to embed frames in a `.pkg.slp`.

Available plugins and their aliases:

| Plugin | Aliases |
|--------|---------|
| `opencv` | `"opencv"`, `"cv"`, `"cv2"`, `"ocv"` |
| `FFMPEG` | `"FFMPEG"`, `"ffmpeg"`, `"imageio-ffmpeg"`, `"imageio_ffmpeg"` |
| `pyav` | `"pyav"`, `"av"` |

With no plugin set, a media video is read with the first one that is installed, in the order `opencv`, `FFMPEG`, `pyav` (AV1 videos are read with `pyav` whenever it is installed). `pyav` is the fastest at reading frames in order, but it is only used when you ask for it.

### Variable frame rate videos

In some videos the frames are not evenly spaced in time: phone recordings, recordings that dropped frames, screen recordings. Frame `k` of such a video is the `k`-th frame shown, which is what reading the video from the start returns. Seeking by an index alone assumes a constant frame rate, so OpenCV, PyAV and FFmpeg all land on other frames when they jump to a frame in these videos, and the frame count of an MKV (whose header has none) is estimated from its duration.

When PyAV is installed, the `opencv` and `pyav` plugins and [`NVDECVideoReader`](#sleap_io.NVDECVideoReader) can find frames by the timestamp of every frame instead, which lands on the exact frame and gives the exact frame count. The timestamps are read from the file's index, without reading the frames themselves. The `frame_timestamps` option says when:

| `frame_timestamps` | MP4 and MOV | MKV and WebM |
|---|---|---|
| `"auto"` (default) | Read when the header does not show evenly spaced frames (a frame count that matches the duration and frame rate). Only the index in the file header is read: about 10 ms and 2 MB for an hour of video, whatever the file size. | Not read: frames are found from the frame rate, and the frame count is estimated. |
| `"scan"` | Always read. | Read. These formats have no index of their frames, so the header of every frame is read, skipping its data: about 1% of a large file, in parallel. About 2 s for an hour of 1080p video (108,000 frames, 45 GB) on an NVMe SSD. |
| `"off"` | Not read. | Not read. |

```python
video = sio.load_video("recording.mkv", frame_timestamps="scan")
```

Without the option, the process-wide default applies. To change it for every video opened afterwards:

```python
sio.set_default_frame_timestamps("off")   # find frames by frame rate, as before 0.10.0a2
sio.set_default_frame_timestamps(None)    # back to "auto"
```

A choice made for one video (here, with `video.open(frame_timestamps=...)`, or by setting `video.frame_timestamps`) wins over the default and is kept when the video is reopened, copied or pickled, or its plugin changes. To undo it, set `video.frame_timestamps = None` and call `video.open()`. A video without its own choice is pickled with the default in use, so it reads the same frames in worker processes. The option is not saved with labels files, so videos loaded from one start with the default.

The timestamps are checked against what FFmpeg reads at the start, middle and end of the video, and not used if they differ or the index cannot be read; frames are then found from the frame rate. They are cached per file for the rest of the session and kept when a video is pickled. AVI files (which store no timestamps) and videos opened from a URL are never read this way.

Videos cut without re-encoding (`ffmpeg -ss ... -c copy`) and videos that start with frames no decoder can decode (a stream cut at an open-GOP keyframe) are handled: those frames are not counted, as reading the video in order skips them too.

!!! note
    The `FFMPEG` plugin reads variable frame rate video at a constant frame rate, repeating or dropping frames, so its frames and frame count differ from the other plugins for these videos. Without PyAV installed, the `opencv` plugin seeks by frame rate as before, so **the same index can return different frames of these videos on machines with and without PyAV**. Install PyAV on both, or set `frame_timestamps="off"` on both.

### Open readers and decoder threads

A media video keeps its reader (an OpenCV capture or a PyAV container) open between frame reads, so that reading consecutive frames is fast. Each open reader has its own decoder threads and buffers: by default one thread per CPU core, up to 16, which is tens of megabytes per open video.

Asking about a video does not leave a reader open. `len(video)`, `video.shape`, `video.fps` and `repr(video)` open the reader the first time if they have to, keep the answer, and close it again, unless frames were already being read from it. Only reading frames keeps a reader open. The exception is a video at a URL, which is fetched again every time it is opened: its reader stays open after the first of these, until you close it.

To close the readers of every video of a project, after going through its videos for example:

```python
labels.close_videos()
```

The videos stay usable: the next frame read opens the reader again. `video.close()` goes further and drops the backend of one video.

When many videos are open at once, fewer decoder threads per video save memory, at the cost of slower decoding of each:

```python
sio.set_default_decoder_threads(2)     # for every reader opened afterwards
sio.set_default_decoder_threads(None)  # back to the library defaults

video = sio.load_video("video.mp4", decoder_threads=1)  # for one video
```

`0` lets the decoder choose, which is also what happens when nothing is set. The default applies to the `opencv` and `pyav` plugins in this process, when a reader is opened; a reader that is already open keeps its threads until it is closed. A number given for one video lasts until that video is closed and opened again, and a copy of the video (`copy.deepcopy`) keeps it. A pickled video takes the default in use with it, so it decodes with the same number of threads in a worker process that has no default of its own.

### GPU decoding with NVDEC

[`NVDECVideoReader`](#sleap_io.NVDECVideoReader) decodes a local video on an NVIDIA GPU. It needs [PyNvVideoCodec](https://pypi.org/project/PyNvVideoCodec/) and PyTorch with CUDA, neither of which sleap-io installs. It is a separate reader, not a `Video` backend: frames are read in order, either as CUDA tensors or into a NumPy buffer.

```python
with sio.NVDECVideoReader("video.mp4") as reader:
    print(reader.using_nvdec, reader.fallback_reason)
    for frame_inds, batch in reader.iter_batches_gpu(32):  # (N, C, H, W) uint8 on GPU
        ...
```

Before decoding, the reader checks that the GPU can decode the video. When it cannot (no GPU, an unsupported codec or pixel format, 10-bit video), it reads with PyAV on the CPU instead and `fallback_reason` says why; pass `strict=True` to raise an error instead. `sio.probe_nvdec(path)` runs the same check on its own.

Frames are identical to the ones PyAV reads, in grayscale and in color, for codecs that every decoder decodes to the same pixels (H.264, HEVC, VP9). For color, this holds on x86 machines: on ARM (aarch64) ones, FFmpeg converts color to RGB with different code, so PyAV's color frames can differ slightly from the GPU's. Grayscale frames don't go through that conversion. Color video is decoded on the GPU when it is 4:2:0 with an even width and height, which nearly all video is; otherwise it is read with PyAV. Frames are decoded in order: reading a frame before the last one read, or far ahead of it, seeks to the keyframe before it. Variable frame rate videos are sought by the timestamp of every frame (see [above](#variable-frame-rate-videos)). Videos whose container has no index or no timestamps to seek by (AVI files with B-frames) are decoded from the start instead.

### TIFF stacks

A TIFF file can hold a whole stack of frames, in one of several layouts. sleap-io uses the axes in the file if ImageJ, OME or tifffile metadata gives them, and otherwise works the layout out from the shape of the stack and the size of its first page. If one page has several samples per pixel, samples that are colors (RGB, with or without alpha) are one image, and any other samples are frames. If the frames look wrong, pass the layout as `format`:

```python
video = sio.load_video("stack.tif", format="THW")
```

Stacks that `tifffile.imwrite` or imageio saved without axes can need it:

- **As many frames as rows.** 480 frames of 480x640 are read as `"HWT"`, like square frames. Pass `format="THW"`, or save the stack with `tifffile.imwrite(path, stack, metadata={"axes": "TYX"})`.
- **Saved from a `(height, width, frames)` array,** which is written one row per page by default. Unless the frames are square, the rows are read as frames. Pass `format="HWT"`.
- **A color image saved as `(3, height, width)`.** It is read as three grayscale frames, as `tifffile` saves three grayscale frames the same way. Pass `format="multi_page"`, or save it with `metadata={"axes": "SYX"}`.

| `format` | Layout of the stack |
|---|---|
| `"THW"` | `(frames, height, width)` |
| `"HWT"` | `(height, width, frames)` |
| `"THWC"` | `(frames, height, width, channels)` |
| `"CHWT"` | `(channels, height, width, frames)` |
| `"multi_page"` | One frame per page or separate image, such as every channel and depth slice of an ImageJ stack |

The layout is saved in SLP files when the video is open, so labels stay on the same frames.

## Embedded videos

When [`Labels`](labels.md) are saved as `.pkg.slp` files with embedded frames, the video data is stored inside the HDF5 file. In this case, the `Video` will have an `HDF5Video` backend pointing to the embedded dataset, and the `source_video` attribute will reference the original video:

```python
labels = sio.load_slp("labels.pkg.slp")
video = labels.videos[0]

# The embedded video points to the .pkg.slp file
video.filename   # "labels.pkg.slp"
video.backend    # HDF5Video

# The original video path is preserved
video.source_video.filename  # "original_recording.mp4"

# Traverse the full provenance chain
video.original_video  # Root video in the chain
```

This provenance chain enables restoring original video paths when extracting labels from packaged files.

## Virtual cropping

A `Video` can expose a virtual, on-read crop of another video — a cropped view whose frames are decoded from the source and sliced in memory, with no pixels copied or re-encoded:

```python
full = sio.load_video("session.mp4")          # (1000, 1080, 1920, 3)
view = full.crop((320, 200, 576, 456))        # (x1, y1, x2, y2), x2/y2 exclusive
view.shape                                     # (1000, 256, 256, 3)
view.source_video is full                      # True

# Map landmark coordinates between source and cropped frames (NaN-preserving):
pts_crop = view.to_crop_coords(pts_source)
```

The view reports the cropped `shape`, `len()`, and `grayscale`, and indexes like any other video. Crops round-trip through `.slp` (stored in a dedicated `/video_crops` dataset; older readers see the uncropped source), and many crops of one file can share a single decoder. See the [Virtual cropping guide](../cropping.md) for conventions, mosaics, performance, and non-goals.

## File management

### Checking existence

```python
video.exists()                    # Check if file is accessible
video.exists(check_all=True)      # For image sequences, check all files
video.exists(dataset="video0")    # For HDF5, check specific dataset
```

!!! note "Remote URLs"
    [`Video.exists()`][sleap_io.Video.exists] also works for remote URL
    filenames — it issues a `HEAD` (falling back to a one-byte Range) probe and
    briefly caches the result so repeated polls (e.g. from a GUI) do not
    re-hit the network.

### Opening and closing

```python
video.open()                      # Open backend for reading
video.close()                     # Close backend and free resources
video.open(plugin="opencv")       # Reopen with a different plugin
```

The `open` and `close` methods remember backend settings (dataset, grayscale, plugin) across cycles.

### Replacing filenames

```python
video.replace_filename("/new/path/to/video.mp4")  # Updates and reopens
video.replace_filename("/new/path.mp4", open=False)  # Update without opening
```

### Saving to a new file

```python
new_video = video.save("output.mp4")                # Save all frames
new_video = video.save("clip.mp4", frame_inds=[0, 10, 20])  # Save specific frames
new_video = video.save("output.mp4", fps=60)         # Override output FPS
```

## Supported formats

| Extension | Backend | Description |
|-----------|---------|-------------|
| `.mp4` | `MediaVideo` | MPEG-4 video |
| `.avi` | `MediaVideo` | Audio Video Interleave |
| `.mov` | `MediaVideo` | QuickTime movie |
| `.mj2` | `MediaVideo` | Motion JPEG 2000 |
| `.mkv` | `MediaVideo` | Matroska video |
| `.h5`, `.hdf5` | `HDF5Video` | HDF5 dataset |
| `.slp` | `HDF5Video` | SLEAP labels with embedded frames |
| `.png` | `ImageVideo` | PNG image sequence |
| `.jpg`, `.jpeg` | `ImageVideo` | JPEG image sequence |
| `.tif`, `.tiff` | `ImageVideo` or `TiffVideo` | TIFF image sequence, or a stack of frames in one file |
| `.bmp` | `ImageVideo` | BMP image sequence |
| `.seq` | `SeqVideo` | Norpix .seq high-speed video (StreamPix) |

## Class diagram

``` mermaid
classDiagram
    class Video:::video {
        +str filename
        +VideoBackend backend
        +shape
        +fps
        +exists()
        +open()
        +close()
    }

    class Labels:::labels {
        +videos
    }

    class LabeledFrame:::labels {
        +Video video
        +int frame_idx
    }

    class VideoBackend:::backend {
        +shape
        +get_frame()
    }

    class MediaVideo:::backend
    class HDF5Video:::backend
    class ImageVideo:::backend
    class SeqVideo:::backend

    Labels "1" *-- "0..*" Video
    LabeledFrame --> Video : references
    Video --> VideoBackend : backend
    VideoBackend <|-- MediaVideo
    VideoBackend <|-- HDF5Video
    VideoBackend <|-- ImageVideo
    VideoBackend <|-- SeqVideo

    classDef video fill:#ef6c00,stroke:#e65100,color:#fff
    classDef labels fill:#43a047,stroke:#2e7d32,color:#fff
    classDef backend fill:#546e7a,stroke:#37474f,color:#fff
```

!!! note "See also"
    - [Labels & Frames](labels.md): How videos are referenced by labeled frames
    - [Examples](../examples.md#video-operations): Practical video operation examples

## API reference

::: sleap_io.Video

::: sleap_io.NVDECVideoReader
