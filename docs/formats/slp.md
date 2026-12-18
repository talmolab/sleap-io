# SLP File Format

The `.slp` file format is SLEAP's native format for storing pose tracking data. It is built on top of [HDF5](https://www.hdfgroup.org/solutions/hdf5/), a hierarchical data format designed for storing and organizing large amounts of scientific data.

SLP files can contain:

- **Video metadata** and references to source video files ([`Video`][sleap_io.Video])
- **Embedded images** with configurable encoding (PNG, JPEG, or raw arrays)
- **Skeleton definitions** with nodes, edges, and symmetries ([`Skeleton`][sleap_io.Skeleton])
- **Labeled frames** with user annotations and model predictions ([`LabeledFrame`][sleap_io.LabeledFrame])
- **Tracks** for identity tracking across frames ([`Track`][sleap_io.Track])
- **Suggestions** for frames to label ([`SuggestionFrame`][sleap_io.SuggestionFrame])
- **Recording sessions** for multi-camera setups ([`RecordingSession`][sleap_io.RecordingSession])
- **Bounding boxes** for object detection and tracking ([`BoundingBox`][sleap_io.BoundingBox])
- **Centroids** for point tracking and TrackMate-style spot detection ([`Centroid`][sleap_io.Centroid])
- **Regions of interest** (ROIs) with vector geometry ([`ROI`][sleap_io.ROI])
- **Segmentation masks** with run-length encoding ([`SegmentationMask`][sleap_io.SegmentationMask])
- **Label images** for dense per-pixel instance segmentation ([`LabelImage`][sleap_io.LabelImage])

In v0.7.0 the annotation types ([`ROI`][sleap_io.ROI], [`SegmentationMask`][sleap_io.SegmentationMask], [`BoundingBox`][sleap_io.BoundingBox], [`Centroid`][sleap_io.Centroid], and [`LabelImage`][sleap_io.LabelImage]) are abstract base classes; instances are always one of the `User*` or `Predicted*` subclasses. The on-disk dtype includes an `is_predicted` flag (and a `score` field for predicted variants).

## HDF5 Layout

SLP files have the following hierarchical structure:

```
file.slp
├── /metadata                    # Group: Format and skeleton metadata
│   ├── @format_id               # Attribute: Format version (float, e.g., 3.0)
│   ├── @required_features       # Attribute: Features a reader must understand (3.0: skeletons_json)
│   └── @json                    # Attribute: JSON metadata string (2.x: also skeletons, nodes; ≤64 KB)
│
├── /videos_json                 # Dataset: Video metadata (variable-length bytes)
├── /tracks_json                 # Dataset: Track metadata (variable-length bytes)
├── /suggestions_json            # Dataset: Suggestions (variable-length bytes, optional)
├── /sessions_json               # Dataset: Recording sessions (calibration + video map + fg range; variable-length bytes, optional)
├── /session_data/               # Group: columnar session frame-group data (Format 2.8+, optional)
│   ├── frame_groups/            # Group (3.0+): int64 frame_idx, ig_start, ig_end
│   ├── instance_groups/         # Group (3.0+): int64 identity_idx, float64 score, instance_3d_score,
│   │                            #   int64 pts3d_start/_end, bool pts3d_predicted, int64 member_start/_end
│   ├── instance_group_members/  # Group (3.0+): int64 camera, lf, inst — columnarized camcorder_to_lf_and_inst_idx_map
│   ├── points_3d                # Dataset: float64 (N, 3) triangulated Instance3D points (chunked+gzip)
│   ├── pred_points_3d           # Dataset: float64 (N, 4) [x,y,z,score] PredictedInstance3D (chunked+gzip)
│   ├── frame_group_meta         # Dataset: per-frame-group JSON metadata blobs (optional)
│   └── instance_group_meta      # Dataset: per-instance-group JSON metadata blobs (optional)
├── /provenance_json             # Dataset: Provenance metadata (JSON bytes, optional)
├── /skeletons_json              # Dataset: Skeletons (compact JSON bytes, 3.0)
│
├── /frames/                     # Group: Labeled frames, one dataset per column (3.0+)
│   ├── video                    # Dataset: int64 index into videos_json
│   ├── frame_idx                # Dataset: int64 frame index in the video
│   ├── instance_id_start/_end   # Dataset: int64 half-open range of /instances rows
│   ├── is_negative              # Dataset: bool, explicitly negative (replaces /negative_frames)
│   └── metadata/                # Group: per-frame metadata, one group per key (optional)
│       └── <key>/values, present
├── /instances/                  # Group: Instances, one dataset per column (3.0+)
│   ├── instance_type            # Dataset: uint8 (0=user, 1=predicted)
│   ├── frame_id                 # Dataset: int64 /frames row
│   ├── skeleton                 # Dataset: int64 skeleton index
│   ├── track                    # Dataset: int64 track index (-1 = none)
│   ├── from_predicted           # Dataset: int64 /instances row (-1 = none)
│   ├── score                    # Dataset: float64 prediction score
│   ├── point_id_start/_end      # Dataset: int64 half-open range of /points or /pred_points rows
│   ├── tracking_score           # Dataset: float64 (NaN = none)
│   └── metadata/                # Group: per-instance metadata, one group per key (optional)
│       └── <key>/values, present
├── /points/                     # Group: User-labeled points, one dataset per column (3.0+)
│   ├── x, y                     # Dataset: float64 coordinates (NaN = no location)
│   ├── visible                  # Dataset: bool, visible in the image
│   ├── verified                 # Dataset: bool, a human acted on the point (was `complete`)
│   ├── labeled                  # Dataset: bool, stored as labeled | visible
│   └── metadata/                # Group: per-point metadata, one group per key (optional)
│       └── <key>/values, present
├── /pred_points/                # Group: Predicted points, columns as /points plus `score` and optional `metadata/` (3.0+)
├── /negative_frames             # Dataset: Negative frame markers (files before 3.0, optional)
│
├── /bboxes/                     # Group: Columnar bounding box storage (Format 2.0+)
│   ├── x1                       # Dataset: float64 top-left x
│   ├── y1                       # Dataset: float64 top-left y
│   ├── x2                       # Dataset: float64 bottom-right x
│   ├── y2                       # Dataset: float64 bottom-right y
│   ├── angle                    # Dataset: float64 rotation angle (radians)
│   ├── video                    # Dataset: int32 video index
│   ├── frame_idx                # Dataset: int64 frame index
│   ├── track                    # Dataset: int32 track index
│   ├── instance                 # Dataset: int32 instance index
│   ├── is_predicted             # Dataset: uint8 (0=user, 1=predicted)
│   ├── score                    # Dataset: float32 confidence score
│   ├── tracking_score           # Dataset: float32 tracking link confidence
│   ├── category                 # Dataset: vlen str category labels
│   ├── name                     # Dataset: vlen str name labels
│   ├── source                   # Dataset: vlen str source labels
│   └── metadata/                # Group: per-box metadata, one group per key (3.0+, optional)
│       └── <key>/values, present
│
├── /centroids/                  # Group: Columnar centroid storage (v0.7.0+)
│   ├── x                        # Dataset: float64 x-coordinate
│   ├── y                        # Dataset: float64 y-coordinate
│   ├── z                        # Dataset: float64 z-coordinate (NaN for 2D)
│   ├── video                    # Dataset: int32 video index
│   ├── frame_idx                # Dataset: int64 frame index
│   ├── track                    # Dataset: int32 track index
│   ├── instance                 # Dataset: int32 instance index
│   ├── is_predicted             # Dataset: uint8 (0=user, 1=predicted)
│   ├── score                    # Dataset: float32 confidence score
│   ├── tracking_score           # Dataset: float32 tracking link confidence
│   ├── category                 # Dataset: vlen str category labels
│   ├── name                     # Dataset: vlen str name labels
│   └── source                   # Dataset: vlen str source labels
│
├── /rois/                       # Group: ROIs, one dataset per column (3.0+, optional)
│   ├── <row columns>            # Datasets: see "ROI Columns" below
│   ├── name, category, source   # Dataset: vlen utf-8 str, one per ROI
│   └── wkb                      # Dataset: Packed WKB geometry bytes (uint8, gzip-compressed)
│
├── /masks/                      # Group: Segmentation masks, one dataset per column (3.0+, optional)
│   ├── <row columns>            # Datasets: see "Mask Columns" below
│   ├── name, category, source   # Dataset: vlen utf-8 str, one per mask
│   ├── rle                      # Dataset: Packed RLE bytes (uint8, gzip-compressed)
│   └── score_maps/              # Group: score map index columns + `data` buffer (optional)
│
├── /label_images/               # Group: Label images, one dataset per column (3.0+, optional)
│   ├── <row columns>            # Datasets: see "Label Image Columns" below
│   ├── source                   # Dataset: vlen utf-8 str, one per label image
│   ├── data                     # Dataset: Pixel data (see "Pixel Data" below)
│   ├── objects/                 # Group: per-object columns, including name and category
│   └── score_maps/              # Group: score map index columns + `data` buffer (optional)
│
├── /video_crops                 # Dataset: JSON, virtual on-read crops (Format 2.3+, optional)
│
├── /identity/                   # Group: re-ID identity catalog (Format 2.5+, optional)
│   ├── name                     # Dataset: vlen utf-8 str, one per identity (catalog order)
│   ├── meta_owner               # Dataset: int32 identity index (EAV metadata; all three omitted if none)
│   ├── meta_key                 # Dataset: vlen utf-8 str metadata key
│   ├── meta_val                 # Dataset: vlen utf-8 str metadata value
│   └── links/                   # Group (3.0+): uint8 owner_type, int64 owner_id, int64 identity_idx,
│                                #   float64 identity_score; one row per detection that has an identity
│
├── /categories/                 # Group: class/category catalog (Format 2.7+, optional)
│   ├── name                     # Dataset: vlen utf-8 str, one per category (catalog order)
│   ├── meta_owner               # Dataset: int32 category index (EAV metadata; all three omitted if none)
│   ├── meta_key                 # Dataset: vlen utf-8 str metadata key
│   ├── meta_val                 # Dataset: vlen utf-8 str metadata value
│   └── links/                   # Group (3.0+): uint8 owner_type, int64 owner_id, int64 category_idx,
│                                #   float64 category_score; one row per detection that has a category
│
├── /embeddings/                 # Group: per-detection re-ID embeddings (Format 2.5+, optional)
│   ├── vectors                  # Dataset: float (N, D), chunked + gzip (all rows share D)
│   ├── owner_type               # Dataset: uint8 (0=instance, 2=centroid, 3=mask, 4=bbox, 5=roi)
│   ├── owner_id                 # Dataset: int64 (/instances row or per-modality list index)
│   ├── category_vectors         # Dataset: float (M, D'), parallel category embeddings (Format 2.7+, optional)
│   ├── category_owner_type      # Dataset: uint8 category-embedding join (Format 2.7+, optional)
│   └── category_owner_id        # Dataset: int64 category-embedding join (Format 2.7+, optional)
│
├── /event_types/                # Group: frame-spanning event catalog (Format 2.6+, optional)
│   ├── name                     # Dataset: vlen utf-8 str, one per event type (catalog order)
│   ├── description              # Dataset: vlen utf-8 str (omitted if all descriptions empty)
│   ├── meta_owner               # Dataset: int32 event-type index (EAV metadata; all three omitted if none)
│   ├── meta_key                 # Dataset: vlen utf-8 str metadata key
│   └── meta_val                 # Dataset: vlen utf-8 str metadata value
│
├── /events/                     # Group: frame-spanning event annotations (Format 2.6+, optional)
│   ├── video                    # Dataset: int64 video index (-1 = none)
│   ├── start_frame / end_frame  # Dataset: int64 inclusive interval bounds
│   ├── type                     # Dataset: int64 index into /event_types (-1 = none)
│   ├── subject_kind/target_kind # Dataset: int8 (0=none/self, 1=track, 2=identity)
│   ├── subject_idx/target_idx   # Dataset: int64 index into tracks or identities (-1 = none)
│   ├── is_predicted             # Dataset: bool (user vs predicted)
│   ├── score                    # Dataset: float64 scalar confidence, NaN=unset (omitted if none set)
│   ├── name / source            # Dataset: vlen utf-8 str free-text
│   ├── scores                   # Dataset: float32 flat framewise traces, chunked+gzip (CSR; omitted if none)
│   ├── score_offsets            # Dataset: int64 (n_events+1) CSR offsets into scores
│   └── meta_owner/meta_key/meta_val  # Dataset: per-event EAV metadata (omitted if none)
│
├── /preview/                    # Group: Downscaled JPEG preview frames (optional)
│   ├── @format_version          # Attribute: int64 layout version of this group (1)
│   ├── video, frame_idx         # Dataset: int64 index into videos_json, frame index
│   ├── orig_width, orig_height  # Dataset: int32 full frame size (pose coordinates)
│   ├── width, height            # Dataset: int32 size of the stored JPEG
│   ├── data_start, data_end     # Dataset: int64 half-open byte range into data
│   └── data                     # Dataset: uint8 concatenated JPEG bytes
│
└── /video{N}/                   # Group: Per-video embedded data (one per video)
    ├── /video                   # Dataset: Embedded image data
    │   ├── @format              # Attribute: "png", "jpg", or "hdf5"
    │   ├── @channel_order       # Attribute: "RGB" or "BGR"
    │   ├── @frames              # Attribute: Total frames in source video
    │   ├── @height              # Attribute: Frame height
    │   ├── @width               # Attribute: Frame width
    │   ├── @channels            # Attribute: Number of channels
    │   └── @fps                 # Attribute: Frames per second (optional)
    ├── /frame_numbers           # Dataset: Embedded frame indices (int array)
    └── /source_video/           # Group: Source video metadata
        ├── @json                # Attribute: JSON with source video info (≤64 KB)
        └── /json                # Dataset: JSON fallback when info exceeds 64 KB (optional)
```

!!! note "Source video metadata over 64 KB"
    Source video metadata is normally stored in the `source_video/@json`
    attribute. If it would exceed HDF5's 64 KB attribute limit (e.g. an image
    sequence with many thousands of filenames), it is written to a
    `source_video/json` *dataset* instead and a warning is emitted; readers prefer
    the dataset when present.

!!! note "Embedded image storage and format"
    For encoded formats (`png`/`jpg`), the `/video` dataset is stored
    **uncompressed and contiguous**: the bytes are already entropy-coded, so gzip
    gained almost nothing while its chunked storage made row-by-row writes
    pathologically slow. Only the raw-array `hdf5` format is gzip-compressed.

    When the source is an image sequence (`ImageVideo`) of PNG/JPEG files, the
    original file bytes are **copied verbatim** — no decode/re-encode cycle — and
    the stored `@format` follows the *source* (e.g. `jpg`) rather than the requested
    default. This is faster, lossless (no added JPEG artifacts), and typically much
    smaller than re-encoding to PNG.

### Core Datasets

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `points/` | group of `(N,)` columns | `f8`, `bool` | User-labeled points (a compound dataset before 3.0) |
| `pred_points/` | group of `(N,)` columns | `f8`, `bool` | Predicted points with scores (a compound dataset before 3.0) |
| `instances/` | group of `(N,)` columns | `u1`, `i8`, `f8` | Instances linking to points (a compound dataset before 3.0) |
| `frames/` | group of `(N,)` columns | `i8`, `bool` | Labeled frames linking to instances (a compound dataset before 3.0) |

Every other table — ROIs, masks, label images and their objects, the score map
indexes, the identity and category links and the session tables — is a group of
1-D columns too since 3.0. A 3.0 file holds no compound dataset.

### Metadata Datasets

| Dataset | Type | Description |
|---------|------|-------------|
| `videos_json` | `bytes[]` | JSON array of video metadata |
| `tracks_json` | `bytes[]` | JSON array of track definitions |
| `suggestions_json` | `bytes[]` | JSON array of suggested frames (optional) |
| `sessions_json` | `bytes[]` | JSON array of recording sessions: calibration + camera→video map + session metadata + (Format 2.8+) an `fg_start`/`fg_end` range into `session_data/frame_groups`; ≤2.7 files instead inline `frame_group_dicts` (optional) |
| `session_data/` | group | Columnar session frame-group data: `frame_groups` / `instance_groups` / `instance_group_members` tables (groups of columns in 3.0, compound datasets before), `points_3d` `(N,3)` / `pred_points_3d` `(N,4)` chunked float matrices, and optional per-row `frame_group_meta` / `instance_group_meta` JSON blobs (Format 2.8+, present only when a session has frame groups) |
| `identity/` | group | re-ID identity catalog: `name` dataset + optional `meta_owner`/`meta_key`/`meta_val` EAV metadata + per-detection `links` (Format 2.5+, optional) |
| `categories/` | group | class/category catalog: `name` dataset + optional `meta_owner`/`meta_key`/`meta_val` EAV metadata + per-detection `links` (Format 2.7+, optional) |
| `embeddings/` | group | Per-detection re-ID embeddings: `vectors` `(N, D)` + `owner_type`/`owner_id` join columns; plus optional parallel `category_vectors` `(M, D')` + `category_owner_type`/`category_owner_id` for category embeddings (Format 2.5+; category datasets 2.7+, optional) |
| `event_types/` | group | Frame-spanning event catalog: `name` dataset + optional `description` + `meta_*` EAV metadata (Format 2.6+, optional) |
| `events/` | group | Frame-spanning event annotations: columnar per-field datasets + ragged CSR `scores`/`score_offsets` framewise traces (Format 2.6+, optional) |
| `provenance_json` | `bytes` | JSON object of provenance metadata (optional) |
| `skeletons_json` | `bytes` | JSON array of skeletons (format 3.0 files; see [Skeletons](#skeletons)) |

`videos_json`, `tracks_json`, `suggestions_json` and `sessions_json` hold one JSON
document per row and are written as variable-length UTF-8 strings. Files written by older versions of sleap-io (and by
SLEAP) store them as fixed-width, zero-padded byte strings instead; both layouts
are read identically.

### Provenance storage and the 64 KB metadata limit

HDF5 caps any single attribute, such as `metadata/@json`, at 64 KB (65,536
bytes). Data that can be large is therefore kept in *datasets*, which have no
such limit: skeletons in `/skeletons_json` (format 3.0, see
[Skeletons](#skeletons)) and provenance — which can grow without bound (e.g.
`merge_history` accrues a record on every [`Labels`][sleap_io.Labels]
`merge()`) — in `/provenance_json`.

Reading is backward compatible: provenance is read from `/provenance_json` when
present, otherwise from the `provenance` key inside the `metadata/@json`
attribute (the legacy layout). When provenance is small it is also mirrored into
the attribute so that older readers, which only look at the attribute, still see
it.

As a final safeguard, if the `metadata/@json` blob would still exceed 64 KB
after relocating provenance, its largest droppable top-level keys are removed
(largest-first) until it fits and a `UserWarning` names the dropped keys. This is
lossless — provenance is already in `/provenance_json` and the other droppable
keys are empty placeholders whose data lives in their own datasets.

The one exception is the 2.x layout, which keeps the skeletons and nodes in the
attribute. Skeletons whose legacy JSON exceeds the limit (a few hundred nodes
with many edges and symmetries) can't be stored there: with the default
`slp_version="auto"` the save writes format 3.0 instead and warns
(`SlpLayoutWarning`), and with `slp_version="v2"` (or `legacy_format=True`) it
raises a `ValueError` that says to save as format 3.0.

### Forward compatibility: preserving unknown datasets

Saving a `.slp` truncates the file and rebuilds it from the in-memory model, so
any top-level dataset/group the writer does not recognize is dropped. This means
an **older** sleap-io version round-tripping a file written by a **newer** version
would silently lose the newer version's additions.

To guard against this, pass `preserve_unknown=True` to
[`save_slp()`][sleap_io.save_slp]:

```python
labels = sio.load_slp("from_newer_version.slp")
sio.save_slp(labels, "out.slp", preserve_unknown=True)
```

Top-level members in the source file (`labels.provenance["filename"]`) that are
not part of the known schema are copied verbatim into the saved file, after the
known sections are written (regenerated data always wins on a name clash). It is
**opt-in** (default `False`) and best-effort: it requires the source file to still
exist and be readable HDF5. Per-video embedded groups (`video0`, `video1`, ...)
and all datasets listed above are part of the known schema and are regenerated,
not carried over.

Unknown *columns* inside a known table (for example a new per-point column in
`/points` or a new column of `/masks`) are handled separately and need no
opt-in; see [Unknown columns](#unknown-columns). A newer writer can also list features in the
`/metadata` `required_features` attribute: a reader that doesn't support every
listed feature refuses the file instead of misreading it.

## Videos

Video metadata is stored in the `/videos_json` dataset as an array of JSON strings. Each video entry contains:

```json
{
    "filename": "path/to/video.mp4",
    "backend": {
        "type": "MediaVideo",
        "shape": [1000, 480, 640, 3],
        "filename": "path/to/video.mp4",
        "grayscale": false,
        "bgr": true,
        "fps": 30.0
    },
    "source_video": null
}
```

### Backend Types

| Type | Description | Key Fields |
|------|-------------|------------|
| `MediaVideo` | Standard video files (mp4, avi, mov, etc.) | `filename`, `bgr`, `fps` |
| `HDF5Video` | Embedded frames in HDF5 | `dataset`, `input_format`, `has_embedded_images` |
| `ImageVideo` | Image sequences | `filename`, `filenames` (list) |
| `TiffVideo` | TIFF stacks | `filename`, `keep_open` |

### Source Video Lineage

Videos can have a `source_video` field that tracks the original video when frames are embedded:

```json
{
    "filename": ".",
    "backend": {
        "type": "HDF5Video",
        "dataset": "video0/video"
    },
    "source_video": {
        "filename": "original.mp4",
        "backend": { ... }
    }
}
```

This creates a chain of provenance, allowing the original video to be restored when extracting embedded data.

### Virtual Crops (Format 2.3+)

A [virtually-cropped video](../cropping.md) stores its crop rect in a dedicated top-level
`/video_crops` dataset (a single JSON string), written **only when at least one video is
cropped**. Its `/videos_json` entry describes the **uncropped source** backend, and its
`source_video` is the uncropped original — so a reader that does not understand
`/video_crops` simply loads the full-frame source (a graceful, lossy degrade).

```json
[
  {"video": 2, "crop": [128, 96, 384, 352], "fill": 0},
  {"video": 5, "crop": [0, 0, 256, 256], "fill": 0}
]
```

- `video` — integer index into the `/videos_json` video list.
- `crop` — `[x1, y1, x2, y2]` in **source** pixel coordinates, `x2`/`y2` exclusive.
- `fill` — out-of-bounds fill value (regions outside the source are padded, not clamped).

The presence of any crop bumps `format_id` to `2.3`. Files with no crops are byte-identical
to earlier versions (no `/video_crops` dataset, no version bump).

## Embedded Images

Frames can be embedded directly in SLP files for portability. Embedded frames are stored in `/video{N}/` groups.

### Encoding Formats

| Format | Storage | Compression | Notes |
|--------|---------|-------------|-------|
| `png` | `int8[]` | Lossless PNG | Default, best quality |
| `jpg` | `int8[]` | Lossy JPEG | Smaller files, some quality loss |
| `hdf5` | Raw array | Optional gzip | No encoding overhead, large files |

Choose the format with `image_format` and the encoder setting with `image_quality`
when saving:

```python
labels.save("labels.pkg.slp", embed="user", image_format="jpg", image_quality=95)
```

- **Default (`image_format=None`)**: frames that are already PNG or JPEG keep their
  format and are byte-copied: image files (`ImageVideo`) and frames embedded in
  another package. Everything else (video files, TIFF, other images) is encoded
  as PNG.
- **Explicit format**: applies to every embedded video. Frames already stored in
  that format are byte-copied; the rest are decoded and re-encoded, so
  `image_format="jpg"` converts a PNG package to JPEG.
- **`image_quality`**: JPEG quality (0-100) for `"jpg"` or PNG compression level
  (0-9) for `"png"`, applied to re-encoded frames. `None` uses the encoder default
  (JPEG quality 95 with OpenCV, 75 with imageio). Byte-copied frames keep their
  bytes.
- **Grayscale**: a video with `grayscale=True` is encoded with one channel. Set it
  on a video whose frames are gray but stored with three channels to shrink the
  package and speed up decoding.

JPEG decodes several times faster than PNG and is smaller, which matters when
training reads embedded frames at random. PNG stays lossless.

The CLI exposes the same options as `--image-format` and `--image-quality` on
every command that writes an SLP file (see [SLP save options](../cli.md#slp-save-options)).

!!! tip "Keying frames of a package"
    Every embedded video of a package has the package as its `filename`, so a
    video's file name doesn't tell the videos of one package apart, and
    `(video.filename, frame_idx)` can name two different frames. Key frames by the
    video's position instead, `(labels.videos.index(lf.video), lf.frame_idx)`, or by
    the `Video` object itself. A video's original file, when recorded, is
    `video.source_video.filename`.

### Frame Selection Modes

When saving with embedded frames, the `embed` parameter controls which frames to include:

| Mode | Description |
|------|-------------|
| `None` | Re-embed existing embedded frames |
| `True` / `"all"` | All labeled frames and suggestions |
| `"user"` | Only user-labeled frames |
| `"suggestions"` | Only suggested frames |
| `"user+suggestions"` | Both user and suggested frames |
| `"source"` | No embedding, restore source video |
| `list[(Video, int)]` | Custom list of (video, frame_idx) pairs |

### Channel Order

The `channel_order` attribute (introduced in format 1.4) tracks the color channel ordering:

- **OpenCV encoding**: BGR (`"BGR"`)
- **imageio encoding**: RGB (`"RGB"`)
- **Raw HDF5 arrays**: RGB (`"RGB"`)

This ensures correct color reproduction when reading embedded frames.

## Preview Frames

An SLP file can carry a few small JPEG frames in an optional `/preview` group,
so a file browser or viewer (macOS Quick Look, for example) can draw the poses
over a real frame without opening the videos, which may be linked rather than
embedded. The group is new in sleap-io 0.10 and is independent of the table
layout: it is written in both the 2.x layout and format 3.0, doesn't change
`format_id` or make a save choose format 3.0, and readers that don't know it
ignore it. sleap-io loads it into [`Labels.preview_frames`][sleap_io.Labels]
as [`PreviewFrame`][sleap_io.PreviewFrame] objects.

| Member | Shape | Dtype | Description |
|--------|-------|-------|-------------|
| `@format_version` | scalar | `i8` | Layout version of the group, currently `1` |
| `video` | `(N,)` | `i8` | Row of `videos_json` the frame comes from |
| `frame_idx` | `(N,)` | `i8` | Frame index in that video |
| `orig_width`, `orig_height` | `(N,)` | `i4` | Size of the full frame, the space pose coordinates are in |
| `width`, `height` | `(N,)` | `i4` | Size of the stored JPEG (at most the full size; never upscaled) |
| `data_start`, `data_end` | `(N,)` | `i8` | Half-open byte range of frame `i` in `data` |
| `data` | `(B,)` | `u1` | Baseline JPEG images (RGB or grayscale), concatenated, uncompressed |

To draw a pose on a preview, scale its coordinates by `width / orig_width` and
`height / orig_height`.

**Writing.** The `preview` option of [`save_slp`][sleap_io.save_slp] controls
the group: `"auto"` (the default) keeps previews the labels already hold and
otherwise stores one frame only if a local, non-embedded video has been read
(its reader is open, or its shape was read from the file), so a save never opens
an untouched video just for a preview; `.pkg.slp` files,
whose frames are embedded, get none. `True` captures one frame, an integer `n`
captures up to `n`, and `False` or `0` writes no group. Frames are chosen from
frames with user instances first, then other annotated frames, then frame 0,
scaled to at most 768 pixels on the long side. Capture is best-effort: a video
that can't be read is skipped without failing the save.

**Reading.** Rows whose `video` index is out of range or whose byte range falls
outside `data` are skipped, and a group missing one of the datasets above is
ignored. A group without `@format_version` is read as version 1. A group whose
`@format_version` is not a whole number from 1 to the version this sleap-io
writes is skipped with a `UserWarning`: the labels load as usual, with no
preview frames, and `sio show` reports the group as skipped. A group in a newer
layout (a larger whole number) is carried over unchanged when the labels are
saved in place or with `preserve_unknown=True` and `preview="auto"`, unless the
save writes a new preview; any other save drops it. A group with an invalid
version is always dropped.

## Skeletons

[`Skeleton`][sleap_io.Skeleton] definitions are stored in one of two places:

- **Format 3.0**: the top-level `/skeletons_json` dataset, in the compact layout
  below. The file lists `skeletons_json` in the `/metadata` `required_features`
  attribute, and the `metadata/@json` attribute has no `skeletons` or `nodes`
  keys.
- **2.x layout**: the `/metadata` group's `json` attribute, in the legacy
  networkx/jsonpickle layout ([below](#legacy-json-format-2x-slp-files)), which
  holds a global node list and skeleton definitions that reference
  [`Node`][sleap_io.Node]s by index.

Readers use `/skeletons_json` when the file has it and the legacy keys
otherwise.

### `/skeletons_json` (format 3.0)

A scalar fixed-length byte string dataset (`S<n>`) holding UTF-8 JSON: an array
with one object per skeleton, in skeleton-index order (the index that
`/instances/skeleton` refers to).

```json
[{"name":"fly","nodes":["head","thorax","wingL","wingR"],"edges":[[1,0],[1,2],[1,3]],"symmetries":[[2,3]]}]
```

| Key | Type | Description |
|-----|------|-------------|
| `name` | `string` | Skeleton name. Omitted when the skeleton has no name; a missing key and `null` both mean no name |
| `nodes` | `string[]` | Node names, in node order. Any string is a valid name |
| `edges` | `[int, int][]` | `[source, destination]` indices into this skeleton's `nodes`, in edge order |
| `symmetries` | `[int, int][]` | `[a, b]` indices into this skeleton's `nodes` with `a < b`, in symmetry order |

`nodes`, `edges` and `symmetries` are always written (as empty arrays when
empty). Two skeletons may share a name, a skeleton may have no nodes, and readers
ignore keys they don't know. There is no global node list and no node weight.

An in-place update (sleap-io.js, which can't delete a dataset) may overwrite the
value with shorter JSON padded with trailing NUL bytes to the dataset's size, so
readers strip trailing NULs before parsing. Fresh writes are not padded.

Writers serialize canonically, so that sleap-io and sleap-io.js write the same
bytes for the same skeletons: keys in the order above, no whitespace, non-ASCII
characters unescaped (`json.dumps(..., separators=(",", ":"), ensure_ascii=False)`
in Python, `JSON.stringify` in JavaScript). Readers don't depend on it. See
[`encode_skeletons_json`][sleap_io.io.skeleton.encode_skeletons_json] and
[`decode_skeletons_json`][sleap_io.io.skeleton.decode_skeletons_json].

### Legacy JSON Format (2.x SLP Files)

```json
{
    "version": "2.0.0",
    "skeletons": [
        {
            "directed": true,
            "graph": {"name": "Skeleton-0", "num_edges_inserted": 5},
            "links": [
                {"source": 0, "target": 1, "type": {"py/reduce": [{"py/type": "sleap.skeleton.EdgeType"}, {"py/tuple": [1]}]}},
                {"source": 1, "target": 2, "type": {"py/id": 1}}
            ],
            "nodes": [{"id": 0}, {"id": 1}, {"id": 2}]
        }
    ],
    "nodes": [
        {"name": "head", "weight": 1.0},
        {"name": "thorax", "weight": 1.0},
        {"name": "abdomen", "weight": 1.0}
    ]
}
```

### Edge Types

[`Edge`][sleap_io.Edge]s are encoded with a type field using Python's pickle-style encoding:

| Type ID | Meaning | Description |
|---------|---------|-------------|
| `1` | Regular edge | Skeletal connection between nodes |
| `2` | Symmetry edge | Bilateral symmetry relationship |

The first occurrence of each type uses the full `py/reduce` encoding; subsequent occurrences use `py/id` references.

### Symmetries

[`Symmetry`][sleap_io.Symmetry] relationships define bilateral pairings (e.g., left/right body parts). They are stored as edges with type `2`:

```json
{
    "source": 3,
    "target": 4,
    "type": {"py/reduce": [{"py/type": "sleap.skeleton.EdgeType"}, {"py/tuple": [2]}]}
}
```

!!! note "Symmetry Deduplication"
    Legacy SLEAP files may store symmetries bidirectionally. The decoder automatically deduplicates them.

### YAML Format

In addition to the JSON format stored in SLP files, sleap-io supports a simplified YAML format for [`Skeleton`][sleap_io.Skeleton] definitions. This format is more human-readable and easier to edit manually.

!!! info "Preferred Format"
    The YAML format is the preferred format for skeleton definitions in sleap-nn and new tooling. The JSON format will be maintained for backwards compatibility with existing SLP files.

#### Structure

```yaml
skeleton_name:
  nodes:
    - name: head
    - name: thorax
    - name: abdomen
  edges:
    - source:
        name: head
      destination:
        name: thorax
    - source:
        name: thorax
      destination:
        name: abdomen
  symmetries:
    - - name: left_wing
      - name: right_wing
```

#### Fields

| Field | Type | Description |
|-------|------|-------------|
| `nodes` | `list[dict]` | List of [`Node`][sleap_io.Node] definitions with `name` key |
| `edges` | `list[dict]` | List of [`Edge`][sleap_io.Edge] definitions with `source` and `destination` |
| `symmetries` | `list[list]` | List of [`Symmetry`][sleap_io.Symmetry] pairs, each as a list of two node references |

#### Multiple Skeletons

The YAML format supports multiple skeletons in a single file, with skeleton names as top-level keys:

```yaml
fly:
  nodes:
    - name: head
    - name: thorax
  edges:
    - source: { name: head }
      destination: { name: thorax }
  symmetries: []

mouse:
  nodes:
    - name: nose
    - name: spine
  edges:
    - source: { name: nose }
      destination: { name: spine }
  symmetries: []
```

#### API Functions

Use the following functions to work with YAML skeletons:

- [`encode_yaml_skeleton`][sleap_io.io.skeleton.encode_yaml_skeleton] - Encode skeleton(s) to YAML string
- [`decode_yaml_skeleton`][sleap_io.io.skeleton.decode_yaml_skeleton] - Decode skeleton(s) from YAML string or file

## Metadata

The `/metadata` group stores format information and serialized metadata about the labels.

### Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `format_id` | `float` | Format version (e.g., `3.0`) |
| `required_features` | `str[]` | Features a reader must support to read the file (optional). Format 3.0 files written by sleap-io list `skeletons_json` (skeletons in the `/skeletons_json` dataset) |
| `json` | `bytes` | JSON-encoded metadata string |

### JSON Structure

The `json` attribute contains a JSON object with the following fields:

```json
{
    "version": "2.0.0",
    "skeletons": [...],
    "nodes": [...],
    "videos": [],
    "tracks": [],
    "suggestions": [],
    "negative_anchors": {},
    "provenance": {
        "sleap_version": "1.3.4",
        "filename": "labels.slp"
    }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `version` | `string` | SLEAP software version |
| `skeletons` | `array` | Skeleton graph definitions (see [Skeletons](#skeletons)). 2.x layout only: format 3.0 files store skeletons in `/skeletons_json` |
| `nodes` | `array` | Node definitions with names and weights. 2.x layout only |
| `videos` | `array` | Empty (stored in `/videos_json` dataset) |
| `tracks` | `array` | Empty (stored in `/tracks_json` dataset) |
| `suggestions` | `array` | Empty (stored in `/suggestions_json` dataset) |
| `negative_anchors` | `object` | Negative sample anchors for training |
| `provenance` | `object` | File origin and creation metadata |

### Provenance

The `provenance` field tracks the origin and history of the labels file:

| Key | Type | Set by | Description |
|-----|------|--------|-------------|
| `sleap_version` | `string` | SLEAP | SLEAP version that created the file |
| `filename` | `string` | `load_slp` | Original filename (set on load) |
| `source_labels` | `string` | `split` / `extract` | Path to parent labels file |
| `merge_history` | `array` | `merge` | Records of merge operations (timestamp, source, strategy) |
| *custom* | `any` | user | Additional user-defined provenance data |

Subsets made with `Labels.extract`, `Labels.split`, `Labels.make_training_splits`
or `sio split` carry a deep copy of the parent's provenance (including custom
keys), except `filename`, which is replaced by `source_labels`.

!!! note "Custom Provenance"
    The provenance dictionary can contain arbitrary key-value pairs for
    tracking custom metadata. Values must be JSON-serializable. Path objects
    are auto-converted to strings on save.

!!! example "Recording segmentation model parameters"
    When using segmentation tools like Cellpose, record the model parameters
    in provenance for reproducibility:

    ```python
    import sleap_io as sio

    # Label images live on LabeledFrames, not on Labels directly.
    labels = sio.Labels(
        labeled_frames=[
            sio.LabeledFrame(video=video, frame_idx=t, label_images=[li])
            for t, li in enumerate(label_images)
        ],
        videos=[video],
    )
    labels.provenance["segmentation_model"] = "cellpose"
    labels.provenance["cellpose_model_type"] = "cyto3"
    labels.provenance["cellpose_diameter"] = 30
    labels.provenance["cellpose_cellprob_threshold"] = 0.0
    labels.save("segmentation.slp")

    # Later, verify parameters:
    loaded = sio.load_slp("segmentation.slp")
    print(loaded.provenance["cellpose_diameter"])  # 30
    ```

## Tracks

[`Track`][sleap_io.Track]s enable identity tracking of individual animals across frames. Track metadata is stored in the `/tracks_json` dataset as an array of JSON strings.

### JSON Structure

Each track is stored as a two-element JSON array:

```json
[0, "track_name"]
```

| Index | Type | Description |
|-------|------|-------------|
| `0` | `int` | Spawned frame index (reserved, currently always `0`) |
| `1` | `string` | Track name for identification |

### Example

```json
[0, "mouse_1"]
[0, "mouse_2"]
[0, "female"]
```

### Instance Linking

[`Instance`][sleap_io.Instance]s reference tracks by index in the `/instances` dataset:

- `track = 0` → First track in `/tracks_json`
- `track = 1` → Second track in `/tracks_json`
- `track = -1` → Untracked instance

!!! note "Track Identity"
    Tracks are compared by object identity, not name. Two tracks with the same name are considered different unless they are the same object. This allows multiple tracks to share a name if needed.

## Identities

[`Identity`][sleap_io.Identity] objects represent ground-truth animal identities that persist across sessions and videos. An `Identity` has exactly two fields: a human-readable `name` (a `string`, not required to be unique) and a free-form `metadata` mapping of string keys to string values. Identities are matched by `name` by default (see [`Identity.matches`][sleap_io.Identity.matches]), so two detections labeled `"mouse_A"` refer to the same animal across separately loaded files and merges.

[`Labels.identities`][sleap_io.Labels] is the catalog of these objects — a list, like [`Labels.tracks`][sleap_io.Labels] — auto-collected in first-seen order from the detections and instance groups. Identities are stored in the optional `/identity` group (Format 2.5+).

!!! note "No dedicated color"
    There is no `color` field on an `Identity`. If a visualization color is desired, store it as a conventional metadata entry such as `metadata["color"] = "#e6194b"`; it persists like any other metadata key. Coloring *by identity* uses the palette index into `Labels.identities` order (identical to color-by-track), not a per-identity color.

### Catalog (`/identity/name`)

The `name` dataset holds one variable-length UTF-8 string per identity, in catalog order:

```python
f["/identity/name"][:]  # ["mouse_A", "mouse_B"]
```

### Metadata (`/identity/meta_owner`, `/identity/meta_key`, `/identity/meta_val`)

Free-form per-identity metadata is stored as an entity-attribute-value (EAV) table: three parallel datasets with one row per `(identity, key, value)` triple.

| Dataset | Type | Description |
|---------|------|-------------|
| `meta_owner` | `int32` | Index of the owning identity in `/identity/name` |
| `meta_key` | vlen `str` | Metadata key |
| `meta_val` | vlen `str` | Metadata value |

All three datasets are omitted entirely when no identity carries any metadata. A conventional key such as `metadata["color"] = "#e6194b"` rides here like any other entry.

### Per-Detection Linking (`/identity/links`)

Per-detection identity assignments are stored in the `/identity/links` table — a group of 1-D columns since 3.0 (a compound dataset before) — with one row per detection that carries an identity. Each row joins a detection — identified by an `owner_type`/`owner_id` pair (the same join scheme as the `/embeddings` group) — to an entry in the identity catalog:

| Column | Type | Description |
|--------|------|-------------|
| `owner_type` | `uint8` | Detection modality code (shared `OWNER_*` codes: `0`=instance, `2`=centroid, `3`=mask, `4`=bbox, `5`=roi) |
| `owner_id` | `int64` | Per-owner-type positional id: the global instance id for instance owners, or the global per-modality list index for centroid / mask / bbox / ROI owners (each enumeration order over frames then the modality, matching `write_lfs` / `write_masks` / `write_centroids` / `write_bboxes` / `write_rois`; static ROIs follow frame ROIs) |
| `identity_idx` | `int64` | Index into `/identity/name` (`int32` before 3.0) |
| `identity_score` | `float64` | Identity-assignment score (NaN if unrecorded; `float32` before 3.0) |

The columns are resizable (`maxshape=(None,)`, so chunked). On read, an
`identity_idx` outside the catalog raises for a 3.0 table and warns for an older
one. This is additive: old readers ignore the group, and detections without an identity simply have no row. Each detection carries a single `identity_embedding` slot; those vectors, when present, live in the `/embeddings` group — see [Embeddings](#embeddings).

### Instance Group Linking

`InstanceGroup`s reference identities by index via the `identity_idx` field in the session JSON:

```json
{
    "camcorder_to_lf_and_inst_idx_map": {...},
    "identity_idx": 0
}
```

The index corresponds to the position in `/identity/name`.

### Optional Group

The `/identity` group is only written when the [`Labels`][sleap_io.Labels] object contains identities. On read, a missing group defaults to an empty catalog.

## Categories

[`Category`][sleap_io.Category] objects name the **class** a detection belongs to (e.g. `"female_fly"`, `"fur_shaved"`), assigned by classification or re-ID. A `Category` has exactly two fields: a human-readable `name` (a `string`, not required to be unique) and a free-form `metadata` mapping of string keys to string values. Categories are matched by `name` by default (see [`Category.matches`][sleap_io.Category.matches]), so two detections labeled `"female_fly"` refer to the same class across separately loaded files and merges.

[`Labels.categories`][sleap_io.Labels] is the catalog of these objects — a list, like [`Labels.identities`][sleap_io.Labels] — auto-collected in first-seen order from the detections and instance groups on save. The `/categories` group is a **fully self-contained mirror of `/identity`** (its own catalog, EAV metadata, and per-detection `links`), introduced at **Format 2.7** (additive; older readers ignore it and category-free files are byte-identical).

!!! note "Legacy `category` string"
    Older files stored a free-form class label on ROI / bounding-box / centroid / mask annotations (the `roi_categories` / `mask_categories` / bbox / centroid `category` datasets). Those remain unchanged; the new `/categories` catalog is the first-class promotion of that concept and is written separately. See [Categories](../model/category.md).

### Catalog (`/categories/name`)

The `name` dataset holds one variable-length UTF-8 string per category, in catalog order:

```python
f["/categories/name"][:]  # ["female_fly", "male_fly"]
```

Categories that are equal by both `name` and metadata are stored as **one** entry, at the position of the first of them, and every detection that carries any of them links to it. `Category` objects compare by identity, and a detection given its category as a string gets an object of its own, so without this a file of N boxes named `"body"` would store N entries. Categories that differ in metadata stay separate entries, including ones that share a `name`. Readers apply the same rule to files that do hold repeated entries (written by earlier versions of sleap-io): identical entries load as one `Category` object, in first-seen order.

### Metadata (`/categories/meta_owner`, `/categories/meta_key`, `/categories/meta_val`)

Free-form per-category metadata is stored as an entity-attribute-value (EAV) table, exactly like `/identity`: three parallel datasets with one row per `(category, key, value)` triple.

| Dataset | Type | Description |
|---------|------|-------------|
| `meta_owner` | `int32` | Index of the owning category in `/categories/name` |
| `meta_key` | vlen `str` | Metadata key |
| `meta_val` | vlen `str` | Metadata value |

All three datasets are omitted entirely when no category carries any metadata.

### Per-Detection Linking (`/categories/links`)

Per-detection category assignments are stored in the `/categories/links` table — a group of 1-D columns since 3.0 (a compound dataset before) — with one row per detection that carries a category. Each row joins a detection — identified by an `owner_type`/`owner_id` pair (the same join scheme as `/identity/links` and `/embeddings`) — to an entry in the category catalog:

| Column | Type | Description |
|--------|------|-------------|
| `owner_type` | `uint8` | Detection modality code (shared `OWNER_*` codes: `0`=instance, `2`=centroid, `3`=mask, `4`=bbox, `5`=roi) |
| `owner_id` | `int64` | Per-owner-type positional id (same enumeration as `/identity/links`: global instance id for instance owners, or global per-modality list index for centroid / mask / bbox / ROI owners; static ROIs follow frame ROIs) |
| `category_idx` | `int64` | Index into `/categories/name` (`int32` before 3.0) |
| `category_score` | `float64` | Category-assignment score (NaN if unrecorded; `float32` before 3.0) |

As for `/identity/links`, the columns are resizable and an out-of-range
`category_idx` raises for a 3.0 table and warns for an older one.

This is additive: old readers ignore the group, and detections without a category simply have no row. Each detection also carries a single `category_embedding` slot; those vectors, when present, live alongside identity vectors in the `/embeddings` group as parallel `category_*` datasets — see [Embeddings](#embeddings).

### Optional Group

The `/categories` group is only written when the [`Labels`][sleap_io.Labels] object contains categories. On read, a missing group defaults to an empty catalog.

## Embeddings

Per-detection appearance / re-identification [`Embedding`][sleap_io.Embedding] vectors are stored in the optional `/embeddings` group (Format 2.5+). An `Embedding` is a bare value object wrapping a single 1-D feature `vector` of shape `(D,)` (its `dim` property returns `D`); each detection — an instance, [`Centroid`][sleap_io.Centroid], [`BoundingBox`][sleap_io.BoundingBox], [`SegmentationMask`][sleap_io.SegmentationMask], or [`ROI`][sleap_io.ROI] — carries at most one, in its `identity_embedding` slot.

The group is a single columnar struct-of-arrays. Row `i` of all three datasets describes the same detection:

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `vectors` | `(N, D)` | float | Stacked embedding vectors, one row per detection. Chunked so whole rows stay within a chunk (a single-detection read touches exactly one chunk) and gzip-compressed. The floating dtype is preserved from the source vectors (typically `float32`) |
| `owner_type` | `(N,)` | `uint8` | Detection modality code (shared `OWNER_*` codes: `0`=instance, `2`=centroid, `3`=mask, `4`=bbox, `5`=roi) |
| `owner_id` | `(N,)` | `int64` | Per-owner-type positional id: the global instance id for instance owners, or the global per-modality list index for centroid / mask / bbox / ROI owners (matching `write_lfs` / `write_masks` / `write_centroids` / `write_bboxes` / `write_rois`; static ROIs follow frame ROIs) |

All identity vectors in a file share a single dimensionality `D`; a mix of dimensionalities is rejected at write time. The `owner_type`/`owner_id` join is identical to the one used by `/identity/links`, so a detection's identity link and its embedding are matched by the same pair.

### Category embeddings (parallel datasets, Format 2.7+)

Each detection can also carry a `category_embedding` (the appearance vector its class was predicted from). These are stored in the **same `/embeddings` group** as a set of **parallel, independent datasets**, added at Format 2.7:

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `category_vectors` | `(M, D')` | float | Stacked category embedding vectors, chunked + gzip-compressed |
| `category_owner_type` | `(M,)` | `uint8` | Detection modality code (same shared `OWNER_*` codes) |
| `category_owner_id` | `(M,)` | `int64` | Same per-owner-type positional id join as the identity columns |

Category vectors are kept **independent** of the identity `vectors`/`owner_type`/`owner_id` datasets rather than sharing one table, so the two embedding kinds need **not** share dimensionality (`D` may differ from `D'`). A file with only identity embeddings has no `category_*` datasets and stays byte-identical to a pre-2.7 file. On read, absent `category_*` datasets simply mean no detection receives a category embedding.

### Optional Group

The `/embeddings` group is only written when at least one detection carries an `identity_embedding` or a `category_embedding` and embedding vectors are being persisted. Passing `save_slp(labels, path, save_embedding_vectors=False)` writes the identity and category `links` but skips the `/embeddings` group entirely, so the (potentially large) vectors are omitted while the identity/category assignments are kept. On read, a missing group means no detection receives an embedding.

## Events

Frame-spanning [`Event`][sleap_io.Event] annotations — behavior bouts, stimulus epochs, review flags, or any labeled time range — and their [`EventType`][sleap_io.EventType] catalog are stored in the optional `/event_types` and `/events` groups (Format 2.6+). Unlike every other annotation, an event has a *temporal extent* (an inclusive `[start_frame, end_frame]` interval) and lives on [`Labels.events`][sleap_io.Labels] rather than on any [`LabeledFrame`][sleap_io.LabeledFrame]. Bumps `format_id` to `2.6`; both groups are additive, so old readers ignore them and event-free files are byte-identical.

### Catalog (`/event_types`)

Mirrors `/identity`: a `name` string dataset (one per type, catalog order), an optional `description` string dataset (omitted when every description is empty), and an optional `meta_owner` / `meta_key` / `meta_val` EAV metadata table (omitted when no type carries metadata). [`Labels.event_types`][sleap_io.Labels] is the catalog, auto-collected and deduped by name from `labels.events` on save.

### Annotations (`/events`)

A columnar struct-of-arrays (one dataset per field, like `/bboxes`); row `i` of every dataset describes event `i`:

| Dataset | Dtype | Description |
|---------|-------|-------------|
| `video` | `int64` | Index into the videos list (`-1` = none) |
| `start_frame` / `end_frame` | `int64` | Inclusive interval bounds (stored `int64`, read defensively) |
| `type` | `int64` | Index into `/event_types` (`-1` = none) |
| `subject_kind` / `target_kind` | `int8` | Participant kind: `0`=none/self, `1`=track, `2`=identity |
| `subject_idx` / `target_idx` | `int64` | Index into tracks (kind 1) or identities (kind 2) (`-1` = none) |
| `is_predicted` | `bool` | User vs. predicted event |
| `score` | `float64` | Scalar event-level confidence; NaN = unset. **Omitted** when no event sets one |
| `name` / `source` | vlen `str` | Free-text |
| `meta_owner` / `meta_key` / `meta_val` | mixed | Per-event EAV metadata (omitted when none) |

Framewise `PredictedEvent.scores` traces are variable-length, so they are stored as a **ragged CSR pair** (the same idiom as mask RLE / ROI WKB): a flat `scores` (`float32`, chunked + gzip) dataset plus an `score_offsets` (`int64`, length `n_events + 1`) dataset. Event `i`'s trace is `scores[score_offsets[i]:score_offsets[i+1]]`; an event with no trace gets a zero-length slice. Both trace datasets are omitted entirely when no event has a framewise trace. The scalar `score` and the framewise `scores` are independent — a predictor may set either, both, or neither.

### Optional Groups

Both groups are only written when the [`Labels`][sleap_io.Labels] object has events / event types; every column is presence-guarded so unused features cost zero bytes. On read, missing groups default to empty `events` / `event_types` lists.

## Suggestions

Suggestions indicate frames that should be labeled, typically generated by active learning algorithms or manual selection. Suggestion metadata is stored in the `/suggestions_json` dataset.

### JSON Structure

Each suggestion is stored as a JSON object:

```json
{
    "video": "0",
    "frame_idx": 42,
    "group": 0
}
```

| Field | Type | Description |
|-------|------|-------------|
| `video` | `string` | Video index (as string) |
| `frame_idx` | `int` | Frame index within the video |
| `group` | `int` | Suggestion group ID (default: `0`) |

### Groups

The `group` field enables organizing suggestions into batches, useful for:

- Separating suggestions by generation method
- Tracking labeling progress across multiple sessions
- Grouping frames by difficulty or priority

### Optional Dataset

The `/suggestions_json` dataset is optional. Files without suggestions will not contain this dataset, and the reader returns an empty list when it's missing.

## Sessions

Recording sessions store multi-camera calibration data and synchronized frame groups. Small, bounded session data (calibration + the camera→video map + session-level metadata) lives in the `/sessions_json` dataset; the unbounded per-frame payload (frame groups, instance groups, 3D points, and their metadata) lives in the columnar `/session_data` group (**Format 2.8+**).

Older files (**≤ 2.7**) store the *entire* session — including every frame group and its inline 3D points — as one JSON string per session inside `/sessions_json`. This did not scale: a single multi-view project could produce a hundreds-of-MB string dominated by 3D point *text*, which also exceeds the ~0.45 GB limit for reading an HDF5 variable-length string in JS/WASM consumers. Format 2.8 moves that numeric payload into typed, chunked datasets referenced by row range (mirroring how 2D `/points` are referenced from `/instances`). The reader accepts both layouts (see [Backward Compatibility](#sessions-backward-compatibility)).

### Slim `sessions_json` (Format 2.8+)

Each session is stored as a compact JSON object holding only bounded, `O(cameras)` data plus a range into `/session_data/frame_groups`:

```json
{
    "calibration": {
        "cam_0": {
            "name": "Camera 1",
            "size": [1080, 1920],
            "matrix": [[...], [...], [...]],
            "distortions": [...],
            "rotation": [...],
            "translation": [...]
        },
        "cam_1": {...},
        "metadata": {}
    },
    "camcorder_to_video_idx_map": {
        "0": 0,
        "1": 1
    },
    "fg_start": 0,
    "fg_end": 120000
}
```

`fg_start`/`fg_end` are a half-open range into the `/session_data/frame_groups` dataset. Session-level metadata is merged in at the top level (as before).

### The `/session_data` group (Format 2.8+)

All `O(frames × instances × nodes)` session data is stored columnar, so it streams and compresses like the rest of the file. From 3.0 the three tables are groups of resizable 1-D columns (`maxshape=(None,)`); before 3.0 they were compound datasets with the types in parentheses:

| Member | Kind | Columns / shape |
|---------|------|-----------------|
| `frame_groups/` | columns | `frame_idx` (i8), `ig_start` (i8; u8 before 3.0), `ig_end` (i8; u8) — range into `instance_groups` |
| `instance_groups/` | columns | `identity_idx` (i8, -1 if none; i4 before 3.0), `score` (f8, NaN if none), `instance_3d_score` (f8, NaN if none), `pts3d_start`/`pts3d_end` (i8, -1 if no 3D), `pts3d_predicted` (bool; u1), `member_start`/`member_end` (i8; u8) — range into `instance_group_members` |
| `instance_group_members/` | columns | `camera` (i8; u4), `lf` (i8), `inst` (i8; u4) — the columnarized `camcorder_to_lf_and_inst_idx_map` |
| `points_3d` | `float64 (N, 3)` | Triangulated `Instance3D` coordinates, chunked + gzip, sliced by `pts3d_start:pts3d_end` when `pts3d_predicted == 0` |
| `pred_points_3d` | `float64 (N, 4)` | `[x, y, z, score]` for `PredictedInstance3D`, chunked + gzip, sliced when `pts3d_predicted == 1` |
| `frame_group_meta` | `str[]` | One `json.dumps(metadata)` blob per frame group (presence-guarded; omitted when all empty) |
| `instance_group_meta` | `str[]` | One `json.dumps(metadata)` blob per instance group (presence-guarded) |

`NaN` rows in `points_3d`/`pred_points_3d` denote missing/unresolved keypoints and round-trip natively. The group (and, for `legacy_format=True`, the 2.8 version bump) is only written when a session actually has frame groups.

On read, the ranges are checked: `ig_start`/`ig_end` must fall inside `instance_groups`, `member_start`/`member_end` inside `instance_group_members`, 3D ranges inside `points_3d` or `pred_points_3d`, `identity_idx` must be -1 or an identity, `lf` a `/frames` row, and `camera`/`inst` non-negative. A problem raises for 3.0 tables and warns for older ones, which are read leniently (an unreadable frame group is skipped).

### Legacy inline structure (≤ 2.7)

Files written before 2.8 carry an extra `frame_group_dicts` key inside each `/sessions_json` blob and have **no** `/session_data` group:

```json
{
    "calibration": {...},
    "camcorder_to_video_idx_map": {...},
    "frame_group_dicts": [...]
}
```

Each frame-group dict nests `instance_groups`, each with `camcorder_to_lf_and_inst_idx_map` and inline 3D (`points`, `instance_3d_score`, `instance_3d_point_scores`).

### Calibration

Camera calibration data is stored per camera with these fields:

| Field | Type | Shape | Description |
|-------|------|-------|-------------|
| `name` | `string` | - | Camera identifier |
| `size` | `int[]` | `(2,)` | Image dimensions `[height, width]` |
| `matrix` | `float[][]` | `(3, 3)` | Intrinsic camera matrix |
| `distortions` | `float[]` | `(5,)` | Radial-tangential distortion coefficients `[k1, k2, p1, p2, k3]` |
| `rotation` | `float[]` | `(3,)` | Rotation vector (axis-angle representation) |
| `translation` | `float[]` | `(3,)` | Translation vector |

### Camera-Video Mapping

The `camcorder_to_video_idx_map` object maps camera indices to video indices in `/videos_json`:

```json
{
    "0": 0,
    "1": 1
}
```

This links each camera in the calibration to its corresponding video.

### Frame Groups

Frame groups synchronize labeled frames across multiple cameras at the same time point. Each frame group contains:

- A frame index identifying the synchronized time point
- Instance groups linking instances across camera views
- References to `LabeledFrame` objects by index

Instance groups may also contain 3D reconstruction data. In Format 2.8+ this is columnar (`instance_groups.pts3d_*` → `points_3d`/`pred_points_3d`, `instance_groups.identity_idx`, `instance_group_meta`); in legacy files it is inline on each instance-group dict (`points`, `instance_3d_score`, `instance_3d_point_scores`, `identity_idx`).

### Sessions backward compatibility

The reader dispatches on the presence of the `/session_data` group:

- **`/session_data` present (Format 2.8+):** frame groups are reconstructed from the columnar tables using each session's `fg_start`/`fg_end` range.
- **absent (≤ 2.7):** frame groups are reconstructed from the inline `frame_group_dicts` (including inline 3D `points`).

Forward compatibility: a reader older than 2.8 opening a 2.8 file sees the slim `sessions_json` (calibration + video map only) and ignores `/session_data`, so it loads the session's calibration but not its frame groups/3D — data is never corrupted, only gracefully absent.

Lazy loads capture the raw `sessions_json` bytes and `/session_data` arrays and copy them on save (no frame materialization), so a lazy re-save preserves frame groups, 3D points and unknown columns losslessly as long as the video list is unchanged. The three tables are written in the layout being saved, whatever layout they were loaded from, so a 3.0 file never gets compound session tables.

### Optional Dataset

The `/sessions_json` dataset is optional (always written when sessions exist, even without frame groups). The `/session_data` group is only present for sessions that have frame groups (Format 2.8+). Files without multi-camera sessions contain neither.

## Instances

[`Instance`][sleap_io.Instance]s represent individual animals or objects in a frame.
From format 3.0, `/instances` is a group with one 1-D dataset per column:

| Column | Dtype | Description |
|--------|-------|-------------|
| `instance_type` | `u1` | `0` = user, `1` = predicted (see below) |
| `frame_id` | `i8` | The `/frames` row holding the instance |
| `skeleton` | `i8` | Index into the skeletons in `/metadata` |
| `track` | `i8` | Index into `tracks_json`; `-1` = untracked |
| `from_predicted` | `i8` | The `/instances` row of the source prediction; `-1` = none |
| `score` | `f8` | Prediction score; `0` for user instances |
| `point_id_start`, `point_id_end` | `i8` | Half-open range of rows in `/points` (user) or `/pred_points` (predicted) |
| `tracking_score` | `f8` | Track assignment confidence; NaN reads as `None` |
| `metadata/` | group | Per-instance [metadata](#record-metadata) |

There is no `instance_id` column: **the row number is the id**, and every link to
an instance (`from_predicted`, the `instance` column of `/bboxes`, `/centroids`,
`/rois`, `/masks` and `/label_image_objects`, and the identity, category and
embedding `owner_id` of instances) is a row number.

### Instance Types

| Type | Value | Data Model Class | Description |
|------|-------|------------------|-------------|
| `USER` | `0` | [`Instance`][sleap_io.Instance] | User-labeled annotation |
| `PREDICTED` | `1` | [`PredictedInstance`][sleap_io.PredictedInstance] | Model prediction |

Rows of any other type are skipped when reading.

### Instance Linking

The `from_predicted` field links user [`Instance`][sleap_io.Instance]s to their source [`PredictedInstance`][sleap_io.PredictedInstance]s, enabling tracking of corrections made to model outputs.

### Instances before 3.0

Older files store `/instances` as one compound dataset, with the instance id stored
in each row:

```python
instance_dtype = np.dtype([
    ("instance_id", "i8"),        # Instance id (the row number in practice)
    ("instance_type", "u1"),      # 0=USER, 1=PREDICTED
    ("frame_id", "u8"),           # Frame id
    ("skeleton", "u4"),           # Index into skeletons list
    ("track", "i4"),              # Index into tracks list (-1 if untracked)
    ("from_predicted", "i8"),     # Instance id of the source prediction (-1 if none)
    ("score", "f4"),              # Prediction score (0.0 for user)
    ("point_id_start", "u8"),     # Start index in points array
    ("point_id_end", "u8"),       # End index (exclusive)
    ("tracking_score", "f4"),     # Tracking confidence (format >= 1.2)
])
```

When reading them, sleap-io checks that every stored `instance_id` (and `frame_id`
in `/frames`) equals its row, as it does in every file sleap-io and SLEAP write. If
not, `from_predicted`, `frame_id` and every link to an instance listed above are
mapped through stored id → row, and links to ids that match no row are dropped.
Files older than format 1.2 have no `tracking_score` column; their instances read
with a tracking score of 0.0, as before.

## Points

Points are stored in two tables, one for user-labeled and one for predicted
instances. `/instances` rows point into one of them through `point_id_start` and
`point_id_end`, chosen by `instance_type`.

### User Points (`/points`)

From format 3.0, `/points` is a group with one 1-D dataset per column:

| Column | Dtype | Description |
|--------|-------|-------------|
| `x`, `y` | `f8` | Coordinates. NaN means the point has no location. |
| `visible` | `bool` | Visible in the image. `False` covers occluded and out-of-view points. |
| `verified` | `bool` | A human placed, moved or toggled the point (the SLEAP GUI sets it). Stored but not interpreted. Named `complete` before 3.0. |
| `labeled` | `bool` | The source annotated this node. Written as `labeled \| visible`, since a visible point is always labeled. |
| `metadata/` | group | Per-point [metadata](#record-metadata) |

Together the flags and coordinates give the four
[point states](../model/poses.md#point-flags-and-states): visible, occluded (hidden
with an estimated location), absent (hidden, no location) and unlabeled.

### Predicted Points (`/pred_points`)

The same columns as `/points`, plus:

| Column | Dtype | Description |
|--------|-------|-------------|
| `score` | `f8` | Prediction confidence |

### Reading rules

These rules apply to every 3.0 pose table (`/points`, `/pred_points`, `/instances`
and `/frames`):

* **Missing optional columns** take a default: `visible` and `verified` read as
  `False`, `labeled` as `True`, and `score` as NaN. `x` and `y` are required. In
  `/instances`, `track` and `from_predicted` default to `-1` and `score` and
  `tracking_score` to NaN; in `/frames`, `is_negative` defaults to `False`. The other
  columns are required.
* **Any numeric dtype is accepted** in any column, so writers without a native
  `bool` type (for example h5wasm) can store flags as integers.
* **Unknown columns** are kept; see [Unknown columns](#unknown-columns).
* The reader checks each table separately: a group is read as columns, a dataset as
  the 2.x layout below. Every column of a table is read in one pass, so files that
  mix the two layouts (columnar points with compound instances and frames) read too.
* **Range checks** run once over the four tables after reading them. They check that
  every column of a table has the same length, that the frames' instance ranges
  never decrease and end at the instance count, that each instance's `frame_id` is
  the frame whose range holds it, that point ranges fit inside their point table,
  that `from_predicted` is an instance row (or `-1`) and that `video` indexes a
  video. In 3.0 tables a violation raises a `ValueError` naming the table. Tables
  before 3.0 have always been read leniently (some have orphan rows, for example),
  so for them it is a warning. Empty tables are valid.

### Unknown columns

Columns of a table that this version of sleap-io doesn't know (for example a
column added by a newer release) are carried through a save as long as the table's
rows are still in their loaded order. This covers the pose tables (`/points`,
`/pred_points`, `/instances`, `/frames`) and the tables converted to columns in
3.0: `/rois`, `/masks` and `/masks/score_maps`, `/label_images` with its
`objects/` and `score_maps/`, `/identity/links`, `/categories/links` and the
`/session_data` tables.

* lazy-loaded labels always keep the pose and session table columns, and keep the
  others while the annotations (and links) are the ones loaded;
* eagerly loaded labels keep them when the objects owning the table's rows are the
  ones loaded and in the same order: instances (with their points arrays),
  frames, ROIs, masks, label images and their objects, frame groups, instance
  groups and their `(instance group, camera)` members. Link rows are matched by
  their `(owner_type, owner_id, catalog index)` values. Editing values in place is
  fine; adding, removing, replacing or reordering records is not;
* otherwise (including when a table loses all its rows), and with
  `slp_version="v2"`, the columns are dropped with a warning. With the default
  `slp_version="auto"`, unknown columns make the save write format 3.0.

### Compression

Pose and row columns (`/points`, `/pred_points`, `/instances`, `/frames` and their
metadata, and the columns of the ROI, mask, label image, link and session tables)
are written contiguous and uncompressed by default, which reads fastest, including
for lazy loading and remote files. Pass `compression="gzip"` or `"lzf"` to
[`save_slp`][sleap_io.save_slp] (also accepted by
[`Labels.save`][sleap_io.Labels.save] and [`save_file`][sleap_io.save_file]) to
write chunked columns with the shuffle filter instead:

```python
sio.save_slp(labels, "labels.slp", compression="gzip")
```

Datasets that are compressed by default (the ROI `wkb` and mask `rle` buffers,
score maps, label image data, 3D points and embeddings) stay compressed regardless.
The link and session columns are resizable, so they are always chunked.

### Files before 3.0

Older files store each table as one compound dataset:

```python
point_dtype = np.dtype([
    ("x", "f8"),        # X coordinate
    ("y", "f8"),        # Y coordinate
    ("visible", "?"),   # Is point visible
    ("complete", "?"),  # Human-edited in SLEAP GUI (read as `verified`)
])
predicted_point_dtype = np.dtype(point_dtype.descr + [("score", "f8")])
```

By default (`clean_legacy_points=True`, `legacy_hidden="absent"`), reading an
older file cleans up its points:

* `complete` is read as `verified`, and every point starts as `labeled=True`;
* **hidden points lose their stale coordinates** (NaN), becoming
  `PointState.ABSENT` (`labeled=True`, `visible=False`, `xy=NaN`) so training
  supervises against them regardless of whatever stale position the SLEAP GUI
  left behind when toggling visibility off. Un-hiding a node of a cleaned
  project therefore no longer restores its previous position;
* **visible points with NaN coordinates become hidden** (`PointState.ABSENT`).
  This normalizes old prediction files so `n_visible`, `is_empty`,
  `remove_empty_instances` and the dictionary and dataframe exports count these
  points as hidden.

Two opt-in flags customize legacy point reading on `load_slp`, `load_file`, and
`load_labels_set` (ignored for format 3.0 files):

* `clean_legacy_points=False` preserves the raw stored legacy coordinates and
  visibility flags verbatim for lossless round-tripping. Hidden points that held
  coordinates then read as `PointState.OCCLUDED`, so an all-hidden instance is
  not `is_empty` until `labels.clean_legacy_points()` is called.
* `legacy_hidden="unlabeled"` upcasts hidden points in older files to
  `PointState.UNLABELED` (`labeled=False`, `visible=False`, `xy=NaN`), since
  older SLEAP versions had no way to mark a point as unlabeled. Cannot be
  combined with `clean_legacy_points=False`.

`Labels.source_format_id` reports which format the labels were loaded from (or
last saved to). `labels.clean_legacy_points()` applies the same clean-up (and
optional `legacy_hidden="unlabeled"` upcast) in memory and does nothing for
labels loaded from (or last saved as) format 3.0, or built in memory. A merge
keeps the mark of the labels merged into, so clean up each old file before
merging it into other labels.

Two limits come with the 2.x layout. Labels from an old file loaded with
`clean_legacy_points=False` and saved as format 3.0 keep their stale hidden
positions, which then read as occluded estimates for good, so clean up first if
they are stale. And an occluded estimate can't be told from a stale position in
a 2.x file, so a save with `slp_version="auto"` writes labels holding one in
format 3.0 (see [Which layout a save writes](#which-layout-a-save-writes)); an
explicit `slp_version="v2"` writes it with a warning, and loading that file
clears it by default.

### Which layout a save writes

sleap-io reads both layouts. When it saves, it writes the 2.x layout that
sleap-io < 0.10 and SLEAP can open, unless something needs format 3.0. The
`slp_version` option of every function that saves an SLP file (`save_slp`,
`Labels.save`, `save_file`, `LabelsSet.save`, `Labels.make_training_splits`,
`Labels.trim`, `LabelImageWriter` and `merge_label_images`) and the
`--slp-version` option of every `sio` command that writes one choose the layout:

| `slp_version` | Command line | Layout written |
| --- | --- | --- |
| `"auto"` (default) | `--slp-version auto` | The 2.x layout, unless the rule below calls for format 3.0 |
| `"v2"` | `--slp-version v2` or `--legacy-format` | Always the 2.x layout |
| `"v3"` | `--slp-version v3` | Always format 3.0 |

With `"auto"`, a save writes format 3.0 when:

1. the format 3.0 defaults are on (see below);
2. the labels were loaded from a format 3.0 file, or last saved as one, so a file
   never changes layout without being asked to (copies, extracts and splits of
   such labels count as loaded from it); or
3. the labels hold something only format 3.0 can store: points marked as not
   labeled (`labeled=False`), occluded estimates (hidden points with
   coordinates, `PointState.OCCLUDED`), metadata on points, instances, frames or
   bounding boxes (see [Record Metadata](#record-metadata)), or unknown columns
   kept from a file written by a newer sleap-io. The save then warns once
   (`sio.SlpLayoutWarning`), naming what forced it.

Occluded estimates need format 3.0 because a reader can't tell them from the
stale positions the SLEAP GUI leaves on hidden nodes in 2.x files, which loading
clears by default (see [Files before 3.0](#files-before-30)). COCO and
Ultralytics imports that read `v=1` keypoints as occluded or `v=0` keypoints as
not labeled, and merges that mark new nodes as not labeled, need it too.

The one exception is labels loaded from a file older than 3.0 with
`clean_legacy_points=False` (`--no-clean-legacy-points`): their hidden points
hold the file's stale positions, kept as asked, so they don't count as occluded
estimates and the labels are saved in the 2.x layout again, byte for byte the
same points. The exemption belongs to the labels, not to single points: every
hidden point with coordinates in them counts as stale, including points hidden
or added after the load (an estimate set there is written to the 2.x layout and
cleared when the file is loaded with the defaults). It follows copies, extracts,
splits, materialized and lazily loaded labels; `merge` keeps the exemption of the
labels merged into, and labels with no frames yet take it on from labels merged
into them. A save in the 2.x layout keeps it; `labels.clean_legacy_points()` or
a save in format 3.0 ends it. New `Labels` built from such labels' frames, and
labels rebuilt by the dictionary codec (`to_dict` / `from_dict`), don't carry
it, so their stale positions count as occluded estimates and a default save
writes format 3.0 with a warning: call `clean_legacy_points()` first if they are
stale.

!!! note "The rule for other readers and writers"
    With `slp_version="auto"`, after the earlier rules (format 3.0 defaults on,
    or labels loaded from or last saved as format 3.0, which give format 3.0),
    a save writes format 3.0 when the labels hold a hidden point (labeled, not
    visible) whose x and y are both finite, among user or predicted points, and
    warns that the 2.x layout can't store it. Labels loaded from a file older
    than 3.0 without cleaning up its points are exempt as a whole: a flag set at
    load, kept by copies, extracts, materialized labels and 2.x saves, kept by
    `merge` from the labels merged into (labels with no frames take it from the
    labels merged in), and ended by `clean_legacy_points()` or a format 3.0
    save. Several files written together decide from each file's labels and
    share the result. An explicit `"v2"` writes such points with a warning.
    When reading, hidden points of a file older than 3.0 lose their coordinates
    by default; in format 3.0 they keep them.

When one call writes several files (`LabelsSet.save`, `make_training_splits`,
`sio split`), they share one layout: format 3.0 if any of them needs it, with
one warning. `sio.resolve_slp_version(labels_list)` makes the same decision for
code that writes several files itself.

```python
sio.save_slp(labels, "labels.slp")                    # 2.x unless needed
sio.save_slp(labels, "labels.slp", slp_version="v3")  # always format 3.0
sio.save_slp(labels, "labels.slp", slp_version="v2")  # always the 2.x layout
```

**The 2.x layout, written strictly.** `slp_version="v2"` (or
`legacy_format=True`) writes compound `/points`, `/pred_points`, `/instances`
and `/frames` tables, `/negative_frames`, and the 2.x `format_id` for the
features used. The other tables are written in their 2.x layout too: the
compound ROI, mask, label image, score map, identity and category link, and
session tables, with the separate `roi_*`, `mask_*` and `label_image_*` string
datasets (see [ROIs before 3.0](#rois-before-30),
[Masks before 3.0](#masks-before-30) and
[Label images before 3.0](#label-images-before-30)). In `/frames`, each
embedded video is stored under its `videoN` number, as older readers expect;
lazy labels are written from their raw tables without materializing frames.
Content the 2.x layout can't store is handled as follows:

* points marked as not labeled raise a `ValueError` before anything is written;
  `unlabeled_as="absent"` (`--unlabeled-as absent`) saves them as hidden points
  with no location (labeled, not visible, NaN coordinates), with a warning;
* metadata and unknown columns are dropped, with a warning;
* hidden points keep whatever coordinates they hold. Occluded estimates (outside
  labels loaded raw from a file older than 3.0) are written with a warning,
  since loading the file clears them by default.

**The format 3.0 defaults.** `sio.set_v3_defaults(True)`, the context manager
`with sio.v3_defaults(): ...`, or the environment variable
`SLEAP_IO_V3_DEFAULTS=1` turn on, for a whole process, everything that is
opt-in because it creates content only format 3.0 stores or changes what is in a
file:

| Default | With the format 3.0 defaults | Option |
| --- | --- | --- |
| Saves write the 2.x layout unless needed | Saves write format 3.0 | `slp_version` |
| COCO and Ultralytics `v=0` read as hidden, `v=1` as visible | `v=0` unlabeled, `v=1` occluded | `visibility_encoding`, `v0_as` |
| COCO fields are not kept | Kept as record metadata | `keep_metadata` |
| Nodes added by a skeleton change or merge are hidden | Unlabeled | `unmapped` |

Explicit options win over them: `slp_version="v2"` still writes the 2.x layout.

### Coordinate System

!!! warning "Coordinate System Change"
    Format 1.1 changed the coordinate system from pixel corner to pixel center.

| Format | Origin | Notes |
|--------|--------|-------|
| < 1.1 | Top-left corner of pixel at (0, 0) | Legacy |
| >= 1.1 | Center of pixel at (0, 0) | Current |

When reading format < 1.1 files, the reader applies a -0.5 offset to convert
coordinates. The shift happens when the point table is read, so a lazy re-save writes
the converted coordinates.

## Labeled Frames

[`LabeledFrame`][sleap_io.LabeledFrame]s link video frames to their instances. From
format 3.0, `/frames` is a group with one 1-D dataset per column:

| Column | Dtype | Description |
|--------|-------|-------------|
| `video` | `i8` | Index into `videos_json` |
| `frame_idx` | `i8` | Frame index within the video |
| `instance_id_start`, `instance_id_end` | `i8` | Half-open range of `/instances` rows |
| `is_negative` | `bool` | The frame is explicitly negative (see [Negative Frames](#negative-frames)) |
| `metadata/` | group | Per-frame [metadata](#record-metadata) |

As in `/instances`, there is no `frame_id` column: the row number is the id.

### Frames before 3.0

Older files store `/frames` as one compound dataset:

```python
frame_dtype = np.dtype([
    ("frame_id", "u8"),           # Frame id (the row number in practice)
    ("video", "u4"),              # Video index or sparse video ID
    ("frame_idx", "u8"),          # Frame index within video
    ("instance_id_start", "u8"),  # Start index in instances array
    ("instance_id_end", "u8"),    # End index (exclusive)
])
```

### Video ID Mapping

In 3.0, `video` is always the list index into `videos_json`; an embedded video's
`videoN` number is kept only in its backend `dataset` path. Files before 3.0 may
instead store sparse video IDs derived from the embedded video group names (e.g., 0,
15, 29). When reading them, ids that are exactly the list indices `0..n-1` are kept,
and otherwise each embedded video's number is mapped to its index. This guess runs
once, when the table is read, so lazy labels and every raw-table consumer see list
indices.

An embedded video's number can equal another video's list index, for example when
a project refers to an external video and to frames embedded in a package. The
guess then puts frames on the wrong video. `legacy_format=True` therefore picks the
ids by what readers do with them:

1. List indices, when the guess reads them correctly. Every reader does then. This
   is always the case when no embedded number differs from its index.
2. Otherwise, per video, its list index if the guess reads that back onto it, else
   its embedded number.
3. Otherwise the embedded numbers.
4. If none of these is read correctly, list indices with the attribute
   `video_ids = "index"` on `/frames` and `/negative_frames`, and a warning.

A table with that attribute is read by list index, with no guessing.

Which older readers read which case:

| Stored | Readers that guess from opened videos (sleap-io 0.9.5 and older, eager) | Readers that take ids as list indices (sleap-io 0.9.5 lazy, or with `open_videos=False`) |
| --- | --- | --- |
| Case 1 | correct | correct |
| Cases 2 and 3 | correct | wrong for the videos stored by embedded number (an error if the number is past the end of the list, the wrong video otherwise) |
| Case 4 (marked) | wrong for some frames | correct |

## Record Metadata

Instances, frames and bounding boxes can carry a `metadata` dictionary of scalar
values, and instances can also carry per-point `point_metadata` columns aligned to
their skeleton nodes (see [metadata](../model/poses.md#metadata)). From format 3.0
each key is stored as a column of its table:

```
/points/metadata/<key>/values       bool | i8 | f8 | vlen UTF-8 str, one row per user point
/points/metadata/<key>/present      bool, written only when some user points lack the key
/pred_points/metadata/<key>/...     the same, one row per predicted point
/instances/metadata/<key>/values    bool | i8 | f8 | vlen UTF-8 str, one row per instance
/instances/metadata/<key>/present   bool, written only when some instances lack the key
/frames/metadata/<key>/...          the same, one row per frame
/bboxes/metadata/<key>/...          the same, one row per bounding box
```

* Every record (or point) of a table holds one kind of value per key (`bool`,
  `int`, `float` or `str`; `int` and `float` mix as `float`), checked by
  [`Labels.check_metadata()`][sleap_io.Labels.check_metadata] before anything is
  written. User points (`/points`) and predicted points (`/pred_points`) are
  separate tables.
* Records or points that lack a key (or hold `None`, or `NaN` for float point
  metadata) get a placeholder value (`False`, `0`, NaN or `""`) with `present`
  set to `False`, and read back without the key (or as `None`/`NaN` when other
  nodes on the same instance have values). Keys that no record or point holds
  aren't written.
* Readers ignore members of `metadata/` that aren't a group with a 1-D `values`
  dataset of one of these kinds. String values may also be stored as fixed-length
  strings, and boolean values as integers (sleap-io.js writes `uint8`) when the
  `values` dataset has the string attribute `kind = "bool"`.
* Lazy-loaded labels keep the point, predicted point, instance and frame metadata
  columns beside the raw tables, so lazy saves write them back unchanged. Boxes
  are read into objects even by lazy loads, so their metadata travels with them.
* The 2.x layout stores no metadata: `slp_version="auto"` writes format 3.0 when
  there is any, and `slp_version="v2"` drops it with a warning.

## Negative Frames

Negative frames are frames explicitly marked as containing no instances (pure background). They are valuable for training, helping models learn what backgrounds look like without any animals present. Negative frames are distinct from "empty frames" which had instances that were deleted.

### Storage

Like all labeled frames, negative frames have a row in `/frames`, with an empty
instance range (`instance_id_start == instance_id_end`). From format 3.0, the
`is_negative` column of that row marks the frame as intentionally negative rather
than accidentally empty.

### `/negative_frames` (before 3.0)

Older files (and `legacy_format=True`) mark negative frames in a separate
`/negative_frames` dataset instead, which the reader still reads:

```python
negative_frames_dtype = np.dtype([
    ("video_id", "u4"),   # Video ID as stored in /frames (see Video ID Mapping)
    ("frame_idx", "u8"),  # Frame index within video
])
```

For example, a file with two negative frames:

```python
negative_frames = [
    (0, 42),   # Video 0, frame 42 is negative
    (0, 100),  # Video 0, frame 100 is negative
]
```

### Data Model Integration

When loading SLP files, the `is_negative` attribute is set on [`LabeledFrame`][sleap_io.LabeledFrame] objects:

```python
import sleap_io as sio

labels = sio.load_slp("labels.slp")

# Access negative frames
negative = labels.negative_frames  # List of LabeledFrames with is_negative=True

# Check if a frame is negative
for lf in labels:
    if lf.is_negative:
        print(f"Frame {lf.frame_idx} is a negative frame")

# Negative frames are included in user_labeled_frames for training export
user_frames = labels.user_labeled_frames  # Includes negative frames
```

### clean() Behavior

When calling [`Labels.clean(frames=True)`][sleap_io.Labels.clean], negative frames are preserved even though they have no instances. Only non-negative empty frames are removed. Frames that contain spatial annotations (centroids, bounding boxes, masks, ROIs, or label images) but no instances are also preserved.

When `tracks=True` (the default), `clean()` also removes spatial annotations within frames that reference tracks no longer in the dataset. This prevents orphaned references after track cleanup.

### Optional Dataset

The `/negative_frames` dataset of files before 3.0 is optional. Files without negative frames don't contain it, and all their frames have `is_negative=False`.

## Lazy Loading

For large SLP files with hundreds of thousands of frames, sleap-io provides a lazy loading mode that defers [`Labels`][sleap_io.Labels] object creation until needed.

!!! tip "Streaming from a URL"
    `.slp`/`.pkg.slp` files can be opened straight from `http`/`https`, cloud, or Google Drive URLs via [`load_slp`][sleap_io.load_slp] with lazy range-based reads (embedded `pkg.slp` frames reopen the remote file on demand). See [Loading from URLs](../remote.md).

### Architecture

```
Labels (lazy mode)
├── LazyDataStore
│   ├── frames_data (numpy array)
│   ├── instances_data (numpy array)
│   ├── points_data (numpy array)
│   ├── pred_points_data (numpy array)
│   └── point_metadata, pred_point_metadata, instance_metadata, frame_metadata (metadata columns)
└── LazyFrameList
    └── Materializes frames on-demand
```

### Performance Benefits

| Operation | Eager | Lazy | Speedup |
|-----------|-------|------|---------|
| Load file | ~0.5s | ~0.005s | **~100x** |
| Load + numpy() | ~0.9s | ~0.4s | **~2x** |
| Full iteration | ~0.0002s | ~0.4s | Eager faster |

*Benchmarks on 18,000 frames with ~40,000 instances.*

### When to Use Lazy Loading

**Recommended for:**

- Converting to NumPy arrays (`labels.numpy()`)
- Saving to another file without modifications
- Accessing a small subset of frames
- Quick metadata inspection

**Not recommended for:**

- Iterating over all frames (eager is faster)
- Modifying data (must materialize first)
- Multiple passes over the data

### Fast Paths

Lazy labels support optimized code paths:

1. **numpy() conversion**: Builds arrays directly from raw HDF5 data without creating Python objects
2. **Saving**: Copies raw arrays directly without materialization (when `embed` is `None`, `False`, or `"source"`)
3. **Metadata queries**: Properties like `n_user_instances`, `n_pred_instances` use O(1) array operations

### Usage

```python
import sleap_io as sio

# Load lazily
labels = sio.load_slp("predictions.slp", lazy=True)

# Check lazy state
print(labels.is_lazy)  # True

# Fast numpy conversion
poses = labels.numpy()

# Materialize when modifications needed
labels = labels.materialize()
labels.append(new_frame)  # Now works
```

## Bounding Boxes

[`BoundingBox`][sleap_io.BoundingBox] annotations store axis-aligned or oriented bounding boxes for object detection and tracking workflows. Bounding box support was introduced in format 1.7. Format 2.0+ uses columnar storage under the `/bboxes/` HDF5 group.

### Columnar Datasets (Format 2.0+)

Bounding box data is stored as individual datasets within the `/bboxes/` HDF5 group:

| Dataset | Dtype | Description |
|---------|-------|-------------|
| `x1` | `float64` | Top-left x-coordinate in pixels |
| `y1` | `float64` | Top-left y-coordinate in pixels |
| `x2` | `float64` | Bottom-right x-coordinate in pixels |
| `y2` | `float64` | Bottom-right y-coordinate in pixels |
| `angle` | `float64` | Rotation angle in radians (0 = axis-aligned) |
| `video` | `int32` | Video index (-1 if none) |
| `frame_idx` | `int64` | Frame index (-1 if none) |
| `track` | `int32` | Track index (-1 if none) |
| `instance` | `int32` | Instance index (-1 if none) |
| `is_predicted` | `uint8` | 0 = UserBoundingBox, 1 = PredictedBoundingBox |
| `score` | `float32` | Confidence score (NaN for user bboxes) |
| `tracking_score` | `float32` | Tracking link confidence (NaN if unset) |
| `category` | vlen `str` | Category label per bounding box |
| `name` | vlen `str` | Name label per bounding box |
| `source` | vlen `str` | Source label per bounding box |

### User vs Predicted

- `is_predicted = 0`: [`UserBoundingBox`][sleap_io.UserBoundingBox] -- human-annotated
- `is_predicted = 1`: [`PredictedBoundingBox`][sleap_io.PredictedBoundingBox] -- model-predicted, `score` contains the confidence value

### String Metadata

String metadata (`category`, `name`, `source`) is stored as vlen string datasets within the `/bboxes/` group, one entry per bounding box. From 3.0, a box's `metadata` dictionary is stored in `/bboxes/metadata/` (see [Record Metadata](#record-metadata)); `legacy_format=True` drops it with a warning. The other `/bboxes` columns keep their types.

### Optional Dataset

The `/bboxes/` group is only written when the [`Labels`][sleap_io.Labels] object contains bounding boxes. On read, a missing group defaults to an empty list.

!!! note "Legacy format (1.7--1.9)"
    Older SLP files store bounding boxes as a single structured array dataset (`/bboxes`)
    with `x_center`, `y_center`, `width`, `height` columns and JSON-encoded string
    attributes. The reader auto-detects whether `/bboxes` is a group (format 2.0+) or a
    dataset (legacy) and handles both transparently.

### Migration from Format 1.5/1.6

When reading older files without a `/bboxes` dataset or group, any ROIs with axis-aligned rectangular geometry (`is_bbox = True`) are automatically migrated to [`UserBoundingBox`][sleap_io.UserBoundingBox] objects in `Labels.bboxes`. The migrated ROIs are removed from `Labels.rois`.

## Centroids

[`Centroid`][sleap_io.Centroid] annotations store lightweight 2D or 3D point detections used for point tracking and TrackMate-style spot workflows. Centroid storage was added in v0.7.0 and uses a columnar HDF5 group, mirroring the bounding box layout.

### Columnar Datasets

Centroid data is stored as individual datasets within the `/centroids/` HDF5 group:

| Dataset | Dtype | Description |
|---------|-------|-------------|
| `x` | `float64` | x-coordinate in pixels |
| `y` | `float64` | y-coordinate in pixels |
| `z` | `float64` | z-coordinate (NaN for 2D centroids) |
| `video` | `int32` | Video index (-1 if none) |
| `frame_idx` | `int64` | Frame index (-1 if none) |
| `track` | `int32` | Track index (-1 if none) |
| `instance` | `int32` | Instance index (-1 if none) |
| `is_predicted` | `uint8` | 0 = UserCentroid, 1 = PredictedCentroid |
| `score` | `float32` | Confidence score (NaN for user centroids) |
| `tracking_score` | `float32` | Tracking link confidence (NaN if unset) |
| `category` | vlen `str` | Category label per centroid |
| `name` | vlen `str` | Name label per centroid |
| `source` | vlen `str` | Source label (e.g., `"trackmate"`) |

The `z` dataset is always written but stores `NaN` for 2D centroids. This makes the columnar layout uniform between 2D point tracking and 3D triangulated workflows without requiring a separate dtype.

### User vs Predicted

- `is_predicted = 0`: [`UserCentroid`][sleap_io.UserCentroid] -- human-annotated
- `is_predicted = 1`: [`PredictedCentroid`][sleap_io.PredictedCentroid] -- model- or tracker-detected, `score` contains the detection confidence

### String Metadata

Per-centroid `category`, `name`, and `source` strings are stored as vlen string datasets within the `/centroids/` group. The `source` field is the canonical place for tracker provenance — for example, `sio.load_trackmate(...)` sets `source="trackmate"`.

### Optional Group

The `/centroids/` group is only written when the [`Labels`][sleap_io.Labels] object contains centroids. On read, a missing group defaults to an empty list.

!!! note "Format version"
    Centroid presence alone does not bump the SLP format version — the `/centroids/` group rides alongside whatever other state drives the file's `format_id` (see [Version History](#version-history) below). A file containing only centroids and pose instances may still be written at format 1.4.

## Regions of Interest (ROIs)

[`ROI`][sleap_io.ROI]s store vector geometry annotations such as polygons and other shapes. ROI support was introduced in format 1.5.

### ROI Columns

From format 3.0, `/rois` is a group with one 1-D dataset per column, one row per ROI, plus the `wkb` byte buffer:

| Column | Type | Description |
|--------|------|-------------|
| `annotation_type` | `u1` | Legacy enum, always written as 0 |
| `video` | `i8` | Video index (-1 if none) |
| `frame_idx` | `i8` | Frame index (-1 for static ROIs) |
| `track` | `i8` | Track index (-1 if none) |
| `instance` | `i8` | `/instances` row (-1 if none) |
| `is_predicted` | `bool` | `False` = [`UserROI`][sleap_io.UserROI], `True` = [`PredictedROI`][sleap_io.PredictedROI] |
| `score` | `f8` | Confidence score (NaN for user ROIs) |
| `tracking_score` | `f8` | Tracking link confidence (NaN if unset) |
| `wkb_start`, `wkb_end` | `i8` | Byte range of the ROI's geometry in `wkb` |
| `name`, `category`, `source` | vlen `str` | String metadata |

`wkb` is a flat `uint8` buffer of [WKB (Well-Known Binary)](https://en.wikipedia.org/wiki/Well-known_text_representation_of_geometry#Well-known_binary) geometry bytes. Variable-length bytes can't hold the NUL bytes that WKB contains, so each ROI's geometry is the range `wkb[wkb_start:wkb_end]`.

`wkb` is stored with the HDF5 gzip filter (`compression="gzip", compression_opts=1`), a transparent on-disk storage detail: readers decompress it automatically and byte ranges are unchanged. This is lossless and typically shrinks the buffer ~2x on polygon-heavy ROI sets. Browser/h5wasm readers must support the deflate filter, which is already required for mask RLE bytes, embedded video frames and chunked label image data.

The `annotation_type` column is retained for backward compatibility but no longer used. Use the `category` string for semantic classification and [`BoundingBox`][sleap_io.BoundingBox] for detection annotations.

On read, `instance`, `is_predicted`, `score`, `tracking_score`, `name`, `category` and `source` are optional (taking -1, `False`, NaN, NaN and `""`); the other columns are required. Ranges outside `wkb` and links to videos, tracks or instances that don't exist raise for a 3.0 table and warn for an older one.

### ROIs before 3.0

Files before 3.0 store ROIs across separate root datasets:

- `/rois`: a compound dataset with the row columns below
- `/roi_wkb`: the gzip-compressed WKB buffer
- `/roi_categories`, `/roi_names`, `/roi_sources`: one vlen string per ROI (format 1.9+). Earlier files hold them as JSON attributes on `/rois` (`@categories`, `@names`, `@sources`).

```python
roi_dtype = np.dtype([
    ("annotation_type", "u1"),  # Legacy field, always written as 0
    ("video", "i4"),            # Video index (-1 if none)
    ("frame_idx", "i8"),        # Frame index (-1 for static ROIs)
    ("track", "i4"),            # Track index (-1 if none)
    ("is_predicted", "u1"),     # 0 = UserROI, 1 = PredictedROI (Format 1.9+)
    ("score", "f4"),            # Confidence score (NaN for user ROIs) (Format 1.9+)
    ("tracking_score", "f4"),   # Tracking link confidence (NaN if unset)
    ("wkb_start", "u8"),        # Start byte offset into /roi_wkb
    ("wkb_end", "u8"),          # End byte offset into /roi_wkb
    ("instance", "i4"),         # Instance index (-1 if none) (Format 1.6+)
])
```

The 2.x layout (written by default when nothing needs format 3.0, or with `slp_version="v2"`) is this one. A 2.x file without `/roi_wkb` reads no ROIs, as it always has.

### Static vs Temporal ROIs

- **Static ROIs**: `frame_idx = -1`. Apply globally (e.g., arena boundaries).
- **Temporal ROIs**: `frame_idx >= 0`. Associated with a specific frame in a video.

Static ROIs are written after the frame ROIs.

### Optional Group

`/rois` is only written when the [`Labels`][sleap_io.Labels] object contains ROIs. On read, a missing table defaults to an empty list.

## Segmentation Masks

[`SegmentationMask`][sleap_io.SegmentationMask]s store raster binary masks using run-length encoding (RLE). Mask support was introduced in format 1.5.

### Mask Columns

From format 3.0, `/masks` is a group with one 1-D dataset per column, one row per mask, plus the `rle` byte buffer and an optional `score_maps/` group (see [Score Maps](#score-maps)):

| Column | Type | Description |
|--------|------|-------------|
| `height`, `width` | `i8` | Mask size in pixels |
| `annotation_type` | `u1` | Legacy enum, always written as 2 (SEGMENTATION) |
| `video` | `i8` | Video index (-1 if none) |
| `frame_idx` | `i8` | Frame index (-1 if none) |
| `track` | `i8` | Track index (-1 if none) |
| `instance` | `i8` | `/instances` row (-1 if none) |
| `from_predicted` | `i8` | `/masks` row of the source prediction (-1 if none) |
| `is_predicted` | `bool` | `False` = `UserSegmentationMask`, `True` = `PredictedSegmentationMask` |
| `score` | `f8` | Confidence score (NaN for user masks) |
| `tracking_score` | `f8` | Tracking link confidence (NaN if unset) |
| `rle_start`, `rle_end` | `i8` | Byte range of the mask's RLE counts in `rle` |
| `scale_x`, `scale_y` | `f8` | Spatial scale (1.0 = native resolution) |
| `offset_x`, `offset_y` | `f8` | Spatial offset in pixels |
| `name`, `category`, `source` | vlen `str` | String metadata |

The RLE encoding stores `uint32` run-length counts packed as little-endian `uint8` bytes in `rle`; each mask's counts are `rle[rle_start:rle_end]`.

`rle` is stored with the HDF5 gzip filter (`compression="gzip", compression_opts=1`), a transparent on-disk storage detail: readers decompress it automatically and byte ranges are unchanged. RLE counts are run-lengths whose packed bytes are highly redundant, so gzip is lossless and typically shrinks the buffer ~8x (and the whole file ~5x on fragmented segmentation masks). An empty buffer (only degenerate empty-RLE masks) is written uncompressed.

On read, `annotation_type`, `instance`, `from_predicted`, `is_predicted`, `score`, `tracking_score`, the spatial columns and the strings are optional; the other columns are required. Ranges outside `rle`, a `from_predicted` that isn't a mask row and links to videos, tracks or instances that don't exist raise for a 3.0 table and warn for an older one.

### Masks before 3.0

Files before 3.0 store masks across separate root datasets:

- `/masks`: a compound dataset with the row columns below
- `/mask_rle`: the gzip-compressed RLE buffer
- `/mask_categories`, `/mask_names`, `/mask_sources`: one vlen string per mask (format 1.9+). Earlier files hold them as JSON attributes on `/masks` (`@categories`, `@names`, `@sources`).

```python
mask_dtype = np.dtype([
    ("height", "u4"),           # Mask height in pixels
    ("width", "u4"),            # Mask width in pixels
    ("annotation_type", "u1"),  # Legacy field, always written as 2
    ("video", "i4"),            # Video index (-1 if none)
    ("frame_idx", "i8"),        # Frame index (-1 for static masks)
    ("track", "i4"),            # Track index (-1 if none)
    ("instance", "i4"),         # Instance index (-1 if none) (Format 1.9+)
    ("from_predicted", "i4"),   # Source prediction index into this mask list, -1 if none (Format 2.4+)
    ("is_predicted", "u1"),     # 0 = UserSegmentationMask, 1 = Predicted (Format 1.9+)
    ("score", "f4"),            # Confidence score (NaN for user masks) (Format 1.9+)
    ("tracking_score", "f4"),   # Tracking link confidence (NaN if unset)
    ("rle_start", "u8"),        # Start byte offset into /mask_rle
    ("rle_end", "u8"),          # End byte offset into /mask_rle
    ("scale_x", "f4"),          # Spatial scale x (1.0 = native res) (Format 2.1+)
    ("scale_y", "f4"),          # Spatial scale y (1.0 = native res) (Format 2.1+)
    ("offset_x", "f4"),         # Spatial offset x in pixels (Format 2.1+)
    ("offset_y", "f4"),         # Spatial offset y in pixels (Format 2.1+)
])
```

The 2.x layout (written by default when nothing needs format 3.0, or with `slp_version="v2"`) is this one. A 2.x file without `/mask_rle` reads no masks, as it always has.

### Optional Group

`/masks` is only written when the [`Labels`][sleap_io.Labels] object contains masks. On read, a missing table defaults to an empty list.

The [`UserSegmentationMask.from_predicted`][sleap_io.UserSegmentationMask] provenance link (set by [`PredictedSegmentationMask.to_user()`][sleap_io.PredictedSegmentationMask]) is persisted (Format 2.4+) in the `from_predicted` column as an index into the flat mask list, mirroring instance `from_predicted` (see the Instances → Instance Linking section above). On write, the linked `PredictedSegmentationMask` is resolved to its global mask index in a deferred pass; a `None` link or a source that is no longer in `labels.masks` is written as `-1`. On read, the index is resolved back to the mask object in a deferred pass after all masks are constructed; `-1` loads as `None`. Files written before Format 2.4 (which lack the column) load `from_predicted` as `None`.

## Score Maps

Score maps store per-pixel confidence values for predicted segmentation masks and label images. They are only written when a `PredictedSegmentationMask` or `PredictedLabelImage` has a `score_map` set.

### Score Map Columns

From format 3.0, `/masks/score_maps` and `/label_images/score_maps` are groups with one row per score map:

| Column | Type | Description |
|--------|------|-------------|
| `mask_idx` (masks) or `li_idx` (label images) | `i8` | Row of the owning `/masks` or `/label_images` table |
| `data_start`, `data_end` | `i8` | Byte range of the compressed map in `data` |
| `height`, `width` | `i8` | Score map size in pixels |
| `scale_x`, `scale_y` | `f8` | Score map spatial scale (optional, default 1.0) |
| `offset_x`, `offset_y` | `f8` | Score map spatial offset in pixels (optional, default 0.0) |

Each score map is a `float32` array compressed with zlib and packed into the group's `data` buffer, a flat `uint8` dataset that is chunked but not filtered (the maps are already compressed). An index that isn't a row of the owning table or a range outside `data` raises for a 3.0 table and warns for an older one.

### Score maps before 3.0

Files before 3.0 store the index as a compound dataset next to its buffer: `/mask_score_map_index` with `/mask_score_maps`, and `/label_image_score_map_index` with `/label_image_score_maps`:

```python
mask_score_map_index_dtype = np.dtype([
    ("mask_idx", "u4"),     # Index into /masks (li_idx into /label_images)
    ("data_start", "u8"),   # Start byte offset into /mask_score_maps
    ("data_end", "u8"),     # End byte offset into /mask_score_maps
    ("height", "u4"),       # Score map height in pixels
    ("width", "u4"),        # Score map width in pixels
    ("scale_x", "f4"),      # Score map spatial scale x (Format 2.1+)
    ("scale_y", "f4"),      # Score map spatial scale y (Format 2.1+)
    ("offset_x", "f4"),     # Score map spatial offset x in pixels (Format 2.1+)
    ("offset_y", "f4"),     # Score map spatial offset y in pixels (Format 2.1+)
])
```

## Label Images

[`LabelImage`][sleap_io.LabelImage]s store dense per-pixel instance segmentation data, where each pixel is assigned an integer label corresponding to an object. Label image support was introduced in format 1.8.

### Label Image Columns

From format 3.0, `/label_images` is a group with one 1-D dataset per column, one row per label image, plus the pixel `data`, an `objects/` group and an optional `score_maps/` group (see [Score Maps](#score-maps)):

| Column | Type | Description |
|--------|------|-------------|
| `video` | `i8` | Video index (-1 if none) |
| `frame_idx` | `i8` | Frame index |
| `height`, `width` | `i8` | Image size in pixels |
| `n_objects`, `objects_start` | `i8` | The image's objects are `objects/` rows `objects_start` to `objects_start + n_objects` |
| `data_start`, `data_end` | `i8` | Byte range of the image in a flat `data` buffer (0 for chunked data) |
| `is_predicted` | `bool` | `False` = `UserLabelImage`, `True` = `PredictedLabelImage` |
| `score` | `f8` | Confidence score (NaN for user label images) |
| `scale_x`, `scale_y` | `f8` | Spatial scale (1.0 = native resolution) |
| `offset_x`, `offset_y` | `f8` | Spatial offset in pixels |
| `source` | vlen `str` | Source string |

`objects/` has one row per object:

| Column | Type | Description |
|--------|------|-------------|
| `label_id` | `i8` | Pixel label value in the image data |
| `track` | `i8` | Track index (-1 if none) |
| `instance` | `i8` | `/instances` row (-1 if none) |
| `score` | `f8` | Per-object confidence score (NaN if unset) |
| `tracking_score` | `f8` | Tracking link confidence (NaN if unset) |
| `name`, `category` | vlen `str` | String metadata |

Object ranges outside `objects/`, rows without pixel data, data ranges outside a flat buffer and links to videos, tracks or instances that don't exist raise for a 3.0 table and warn for an older one.

### Pixel Data

Label image pixel data is stored as `int32` arrays (0 = background, positive values = object IDs) in `/label_images/data`, in one of two formats:

**Chunked format (v2.2+):** When all frames share the same `(H, W)` dimensions, pixel data is stored as a 3D `(T, H, W)` int32 dataset with chunk shape `(1, H, W)` and gzip-1 compression. Data is written via `write_direct_chunk` (pre-compressed with `zlib.compress(level=1)`) for ~43x throughput improvement over standard h5py writes. The `data_start` and `data_end` columns are unused (set to 0).

**Blob format (v1.8+):** Each frame is individually zlib-compressed and packed into `data` as a flat `uint8` byte array, with `[data_start, data_end)` giving each frame's byte range. When frame sizes are mixed, the writer falls back to this format automatically.

The reader detects the format from `data.ndim` (3 = chunked, 1 = blob). Pixels load lazily, on first `.data` access.

The streaming [`LabelImageWriter`][sleap_io.LabelImageWriter] and [`merge_label_images`][sleap_io.merge_label_images] write SLP 3.0 with chunked data. Their files hold no instances, so objects link to none (`instance = -1`). `merge_label_images` reads sources of any layout, with the same checks as loading them.

### Label images before 3.0

Files before 3.0 store label images across separate root datasets:

- `/label_images`: a compound dataset (`LI_DTYPE`: `video` i4, `frame_idx` i8, `height`/`width`/`n_objects`/`objects_start` u4, `data_start`/`data_end` u8, `is_predicted` u1, `score` and the spatial columns f4)
- `/label_image_objects`: a compound dataset (`OBJ_DTYPE`: `label_id`/`track`/`instance` i4, `score`/`tracking_score` f4)
- `/label_image_data`: the pixel data, in either format above
- `/label_image_sources`, `/label_image_obj_categories`, `/label_image_obj_names`: vlen strings (format 1.9+). Earlier files hold them as JSON attributes on `/label_images` (`@sources`) and `/label_image_objects` (`@categories`, `@names`).

The 2.x layout (written by default when nothing needs format 3.0, or with `slp_version="v2"`) is this one.

### Optional Group

`/label_images` is only written when the [`Labels`][sleap_io.Labels] object contains label images. On read, a missing table defaults to an empty list.

## Storage Representation Matrix

Different data structures use different on-disk representations, chosen per subsystem (fixed-width structural rows, bulk numeric data that must stream, and open-ended metadata each get a different form). This section consolidates, for every data structure at the current format (**3.0**), its representation, the format version that introduced it, and its read/write support.

### Representation kinds

| Kind | Meaning |
|---|---|
| **compound** | A single HDF5 dataset with a compound (structured) dtype — multiple named fields per row, usually row-range–sliced by an index table. |
| **columnar group** | An HDF5 group with one plain 1-D dataset **per field** (struct-of-arrays), all parallel-indexed. |
| **EAV** | A columnar entity-attribute-value triple (`meta_owner` / `meta_key` / `meta_val`) encoding arbitrary per-entity `metadata` dicts. |
| **plain matrix** | A single numeric dataset (2-D or 3-D), no named fields. |
| **ragged CSR** | A flat concatenated values dataset sliced by an offset/index array. |
| **string** | A variable-length UTF-8 string dataset, one string per row. |
| **JSON** | A variable-length UTF-8 string dataset whose values are JSON documents. |
| **attribute** | Stored as an HDF5 attribute, not a dataset. |

### Write is single-method; read is broader

- **Write:** the Python library writes **exactly one native representation per data structure** in format 3.0, and **no compound dataset** there. The 2.x layout, which saves write unless a file needs format 3.0 or `slp_version="v3"` is given, is written instead (compound `/points`, `/pred_points`, `/instances`, `/frames`, `/negative_frames`, ROI, mask, label image, score map, link and session tables, and the separate `roi_*`, `mask_*` and `label_image_*` datasets) for older readers. It never writes the h5wasm flat-2D substitute.
- **Read:** the **compound** readers *also* accept the flat-2D + `field_names` encoding that [sleap-io.js](https://github.com/talmolab/sleap-io.js) writes (h5wasm cannot create compound datasets), routed through `utils._read_dataset_from_open_file`. Every other kind (columnar / matrix / string / JSON) is read directly and is already h5wasm-native, so no conversion is needed. **`compound` is therefore the only kind with a browser-interop dependency** (see [Browser-side compatibility](#browser-side-compatibility-h5wasm-sleap-iojs)).

### Matrix

`Reads JS flat-2D` = the read path accepts the sleap-io.js flat-2D + `field_names` encoding (only meaningful, and only needed, for **compound** datasets).

| Data structure | HDF5 path(s) | Representation | Ver | Reads JS flat-2D |
|---|---|---|---|---|
| Labeled frames / instances | `/frames`, `/instances` | columnar group (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Instance / frame metadata | `/instances/metadata/`, `/frames/metadata/` | columnar group (one per key) | **3.0** | n/a |
| Point metadata | `/points/metadata/`, `/pred_points/metadata/` | columnar group (one per key) | **3.0** | n/a |
| 2D points | `/points`, `/pred_points` | columnar group (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Negative frames | `/frames/is_negative` (`/negative_frames` before 3.0) | columnar (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Segmentation masks (table) | `/masks` (compound before 3.0) | columnar group | **3.0** | ✅ (2.x files) |
| Mask RLE geometry | `/masks/rle` (`/mask_rle` before 3.0) | ragged CSR | 1.5 | n/a |
| ROIs (table) | `/rois` (compound before 3.0) | columnar group | **3.0** | ✅ (2.x files) |
| ROI geometry (WKB) | `/rois/wkb` (`/roi_wkb` before 3.0) | ragged CSR | 1.5 | n/a |
| Bounding boxes / centroids | `/bboxes`, `/centroids` | columnar group | 2.0 † | n/a |
| Bounding box metadata | `/bboxes/metadata/` | columnar group (one per key) | **3.0** | n/a |
| Label images (table + objects) | `/label_images`, `/label_images/objects` (`/label_image_objects` before 3.0) | columnar group (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Label-image pixel maps | `/label_images/data` (T,H,W) (`/label_image_data` before 3.0) | plain matrix (ragged CSR for mixed sizes) | 2.2 | n/a |
| Dense score-map index tables | `/masks/score_maps`, `/label_images/score_maps` (`/mask_score_map_index`, `/label_image_score_map_index` before 3.0) | columnar group (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Dense score-map blobs | `…/score_maps/data` (`/mask_score_maps`, `/label_image_score_maps` before 3.0) | ragged CSR | 1.9 | n/a |
| Identity / category catalog names | `/identity/name`, `/categories/name` | string | 2.5 / 2.7 | n/a |
| Identity / category / event metadata | `…/meta_owner`, `…/meta_key`, `…/meta_val` | EAV | 2.5 / 2.7 / 2.6 | n/a |
| Per-detection identity / category **links** | `/identity/links`, `/categories/links` | columnar group (compound before 3.0) | **3.0** | ✅ (2.x files) |
| Re-ID / category embeddings + join cols | `/embeddings/vectors`, `owner_type`, `owner_id`, `category_*` | plain matrix | 2.5 / 2.7 | n/a |
| Event types catalog | `/event_types/name`, `/description` | string | 2.6 | n/a |
| Frame-spanning events | `/events/*` (video, start_frame, …) | columnar group | 2.6 | n/a |
| Event framewise score traces | `/events/scores` + `/events/score_offsets` | ragged CSR | 2.6 | n/a |
| **Sessions** — calibration + video map + frame-group range | `sessions_json` | JSON | **2.8** | n/a |
| **Session frame groups / instance groups / members** | `/session_data/frame_groups`, `/instance_groups`, `/instance_group_members` | columnar group (compound in 2.8) | **3.0** | ✅ (2.x files) |
| **3D points** (row-range sliced) | `/session_data/points_3d` (N,3), `/pred_points_3d` (N,4) | plain matrix | **2.8** | n/a |
| **Per-group session metadata** | `/session_data/frame_group_meta`, `/instance_group_meta` | JSON (per row) | **2.8** | n/a |
| Videos / tracks / suggestions / provenance | `videos_json`, `tracks_json`, `suggestions_json`, `provenance_json` | JSON | 1.0 / 2.x | n/a |
| Virtual video crops | `/video_crops` | JSON | 2.3 | n/a |
| Per-detection string metadata | `name`/`category`/`source` columns of `/rois`, `/masks`, `/label_images` and its `objects/` (`/mask_*`, `/roi_*`, `/label_image_*` before 3.0) | string | 1.9 | n/a |
| Skeletons + provenance + `format_id` | `/metadata` attrs (`json`, `format_id`) | attribute | 1.0 | n/a |

† Centroid presence alone does not bump `format_id` (see [Centroids](#centroids)); both `/bboxes` and `/centroids` use the same columnar-group mechanism introduced at 2.0.

### Notes

- **The sessions subsystem deliberately mixes three representations** — columnar groups (the small structural index tables; compound in 2.8), plain matrix (the bulk 3D coordinates, chunked + gzip so they stream), and per-row JSON (arbitrary group metadata) — matching each payload to the right storage (see [Sessions](#sessions)).
- **Only `compound` has a browser-interop dependency**, and only for reading 2.x files: every 2.x compound table, including the dense score-map index tables, is read through one normaliser per table that also accepts the flat-2D encoding. A 3.0 file holds no compound dataset.
- **Byte data stays in flat `uint8` buffers** (WKB, RLE, score maps, blob pixel data) sliced by start/end columns, since variable-length bytes can't hold NUL bytes.
- **Lazy loads** copy the `/session_data` tables + `sessions_json` on save without materializing frames, writing the tables in the layout being saved.

## Version History

The SLP format has evolved through several versions, tracked by the `format_id` attribute in `/metadata`.

sleap-io refuses files whose `format_id` is at or above `SLP_FORMAT_ID_LIMIT` (currently `4.0`), raising a `ValueError` that asks you to upgrade sleap-io before any table is read. Files without a `format_id` are not affected by this check. It also refuses files whose `/metadata` `required_features` attribute lists a feature it doesn't support.

sleap-io 0.10 writes the 2.x layout, with the 2.x `format_id` that the features in use call for (see below), unless a file needs format 3.0 or format 3.0 is asked for (see [Which layout a save writes](#which-layout-a-save-writes)); sleap-io 0.9.x and SLEAP refuse 3.0 files.

### Format 1.0

Initial release format.

### Format 1.1

**Coordinate system change**: Changed from top-left pixel corner at (0, 0) to pixel center at (0, 0).

- Reading: Applies -0.5 offset to coordinates from older files
- Writing: Always uses new coordinate system

### Format 1.2

**Added tracking_score field** to instance dtype.

- Instance dtype expanded from 9 to 10 fields
- `tracking_score` stores tracking confidence for multi-animal workflows
- Reading: Defaults to 0.0 for older files

### Format 1.3

Minor handling improvements for tracking_score (no schema change from 1.2).

### Format 1.4

**Added channel_order attribute** to embedded video datasets.

- Tracks RGB vs BGR channel ordering for embedded images
- Ensures correct color reproduction across different encoding backends
- Reading: Defaults to RGB if attribute missing

### Format 1.5

**Added ROI and segmentation mask support.**

- New datasets: `/rois`, `/roi_wkb` for vector geometry (WKB-encoded)
- New datasets: `/masks`, `/mask_rle` for binary masks (RLE-encoded)
- String metadata stored as JSON HDF5 attributes (`categories`, `names`, `sources`)
- Backward compatible: datasets only written when non-empty, missing datasets default to empty lists on read
- Requires `shapely>=2.0` for geometry operations

### Format 1.6

**Added ROI-instance association.**

- Added `instance` field (`i4`) to the `/rois` dtype for linking ROIs to specific instances
- ROI instance associations are persisted via instance index

### Format 1.7

**Added bounding box support.**

- New dataset: `/bboxes` for first-class bounding box annotations
- Supports axis-aligned and oriented (rotated) bounding boxes
- User/predicted distinction via `is_predicted` flag and `score` field
- Migration on read: rectangular ROIs from older files are automatically converted to [`BoundingBox`][sleap_io.BoundingBox] objects
- `annotation_type` and `score` fields on `/rois` and `/masks` are now legacy (always written as constants)

### Format 1.8

**Added label image support.**

- New datasets: `/label_images`, `/label_image_objects`, `/label_image_data` for per-pixel segmentation annotations
- First-class `LabelImage` type for instance segmentation workflows

### Format 1.9

**Added Instance3D and predicted variant support.**

- Extended `InstanceGroup` serialization with `instance_3d_score` and `instance_3d_point_scores` fields
- `Instance3D` and `PredictedInstance3D` provide structured 3D keypoint storage
- Added `is_predicted` (`u1`) and updated `score` fields to ROI, mask, and label image dtypes for predicted variant support (`PredictedROI`, `PredictedSegmentationMask`, `PredictedLabelImage`)
- Added `instance` (`i4`) field to mask dtype for mask-instance association
- Migrated ROI and mask string metadata from JSON attributes to vlen HDF5 string datasets (`/roi_categories`, `/roi_names`, `/roi_sources`, `/mask_categories`, `/mask_names`, `/mask_sources`)
- Added label image string metadata datasets (`/label_image_sources`, `/label_image_obj_categories`, `/label_image_obj_names`)
- Added score map datasets (`/mask_score_map_index`, `/mask_score_maps`, `/label_image_score_map_index`, `/label_image_score_maps`)
- Backward compatible: new fields are optional, old readers skip unknown keys via metadata pass-through

### Format 2.0

**Columnar bounding box storage.**

- `/bboxes` changed from a structured array dataset to an HDF5 group with columnar datasets
- Bounding box coordinates use `x1`/`y1`/`x2`/`y2` (top-left/bottom-right) representation instead of `x_center`/`y_center`/`width`/`height`
- String metadata (`category`, `name`, `source`) stored as vlen string datasets within the group
- The reader auto-detects whether `/bboxes` is a group (format 2.0+) or a dataset (legacy 1.7--1.9) and handles both transparently

### Format 2.1

**Multi-resolution spatial metadata for dense annotations.**

- Added `scale_x`, `scale_y`, `offset_x`, `offset_y` (`f4`) fields to `mask_dtype`, `label_image_dtype`, `mask_score_map_index_dtype`, and `label_image_score_map_index_dtype`
- Lets a [`SegmentationMask`][sleap_io.SegmentationMask] or [`LabelImage`][sleap_io.LabelImage] describe pixel data at half resolution, quarter resolution, or any spatial offset/scale relative to the source video
- A `(scale, offset)` of `((1.0, 1.0), (0.0, 0.0))` means native resolution; e.g., `stride=2` constructors set `scale=(0.5, 0.5)` for half-resolution masks
- Triggered automatically when any mask or label image has non-trivial spatial transform; otherwise the format remains 1.x or 2.0
- Backward compatible: older readers ignore the new fields; writers always emit them but set defaults for unset cases

### Format 2.2

**Chunked label image storage and lazy loading.**

- `/label_image_data` can now be a 3D `(T, H, W)` int32 dataset with per-frame gzip chunks instead of the legacy flat byte blob
- Written via `write_direct_chunk` with `zlib.compress(level=1)` for ~43x faster writes than standard h5py
- Pixel data is loaded lazily: the HDF5 file stays open and each frame is decompressed on first `.data` access
- Format auto-detected on read by `label_image_data.ndim` (3 = chunked, 1 = blob)
- Falls back to blob format when frame sizes are not uniform
- New [`LabelImageWriter`][sleap_io.LabelImageWriter] enables streaming writes with constant memory
- New [`merge_label_images()`][sleap_io.merge_label_images] copies raw compressed chunks between files (zero decompression for chunked sources)
- Backward compatible: old files (v1.8-v2.1) remain fully readable; `data_start`/`data_end` fields are unused (set to 0) in chunked format

### Format 2.3

**Virtual on-read video crops.**

- Optional `/video_crops` dataset stores per-video crop rectangles applied virtually on read (see [Virtual Crops](#virtual-crops-format-23) above)
- Triggered only when a video carries a crop; uncropped files stay byte-identical and at `format_id <= 2.2`
- Purely additive: does not cross the only legacy threshold (`< 1.4`)

### Format 2.4

**Persisted mask `from_predicted` provenance.**

- Added a `from_predicted` (`i4`) column to `mask_dtype` storing the index of the source [`PredictedSegmentationMask`][sleap_io.PredictedSegmentationMask] in the flat mask list (`-1` if none), mirroring instance `from_predicted`
- Lets [`UserSegmentationMask.from_predicted`][sleap_io.UserSegmentationMask] (set by [`PredictedSegmentationMask.to_user()`][sleap_io.PredictedSegmentationMask]) survive a save/load round-trip when the source prediction is also saved
- Triggered automatically when any mask records a `from_predicted` link; otherwise the format stays at whatever other state drives `format_id`
- Backward compatible: the column is always written but reads are gated on its presence, so files written before 2.4 (which lack the column) load `from_predicted` as `None`

### Format 2.5

**Re-ID identity subsystem: identity catalog, per-detection links, and appearance embeddings.**

- New optional `/identity` group (see [Identities](#identities)):
    - `name` — one variable-length UTF-8 string per [`Identity`][sleap_io.Identity], in catalog order
    - `meta_owner` / `meta_key` / `meta_val` — an entity-attribute-value table of per-identity `metadata` (one row per `(identity, key, value)` triple), all three omitted when no identity carries metadata
    - `links` — a structured dataset (`owner_type`, `owner_id`, `identity_idx`, `identity_score`) with one row per detection that carries an identity, joining it to a catalog entry. The `owner_type` column uses the shared `OWNER_*` codes (`0`=instance, `2`=centroid, `3`=mask, `4`=bbox, `5`=roi), the same scheme as the `/embeddings` join
- New optional `/embeddings` group holding per-detection appearance / re-ID vectors as a single columnar struct-of-arrays: `vectors` `(N, D)` float (chunked so whole rows stay within a chunk, gzip-compressed; all vectors share one `D`) plus the `owner_type`/`owner_id` join columns (see [Embeddings](#embeddings)). Persists the single `identity_embedding` slot on each instance, `SegmentationMask`, `Centroid`, `BoundingBox`, or `ROI`; large float vectors live in gzipped numeric datasets, never in JSON
- Triggered automatically when any detection carries an [`Identity`][sleap_io.Identity] or an embedding; identity- and embedding-free files stay at `format_id <= 2.4`. Pass `save_slp(..., save_embedding_vectors=False)` to write the identity `links` but skip the (large) `/embeddings` group
- Backward compatible: reads are gated on group presence, so older readers ignore both groups

### Format 2.6

**Frame-spanning events: event catalog and interval annotations.**

- New optional `/event_types` group (a `name` string dataset + optional `description` + `meta_*` EAV metadata) and `/events` group (a columnar struct-of-arrays plus a ragged CSR `scores`/`score_offsets` pair for optional framewise `PredictedEvent.scores`) — see [Events](#events)
- An [`Event`][sleap_io.Event] has a *temporal extent* (an inclusive `[start_frame, end_frame]` interval) and lives on [`Labels.events`][sleap_io.Labels] rather than a `LabeledFrame`; participants are stored as `(kind, idx)` pairs referencing tracks or identities
- Triggered automatically when the file has any events / event types; event-free files stay at `format_id <= 2.5`
- Backward compatible: reads are gated on group presence, so older readers ignore both groups

### Format 2.7

**Class/category subsystem: category catalog, per-detection links, and category appearance embeddings.**

- New optional `/categories` group (see [Categories](#categories)), a fully self-contained mirror of `/identity`:
    - `name` — one variable-length UTF-8 string per [`Category`][sleap_io.Category], in catalog order
    - `meta_owner` / `meta_key` / `meta_val` — an entity-attribute-value table of per-category `metadata`, all three omitted when no category carries metadata
    - `links` — a structured dataset (`owner_type`, `owner_id`, `category_idx`, `category_score`) with one row per detection that carries a category, using the same shared `OWNER_*` join codes as `/identity/links`
- Category appearance vectors (the `category_embedding` slot on each instance, `SegmentationMask`, `Centroid`, `BoundingBox`, or `ROI`) live in the **same `/embeddings` group** as **parallel, independent** datasets — `category_vectors` `(M, D')` plus `category_owner_type` / `category_owner_id` — kept separate from the identity `vectors` datasets so the two embedding kinds need not share dimensionality (see [Embeddings](#category-embeddings-parallel-datasets-format-27))
- Triggered automatically when any detection carries a [`Category`][sleap_io.Category] or a category embedding; category-free files stay at `format_id <= 2.6`. Pass `save_slp(..., save_embedding_vectors=False)` to write the category `links` but skip the (large) category vectors
- Backward compatible and byte-identical for unused features: the `/categories` group and the `category_*` embedding datasets are only written when present, so identity-only files stay unchanged

### Format 2.8

**Columnar RecordingSession storage: frame groups and 3D points moved out of the `sessions_json` string.**

- Previously an entire [`RecordingSession`][sleap_io.RecordingSession] — every frame group with its inline 3D points — was serialized as one JSON string per session in `/sessions_json`. For real multi-view projects this string grew to hundreds of MB (dominated by 3D point *text*) and became unreadable in JS/WASM consumers past the ~0.45 GB variable-length-string limit
- `/sessions_json` now holds only the small, bounded per-session data — calibration, `camcorder_to_video_idx_map`, session-level metadata, and an `fg_start`/`fg_end` range into `session_data/frame_groups`
- New optional `/session_data` group (see [Sessions](#sessions)) stores the unbounded per-frame payload columnar: `frame_groups` / `instance_groups` / `instance_group_members` struct tables (the last columnarizing the old `camcorder_to_lf_and_inst_idx_map`), `points_3d` `(N, 3)` and `pred_points_3d` `(N, 4 = xyz+score)` chunked+gzip float matrices sliced by row range, plus presence-guarded per-row `frame_group_meta` / `instance_group_meta` JSON blobs. `NaN` denotes missing keypoints and round-trips natively
- Triggered automatically only when a session has frame groups; session-free and single-view files stay at `format_id <= 2.7` and are byte-identical
- Backward compatible: the reader dispatches on `/session_data` presence and still parses the legacy inline `frame_group_dicts` (with inline `points`) of ≤ 2.7 files. Lazy loads copy the raw `sessions_json` + `/session_data` verbatim on save, so a lazy re-save preserves frame groups and 3D losslessly (previously the lazy path dropped them)
- Coordinated cross-port change: the [`sleap-io.js`](https://github.com/talmolab/sleap-io.js) browser port adopts the same `/session_data` layout in a companion release. Because h5wasm cannot create HDF5 compound datasets, it writes the `frame_groups` / `instance_groups` / `instance_group_members` struct tables as flat 2D arrays with a `field_names` attribute (exactly as it already does for `points` / `instances` / `frames`); the Python reader converts them on read. The `points_3d` / `pred_points_3d` float matrices are plain 2D arrays and need no conversion in either direction

### Format 3.0 (Current)

**Breaking: tables are stored one dataset per column.**

- `/points` and `/pred_points` are groups of 1-D columns (`x`, `y`, `visible`, `verified`, `labeled`, plus `score` for predictions) instead of compound datasets (see [Points](#points))
- `/instances` and `/frames` are groups of 1-D columns with `f8` floats, `i8` integers, `bool` flags and a `u1` `instance_type` (see [Instances](#instances) and [Labeled Frames](#labeled-frames)). Their `instance_id` and `frame_id` columns are dropped: the row number is the id. Older files whose stored ids aren't row numbers have their links remapped on read
- `/frames/video` is always the list index into `videos_json`; sparse embedded video ids are only guessed for older files
- `/frames/is_negative` replaces the `/negative_frames` dataset, which is still read from older files
- `tracking_score` NaN reads as `None`
- Every remaining compound table is a group of columns too, so a 3.0 file holds no compound dataset: [`/rois`](#regions-of-interest-rois) (with its `wkb` buffer and `name`/`category`/`source` columns, replacing `/roi_wkb` and the `/roi_*` string datasets), [`/masks`](#segmentation-masks) (with `rle` and `score_maps/`, replacing `/mask_rle`, `/mask_*` and `/mask_score_map*`), [`/label_images`](#label-images) (with `data`, `objects/` and `score_maps/`, replacing `/label_image_*`), `/identity/links`, `/categories/links` and the [`/session_data`](#sessions) tables. Converted tables use the same number types, and byte data stays in flat `uint8` buffers with start/end ranges and today's gzip defaults
- New per-record and per-point metadata columns in `/points/metadata/`, `/pred_points/metadata/`, `/instances/metadata/`, `/frames/metadata/` and `/bboxes/metadata/` (see [Record Metadata](#record-metadata))
- Every table is range-checked on read: strictly for 3.0 tables, with a warning for older ones
- New per-point `labeled` column, so unlabeled points round-trip; `complete` is renamed `verified`
- Unknown columns are carried through re-saves, and `/metadata` gains an optional `required_features` attribute
- Skeletons are stored in the compact `/skeletons_json` dataset (listed in `required_features` as `skeletons_json`) instead of the `metadata/@json` attribute, so skeletons of any size can be saved (see [Skeletons](#skeletons))
- Older files clean up their points by default (`clean_legacy_points=True`: hidden points lose stale coordinates and stay labeled as `PointState.ABSENT`, and visible points without coordinates become hidden); pass `clean_legacy_points=False` to preserve raw stored points verbatim or `legacy_hidden="unlabeled"` to upcast legacy hidden points to unlabeled
- Pose and row columns are uncompressed by default; `compression="gzip"` or `"lzf"` compresses them
- [`LabelImageWriter`][sleap_io.LabelImageWriter] and [`merge_label_images`][sleap_io.merge_label_images] write 3.0 when asked (or when a merged source is 3.0), and lazy saves write session tables loaded from older files in the layout being saved
- sleap-io 0.9.x and SLEAP refuse to open 3.0 files, so saves write the 2.x layout unless format 3.0 is needed or asked for (see [Which layout a save writes](#which-layout-a-save-writes))

## Browser-side compatibility (h5wasm / sleap-io.js)

[`sleap-io.js`](https://github.com/talmolab/sleap-io.js) is the browser port of this library and writes SLP files via [h5wasm](https://github.com/usnistgov/h5wasm). h5wasm cannot create HDF5 compound (structured) datasets, so in files before 3.0 it stores compound datasets — `points`, `pred_points`, `instances`, `frames`, the link tables and (Format 2.8+) the `/session_data` struct tables (`frame_groups`, `instance_groups`, `instance_group_members`) — as **flat 2D arrays** with the same per-row field layout as the structured dtype, tagged with a `field_names` attribute. The Python reader detects this representation (via shape and the `field_names` attribute) and auto-converts on the fly, so files written by sleap-io.js round-trip cleanly through the Python library without a manual conversion step. Multiple HDF5 string encodings are also tolerated (PR #378).

From 3.0, sleap-io.js needs to read and write the columnar layout (groups of plain 1-D datasets, which h5wasm creates natively) to open new files; flags may be stored as integers, since readers accept any numeric type in any column.

The mask `rle` and ROI `wkb` buffers (`/mask_rle` and `/roi_wkb` before 3.0) are stored with the HDF5 gzip (deflate) filter. Readers must support deflate to read them — this is already required for the SLP format's embedded video frames (and the chunked label image data), and h5wasm bundles zlib, so no additional reader capability is introduced.

## API

### High-Level Functions

::: sleap_io.io.main.load_slp
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.main.save_slp
    options:
      heading_level: 4
      show_root_toc_entry: false

### Core Module

::: sleap_io.io.slp.read_labels
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.write_labels
    options:
      heading_level: 4
      show_root_toc_entry: false

### Video I/O

::: sleap_io.io.slp.read_videos
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.write_videos
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.embed_videos
    options:
      heading_level: 4
      show_root_toc_entry: false

### Skeleton I/O

::: sleap_io.io.slp.read_skeletons
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.serialize_skeletons
    options:
      heading_level: 4
      show_root_toc_entry: false

### Instance I/O

::: sleap_io.io.slp.read_instances
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.read_points
    options:
      heading_level: 4
      show_root_toc_entry: false

::: sleap_io.io.slp.read_pred_points
    options:
      heading_level: 4
      show_root_toc_entry: false

### Lazy Loading

::: sleap_io.io.slp_lazy.LazyDataStore
    options:
      heading_level: 4
      show_root_toc_entry: false
      show_source: false
      members:
        - materialize_frame
        - materialize_all
        - to_numpy
        - get_user_frame_indices

::: sleap_io.io.slp_lazy.LazyFrameList
    options:
      heading_level: 4
      show_root_toc_entry: false
      show_source: false
