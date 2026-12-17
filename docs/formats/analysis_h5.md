# Analysis HDF5 Format

The SLEAP Analysis HDF5 format is a portable, **zero-dependency bridge format** for exporting pose tracking predictions and the complete SLP 3.0 data model as plain HDF5 datasets (with no compound dtypes, RLE, or WKB). It is designed for effortless loading in Python (`h5py`), MATLAB (`h5read`), R, Julia, and JavaScript (`sleap-io.js` / `h5wasm`), as well as full round-trip loading in `sleap-io`.

!!! warning "Shape change in v0.7.0"

    The frame dimension of every pose array in this file is `n_frames == len(video)` (unless sliced via `start_frame` / `end_frame` or `all_frames=False`), not `last_labeled_frame + 1` as in v0.6.x. Frames past the last labeled frame are filled with `NaN` for pose coordinates and `0` for track occupancy.

## Overview

Analysis HDF5 files are **presence-guarded**: a pose-only project produces a compact file with only the core pose arrays, while SLP 3.0 projects seamlessly include any populated modalities:

- **Pose coordinates & states** (`tracks`, `track_occupancy`, `point_states`, `point_labeled`, optional `point_verified`, `instance_is_predicted`, and optional confidence scores)
- **Negative frames & per-record metadata** (`frame_is_negative`, `/frame_metadata`, `/instance_metadata`, `/bboxes/metadata`). Per-point `point_metadata` isn't stored: saving instances that have it warns, naming the keys, and drops it.
- **Identities & categories** (`identity_names`/`identity_metadata`, `category_names`/`category_metadata`, plus dense pose-aligned index & score arrays)
- **Standalone detections** (`/centroids`, `/bboxes`, `/rois` as GeoJSON, `/masks` as plain `uint8` rasters + optional score maps, `/label_images` as plain `int32` rasters + objects + optional score maps)
- **Temporal events** (`/event_types`, `/events` with optional framewise `float32` score traces)
- **3D & multi-camera sessions** (`/cameras`, `tracks_3d`, `track_occupancy_3d`, 3D scores, `track_names_3d`, `identity_inds_3d`)
- **Appearance embeddings** (opt-in `/embeddings` via `save_embedding_vectors=True`)
- **Pose-free projects** (files with no pose instances cleanly omit all pose arrays and skeleton datasets while remaining auto-detected via `@format = "analysis"`)

## HDF5 Layout

```
analysis.h5
├── tracks                        # (4D float64, gzip) Pose coordinates; @dims, @include_occluded
├── track_occupancy               # (2D uint8, gzip)   Track presence per frame; @dims
├── point_scores                  # (3D float64, gzip) Per-point confidence (omitted if include_scores=False); @dims
├── point_states                  # (3D int8, gzip)    0=UNLABELED, 1=OCCLUDED, 2=VISIBLE, 3=ABSENT; @dims, @state_names
├── point_labeled                 # (3D uint8, gzip)   1 if labeled|visible else 0; @dims
├── point_verified                # (3D uint8, gzip)   [presence-guarded] 1 if verified; @dims
├── instance_scores               # (2D float64, gzip) Per-instance confidence (omitted if include_scores=False); @dims
├── tracking_scores               # (2D float64, gzip) Tracking confidence (omitted if include_scores=False); @dims
├── instance_is_predicted         # (2D uint8, gzip)   1 for PredictedInstance, 0 for Instance/empty; @dims
│
├── track_names                   # (1D vlen UTF-8)    Track names (written if pose or standalone tracks exist)
├── node_names                    # (1D vlen UTF-8)    Skeleton node names (omitted if labels.skeletons is empty)
├── edge_names                    # (2D vlen UTF-8)    Skeleton edge name pairs (E, 2)
├── edge_inds                     # (2D int32)         Skeleton edge node-index pairs (E, 2)
│
├── frame_is_negative             # (1D uint8, gzip)   [presence-guarded] Negative frames; @dims=["frame"]
├── frame_metadata/<key>/         # [presence-guarded] Per-frame scalar metadata
│   ├── values                    # (1D typed)         @dims=["frame"], @kind="bool"|"int"|"float"|"str"
│   └── present                   # (1D uint8)         Omitted when all frames have the key
├── instance_metadata/<key>/      # [presence-guarded] Per-instance scalar metadata
│   ├── values                    # (2D typed)         Same shape & @dims as instance_scores, @kind=...
│   └── present                   # (2D uint8)         Omitted when all slots have the key
│
├── identity_names                # (1D vlen UTF-8)    [presence-guarded] Identity catalog names
├── identity_metadata             # (1D vlen JSON)     [presence-guarded] Identity metadata JSON strings
├── category_names                # (1D vlen UTF-8)    [presence-guarded] Category catalog names
├── category_metadata             # (1D vlen JSON)     [presence-guarded] Category metadata JSON strings
├── instance_identity_inds        # (2D int32, gzip)   [presence-guarded] -1=unset; @dims matches instance_scores
├── instance_identity_scores      # (2D float64, gzip) [presence-guarded] NaN=unset; @dims matches instance_scores
├── instance_category_inds        # (2D int32, gzip)   [presence-guarded] -1=unset; @dims matches instance_scores
├── instance_category_scores      # (2D float64, gzip) [presence-guarded] NaN=unset; @dims matches instance_scores
│
├── centroids/                    # [presence-guarded] x, y, z + common detection columns
├── bboxes/                       # [presence-guarded] x1, y1, x2, y2, angle + common cols + optional metadata/
├── rois/                         # [presence-guarded] geojson (vlen JSON str, no WKB) + common cols
├── masks/                        # [presence-guarded] data (3D uint8 or data/0..N-1 2D uint8) + cols + optional score_maps/
├── label_images/                 # [presence-guarded] data (3D int32 or data/0..N-1 2D int32) + cols + objects/ + optional score_maps/
├── event_types/                  # [presence-guarded] name + optional description, metadata
├── events/                       # [presence-guarded] start_frame, end_frame, type_idx, participants, scores, ...
│
├── cameras/                      # [presence-guarded] Multi-camera calibration; @camera_index, @session_metadata
├── tracks_3d                     # (4D float64, gzip) [presence-guarded] 3D keypoints; @dims with "xyz"
├── track_occupancy_3d            # (2D uint8, gzip)   [presence-guarded] Same dims convention as track_occupancy
├── point_scores_3d               # (3D float64, gzip) [presence-guarded, omitted if include_scores=False]
├── instance_scores_3d            # (2D float64, gzip) [presence-guarded, omitted if include_scores=False]
├── instance_3d_is_predicted      # (2D uint8, gzip)   [presence-guarded]
├── track_names_3d                # (1D vlen UTF-8)    [presence-guarded]
├── identity_inds_3d              # (1D int32)         [presence-guarded] -1=none
│
├── embeddings/                   # [opt-in save_embedding_vectors=True, presence-guarded]
│   ├── identity_vectors          # (M, D) float32/float64 gzip + identity_owner_{type,frame,idx}
│   └── category_vectors          # (M, D) float32/float64 gzip + category_owner_{type,frame,idx}
│
├── labels_path                   # (scalar str)       Source labels path (credentials masked)
├── video_path                    # (scalar str)       Source video path (credentials masked)
├── video_ind                     # (scalar int32)     Index in labels.videos (-1 if absent)
├── provenance                    # (scalar JSON str)  Source provenance (credentials masked)
├── first_frame                   # (scalar int32)     Video frame index at frame-axis index 0
│
├── @format                       # Attribute: "analysis"
├── @sleap_io_version             # Attribute: sleap-io package version
├── @preset                       # Attribute: "matlab", "standard", or "custom"
├── @skeleton_name                # Attribute: Skeleton name (save_metadata=True, when skeleton exists)
├── @skeleton_symmetries          # Attribute: Symmetry pairs JSON (save_metadata=True, when skeleton exists)
└── @video_backend_metadata       # Attribute: Video backend metadata JSON (save_metadata=True)
```

!!! warning "`provenance`, `labels_path`, `first_frame`, and skeleton edges are datasets, not attributes"
    Read them as `f["provenance"]`, `f["labels_path"]`, `f["first_frame"]`, `f["edge_names"]`, and `f["edge_inds"]` — **not** `f.attrs[...]`.

## Axis Ordering Presets

The `preset` parameter controls the axis ordering of dense 2D/3D/4D pose arrays (and 3D poses, substituting `"xyz"` in the `"xy"` slot).

### `matlab` Preset (Default)

Optimized for MATLAB's column-major memory layout. Compatible with SLEAP's original analysis export.

| Dataset | Shape | Dimensions |
|---------|-------|------------|
| `tracks` | `(n_tracks, 2, n_nodes, n_frames)` | `["track", "xy", "node", "frame"]` |
| `track_occupancy` | `(n_frames, n_tracks)` | `["frame", "track"]` |
| `point_scores` / `point_states` / `point_labeled` / `point_verified` | `(n_tracks, n_nodes, n_frames)` | `["track", "node", "frame"]` |
| `instance_scores` / `tracking_scores` / `instance_is_predicted` | `(n_tracks, n_frames)` | `["track", "frame"]` |
| `tracks_3d` | `(n_tracks_3d, 3, n_nodes, n_frames)` | `["track", "xyz", "node", "frame"]` |
| `track_occupancy_3d` | `(n_frames, n_tracks_3d)` | `["frame", "track"]` |

**MATLAB usage:**

```matlab
data = h5read('analysis.h5', '/tracks');
% Access frame 10, track 1, node 3: data(1, :, 3, 10) -> [x, y]

states = h5read('analysis.h5', '/point_states');
% 0=unlabeled, 1=occluded, 2=visible, 3=absent

occupancy = h5read('analysis.h5', '/track_occupancy');
% Check if track 1 is present in frame 10: occupancy(10, 1)
```

### `standard` Preset

Python-native ordering with frame as the first axis for intuitive indexing.

| Dataset | Shape | Dimensions |
|---------|-------|------------|
| `tracks` | `(n_frames, n_tracks, n_nodes, 2)` | `["frame", "track", "node", "xy"]` |
| `track_occupancy` | `(n_frames, n_tracks)` | `["frame", "track"]` |
| `point_scores` / `point_states` / `point_labeled` / `point_verified` | `(n_frames, n_tracks, n_nodes)` | `["frame", "track", "node"]` |
| `instance_scores` / `tracking_scores` / `instance_is_predicted` | `(n_frames, n_tracks)` | `["frame", "track"]` |
| `tracks_3d` | `(n_frames, n_tracks_3d, n_nodes, 3)` | `["frame", "track", "node", "xyz"]` |
| `track_occupancy_3d` | `(n_frames, n_tracks_3d)` | `["frame", "track"]` |

**Python usage:**

```python
import h5py

with h5py.File("analysis.h5", "r") as f:
    first_frame = int(f["first_frame"][()])
    tracks = f["tracks"][:]          # (n_frames, n_tracks, n_nodes, 2)
    states = f["point_states"][:]    # 0=unlabeled, 1=occluded, 2=visible, 3=absent
    occupancy = f["track_occupancy"][:]
```

!!! note "track_occupancy ordering"
    Under `preset="matlab"`, `track_occupancy` (and `track_occupancy_3d`) keeps shape `(n_frames, n_tracks)` to match SLEAP's original analysis export. Under `preset="standard"` or custom dimension positions, it follows the configured 2D order and always records its order in `@dims`.

## Export Options

```python
import sleap_io as sio

sio.save_analysis_h5(
    labels,
    "analysis.h5",
    preset="standard",             # "matlab" (default) or "standard"
    include_occluded=True,         # Keep estimated (x, y) for PointState.OCCLUDED points
    save_embedding_vectors=True,   # Opt-in: write /embeddings vectors
    start_frame=100,               # Inclusive start frame index
    end_frame=500,                 # Exclusive end frame index
    include_scores=True,           # Set False to omit score arrays
    min_occupancy=0.0,             # Track occupancy filter
)
```

- **`include_occluded`** (`bool`, default `False`): When `False`, `tracks` stores `NaN` for all non-visible points (exact backwards compatibility). When `True`, `PointState.OCCLUDED` points retain their estimated `(x, y)` coordinates in `tracks`, while `ABSENT` and `UNLABELED` remain `NaN`. Stored on `tracks` as the `@include_occluded` attribute.
- **`save_embedding_vectors`** (`bool`, default `False`): Opt-in (matching `save_slp`). When `True`, writes `/embeddings` for any exported pose instance, centroid, mask, bbox, or ROI carrying `identity_embedding` or `category_embedding`.
- **`start_frame` / `end_frame`** (`int | None`): Slices the exported video frame range `[start_frame, end_frame)`. `first_frame` records the video frame index at axis index 0 so `load_analysis_h5` restores exact video frame indices. Static annotations (`frame_idx = -1`) on the exported video (or `video=None`) are always included.
- **`include_scores`** (`bool`, default `True`): When `False`, omits `point_scores`, `instance_scores`, `tracking_scores`, `point_scores_3d`, and `instance_scores_3d`. `load_analysis_h5` treats absent score datasets as `NaN`.

## Core & SLP 3.0 Datasets

### Pose & Point States

| Dataset | Dtype | Description |
|---------|-------|-------------|
| `tracks` | `float64` | `(x, y)` coordinates; `@include_occluded` records whether occluded estimates are kept |
| `track_occupancy` | `uint8` | `1` where a track slot has an instance in that frame, `0` otherwise |
| `point_scores` | `float64` | Per-point confidence scores (`NaN` if unset; omitted when `include_scores=False`) |
| `point_states` | `int8` | `0=UNLABELED`, `1=OCCLUDED`, `2=VISIBLE`, `3=ABSENT` (empty slots `= 0`); `@state_names` JSON list |
| `point_labeled` | `uint8` | `1` if `labeled | visible` else `0` |
| `point_verified` | `uint8` | Presence-guarded: written only when any exported point has `verified=True` |
| `instance_scores` | `float64` | Per-instance confidence (`NaN` for user instances; omitted when `include_scores=False`) |
| `tracking_scores` | `float64` | Per-instance tracking score (`NaN` if unset; omitted when `include_scores=False`) |
| `instance_is_predicted` | `uint8` | `1` for `PredictedInstance`, `0` for user `Instance` or empty slot |

### Negative Frames & Record Metadata

- `frame_is_negative` (`uint8`, 1D `(n_frames,)`, `@dims=["frame"]`): Presence-guarded; `1` for frames explicitly marked as negative/background.
- `/frame_metadata/<key>/values` (1D `(n_frames,)`, `@dims=["frame"]`, `@kind`) and `/instance_metadata/<key>/values` (2D matching `instance_scores` shape & `@dims`, `@kind`): Presence-guarded scalar record metadata matching SLP 3.0 types (`"bool"` stored as `uint8`, `"int"` as `int32`/`int64`, `"float"` as `float64`, `"str"` as vlen UTF-8). An optional sibling `present` (`uint8`) dataset is written when the key is sparse and omitted when present on every slot.

### Identities & Categories

- Top-level catalogs (presence-guarded): `identity_names`, optional `identity_metadata` (JSON strings), `category_names`, optional `category_metadata` (JSON strings).
- Pose-aligned 2D arrays (presence-guarded, same shape & `@dims` as `instance_scores`): `instance_identity_inds` (`int32`, `-1`=unset), `instance_identity_scores` (`float64`, `NaN`=unset), `instance_category_inds` (`int32`, `-1`=unset), `instance_category_scores` (`float64`, `NaN`=unset).

### Standalone Detection Groups

All groups are presence-guarded and filtered to the exported video and `[start_frame, end_frame)` range (static annotations with `frame_idx = -1` are always included). Common columns: `frame_idx`, `track_idx`, `instance_slot` (`int32`, `-1`=none), `is_predicted` (`uint8`), `score`, `tracking_score` (`float64`), `category`, `name`, `source` (vlen UTF-8), plus per-group presence-guarded `identity_idx`/`identity_score` and `category_idx`/`category_score`.

- `/centroids/`: `x`, `y`, `z` (`float64`, `z=NaN` for 2D) + common columns.
- `/bboxes/`: `x1`, `y1`, `x2`, `y2`, `angle` (`float64`) + common columns + optional `/bboxes/metadata/<key>/{values, present}`.
- `/rois/`: `geojson` (vlen UTF-8 GeoJSON geometry strings; no WKB) + common columns.
- `/masks/`: Zero-dependency `uint8` (0/1) binary pixel arrays — 3D dataset `/masks/data` `(N, H, W)` chunked `(1, H, W)` gzip when all masks share uniform positive `(H, W)`, or group `/masks/data/0, 1, ...` of 2D `(H_i, W_i)` datasets when mixed or 0-sized — plus `height`, `width`, `from_predicted` (`int32`), `scale_x`, `scale_y`, `offset_x`, `offset_y` (`float64`), common columns, and optional `/masks/score_maps/`.
- `/label_images/`: Plain `int32` pixel arrays (3D dataset `/label_images/data` `(N, H, W)` if uniform, else group `/label_images/data/0, 1, ...`), metadata columns, `/label_images/objects/` (`label_id`, `track_idx`, `instance_slot`, `score`, `tracking_score`, `name`, `category`), and optional `/label_images/score_maps/`.
- `/event_types/` & `/events/`: Event type catalog (`name`, optional `description`, `metadata`) and events (`start_frame`, `end_frame`, `type_idx`, `subject_idx`, `target_idx`, `subject_kind`/`target_kind` where `0=none, 1=track, 2=identity`, `is_predicted`, `score`, `name`, `source`, optional flat `float32` `scores` + `score_offsets`, optional `metadata`).

### 3D / Multi-Camera Sessions & Embeddings

- `/cameras/`: Written when the exported video belongs to a `RecordingSession`. Stores `camera_names`, `video_paths` (credentials masked), `video_inds`, `size` `(C, 2)`, `matrix` `(C, 3, 3)`, `distortions` `(C, K)`, `rotation` `(C, 3)`, `translation` `(C, 3)`, plus root group attributes `@camera_index` and `@session_metadata`. When 3D poses exist in range, writes `tracks_3d`, `track_occupancy_3d`, `point_scores_3d`, `instance_scores_3d`, `instance_3d_is_predicted`, `track_names_3d`, and `identity_inds_3d`.
- `/embeddings/`: Written only when `save_embedding_vectors=True` and embeddings exist. Stores `identity_vectors` `(M, D)` + `identity_owner_type` (`0=instance, 2=centroid, 3=mask, 4=bbox, 5=roi`), `identity_owner_frame` (`int32`), `identity_owner_idx` (`int32`), and parallel `category_*` datasets.

## Attributes

### File-Level Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `format` | string | Always `"analysis"` (also enables format detection for pose-free files) |
| `sleap_io_version` | string | `sleap-io` package version that wrote the file (provenance stamp, not a format gate) |
| `preset` | string | Axis ordering: `"matlab"`, `"standard"`, or `"custom"` |
| `skeleton_name` | string | Skeleton name (`save_metadata=True`, when a skeleton exists) |
| `skeleton_symmetries` | JSON string | Symmetry pairs as `[["left", "right"], ...]` (`save_metadata=True`, when a skeleton exists) |
| `video_backend_metadata` | JSON string | Per-video backend metadata (`save_metadata=True`, credentials masked) |

## Track Filtering & Custom Axis Ordering

```python
import sleap_io as sio

# Keep only tracks present in >=50% of frames
sio.save_analysis_h5(labels, "filtered.h5", min_occupancy=0.5)

# Custom explicit axis ordering (mutually exclusive with preset)
sio.save_analysis_h5(
    labels,
    "custom.h5",
    frame_dim=0,
    track_dim=1,
    node_dim=2,
    xy_dim=3,
)
```

## Reading Analysis HDF5

```python
import sleap_io as sio

# Full SLP 3.0 round-trip load (also auto-detected by sio.load_file)
labels = sio.load_analysis_h5("analysis.h5")
```

## CLI Usage

```bash
# Export to Analysis HDF5 (default matlab preset)
sio export predictions.slp -o analysis.h5

# Use standard (Python-native) ordering with occluded point estimates and embeddings
sio export predictions.slp -o analysis.h5 --h5-dim-order standard --include-occluded --save-embedding-vectors

# Slice frame range and filter tracks by occupancy
sio export predictions.slp -o filtered.h5 --start-frame 100 --end-frame 500 --min-occupancy 0.5
```

## API Reference

::: sleap_io.io.main.load_analysis_h5
    options:
      heading_level: 3
      show_root_toc_entry: false

::: sleap_io.io.main.save_analysis_h5
    options:
      heading_level: 3
      show_root_toc_entry: false
