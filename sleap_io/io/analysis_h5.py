"""SLEAP Analysis HDF5 format I/O.

This module provides read/write support for the SLEAP Analysis HDF5 format — a
portable, zero-dependency HDF5 format for exporting pose tracking predictions
and the full SLP 3.0 data model (point states, record metadata, identities,
categories, centroids, bounding boxes, ROIs, segmentation masks, label images,
events, 3D multi-camera sessions, and optional embeddings) as plain HDF5
datasets without compound types.

Format features:
- Configurable axis ordering via presets or explicit dimension positions
- Compressed storage with gzip (zero-dependency plain arrays; no RLE or WKB)
- Self-documenting: dimension names stored as dataset ``dims`` attributes
- Presence-guarded SLP 3.0 groups (minimal files for pose-only projects)
- Pose-free project support (standalone modalities without pose arrays)
- Full round-trip support in ``read_labels`` / ``load_analysis_h5``

Dataset Shapes and Dimensions
-----------------------------

The format stores pose data in dense numpy arrays. The ``preset`` parameter
controls the axis ordering. Two presets are available:

**preset="standard" (Python-native, intuitive indexing):**

Arrays are stored with frame as the first axis, enabling natural indexing
like ``tracks[frame, track, node, :]`` to get (x, y) coordinates.

::

    tracks:                (n_frames, n_tracks, n_nodes, 2)
                           dims: ("frame", "track", "node", "xy")
    track_occupancy:       (n_frames, n_tracks)
                           dims: ("frame", "track")
    point_scores:          (n_frames, n_tracks, n_nodes)
                           dims: ("frame", "track", "node")
    point_states:          (n_frames, n_tracks, n_nodes)
                           dims: ("frame", "track", "node")
    point_labeled:         (n_frames, n_tracks, n_nodes)
                           dims: ("frame", "track", "node")
    point_verified:        (n_frames, n_tracks, n_nodes)  [presence-guarded]
                           dims: ("frame", "track", "node")
    instance_scores:       (n_frames, n_tracks)
                           dims: ("frame", "track")
    tracking_scores:       (n_frames, n_tracks)
                           dims: ("frame", "track")
    instance_is_predicted: (n_frames, n_tracks)
                           dims: ("frame", "track")

**preset="matlab" (default, SLEAP-compatible):**

Arrays are stored in the order used by SLEAP's original analysis export,
which is optimized for MATLAB's column-major memory layout.

::

    tracks:                (n_tracks, 2, n_nodes, n_frames)
                           dims: ("track", "xy", "node", "frame")
    track_occupancy:       (n_frames, n_tracks)
                           dims: ("frame", "track")
    point_scores:          (n_tracks, n_nodes, n_frames)
                           dims: ("track", "node", "frame")
    point_states:          (n_tracks, n_nodes, n_frames)
                           dims: ("track", "node", "frame")
    point_labeled:         (n_tracks, n_nodes, n_frames)
                           dims: ("track", "node", "frame")
    point_verified:        (n_tracks, n_nodes, n_frames)  [presence-guarded]
                           dims: ("track", "node", "frame")
    instance_scores:       (n_tracks, n_frames)
                           dims: ("track", "frame")
    tracking_scores:       (n_tracks, n_frames)
                           dims: ("track", "frame")
    instance_is_predicted: (n_tracks, n_frames)
                           dims: ("track", "frame")

Note: ``track_occupancy`` has different axis ordering than other 2D arrays.
This matches SLEAP's original behavior where ``track_occupancy`` was stored
with frames first, while other arrays have tracks first. This quirk is
preserved for exact MATLAB compatibility with SLEAP's analysis export.

Note: By default (``include_occluded=False``), ``tracks`` holds NaN for every
point that is not visible. Pass ``include_occluded=True`` to retain estimated
``(x, y)`` coordinates for ``PointState.OCCLUDED`` points. ``point_states``
(``int8``: ``0=UNLABELED, 1=OCCLUDED, 2=VISIBLE, 3=ABSENT``) and
``point_labeled`` (``uint8``) distinguish all four point states on read.

Custom Axis Ordering
--------------------

For advanced use cases, you can specify explicit dimension positions using
the ``frame_dim``, ``track_dim``, ``node_dim``, and ``xy_dim`` parameters.
These are mutually exclusive with ``preset``.

HDF5 Attributes
---------------

Each dense pose dataset stores its dimension names in the ``dims`` attribute
as a JSON list of strings. File-level attributes include:

- ``preset``: str, the preset used ("matlab", "standard", or "custom")
- ``format``: str, always "analysis" for this format
- ``sleap_io_version``: str, `sleap-io` package version that wrote the file

Example:
    >>> import sleap_io as sio
    >>> labels = sio.load_slp("predictions.slp")
    >>> sio.save_analysis_h5(labels, "predictions.analysis.h5")
    >>> labels_loaded = sio.load_analysis_h5("predictions.analysis.h5")

    To save with Python-native ordering and occluded estimates:
    >>> sio.save_analysis_h5(
    ...     labels, "output.h5", preset="standard", include_occluded=True
    ... )
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from sleap_io.codecs.numpy import _AnalysisPoseData, _build_analysis_pose_data
from sleap_io.io._remote import _mask_url_credentials_deep, _redact_names
from sleap_io.model.bbox import BoundingBox, PredictedBoundingBox, UserBoundingBox
from sleap_io.model.camera import (
    Camera,
    CameraGroup,
    FrameGroup,
    InstanceGroup,
    RecordingSession,
)
from sleap_io.model.category import Category
from sleap_io.model.centroid import Centroid, PredictedCentroid, UserCentroid
from sleap_io.model.embedding import Embedding
from sleap_io.model.event import Event, EventType, PredictedEvent, UserEvent
from sleap_io.model.identity import Identity
from sleap_io.model.instance import (
    Instance,
    Instance3D,
    PointState,
    PredictedInstance,
    PredictedInstance3D,
    Track,
)
from sleap_io.model.label_image import (
    LabelImage,
    PredictedLabelImage,
    UserLabelImage,
)
from sleap_io.model.labeled_frame import LabeledFrame
from sleap_io.model.labels import Labels
from sleap_io.model.mask import (
    PredictedSegmentationMask,
    SegmentationMask,
    UserSegmentationMask,
)
from sleap_io.model.record_metadata import metadata_column_kinds
from sleap_io.model.roi import ROI, PredictedROI, UserROI
from sleap_io.model.skeleton import Skeleton
from sleap_io.model.video import Video
from sleap_io.version import __version__

# =============================================================================
# Constants & Preset Definitions
# =============================================================================

_VLEN_STR = h5py.string_dtype(encoding="utf-8")

_POINT_STATE_NAMES = ["unlabeled", "occluded", "visible", "absent"]

# Owner type codes matching sleap_io.io.slp (for /embeddings).
_OWNER_INSTANCE = 0
_OWNER_CENTROID = 2
_OWNER_MASK = 3
_OWNER_BBOX = 4
_OWNER_ROI = 5

# Event participant kind codes (for /events).
_PARTICIPANT_NONE = 0
_PARTICIPANT_TRACK = 1
_PARTICIPANT_IDENTITY = 2

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

# Canonical internal shape: (frame, track, node, xy) for tracks.
# Presets define dimension positions in the stored 4D array.
PRESETS: dict[str, dict[str, int]] = {
    # Standard: (frame, track, node, xy) - intuitive Python indexing
    "standard": {"frame": 0, "track": 1, "node": 2, "xy": 3},
    # MATLAB: (track, xy, node, frame) - SLEAP-compatible column-major
    "matlab": {"frame": 3, "track": 0, "node": 2, "xy": 1},
}

_CANONICAL_ORDER_4D = {"frame": 0, "track": 1, "node": 2, "xy": 3}
_CANONICAL_ORDER_3D = {"frame": 0, "track": 1, "node": 2}
_CANONICAL_ORDER_2D = {"frame": 0, "track": 1}


def _get_axis_order(
    preset: str | None,
    frame_dim: int | None,
    track_dim: int | None,
    node_dim: int | None,
    xy_dim: int | None,
) -> tuple[dict[str, int], str]:
    """Resolve axis ordering from preset or explicit dimensions.

    Args:
        preset: Dimension ordering preset ("matlab" or "standard"), or None if
            using explicit dims.
        frame_dim: Position of frame dimension (0-3), or None.
        track_dim: Position of track dimension (0-3), or None.
        node_dim: Position of node dimension (0-3), or None.
        xy_dim: Position of xy dimension (0-3), or None.

    Returns:
        Tuple of (axis_order dict, preset_name string).

    Raises:
        ValueError: If both preset and explicit dims are specified, or if
            explicit dims are incomplete/invalid.
    """
    explicit_dims = [frame_dim, track_dim, node_dim, xy_dim]
    has_explicit = any(d is not None for d in explicit_dims)

    if preset is not None and has_explicit:
        raise ValueError(
            "Cannot specify both 'preset' and explicit dimension positions "
            "(frame_dim, track_dim, node_dim, xy_dim). Use one or the other."
        )

    if has_explicit:
        if not all(d is not None for d in explicit_dims):
            raise ValueError(
                "When using explicit dimensions, all four must be specified: "
                "frame_dim, track_dim, node_dim, xy_dim"
            )
        if set(explicit_dims) != {0, 1, 2, 3}:
            raise ValueError(
                "Dimension positions must be a permutation of [0, 1, 2, 3]. "
                f"Got: frame_dim={frame_dim}, track_dim={track_dim}, "
                f"node_dim={node_dim}, xy_dim={xy_dim}"
            )
        return (
            {"frame": frame_dim, "track": track_dim, "node": node_dim, "xy": xy_dim},
            "custom",
        )

    preset = preset or "matlab"
    if preset not in PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Available: {list(PRESETS.keys())}"
        )
    return PRESETS[preset], preset


def _renumber_order(order: dict[str, int], keep: tuple[str, ...]) -> dict[str, int]:
    """Filter an axis order to `keep` dims and compact positions to `0..k-1`."""
    filtered = {k: v for k, v in order.items() if k in keep}
    positions = sorted(filtered.values())
    return {k: positions.index(v) for k, v in filtered.items()}


def _get_transpose_axes(
    from_order: dict[str, int], to_order: dict[str, int], ndim: int
) -> tuple[int, ...]:
    """Compute transpose axes to convert between axis orderings.

    Args:
        from_order: Source axis ordering (dim_name -> position).
        to_order: Target axis ordering (dim_name -> position).
        ndim: Number of dimensions (4 for tracks, 3 for point_scores, 2 for others).

    Returns:
        Tuple of axis indices for np.transpose.
    """
    if ndim == 4:
        dims = ["frame", "track", "node", "xy"]
    elif ndim == 3:
        dims = ["frame", "track", "node"]
    else:  # ndim == 2
        dims = ["frame", "track"]

    axes = []
    for target_pos in range(ndim):
        for dim in dims:
            if to_order.get(dim) == target_pos:
                axes.append(from_order[dim])
                break
    return tuple(axes)


def _get_dims_tuple(axis_order: dict[str, int], ndim: int) -> tuple[str, ...]:
    """Get dimension names tuple for given axis ordering.

    Args:
        axis_order: Axis ordering (dim_name -> position).
        ndim: Number of dimensions.

    Returns:
        Tuple of dimension names in stored order.
    """
    if ndim == 4:
        dims = ["frame", "track", "node", "xy"]
    elif ndim == 3:
        dims = ["frame", "track", "node"]
    else:  # ndim == 2
        dims = ["frame", "track"]

    result = [""] * ndim
    for dim in dims:
        if dim in axis_order:
            result[axis_order[dim]] = dim
    return tuple(result)


# =============================================================================
# HDF5 Decode / Encode Helpers
# =============================================================================


def _decode_str(val: Any) -> str:
    """Decode bytes / numpy bytes / str / None into a Python str."""
    if val is None:
        return ""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _read_scalar_str(ds: h5py.Dataset) -> str:
    """Read a scalar HDF5 string dataset as a Python str."""
    return _decode_str(ds[()])


def _read_str_array(ds: h5py.Dataset) -> list[str]:
    """Read a 1D HDF5 string dataset (vlen or fixed bytes) as a list of str."""
    if ds.shape == () or len(ds) == 0:
        return []
    return [_decode_str(x) for x in ds[:]]


def _read_str_attr(attrs: h5py.AttributeManager, key: str, default: str = "") -> str:
    """Read a string HDF5 attribute, decoding bytes if needed."""
    if key not in attrs:
        return default
    return _decode_str(attrs[key])


def _read_bool_attr(
    attrs: h5py.AttributeManager, key: str, default: bool = False
) -> bool:
    """Read a boolean HDF5 attribute (accepting bool, 0/1 ints, or strings)."""
    if key not in attrs:
        return default
    raw = attrs[key]
    if isinstance(raw, (bytes, np.bytes_)):
        raw = raw.decode("utf-8", errors="replace").strip().lower()
        return raw in ("true", "1", "yes")
    if isinstance(raw, str):
        return raw.strip().lower() in ("true", "1", "yes")
    if isinstance(raw, np.ndarray) and raw.size == 1:
        raw = raw.item()
    return bool(raw)


def _read_dims_attr(ds: h5py.Dataset) -> tuple[str, ...] | None:
    """Read a dataset's JSON-encoded ``dims`` attribute, if present."""
    if "dims" not in ds.attrs:
        return None
    raw = ds.attrs["dims"]
    if isinstance(raw, (list, tuple, np.ndarray)):
        return tuple(_decode_str(x) for x in raw)
    text = _decode_str(raw)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return tuple(str(x) for x in parsed)
    except Exception:
        pass
    return None


def _transpose_dataset_to_canonical(
    ds: h5py.Dataset,
    fallback_order: dict[str, int],
    ndim: int,
    *,
    xy_alias: str = "xy",
) -> np.ndarray:
    """Read an n-D dataset and transpose it to canonical frame-first order."""
    raw = ds[:]
    dims = _read_dims_attr(ds)
    if dims is not None and len(dims) == ndim:
        # Normalize 3D aliases ("xyz" -> "xy", "track_3d" -> "track").
        stored_order: dict[str, int] = {}
        for i, d in enumerate(dims):
            if d == xy_alias:
                stored_order["xy"] = i
            elif d == "track_3d":
                stored_order["track"] = i
            else:
                stored_order[d] = i
    else:
        stored_order = fallback_order

    if ndim == 4:
        canonical = _CANONICAL_ORDER_4D
    elif ndim == 3:
        canonical = _CANONICAL_ORDER_3D
    else:
        canonical = _CANONICAL_ORDER_2D

    axes = _get_transpose_axes(stored_order, canonical, ndim)
    if axes == tuple(range(ndim)):
        return raw
    return np.transpose(raw, axes)


def _video_path_str(video: Video | None) -> str:
    """Return a masked path string for a Video (handles list filenames and None)."""
    if video is None:
        return ""
    fn = video.filename
    if isinstance(fn, list):
        fn = fn[0] if fn else ""
    if not fn:
        return ""
    masked = _mask_url_credentials_deep(str(fn))
    return str(masked) if masked else ""


def _write_array_dataset(
    parent: h5py.Group,
    name: str,
    data: np.ndarray,
    *,
    dim_names: tuple[str, ...] | list[str] | None = None,
    chunks: tuple[int, ...] | None = None,
    compress: bool = True,
) -> h5py.Dataset:
    """Create a numeric HDF5 dataset with safe gzip compression and optional dims."""
    can_compress = compress and data.ndim > 0 and all(d > 0 for d in data.shape)
    kwargs: dict[str, Any] = {}
    if can_compress:
        kwargs["compression"] = "gzip"
        kwargs["compression_opts"] = 9
        if chunks is not None:
            kwargs["chunks"] = chunks
    ds = parent.create_dataset(name, data=data, **kwargs)
    if dim_names is not None:
        ds.attrs["dims"] = json.dumps(list(dim_names))
    return ds


def _write_vlen_str_dataset(
    parent: h5py.Group,
    name: str,
    values: list[str] | np.ndarray,
    *,
    dim_names: tuple[str, ...] | list[str] | None = None,
) -> h5py.Dataset:
    """Create a variable-length UTF-8 string HDF5 dataset (1D or n-D)."""
    if isinstance(values, np.ndarray):
        arr = values.astype(object)
    else:
        arr = np.empty(len(values), dtype=object)
        for i, s in enumerate(values):
            arr[i] = "" if s is None else str(s)
    ds = parent.create_dataset(name, data=arr, dtype=_VLEN_STR)
    if dim_names is not None:
        ds.attrs["dims"] = json.dumps(list(dim_names))
    return ds


def _write_raster_stack(
    parent: h5py.Group,
    name: str,
    arrays: list[np.ndarray],
    *,
    dtype: np.dtype | type,
    item_dim_name: str,
) -> None:
    """Write a sequence of 2D rasters as a 3D dataset (if uniform) or 2D group.

    If all rasters share the same positive ``(H, W)``, writes a single 3D
    dataset ``(N, H, W)`` chunked as ``(1, H, W)`` with gzip-9 compression.
    Otherwise (mixed shapes or any 0-sized dimension), creates a group
    ``<name>/`` containing 2D datasets ``"0"``, ``"1"``, ...
    """
    shapes = {(arr.shape[0], arr.shape[1]) for arr in arrays}
    if len(shapes) == 1:
        h, w = next(iter(shapes))
        if h > 0 and w > 0:
            stacked = np.stack([np.asarray(a, dtype=dtype) for a in arrays], axis=0)
            _write_array_dataset(
                parent,
                name,
                stacked,
                dim_names=[item_dim_name, "height", "width"],
                chunks=(1, h, w),
            )
            return

    grp = parent.create_group(name)
    for i, arr in enumerate(arrays):
        arr_2d = np.asarray(arr, dtype=dtype)
        _write_array_dataset(grp, str(i), arr_2d, dim_names=["height", "width"])


def _read_raster_stack(node: h5py.Dataset | h5py.Group, count: int) -> list[np.ndarray]:
    """Read a raster stack written by ``_write_raster_stack``."""
    if isinstance(node, h5py.Dataset):
        arr = node[:]
        return [arr[i] for i in range(arr.shape[0])]
    return [node[str(i)][:] for i in range(count)]


# =============================================================================
# Record Metadata Helpers (frame, instance, bbox)
# =============================================================================


def _build_grid_metadata(
    shape: tuple[int, ...],
    slot_records: list[tuple[tuple[int, ...], Any]],
    table_name: str,
) -> dict[str, tuple[str, np.ndarray, np.ndarray | None]]:
    """Build typed metadata arrays for a 1D or 2D grid of records.

    Args:
        shape: Canonical array shape, e.g. ``(n_frames,)``, ``(n_bboxes,)``, or
            ``(n_frames, n_tracks)``.
        slot_records: List of ``(canonical_index_tuple, record_obj)`` pairs
            where each ``record_obj`` has a ``.metadata`` mapping.
        table_name: Table name for validation error messages.

    Returns:
        Dict mapping each metadata key to ``(kind, values_array, present_or_None)``.
        ``present`` is ``None`` when every element of ``shape`` has a non-None
        value; otherwise it is a ``uint8`` array of ``0``/``1``.
    """
    records = [rec for _, rec in slot_records]
    kinds = metadata_column_kinds(records, table_name)
    if not kinds:
        return {}

    result: dict[str, tuple[str, np.ndarray, np.ndarray | None]] = {}
    for key, kind in kinds.items():
        present = np.zeros(shape, dtype=np.uint8)
        if kind == "bool":
            values = np.zeros(shape, dtype=np.uint8)
        elif kind == "int":
            fits_i32 = True
            for _, rec in slot_records:
                v = rec.metadata.get(key)
                if v is not None and not (_INT32_MIN <= int(v) <= _INT32_MAX):
                    fits_i32 = False
                    break
            values = np.zeros(shape, dtype=np.int32 if fits_i32 else np.int64)
        elif kind == "float":
            values = np.full(shape, np.nan, dtype=np.float64)
        else:  # "str"
            values = np.full(shape, "", dtype=object)

        for idx, rec in slot_records:
            val = rec.metadata.get(key)
            if val is not None:
                if kind == "bool":
                    values[idx] = 1 if val else 0
                elif kind == "int":
                    values[idx] = int(val)
                elif kind == "float":
                    values[idx] = float(val)
                else:
                    values[idx] = str(val)
                present[idx] = 1

        result[key] = (kind, values, None if np.all(present == 1) else present)

    return result


def _write_record_metadata_group(
    parent: h5py.Group,
    group_name: str,
    columns: dict[str, tuple[str, np.ndarray, np.ndarray | None]],
    *,
    dim_names: tuple[str, ...] | list[str] | None = None,
    transpose_axes: tuple[int, ...] | None = None,
) -> None:
    """Write a presence-guarded record metadata group (1D or 2D)."""
    if not columns:
        return
    md_grp = parent.create_group(group_name)
    for key, (kind, values, present) in columns.items():
        key_grp = md_grp.create_group(key)
        vals = (
            np.transpose(values, transpose_axes)
            if transpose_axes is not None
            else values
        )
        if kind == "str":
            ds = _write_vlen_str_dataset(key_grp, "values", vals, dim_names=dim_names)
        else:
            ds = _write_array_dataset(key_grp, "values", vals, dim_names=dim_names)
        ds.attrs["kind"] = kind

        if present is not None:
            pres = (
                np.transpose(present, transpose_axes)
                if transpose_axes is not None
                else present
            )
            _write_array_dataset(key_grp, "present", pres, dim_names=dim_names)


def _infer_metadata_kind(ds: h5py.Dataset) -> str:
    """Read ``@kind`` attr on a metadata values dataset, or infer from dtype."""
    kind = _read_str_attr(ds.attrs, "kind", "")
    if kind in ("bool", "int", "float", "str"):
        return kind
    if h5py.check_string_dtype(ds.dtype) is not None or ds.dtype.kind in (
        "S",
        "U",
        "O",
    ):
        return "str"
    if ds.dtype.kind == "b":
        return "bool"
    if ds.dtype.kind in ("i", "u"):
        return "int"
    return "float"


def _convert_metadata_scalar(val: Any, kind: str) -> bool | int | float | str:
    """Convert a scalar read from HDF5 into its Python metadata type."""
    if kind == "bool":
        return bool(val)
    if kind == "int":
        return int(val)
    if kind == "float":
        return float(val)
    return _decode_str(val)


def _read_record_metadata_group(
    parent: h5py.Group,
    group_name: str,
    *,
    ndim: int,
    fallback_order_2d: dict[str, int] | None = None,
) -> dict[str, tuple[str, np.ndarray, np.ndarray | None]]:
    """Read a record metadata group into canonical-ordered arrays."""
    if group_name not in parent or not isinstance(parent[group_name], h5py.Group):
        return {}
    md_grp = parent[group_name]
    columns: dict[str, tuple[str, np.ndarray, np.ndarray | None]] = {}
    for key, member in md_grp.items():
        if not isinstance(member, h5py.Group) or "values" not in member:
            continue
        val_ds = member["values"]
        kind = _infer_metadata_kind(val_ds)
        if ndim == 2:
            assert fallback_order_2d is not None
            values = _transpose_dataset_to_canonical(val_ds, fallback_order_2d, 2)
            present = (
                _transpose_dataset_to_canonical(
                    member["present"], fallback_order_2d, 2
                ).astype(bool)
                if "present" in member
                else None
            )
        else:
            values = val_ds[:]
            present = member["present"][:].astype(bool) if "present" in member else None
        columns[key] = (kind, values, present)
    return columns


# =============================================================================
# Format Detection
# =============================================================================


def is_analysis_h5_file(filename: str | Path) -> bool:
    """Check if file is a SLEAP Analysis HDF5 file.

    Detects both modern Analysis HDF5 files (including pose-free projects with
    root attribute ``format="analysis"``) and legacy Analysis HDF5 files (which
    carry the ``track_occupancy`` dataset without a ``format`` attribute).

    Args:
        filename: Path to the HDF5 file to check.

    Returns:
        True if the file is a SLEAP Analysis HDF5 file, False otherwise.
    """
    try:
        with h5py.File(filename, "r") as f:
            fmt = _read_str_attr(f.attrs, "format", "")
            return fmt == "analysis" or "track_occupancy" in f
    except Exception:
        return False


# =============================================================================
# Common Standalone Detection Column Helpers
# =============================================================================


def _write_common_detection_cols(
    grp: h5py.Group,
    items: list[tuple[int, Any]],
    *,
    track_to_idx: dict[int, int],
    instance_to_slot: dict[int, tuple[int, int]],
    id_to_idx: dict[int, int],
    cat_to_idx: dict[int, int],
) -> None:
    """Write common columns for centroids, bboxes, rois, and masks."""
    n = len(items)
    frame_idx = np.empty(n, dtype=np.int32)
    track_idx = np.full(n, -1, dtype=np.int32)
    instance_slot = np.full(n, -1, dtype=np.int32)
    is_predicted = np.zeros(n, dtype=np.uint8)
    score = np.full(n, np.nan, dtype=np.float64)
    tracking_score = np.full(n, np.nan, dtype=np.float64)
    category_strs: list[str] = []
    names: list[str] = []
    sources: list[str] = []

    has_identity = any(ann.identity is not None for _, ann in items)
    has_category = any(ann.category is not None for _, ann in items)
    identity_idx = np.full(n, -1, dtype=np.int32) if has_identity else None
    identity_score = np.full(n, np.nan, dtype=np.float64) if has_identity else None
    category_idx = np.full(n, -1, dtype=np.int32) if has_category else None
    category_score = np.full(n, np.nan, dtype=np.float64) if has_category else None

    for i, (fidx, ann) in enumerate(items):
        frame_idx[i] = fidx
        if ann.track is not None:
            t_idx = track_to_idx.get(id(ann.track), -1)
            track_idx[i] = t_idx
        if ann.instance is not None:
            slot_info = instance_to_slot.get(id(ann.instance))
            if slot_info is not None and (fidx < 0 or slot_info[0] == fidx):
                instance_slot[i] = slot_info[1]
        if ann.is_predicted:
            is_predicted[i] = 1
            if getattr(ann, "score", None) is not None:
                score[i] = float(ann.score)
        if ann.tracking_score is not None:
            tracking_score[i] = float(ann.tracking_score)
        category_strs.append(ann.category.name if ann.category is not None else "")
        names.append(ann.name or "")
        sources.append(ann.source or "")

        if has_identity and ann.identity is not None:
            assert identity_idx is not None and identity_score is not None
            identity_idx[i] = id_to_idx.get(id(ann.identity), -1)
            if ann.identity_score is not None:
                identity_score[i] = float(ann.identity_score)
        if has_category and ann.category is not None:
            assert category_idx is not None and category_score is not None
            category_idx[i] = cat_to_idx.get(id(ann.category), -1)
            if ann.category_score is not None:
                category_score[i] = float(ann.category_score)

    _write_array_dataset(grp, "frame_idx", frame_idx)
    _write_array_dataset(grp, "track_idx", track_idx)
    _write_array_dataset(grp, "instance_slot", instance_slot)
    _write_array_dataset(grp, "is_predicted", is_predicted)
    _write_array_dataset(grp, "score", score)
    _write_array_dataset(grp, "tracking_score", tracking_score)
    _write_vlen_str_dataset(grp, "category", category_strs)
    _write_vlen_str_dataset(grp, "name", names)
    _write_vlen_str_dataset(grp, "source", sources)

    if identity_idx is not None and identity_score is not None:
        _write_array_dataset(grp, "identity_idx", identity_idx)
        _write_array_dataset(grp, "identity_score", identity_score)
    if category_idx is not None and category_score is not None:
        _write_array_dataset(grp, "category_idx", category_idx)
        _write_array_dataset(grp, "category_score", category_score)


def _read_common_detection_cols(
    grp: h5py.Group,
    *,
    tracks: list[Track | None],
    slot_to_inst: dict[tuple[int, int], Instance],
    identities: list[Identity],
    categories: list[Category],
    cat_by_name: dict[str, Category],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Read common detection columns and resolve object references."""
    frame_idx = grp["frame_idx"][:].astype(np.int32)
    n = len(frame_idx)
    track_idx = (
        grp["track_idx"][:].astype(np.int32)
        if "track_idx" in grp
        else np.full(n, -1, dtype=np.int32)
    )
    instance_slot = (
        grp["instance_slot"][:].astype(np.int32)
        if "instance_slot" in grp
        else np.full(n, -1, dtype=np.int32)
    )
    is_predicted = (
        grp["is_predicted"][:].astype(np.uint8)
        if "is_predicted" in grp
        else np.zeros(n, dtype=np.uint8)
    )
    score = (
        grp["score"][:].astype(np.float64)
        if "score" in grp
        else np.full(n, np.nan, dtype=np.float64)
    )
    tracking_score = (
        grp["tracking_score"][:].astype(np.float64)
        if "tracking_score" in grp
        else np.full(n, np.nan, dtype=np.float64)
    )
    cat_strs = _read_str_array(grp["category"]) if "category" in grp else [""] * n
    names = _read_str_array(grp["name"]) if "name" in grp else [""] * n
    sources = _read_str_array(grp["source"]) if "source" in grp else [""] * n

    identity_idx = (
        grp["identity_idx"][:].astype(np.int32) if "identity_idx" in grp else None
    )
    identity_score = (
        grp["identity_score"][:].astype(np.float64) if "identity_score" in grp else None
    )
    category_idx = (
        grp["category_idx"][:].astype(np.int32) if "category_idx" in grp else None
    )
    category_score = (
        grp["category_score"][:].astype(np.float64) if "category_score" in grp else None
    )

    rows: list[dict[str, Any]] = []
    for i in range(n):
        fidx = int(frame_idx[i])
        t_idx = int(track_idx[i])
        track = tracks[t_idx] if 0 <= t_idx < len(tracks) else None
        slot = int(instance_slot[i])
        inst = slot_to_inst.get((fidx, slot)) if (fidx >= 0 and slot >= 0) else None
        ts = float(tracking_score[i])

        ident: Identity | None = None
        ident_score: float | None = None
        if identity_idx is not None:
            id_i = int(identity_idx[i])
            if 0 <= id_i < len(identities):
                ident = identities[id_i]
            if identity_score is not None and not np.isnan(identity_score[i]):
                ident_score = float(identity_score[i])

        cat: Category | None = None
        cat_score: float | None = None
        if category_idx is not None:
            c_i = int(category_idx[i])
            if 0 <= c_i < len(categories):
                cat = categories[c_i]
            if category_score is not None and not np.isnan(category_score[i]):
                cat_score = float(category_score[i])
        if cat is None and cat_strs[i]:
            cat = cat_by_name.get(cat_strs[i])
            if cat is None:
                cat = Category(name=cat_strs[i])
                categories.append(cat)
                cat_by_name[cat.name] = cat

        rows.append(
            dict(
                track=track,
                tracking_score=None if np.isnan(ts) else ts,
                identity=ident,
                identity_score=ident_score,
                category=cat,
                category_score=cat_score,
                instance=inst,
                name=names[i],
                source=sources[i],
            )
        )

    return frame_idx, is_predicted, score, rows


# =============================================================================
# 3D / RecordingSession Helpers
# =============================================================================


def _build_3d_pose_data(
    session: RecordingSession,
    exported_camera: Camera,
    *,
    first_frame: int,
    last_frame: int,
    n_frames: int,
    skeleton: Skeleton | None,
    id_to_idx: dict[int, int],
    labels_tracks: list[Track],
) -> dict[str, Any] | None:
    """Build canonical 3D pose arrays for a RecordingSession, or None if no 3D."""
    # Collect FrameGroups in range that carry at least one 3D instance.
    fg_entries: list[tuple[int, list[InstanceGroup]]] = []
    resolved_skeleton = skeleton
    for fidx, fg in sorted(session.frame_groups.items()):
        if not (first_frame <= fidx <= last_frame):
            continue
        igs_3d = [
            ig
            for ig in fg.instance_groups
            if ig.instance_3d is not None and ig.instance_3d.points is not None
        ]
        if igs_3d:
            fg_entries.append((fidx, igs_3d))
            if resolved_skeleton is None:
                resolved_skeleton = igs_3d[0].instance_3d.skeleton

    if not fg_entries or resolved_skeleton is None:
        return None

    n_nodes = len(resolved_skeleton.nodes)

    # Determine slotting strategy across frames:
    # 1) Identity-based if any 3D InstanceGroup has an Identity.
    # 2) Track-based if any member 2D instance carries a Track.
    # 3) Positional fallback (track3d_0, track3d_1, ...).
    seen_identities: list[Identity] = []
    seen_identity_ids: set[int] = set()
    for _, igs in fg_entries:
        for ig in igs:
            if ig.identity is not None and id(ig.identity) not in seen_identity_ids:
                seen_identity_ids.add(id(ig.identity))
                seen_identities.append(ig.identity)

    def _ig_track(ig: InstanceGroup) -> Track | None:
        inst = ig.get_instance(exported_camera)
        if inst is not None and inst.track is not None:
            return inst.track
        for member in ig.instance_by_camera.values():
            if member.track is not None:
                return member.track
        return None

    slot_assignments: dict[int, list[tuple[int, InstanceGroup]]] = {}
    track_names_3d: list[str] = []
    identity_inds_3d: list[int] = []

    if seen_identities:
        ident_to_slot = {id(ident): i for i, ident in enumerate(seen_identities)}
        base_n = len(seen_identities)
        max_unidentified = 0
        for fidx, igs in fg_entries:
            assigned: list[tuple[int, InstanceGroup]] = []
            used_slots: set[int] = set()
            unid_idx = 0
            for ig in igs:
                if ig.identity is not None:
                    slot = ident_to_slot[id(ig.identity)]
                    if slot not in used_slots:
                        used_slots.add(slot)
                        assigned.append((slot, ig))
                        continue
                slot = base_n + unid_idx
                unid_idx += 1
                assigned.append((slot, ig))
            max_unidentified = max(max_unidentified, unid_idx)
            slot_assignments[fidx] = assigned
        track_names_3d = [ident.name for ident in seen_identities] + [
            f"track3d_{base_n + k}" for k in range(max_unidentified)
        ]
        identity_inds_3d = [
            id_to_idx.get(id(ident), -1) for ident in seen_identities
        ] + [-1] * max_unidentified
    else:
        seen_tracks: list[Track] = []
        seen_track_ids: set[int] = set()
        # Preserve labels.tracks order first.
        present_track_ids = {
            id(_ig_track(ig))
            for _, igs in fg_entries
            for ig in igs
            if _ig_track(ig) is not None
        }
        for t in labels_tracks:
            if id(t) in present_track_ids and id(t) not in seen_track_ids:
                seen_track_ids.add(id(t))
                seen_tracks.append(t)
        for _, igs in fg_entries:
            for ig in igs:
                t = _ig_track(ig)
                if t is not None and id(t) not in seen_track_ids:
                    seen_track_ids.add(id(t))
                    seen_tracks.append(t)

        if seen_tracks:
            track_to_slot = {id(t): i for i, t in enumerate(seen_tracks)}
            base_n = len(seen_tracks)
            max_untracked = 0
            for fidx, igs in fg_entries:
                assigned = []
                used_slots = set()
                untr_idx = 0
                for ig in igs:
                    t = _ig_track(ig)
                    if t is not None:
                        slot = track_to_slot[id(t)]
                        if slot not in used_slots:
                            used_slots.add(slot)
                            assigned.append((slot, ig))
                            continue
                    slot = base_n + untr_idx
                    untr_idx += 1
                    assigned.append((slot, ig))
                max_untracked = max(max_untracked, untr_idx)
                slot_assignments[fidx] = assigned
            track_names_3d = [t.name for t in seen_tracks] + [
                f"track3d_{base_n + k}" for k in range(max_untracked)
            ]
            identity_inds_3d = [-1] * len(track_names_3d)
        else:
            n_tracks_3d = max(len(igs) for _, igs in fg_entries)
            for fidx, igs in fg_entries:
                slot_assignments[fidx] = [(i, ig) for i, ig in enumerate(igs)]
            track_names_3d = [f"track3d_{i}" for i in range(n_tracks_3d)]
            identity_inds_3d = [-1] * n_tracks_3d

    n_tracks_3d = len(track_names_3d)
    tracks_3d = np.full((n_frames, n_tracks_3d, n_nodes, 3), np.nan, dtype=np.float64)
    occupancy_3d = np.zeros((n_frames, n_tracks_3d), dtype=np.uint8)
    point_scores_3d = np.full(
        (n_frames, n_tracks_3d, n_nodes), np.nan, dtype=np.float64
    )
    instance_scores_3d = np.full((n_frames, n_tracks_3d), np.nan, dtype=np.float64)
    is_predicted_3d = np.zeros((n_frames, n_tracks_3d), dtype=np.uint8)

    for fidx, assigned in slot_assignments.items():
        frame_i = fidx - first_frame
        for slot, ig in assigned:
            inst3d = ig.instance_3d
            assert inst3d is not None and inst3d.points is not None
            occupancy_3d[frame_i, slot] = 1
            pts = np.asarray(inst3d.points, dtype=np.float64)
            tracks_3d[frame_i, slot, : pts.shape[0], :3] = pts[:, :3]

            score_val = inst3d.score if inst3d.score is not None else ig.score
            if score_val is not None:
                instance_scores_3d[frame_i, slot] = float(score_val)

            if isinstance(inst3d, PredictedInstance3D):
                is_predicted_3d[frame_i, slot] = 1
                if inst3d.point_scores is not None:
                    ps = np.asarray(inst3d.point_scores, dtype=np.float64)
                    point_scores_3d[frame_i, slot, : len(ps)] = ps

    return {
        "tracks_3d": tracks_3d,
        "track_occupancy_3d": occupancy_3d,
        "point_scores_3d": point_scores_3d,
        "instance_scores_3d": instance_scores_3d,
        "instance_3d_is_predicted": is_predicted_3d,
        "track_names_3d": track_names_3d,
        "identity_inds_3d": np.array(identity_inds_3d, dtype=np.int32),
    }


def _write_cameras_and_3d(
    f: h5py.File,
    session: RecordingSession,
    exported_video: Video,
    labels: Labels,
    *,
    first_frame: int,
    last_frame: int,
    n_frames: int,
    skeleton: Skeleton | None,
    id_to_idx: dict[int, int],
    include_scores: bool,
    axes_4d: tuple[int, ...],
    axes_3d: tuple[int, ...],
    axes_2d: tuple[int, ...],
    axes_occupancy: tuple[int, ...],
    dims_4d: tuple[str, ...],
    dims_3d: tuple[str, ...],
    dims_2d: tuple[str, ...],
    dims_occupancy: tuple[str, ...],
) -> None:
    """Write ``/cameras`` group and optional 3D pose arrays for a session."""
    cameras = session.camera_group.cameras
    n_cams = len(cameras)
    exported_cam = session.get_camera(exported_video)
    cam_index = cameras.index(exported_cam) if exported_cam in cameras else -1

    video_to_idx = {id(v): i for i, v in enumerate(labels.videos)}

    camera_names: list[str] = []
    video_paths: list[str] = []
    video_inds = np.full(n_cams, -1, dtype=np.int32)
    sizes = np.zeros((n_cams, 2), dtype=np.int32)
    matrices = np.zeros((n_cams, 3, 3), dtype=np.float64)
    dist_k = max((len(c.dist) for c in cameras), default=5)
    distortions = np.zeros((n_cams, dist_k), dtype=np.float64)
    rotations = np.zeros((n_cams, 3), dtype=np.float64)
    translations = np.zeros((n_cams, 3), dtype=np.float64)

    for i, cam in enumerate(cameras):
        camera_names.append(cam.name or "")
        cam_vid = session.get_video(cam)
        video_paths.append(_video_path_str(cam_vid))
        if cam_vid is not None:
            video_inds[i] = video_to_idx.get(id(cam_vid), -1)
        if cam.size is not None:
            sizes[i, 0] = int(cam.size[0])
            sizes[i, 1] = int(cam.size[1])
        matrices[i] = np.asarray(cam.matrix, dtype=np.float64)
        d = np.asarray(cam.dist, dtype=np.float64).ravel()
        distortions[i, : len(d)] = d
        rotations[i] = np.asarray(cam.rvec, dtype=np.float64).ravel()
        translations[i] = np.asarray(cam.tvec, dtype=np.float64).ravel()

    cam_grp = f.create_group("cameras")
    _write_vlen_str_dataset(cam_grp, "camera_names", camera_names)
    _write_vlen_str_dataset(cam_grp, "video_paths", video_paths)
    _write_array_dataset(cam_grp, "video_inds", video_inds)
    _write_array_dataset(cam_grp, "size", sizes)
    _write_array_dataset(cam_grp, "matrix", matrices)
    _write_array_dataset(cam_grp, "distortions", distortions)
    _write_array_dataset(cam_grp, "rotation", rotations)
    _write_array_dataset(cam_grp, "translation", translations)
    cam_grp.attrs["camera_index"] = np.int32(cam_index)
    cam_grp.attrs["session_metadata"] = json.dumps(
        {
            "session": _mask_url_credentials_deep(dict(session.metadata)),
            "calibration": _mask_url_credentials_deep(
                dict(session.camera_group.metadata)
            ),
        },
        default=str,
    )

    if exported_cam is None:
        return

    pose_3d = _build_3d_pose_data(
        session,
        exported_cam,
        first_frame=first_frame,
        last_frame=last_frame,
        n_frames=n_frames,
        skeleton=skeleton,
        id_to_idx=id_to_idx,
        labels_tracks=labels.tracks,
    )
    if pose_3d is None:
        return

    dims_4d_3d = tuple("xyz" if d == "xy" else d for d in dims_4d)
    _write_array_dataset(
        f,
        "tracks_3d",
        np.transpose(pose_3d["tracks_3d"], axes_4d),
        dim_names=dims_4d_3d,
    )
    _write_array_dataset(
        f,
        "track_occupancy_3d",
        np.transpose(pose_3d["track_occupancy_3d"], axes_occupancy),
        dim_names=dims_occupancy,
    )
    if include_scores:
        _write_array_dataset(
            f,
            "point_scores_3d",
            np.transpose(pose_3d["point_scores_3d"], axes_3d),
            dim_names=dims_3d,
        )
        _write_array_dataset(
            f,
            "instance_scores_3d",
            np.transpose(pose_3d["instance_scores_3d"], axes_2d),
            dim_names=dims_2d,
        )
    _write_array_dataset(
        f,
        "instance_3d_is_predicted",
        np.transpose(pose_3d["instance_3d_is_predicted"], axes_2d),
        dim_names=dims_2d,
    )
    _write_vlen_str_dataset(f, "track_names_3d", pose_3d["track_names_3d"])
    _write_array_dataset(f, "identity_inds_3d", pose_3d["identity_inds_3d"])


# =============================================================================
# Embeddings Writer Helper
# =============================================================================


def _write_embedding_section(
    emb_grp: h5py.Group,
    prefix: str,
    entries: list[tuple[int, int, int, np.ndarray]],
) -> None:
    """Write identity_* or category_* datasets into ``/embeddings``."""
    if not entries:
        return
    dims = {vec.shape[0] for _, _, _, vec in entries}
    if len(dims) > 1:
        raise ValueError(
            f"All {prefix} embedding vectors must have the same dimensionality, "
            f"got {sorted(dims)}."
        )
    dtype = np.result_type(*(vec.dtype for _, _, _, vec in entries))
    if not np.issubdtype(dtype, np.floating):
        dtype = np.float32
    vectors = np.stack(
        [vec.astype(dtype, copy=False) for _, _, _, vec in entries], axis=0
    )
    owner_type = np.array([ot for ot, _, _, _ in entries], dtype=np.uint8)
    owner_frame = np.array([of for _, of, _, _ in entries], dtype=np.int32)
    owner_idx = np.array([oi for _, _, oi, _ in entries], dtype=np.int32)

    _write_array_dataset(emb_grp, f"{prefix}_vectors", vectors)
    _write_array_dataset(emb_grp, f"{prefix}_owner_type", owner_type)
    _write_array_dataset(emb_grp, f"{prefix}_owner_frame", owner_frame)
    _write_array_dataset(emb_grp, f"{prefix}_owner_idx", owner_idx)


# =============================================================================
# Read Functions
# =============================================================================


def read_labels(
    filename: str | Path,
    video: Video | str | None = None,
) -> Labels:
    """Load SLEAP Analysis HDF5 file into a ``Labels`` object.

    Supports both legacy Analysis HDF5 files and full SLP 3.0 bridge files
    (including user vs. predicted instances, point states and occluded
    estimates, verified flags, negative frames, per-record metadata,
    identities, categories, centroids, bounding boxes, GeoJSON ROIs, binary
    masks with score maps, label images with objects and score maps, events,
    3D multi-camera sessions, embeddings, and pose-free projects).

    Args:
        filename: Path to Analysis HDF5 file.
        video: Video to associate with data. If None, uses ``video_path`` stored
            in the file. Can be a ``Video`` object or path string.

    Returns:
        ``Labels`` object reconstructed from the Analysis HDF5 file.

    Notes:
        The function automatically detects the axis ordering from stored
        ``dims`` attributes (falling back to the legacy ``transpose`` root
        attribute when absent) and handles all presets and custom orderings.

    See Also:
        write_labels: Save ``Labels`` to an Analysis HDF5 file.
    """
    filename = Path(filename)

    with h5py.File(filename, "r") as f:
        # -----------------------------------------------------------------
        # 1. File-level metadata & video
        # -----------------------------------------------------------------
        video_path = _read_scalar_str(f["video_path"]) if "video_path" in f else ""
        video_ind = int(f["video_ind"][()]) if "video_ind" in f else -1
        first_frame = int(f["first_frame"][()]) if "first_frame" in f else 0

        provenance: dict[str, Any] = {}
        if "provenance" in f:
            prov_str = _read_scalar_str(f["provenance"])
            if prov_str:
                try:
                    provenance = json.loads(prov_str)
                except Exception:
                    provenance = {}

        skeleton_name = _read_str_attr(f.attrs, "skeleton_name", "")
        skeleton_symmetries_raw = _read_str_attr(f.attrs, "skeleton_symmetries", "[]")
        try:
            skeleton_symmetries = json.loads(skeleton_symmetries_raw)
        except Exception:
            skeleton_symmetries = []

        video_backend_metadata_raw = _read_str_attr(
            f.attrs, "video_backend_metadata", "{}"
        )
        try:
            video_backend_metadata = json.loads(video_backend_metadata_raw)
        except Exception:
            video_backend_metadata = {}

        if video is None:
            resolved_video = Video(video_path)
            resolved_video.backend_metadata = video_backend_metadata
        elif isinstance(video, str):
            resolved_video = Video(video)
        else:
            resolved_video = video

        # -----------------------------------------------------------------
        # 2. Skeleton & Track / Identity / Category catalogs
        # -----------------------------------------------------------------
        node_names = _read_str_array(f["node_names"]) if "node_names" in f else []
        edge_names: list[tuple[str, str]] = []
        if "edge_names" in f and len(f["edge_names"]) > 0:
            raw_edges = f["edge_names"][:]
            if raw_edges.ndim == 2 and raw_edges.shape[1] >= 2:
                edge_names = [
                    (_decode_str(pair[0]), _decode_str(pair[1])) for pair in raw_edges
                ]

        skeleton: Skeleton | None = None
        if node_names:
            node_set = set(node_names)
            valid_edges = [
                (s, d) for s, d in edge_names if s in node_set and d in node_set
            ]
            skeleton = Skeleton(
                nodes=node_names,
                edges=valid_edges,
                name=skeleton_name if skeleton_name else None,
            )
            for node1_name, node2_name in skeleton_symmetries:
                try:
                    skeleton.add_symmetry(node1_name, node2_name)
                except (ValueError, KeyError):
                    pass

        track_names = _read_str_array(f["track_names"]) if "track_names" in f else []
        tracks: list[Track | None] = (
            [Track(name=name) for name in track_names] if track_names else []
        )

        # Identities catalog
        identities: list[Identity] = []
        if "identity_names" in f:
            id_names = _read_str_array(f["identity_names"])
            id_metas = (
                _read_str_array(f["identity_metadata"])
                if "identity_metadata" in f
                else [""] * len(id_names)
            )
            for name, meta_str in zip(id_names, id_metas):
                meta = json.loads(meta_str) if meta_str else {}
                identities.append(Identity(name=name, metadata=meta))

        # Categories catalog
        categories: list[Category] = []
        cat_by_name: dict[str, Category] = {}
        if "category_names" in f:
            cat_names = _read_str_array(f["category_names"])
            cat_metas = (
                _read_str_array(f["category_metadata"])
                if "category_metadata" in f
                else [""] * len(cat_names)
            )
            for name, meta_str in zip(cat_names, cat_metas):
                meta = json.loads(meta_str) if meta_str else {}
                cat = Category(name=name, metadata=meta)
                categories.append(cat)
                cat_by_name.setdefault(name, cat)

        # -----------------------------------------------------------------
        # 3. Determine stored axis ordering (for pose and 3D pose)
        # -----------------------------------------------------------------
        has_pose = "tracks" in f
        stored_order: dict[str, int]
        if has_pose:
            tracks_dims = _read_dims_attr(f["tracks"])
            if tracks_dims is not None and len(tracks_dims) == 4:
                stored_order = {dim: i for i, dim in enumerate(tracks_dims)}
            else:
                was_transposed = _read_bool_attr(f.attrs, "transpose", default=True)
                if was_transposed:
                    stored_order = PRESETS["matlab"]
                else:
                    stored_order = {"frame": 0, "node": 1, "xy": 2, "track": 3}
        else:
            preset_attr = _read_str_attr(f.attrs, "preset", "matlab")
            stored_order = PRESETS.get(preset_attr, PRESETS["matlab"])

        stored_order_3d = _renumber_order(stored_order, ("frame", "track", "node"))
        stored_order_2d = _renumber_order(stored_order, ("frame", "track"))

        # Frame containers keyed by video frame_idx
        lf_by_idx: dict[int, LabeledFrame] = {}

        def _get_or_create_lf(fidx: int) -> LabeledFrame:
            lf = lf_by_idx.get(fidx)
            if lf is None:
                lf = LabeledFrame(video=resolved_video, frame_idx=fidx)
                lf_by_idx[fidx] = lf
            return lf

        # Track pose instances by (video_frame_idx, track_slot) for cross-modality links
        slot_to_inst: dict[tuple[int, int], Instance] = {}

        # -----------------------------------------------------------------
        # 4. Pose Arrays
        # -----------------------------------------------------------------
        if has_pose:
            tracks_data = _transpose_dataset_to_canonical(f["tracks"], stored_order, 4)
            n_frames, n_tracks, n_nodes, _ = tracks_data.shape

            if skeleton is None:
                skeleton = Skeleton(nodes=[f"node_{i}" for i in range(n_nodes)])

            if "track_occupancy" in f:
                occupancy_data = _transpose_dataset_to_canonical(
                    f["track_occupancy"], _CANONICAL_ORDER_2D, 2
                )
            else:
                occupancy_data = None

            if "point_scores" in f:
                point_scores_data = _transpose_dataset_to_canonical(
                    f["point_scores"], stored_order_3d, 3
                )
            else:
                point_scores_data = np.full(
                    (n_frames, n_tracks, n_nodes), np.nan, dtype=np.float64
                )

            if "instance_scores" in f:
                instance_scores_data = _transpose_dataset_to_canonical(
                    f["instance_scores"], stored_order_2d, 2
                )
            else:
                instance_scores_data = np.full(
                    (n_frames, n_tracks), np.nan, dtype=np.float64
                )

            if "tracking_scores" in f:
                tracking_scores_data = _transpose_dataset_to_canonical(
                    f["tracking_scores"], stored_order_2d, 2
                )
            else:
                tracking_scores_data = np.full(
                    (n_frames, n_tracks), np.nan, dtype=np.float64
                )

            point_states_data = (
                _transpose_dataset_to_canonical(f["point_states"], stored_order_3d, 3)
                if "point_states" in f
                else None
            )
            point_labeled_data = (
                _transpose_dataset_to_canonical(f["point_labeled"], stored_order_3d, 3)
                if "point_labeled" in f
                else None
            )
            point_verified_data = (
                _transpose_dataset_to_canonical(f["point_verified"], stored_order_3d, 3)
                if "point_verified" in f
                else None
            )
            instance_is_predicted_data = (
                _transpose_dataset_to_canonical(
                    f["instance_is_predicted"], stored_order_2d, 2
                )
                if "instance_is_predicted" in f
                else None
            )

            inst_id_inds = (
                _transpose_dataset_to_canonical(
                    f["instance_identity_inds"], stored_order_2d, 2
                ).astype(np.int32)
                if "instance_identity_inds" in f
                else None
            )
            inst_id_scores = (
                _transpose_dataset_to_canonical(
                    f["instance_identity_scores"], stored_order_2d, 2
                ).astype(np.float64)
                if "instance_identity_scores" in f
                else None
            )
            inst_cat_inds = (
                _transpose_dataset_to_canonical(
                    f["instance_category_inds"], stored_order_2d, 2
                ).astype(np.int32)
                if "instance_category_inds" in f
                else None
            )
            inst_cat_scores = (
                _transpose_dataset_to_canonical(
                    f["instance_category_scores"], stored_order_2d, 2
                ).astype(np.float64)
                if "instance_category_scores" in f
                else None
            )

            instance_metadata_cols = _read_record_metadata_group(
                f, "instance_metadata", ndim=2, fallback_order_2d=stored_order_2d
            )

            for frame_i in range(n_frames):
                frame_idx = first_frame + frame_i
                frame_instances: list[Instance | PredictedInstance] = []
                for track_i in range(n_tracks):
                    points = tracks_data[frame_i, track_i, :, :]
                    has_finite = bool(np.any(~np.isnan(points)))
                    is_occupied = (
                        bool(occupancy_data[frame_i, track_i])
                        if occupancy_data is not None
                        else has_finite
                    )
                    if not has_finite and not is_occupied:
                        continue

                    # Reconstruct point flags
                    visible_flags: np.ndarray | None = None
                    labeled_flags: np.ndarray | None = None
                    verified_flags: np.ndarray | None = None

                    if point_states_data is not None:
                        states = point_states_data[frame_i, track_i, :]
                        finite = np.isfinite(points).all(axis=-1)
                        visible_flags = (states == PointState.VISIBLE) & finite
                        labeled_flags = (states != PointState.UNLABELED) | visible_flags
                    elif point_labeled_data is not None:
                        finite = np.isfinite(points).all(axis=-1)
                        visible_flags = finite
                        labeled_flags = (
                            point_labeled_data[frame_i, track_i, :].astype(bool)
                            | visible_flags
                        )

                    if point_verified_data is not None:
                        verified_flags = point_verified_data[
                            frame_i, track_i, :
                        ].astype(bool)

                    track_obj = tracks[track_i] if track_i < len(tracks) else None
                    tracking_score = float(tracking_scores_data[frame_i, track_i])
                    tracking_score_arg = (
                        None if np.isnan(tracking_score) else tracking_score
                    )

                    ident_obj: Identity | None = None
                    ident_score_arg: float | None = None
                    if inst_id_inds is not None:
                        id_i = int(inst_id_inds[frame_i, track_i])
                        if 0 <= id_i < len(identities):
                            ident_obj = identities[id_i]
                        if inst_id_scores is not None:
                            s = float(inst_id_scores[frame_i, track_i])
                            if not np.isnan(s):
                                ident_score_arg = s

                    cat_obj: Category | None = None
                    cat_score_arg: float | None = None
                    if inst_cat_inds is not None:
                        c_i = int(inst_cat_inds[frame_i, track_i])
                        if 0 <= c_i < len(categories):
                            cat_obj = categories[c_i]
                        if inst_cat_scores is not None:
                            s = float(inst_cat_scores[frame_i, track_i])
                            if not np.isnan(s):
                                cat_score_arg = s

                    # Default to PredictedInstance for legacy files lacking the flag
                    is_pred = (
                        bool(instance_is_predicted_data[frame_i, track_i])
                        if instance_is_predicted_data is not None
                        else True
                    )

                    if is_pred:
                        point_scores = point_scores_data[frame_i, track_i, :]
                        inst_score = float(instance_scores_data[frame_i, track_i])
                        inst: Instance = PredictedInstance.from_numpy(
                            points_data=points,
                            skeleton=skeleton,
                            point_scores=point_scores,
                            score=inst_score if not np.isnan(inst_score) else 0.0,
                            track=track_obj,
                            tracking_score=tracking_score_arg,
                            identity=ident_obj,
                            identity_score=ident_score_arg,
                            category=cat_obj,
                            category_score=cat_score_arg,
                            visible=visible_flags,
                            labeled=labeled_flags,
                            verified=verified_flags,
                        )
                    else:
                        inst = Instance.from_numpy(
                            points_data=points,
                            skeleton=skeleton,
                            track=track_obj,
                            tracking_score=tracking_score_arg,
                            identity=ident_obj,
                            identity_score=ident_score_arg,
                            category=cat_obj,
                            category_score=cat_score_arg,
                            visible=visible_flags,
                            labeled=labeled_flags,
                            verified=verified_flags,
                        )

                    for key, (kind, values, present) in instance_metadata_cols.items():
                        if present is None or present[frame_i, track_i]:
                            inst.metadata[key] = _convert_metadata_scalar(
                                values[frame_i, track_i], kind
                            )

                    frame_instances.append(inst)
                    slot_to_inst[(frame_idx, track_i)] = inst

                if frame_instances:
                    lf = _get_or_create_lf(frame_idx)
                    lf.instances.extend(frame_instances)

        # -----------------------------------------------------------------
        # 5. Frame-level negative flags & record metadata
        # -----------------------------------------------------------------
        if "frame_is_negative" in f:
            neg_arr = f["frame_is_negative"][:].astype(bool)
            for frame_i in np.flatnonzero(neg_arr).tolist():
                lf = _get_or_create_lf(first_frame + frame_i)
                lf.is_negative = True

        frame_metadata_cols = _read_record_metadata_group(f, "frame_metadata", ndim=1)
        for key, (kind, values, present) in frame_metadata_cols.items():
            n_md = len(values)
            indices = (
                range(n_md) if present is None else np.flatnonzero(present).tolist()
            )
            for frame_i in indices:
                lf = _get_or_create_lf(first_frame + frame_i)
                lf.metadata[key] = _convert_metadata_scalar(values[frame_i], kind)

        # -----------------------------------------------------------------
        # 6. Standalone Detection Groups
        # -----------------------------------------------------------------
        # Keep ordered per-modality lists so /embeddings can resolve row indices.
        loaded_centroids: list[Centroid] = []
        if "centroids" in f and isinstance(f["centroids"], h5py.Group):
            c_grp = f["centroids"]
            fidxs, is_preds, scores, common_rows = _read_common_detection_cols(
                c_grp,
                tracks=tracks,
                slot_to_inst=slot_to_inst,
                identities=identities,
                categories=categories,
                cat_by_name=cat_by_name,
            )
            xs = c_grp["x"][:].astype(np.float64)
            ys = c_grp["y"][:].astype(np.float64)
            zs = (
                c_grp["z"][:].astype(np.float64)
                if "z" in c_grp
                else np.full(len(xs), np.nan, dtype=np.float64)
            )
            for i in range(len(fidxs)):
                z_val = None if np.isnan(zs[i]) else float(zs[i])
                kwargs = dict(x=float(xs[i]), y=float(ys[i]), z=z_val, **common_rows[i])
                if is_preds[i]:
                    sc = float(scores[i])
                    c: Centroid = PredictedCentroid(
                        score=0.0 if np.isnan(sc) else sc, **kwargs
                    )
                else:
                    c = UserCentroid(**kwargs)
                loaded_centroids.append(c)
                if int(fidxs[i]) >= 0:
                    _get_or_create_lf(int(fidxs[i])).centroids.append(c)

        loaded_bboxes: list[BoundingBox] = []
        if "bboxes" in f and isinstance(f["bboxes"], h5py.Group):
            b_grp = f["bboxes"]
            fidxs, is_preds, scores, common_rows = _read_common_detection_cols(
                b_grp,
                tracks=tracks,
                slot_to_inst=slot_to_inst,
                identities=identities,
                categories=categories,
                cat_by_name=cat_by_name,
            )
            x1s = b_grp["x1"][:].astype(np.float64)
            y1s = b_grp["y1"][:].astype(np.float64)
            x2s = b_grp["x2"][:].astype(np.float64)
            y2s = b_grp["y2"][:].astype(np.float64)
            angles = (
                b_grp["angle"][:].astype(np.float64)
                if "angle" in b_grp
                else np.zeros(len(x1s), dtype=np.float64)
            )
            bbox_md_cols = _read_record_metadata_group(b_grp, "metadata", ndim=1)
            for i in range(len(fidxs)):
                md: dict[str, Any] = {}
                for key, (kind, values, present) in bbox_md_cols.items():
                    if present is None or present[i]:
                        md[key] = _convert_metadata_scalar(values[i], kind)
                kwargs = dict(
                    x1=float(x1s[i]),
                    y1=float(y1s[i]),
                    x2=float(x2s[i]),
                    y2=float(y2s[i]),
                    angle=float(angles[i]),
                    metadata=md,
                    **common_rows[i],
                )
                if is_preds[i]:
                    sc = float(scores[i])
                    b: BoundingBox = PredictedBoundingBox(
                        score=0.0 if np.isnan(sc) else sc, **kwargs
                    )
                else:
                    b = UserBoundingBox(**kwargs)
                loaded_bboxes.append(b)
                if int(fidxs[i]) >= 0:
                    _get_or_create_lf(int(fidxs[i])).bboxes.append(b)

        loaded_rois: list[ROI] = []
        static_rois: list[ROI] = []
        if "rois" in f and isinstance(f["rois"], h5py.Group):
            from shapely.geometry import shape

            r_grp = f["rois"]
            fidxs, is_preds, scores, common_rows = _read_common_detection_cols(
                r_grp,
                tracks=tracks,
                slot_to_inst=slot_to_inst,
                identities=identities,
                categories=categories,
                cat_by_name=cat_by_name,
            )
            geojsons = _read_str_array(r_grp["geojson"])
            for i in range(len(fidxs)):
                geom = shape(json.loads(geojsons[i]))
                fidx = int(fidxs[i])
                roi_video = (
                    resolved_video
                    if (fidx < 0 and (video_path or video_ind >= 0))
                    else None
                )
                kwargs = dict(geometry=geom, video=roi_video, **common_rows[i])
                if is_preds[i]:
                    sc = float(scores[i])
                    r: ROI = PredictedROI(score=0.0 if np.isnan(sc) else sc, **kwargs)
                else:
                    r = UserROI(**kwargs)
                loaded_rois.append(r)
                if fidx < 0:
                    static_rois.append(r)
                else:
                    _get_or_create_lf(fidx).rois.append(r)

        loaded_masks: list[SegmentationMask] = []
        if "masks" in f and isinstance(f["masks"], h5py.Group):
            m_grp = f["masks"]
            fidxs, is_preds, scores, common_rows = _read_common_detection_cols(
                m_grp,
                tracks=tracks,
                slot_to_inst=slot_to_inst,
                identities=identities,
                categories=categories,
                cat_by_name=cat_by_name,
            )
            n_masks = len(fidxs)
            mask_arrays = _read_raster_stack(m_grp["data"], n_masks)
            scale_x = (
                m_grp["scale_x"][:].astype(np.float64)
                if "scale_x" in m_grp
                else np.ones(n_masks)
            )
            scale_y = (
                m_grp["scale_y"][:].astype(np.float64)
                if "scale_y" in m_grp
                else np.ones(n_masks)
            )
            offset_x = (
                m_grp["offset_x"][:].astype(np.float64)
                if "offset_x" in m_grp
                else np.zeros(n_masks)
            )
            offset_y = (
                m_grp["offset_y"][:].astype(np.float64)
                if "offset_y" in m_grp
                else np.zeros(n_masks)
            )
            from_pred_inds = (
                m_grp["from_predicted"][:].astype(np.int32)
                if "from_predicted" in m_grp
                else np.full(n_masks, -1, dtype=np.int32)
            )

            for i in range(n_masks):
                kwargs = dict(
                    scale=(float(scale_x[i]), float(scale_y[i])),
                    offset=(float(offset_x[i]), float(offset_y[i])),
                    **common_rows[i],
                )
                bin_arr = mask_arrays[i].astype(bool)
                if is_preds[i]:
                    sc = float(scores[i])
                    m: SegmentationMask = PredictedSegmentationMask.from_numpy(
                        bin_arr, score=0.0 if np.isnan(sc) else sc, **kwargs
                    )
                else:
                    m = UserSegmentationMask.from_numpy(bin_arr, **kwargs)
                loaded_masks.append(m)
                if int(fidxs[i]) >= 0:
                    _get_or_create_lf(int(fidxs[i])).masks.append(m)

            # Second pass: wire from_predicted links
            for i, fp_idx in enumerate(from_pred_inds.tolist()):
                if (
                    0 <= fp_idx < n_masks
                    and isinstance(loaded_masks[i], UserSegmentationMask)
                    and isinstance(loaded_masks[fp_idx], PredictedSegmentationMask)
                ):
                    loaded_masks[i].from_predicted = loaded_masks[fp_idx]

            # Optional score maps
            if "score_maps" in m_grp and isinstance(m_grp["score_maps"], h5py.Group):
                sm_grp = m_grp["score_maps"]
                mask_idxs = sm_grp["mask_idx"][:].astype(np.int32)
                n_sm = len(mask_idxs)
                sm_arrays = _read_raster_stack(sm_grp["data"], n_sm)
                sm_sx = sm_grp["scale_x"][:].astype(np.float64)
                sm_sy = sm_grp["scale_y"][:].astype(np.float64)
                sm_ox = sm_grp["offset_x"][:].astype(np.float64)
                sm_oy = sm_grp["offset_y"][:].astype(np.float64)
                for j in range(n_sm):
                    mi = int(mask_idxs[j])
                    if 0 <= mi < n_masks and isinstance(
                        loaded_masks[mi], PredictedSegmentationMask
                    ):
                        pm = loaded_masks[mi]
                        pm.score_map = sm_arrays[j].astype(np.float32)
                        pm.score_map_scale = (float(sm_sx[j]), float(sm_sy[j]))
                        pm.score_map_offset = (float(sm_ox[j]), float(sm_oy[j]))

        if "label_images" in f and isinstance(f["label_images"], h5py.Group):
            li_grp = f["label_images"]
            li_fidxs = li_grp["frame_idx"][:].astype(np.int32)
            n_li = len(li_fidxs)
            li_arrays = _read_raster_stack(li_grp["data"], n_li)
            li_n_objects = (
                li_grp["n_objects"][:].astype(np.int32)
                if "n_objects" in li_grp
                else np.zeros(n_li, dtype=np.int32)
            )
            li_obj_starts = (
                li_grp["objects_start"][:].astype(np.int32)
                if "objects_start" in li_grp
                else np.zeros(n_li, dtype=np.int32)
            )
            li_is_preds = (
                li_grp["is_predicted"][:].astype(np.uint8)
                if "is_predicted" in li_grp
                else np.zeros(n_li, dtype=np.uint8)
            )
            li_scores = (
                li_grp["score"][:].astype(np.float64)
                if "score" in li_grp
                else np.full(n_li, np.nan)
            )
            li_sx = (
                li_grp["scale_x"][:].astype(np.float64)
                if "scale_x" in li_grp
                else np.ones(n_li)
            )
            li_sy = (
                li_grp["scale_y"][:].astype(np.float64)
                if "scale_y" in li_grp
                else np.ones(n_li)
            )
            li_ox = (
                li_grp["offset_x"][:].astype(np.float64)
                if "offset_x" in li_grp
                else np.zeros(n_li)
            )
            li_oy = (
                li_grp["offset_y"][:].astype(np.float64)
                if "offset_y" in li_grp
                else np.zeros(n_li)
            )
            li_sources = (
                _read_str_array(li_grp["source"]) if "source" in li_grp else [""] * n_li
            )

            obj_label_ids = np.empty(0, dtype=np.int32)
            obj_track_idxs = np.empty(0, dtype=np.int32)
            obj_inst_slots = np.empty(0, dtype=np.int32)
            obj_scores = np.empty(0, dtype=np.float64)
            obj_tscores = np.empty(0, dtype=np.float64)
            obj_names: list[str] = []
            obj_cats: list[str] = []
            if "objects" in li_grp and isinstance(li_grp["objects"], h5py.Group):
                o_grp = li_grp["objects"]
                if "label_id" in o_grp and len(o_grp["label_id"]) > 0:
                    obj_label_ids = o_grp["label_id"][:].astype(np.int32)
                    n_obj = len(obj_label_ids)
                    obj_track_idxs = (
                        o_grp["track_idx"][:].astype(np.int32)
                        if "track_idx" in o_grp
                        else np.full(n_obj, -1, dtype=np.int32)
                    )
                    obj_inst_slots = (
                        o_grp["instance_slot"][:].astype(np.int32)
                        if "instance_slot" in o_grp
                        else np.full(n_obj, -1, dtype=np.int32)
                    )
                    obj_scores = (
                        o_grp["score"][:].astype(np.float64)
                        if "score" in o_grp
                        else np.full(n_obj, np.nan)
                    )
                    obj_tscores = (
                        o_grp["tracking_score"][:].astype(np.float64)
                        if "tracking_score" in o_grp
                        else np.full(n_obj, np.nan)
                    )
                    obj_names = (
                        _read_str_array(o_grp["name"])
                        if "name" in o_grp
                        else [""] * n_obj
                    )
                    obj_cats = (
                        _read_str_array(o_grp["category"])
                        if "category" in o_grp
                        else [""] * n_obj
                    )

            loaded_lis: list[LabelImage] = []
            for i in range(n_li):
                fidx = int(li_fidxs[i])
                start_o = int(li_obj_starts[i])
                cnt_o = int(li_n_objects[i])
                objects: dict[int, LabelImage.Info] = {}
                for k in range(start_o, start_o + cnt_o):
                    if k >= len(obj_label_ids):
                        break
                    lid = int(obj_label_ids[k])
                    t_i = int(obj_track_idxs[k])
                    o_track = tracks[t_i] if 0 <= t_i < len(tracks) else None
                    slot = int(obj_inst_slots[k])
                    o_inst = (
                        slot_to_inst.get((fidx, slot))
                        if (fidx >= 0 and slot >= 0)
                        else None
                    )
                    o_sc = float(obj_scores[k])
                    o_tsc = float(obj_tscores[k])
                    objects[lid] = LabelImage.Info(
                        track=o_track,
                        tracking_score=None if np.isnan(o_tsc) else o_tsc,
                        category=obj_cats[k],
                        name=obj_names[k],
                        instance=o_inst,
                        score=None if np.isnan(o_sc) else o_sc,
                    )
                li_kwargs = dict(
                    data=li_arrays[i].astype(np.int32),
                    objects=objects,
                    source=li_sources[i],
                    scale=(float(li_sx[i]), float(li_sy[i])),
                    offset=(float(li_ox[i]), float(li_oy[i])),
                )
                if li_is_preds[i]:
                    sc = float(li_scores[i])
                    li: LabelImage = PredictedLabelImage(
                        score=0.0 if np.isnan(sc) else sc, **li_kwargs
                    )
                else:
                    li = UserLabelImage(**li_kwargs)
                loaded_lis.append(li)
                if fidx >= 0:
                    _get_or_create_lf(fidx).label_images.append(li)

            if "score_maps" in li_grp and isinstance(li_grp["score_maps"], h5py.Group):
                sm_grp = li_grp["score_maps"]
                li_idxs = sm_grp["li_idx"][:].astype(np.int32)
                n_sm = len(li_idxs)
                sm_arrays = _read_raster_stack(sm_grp["data"], n_sm)
                sm_sx = sm_grp["scale_x"][:].astype(np.float64)
                sm_sy = sm_grp["scale_y"][:].astype(np.float64)
                sm_ox = sm_grp["offset_x"][:].astype(np.float64)
                sm_oy = sm_grp["offset_y"][:].astype(np.float64)
                for j in range(n_sm):
                    lii = int(li_idxs[j])
                    if 0 <= lii < n_li and isinstance(
                        loaded_lis[lii], PredictedLabelImage
                    ):
                        pli = loaded_lis[lii]
                        pli.score_map = sm_arrays[j].astype(np.float32)
                        pli.score_map_scale = (float(sm_sx[j]), float(sm_sy[j]))
                        pli.score_map_offset = (float(sm_ox[j]), float(sm_oy[j]))

        # -----------------------------------------------------------------
        # 7. Event Types & Events
        # -----------------------------------------------------------------
        event_types: list[EventType] = []
        if "event_types" in f and isinstance(f["event_types"], h5py.Group):
            et_grp = f["event_types"]
            et_names = _read_str_array(et_grp["name"]) if "name" in et_grp else []
            et_descs = (
                _read_str_array(et_grp["description"])
                if "description" in et_grp
                else [""] * len(et_names)
            )
            et_metas = (
                _read_str_array(et_grp["metadata"])
                if "metadata" in et_grp
                else [""] * len(et_names)
            )
            for name, desc, meta_str in zip(et_names, et_descs, et_metas):
                meta = json.loads(meta_str) if meta_str else {}
                event_types.append(
                    EventType(name=name, description=desc, metadata=meta)
                )

        events: list[Event] = []
        if "events" in f and isinstance(f["events"], h5py.Group):
            ev_grp = f["events"]
            ev_starts = ev_grp["start_frame"][:].astype(np.int32)
            ev_ends = ev_grp["end_frame"][:].astype(np.int32)
            ev_type_idxs = ev_grp["type_idx"][:].astype(np.int32)
            n_ev = len(ev_starts)
            ev_subj_idxs = (
                ev_grp["subject_idx"][:].astype(np.int32)
                if "subject_idx" in ev_grp
                else np.full(n_ev, -1, dtype=np.int32)
            )
            ev_targ_idxs = (
                ev_grp["target_idx"][:].astype(np.int32)
                if "target_idx" in ev_grp
                else np.full(n_ev, -1, dtype=np.int32)
            )
            ev_subj_kinds = (
                ev_grp["subject_kind"][:].astype(np.int8)
                if "subject_kind" in ev_grp
                else np.zeros(n_ev, dtype=np.int8)
            )
            ev_targ_kinds = (
                ev_grp["target_kind"][:].astype(np.int8)
                if "target_kind" in ev_grp
                else np.zeros(n_ev, dtype=np.int8)
            )
            ev_is_preds = (
                ev_grp["is_predicted"][:].astype(np.uint8)
                if "is_predicted" in ev_grp
                else np.zeros(n_ev, dtype=np.uint8)
            )
            ev_scores_scalar = (
                ev_grp["score"][:].astype(np.float64)
                if "score" in ev_grp
                else np.full(n_ev, np.nan)
            )
            ev_names = (
                _read_str_array(ev_grp["name"]) if "name" in ev_grp else [""] * n_ev
            )
            ev_sources = (
                _read_str_array(ev_grp["source"]) if "source" in ev_grp else [""] * n_ev
            )
            ev_metas = (
                _read_str_array(ev_grp["metadata"])
                if "metadata" in ev_grp
                else [""] * n_ev
            )
            ev_flat_scores = (
                ev_grp["scores"][:].astype(np.float32) if "scores" in ev_grp else None
            )
            ev_score_offsets = (
                ev_grp["score_offsets"][:].astype(np.int32)
                if "score_offsets" in ev_grp
                else None
            )

            def _resolve_participant(
                kind_code: int, p_idx: int
            ) -> Track | Identity | None:
                if kind_code == _PARTICIPANT_TRACK and 0 <= p_idx < len(tracks):
                    return tracks[p_idx]
                if kind_code == _PARTICIPANT_IDENTITY and 0 <= p_idx < len(identities):
                    return identities[p_idx]
                return None

            for i in range(n_ev):
                et = event_types[int(ev_type_idxs[i])]
                subject = _resolve_participant(
                    int(ev_subj_kinds[i]), int(ev_subj_idxs[i])
                )
                target = _resolve_participant(
                    int(ev_targ_kinds[i]), int(ev_targ_idxs[i])
                )
                meta = json.loads(ev_metas[i]) if ev_metas[i] else {}
                ev_kwargs = dict(
                    type=et,
                    video=resolved_video,
                    start_frame=int(ev_starts[i]),
                    end_frame=int(ev_ends[i]),
                    subject=subject,
                    target=target,
                    name=ev_names[i],
                    source=ev_sources[i],
                    metadata=meta,
                )
                if ev_is_preds[i]:
                    sc_val = float(ev_scores_scalar[i])
                    trace: np.ndarray | None = None
                    if ev_flat_scores is not None and ev_score_offsets is not None:
                        s_start = int(ev_score_offsets[i])
                        s_end = int(ev_score_offsets[i + 1])
                        if s_end > s_start:
                            trace = ev_flat_scores[s_start:s_end].copy()
                    events.append(
                        PredictedEvent(
                            score=None if np.isnan(sc_val) else sc_val,
                            scores=trace,
                            **ev_kwargs,
                        )
                    )
                else:
                    events.append(UserEvent(**ev_kwargs))

        # -----------------------------------------------------------------
        # 8. Embeddings (re-ID & category vectors)
        # -----------------------------------------------------------------
        if "embeddings" in f and isinstance(f["embeddings"], h5py.Group):
            emb_grp = f["embeddings"]
            for prefix, attr_name in (
                ("identity", "identity_embedding"),
                ("category", "category_embedding"),
            ):
                vec_key = f"{prefix}_vectors"
                if vec_key not in emb_grp:
                    continue
                vectors = emb_grp[vec_key][:]
                owner_type = emb_grp[f"{prefix}_owner_type"][:].astype(np.uint8)
                owner_frame = emb_grp[f"{prefix}_owner_frame"][:].astype(np.int32)
                owner_idx = emb_grp[f"{prefix}_owner_idx"][:].astype(np.int32)
                for k in range(len(vectors)):
                    emb = Embedding(vector=vectors[k])
                    ot = int(owner_type[k])
                    of = int(owner_frame[k])
                    oi = int(owner_idx[k])
                    target_obj: Any = None
                    if ot == _OWNER_INSTANCE:
                        target_obj = slot_to_inst.get((of, oi))
                    elif ot == _OWNER_CENTROID and 0 <= oi < len(loaded_centroids):
                        target_obj = loaded_centroids[oi]
                    elif ot == _OWNER_MASK and 0 <= oi < len(loaded_masks):
                        target_obj = loaded_masks[oi]
                    elif ot == _OWNER_BBOX and 0 <= oi < len(loaded_bboxes):
                        target_obj = loaded_bboxes[oi]
                    elif ot == _OWNER_ROI and 0 <= oi < len(loaded_rois):
                        target_obj = loaded_rois[oi]
                    if target_obj is not None:
                        setattr(target_obj, attr_name, emb)

        # -----------------------------------------------------------------
        # 9. Cameras & 3D RecordingSession
        # -----------------------------------------------------------------
        sessions: list[RecordingSession] = []
        extra_videos: list[Video] = []
        if "cameras" in f and isinstance(f["cameras"], h5py.Group):
            cam_grp = f["cameras"]
            cam_names = (
                _read_str_array(cam_grp["camera_names"])
                if "camera_names" in cam_grp
                else []
            )
            cam_vpaths = (
                _read_str_array(cam_grp["video_paths"])
                if "video_paths" in cam_grp
                else [""] * len(cam_names)
            )
            cam_sizes = (
                cam_grp["size"][:].astype(np.int32)
                if "size" in cam_grp
                else np.zeros((len(cam_names), 2), dtype=np.int32)
            )
            cam_matrices = (
                cam_grp["matrix"][:].astype(np.float64)
                if "matrix" in cam_grp
                else np.repeat(np.eye(3)[None, :, :], len(cam_names), axis=0)
            )
            cam_dists = (
                cam_grp["distortions"][:].astype(np.float64)
                if "distortions" in cam_grp
                else np.zeros((len(cam_names), 5), dtype=np.float64)
            )
            cam_rots = (
                cam_grp["rotation"][:].astype(np.float64)
                if "rotation" in cam_grp
                else np.zeros((len(cam_names), 3), dtype=np.float64)
            )
            cam_trans = (
                cam_grp["translation"][:].astype(np.float64)
                if "translation" in cam_grp
                else np.zeros((len(cam_names), 3), dtype=np.float64)
            )
            cam_index = int(cam_grp.attrs.get("camera_index", -1))

            session_meta_raw = _read_str_attr(cam_grp.attrs, "session_metadata", "{}")
            try:
                session_meta_obj = json.loads(session_meta_raw)
            except Exception:
                session_meta_obj = {}
            sess_meta = session_meta_obj.get("session", {})
            calib_meta = session_meta_obj.get("calibration", {})

            cam_objs: list[Camera] = []
            for c_i in range(len(cam_names)):
                sz = (
                    (int(cam_sizes[c_i, 0]), int(cam_sizes[c_i, 1]))
                    if (cam_sizes[c_i, 0] > 0 or cam_sizes[c_i, 1] > 0)
                    else None
                )
                dist_vec = cam_dists[c_i].ravel()
                if len(dist_vec) < 5:
                    padded = np.zeros(5, dtype=np.float64)
                    padded[: len(dist_vec)] = dist_vec
                    dist_vec = padded
                elif len(dist_vec) > 5:
                    dist_vec = dist_vec[:5]
                cam_objs.append(
                    Camera(
                        name=cam_names[c_i] if cam_names[c_i] else None,
                        size=sz,
                        matrix=cam_matrices[c_i],
                        dist=dist_vec,
                        rvec=cam_rots[c_i],
                        tvec=cam_trans[c_i],
                    )
                )

            camera_group = CameraGroup(cameras=cam_objs, metadata=calib_meta)
            session = RecordingSession(camera_group=camera_group, metadata=sess_meta)

            exported_cam: Camera | None = None
            for c_i, cam in enumerate(cam_objs):
                if c_i == cam_index:
                    session.add_video(resolved_video, cam)
                    exported_cam = cam
                elif c_i < len(cam_vpaths) and cam_vpaths[c_i]:
                    other_vid = Video(cam_vpaths[c_i])
                    session.add_video(other_vid, cam)
                    extra_videos.append(other_vid)

            if "tracks_3d" in f:
                tracks_3d_data = _transpose_dataset_to_canonical(
                    f["tracks_3d"], stored_order, 4, xy_alias="xyz"
                )
                n_frames_3d, n_tracks_3d, n_nodes_3d, _ = tracks_3d_data.shape
                if skeleton is None:
                    skeleton = Skeleton(nodes=[f"node_{i}" for i in range(n_nodes_3d)])

                occ_3d_data = (
                    _transpose_dataset_to_canonical(
                        f["track_occupancy_3d"], _CANONICAL_ORDER_2D, 2
                    )
                    if "track_occupancy_3d" in f
                    else None
                )
                ps_3d_data = (
                    _transpose_dataset_to_canonical(
                        f["point_scores_3d"], stored_order_3d, 3
                    )
                    if "point_scores_3d" in f
                    else None
                )
                is_3d_data = (
                    _transpose_dataset_to_canonical(
                        f["instance_scores_3d"], stored_order_2d, 2
                    )
                    if "instance_scores_3d" in f
                    else np.full((n_frames_3d, n_tracks_3d), np.nan, dtype=np.float64)
                )
                pred_3d_data = (
                    _transpose_dataset_to_canonical(
                        f["instance_3d_is_predicted"], stored_order_2d, 2
                    )
                    if "instance_3d_is_predicted" in f
                    else None
                )
                tnames_3d = (
                    _read_str_array(f["track_names_3d"])
                    if "track_names_3d" in f
                    else []
                )
                id_inds_3d = (
                    f["identity_inds_3d"][:].astype(np.int32)
                    if "identity_inds_3d" in f
                    else np.full(n_tracks_3d, -1, dtype=np.int32)
                )

                for frame_i in range(n_frames_3d):
                    frame_idx = first_frame + frame_i
                    igs: list[InstanceGroup] = []
                    lf = lf_by_idx.get(frame_idx)

                    for t3 in range(n_tracks_3d):
                        pts3 = tracks_3d_data[frame_i, t3, :, :]
                        has_finite_3d = bool(np.any(~np.isnan(pts3)))
                        occ_3d = (
                            bool(occ_3d_data[frame_i, t3])
                            if occ_3d_data is not None
                            else has_finite_3d
                        )
                        if not has_finite_3d and not occ_3d:
                            continue

                        sc3 = float(is_3d_data[frame_i, t3])
                        sc3_arg = None if np.isnan(sc3) else sc3
                        is_pred_3d = (
                            bool(pred_3d_data[frame_i, t3])
                            if pred_3d_data is not None
                            else (ps_3d_data is not None)
                        )
                        if is_pred_3d:
                            ps3 = (
                                ps_3d_data[frame_i, t3, :].copy()
                                if ps_3d_data is not None
                                else None
                            )
                            inst3d: Instance3D = PredictedInstance3D(
                                points=pts3.copy(),
                                skeleton=skeleton,
                                score=sc3_arg,
                                point_scores=ps3,
                            )
                        else:
                            inst3d = Instance3D(
                                points=pts3.copy(),
                                skeleton=skeleton,
                                score=sc3_arg,
                            )

                        id_i = int(id_inds_3d[t3]) if t3 < len(id_inds_3d) else -1
                        ident3d = (
                            identities[id_i] if 0 <= id_i < len(identities) else None
                        )

                        # Link to exported camera's 2D instance in this frame if matched
                        inst_by_cam: dict[Camera, Instance] = {}
                        if exported_cam is not None and lf is not None:
                            matched_2d: Instance | None = None
                            if ident3d is not None:
                                for cand in lf.instances:
                                    if cand.identity is ident3d:
                                        matched_2d = cand
                                        break
                            if matched_2d is None and t3 < len(tnames_3d):
                                tname = tnames_3d[t3]
                                for cand in lf.instances:
                                    if (
                                        cand.track is not None
                                        and cand.track.name == tname
                                    ):
                                        matched_2d = cand
                                        break
                            if matched_2d is not None:
                                inst_by_cam[exported_cam] = matched_2d

                        igs.append(
                            InstanceGroup(
                                instance_by_camera=inst_by_cam,
                                score=sc3_arg,
                                instance_3d=inst3d,
                                identity=ident3d,
                            )
                        )

                    if igs:
                        lf_by_cam = (
                            {exported_cam: lf}
                            if (exported_cam is not None and lf is not None)
                            else {}
                        )
                        session.frame_groups[frame_idx] = FrameGroup(
                            frame_idx=frame_idx,
                            instance_groups=igs,
                            labeled_frame_by_camera=lf_by_cam,
                        )

            sessions.append(session)

    # -----------------------------------------------------------------
    # 10. Assemble Labels
    # -----------------------------------------------------------------
    labeled_frames = [lf_by_idx[idx] for idx in sorted(lf_by_idx)]

    videos_list: list[Video] = []
    if (
        video is not None
        or video_path
        or video_ind >= 0
        or labeled_frames
        or events
        or sessions
    ):
        videos_list.append(resolved_video)
    for ev_vid in extra_videos:
        if ev_vid not in videos_list:
            videos_list.append(ev_vid)

    labels = Labels(
        labeled_frames=labeled_frames,
        videos=videos_list,
        skeletons=[skeleton] if skeleton is not None else [],
        tracks=[t for t in tracks if t is not None],
        identities=identities,
        categories=categories,
        event_types=event_types,
        events=events,
        sessions=sessions,
        rois=static_rois,
        provenance=provenance,
    )

    labels.provenance["filename"] = str(filename)

    return labels


# =============================================================================
# Write Functions
# =============================================================================


def write_labels(
    labels: Labels,
    filename: str | Path,
    *,
    video: Video | int | None = None,
    labels_path: str | None = None,
    all_frames: bool = True,
    min_occupancy: float = 0.0,
    preset: str | None = None,
    frame_dim: int | None = None,
    track_dim: int | None = None,
    node_dim: int | None = None,
    xy_dim: int | None = None,
    save_metadata: bool = True,
    include_occluded: bool = False,
    save_embedding_vectors: bool = False,
    start_frame: int | None = None,
    end_frame: int | None = None,
    include_scores: bool = True,
) -> None:
    """Save ``Labels`` to SLEAP Analysis HDF5 file.

    Exports pose tracks plus all present SLP 3.0 modalities (point states,
    verified flags, negative frames, per-record metadata, identities,
    categories, centroids, bounding boxes, GeoJSON ROIs, binary masks, label
    images, events, 3D multi-camera sessions, and opt-in embeddings) using
    plain HDF5 datasets (no compound dtypes, RLE, or WKB).

    Args:
        labels: ``Labels`` to export.
        filename: Output file path.
        video: Video to export. If None, uses first video. Can be a ``Video``
            object or an integer index.
        labels_path: Source labels path (stored as metadata).
        all_frames: Include all frames from 0 to the end of the video (when
            ``start_frame`` is not specified). Default True.
        min_occupancy: Minimum track occupancy ratio (0-1) to keep.
            0 = keep all non-empty tracks (SLEAP default).
            0.5 = keep tracks with >=50% occupancy.
        preset: Axis ordering preset. Options:

            - ``"matlab"`` (default): SLEAP-compatible ordering for MATLAB.
              tracks shape: ``(n_tracks, 2, n_nodes, n_frames)``
            - ``"standard"``: Intuitive Python ordering.
              tracks shape: ``(n_frames, n_tracks, n_nodes, 2)``

            Mutually exclusive with explicit dimension parameters.

        frame_dim: Position of the frame dimension (0-3). Mutually exclusive
            with ``preset``.
        track_dim: Position of the track dimension (0-3). Mutually exclusive
            with ``preset``.
        node_dim: Position of the node dimension (0-3). Mutually exclusive
            with ``preset``.
        xy_dim: Position of the xy dimension (0-3). Mutually exclusive
            with ``preset``.
        save_metadata: Store extended metadata for full round-trip.
            Default True. Includes skeleton symmetries and video backend metadata.
        include_occluded: If False (default), ``tracks`` holds ``NaN`` for all
            non-visible points (exact backwards compatibility). If True,
            ``PointState.OCCLUDED`` points keep their estimated ``(x, y)``
            coordinates in ``tracks`` (``ABSENT`` and ``UNLABELED`` stay ``NaN``).
        save_embedding_vectors: Opt-in flag (matching ``save_slp``). When True,
            writes ``/embeddings`` with appearance vectors for any exported
            detections carrying ``identity_embedding`` or ``category_embedding``.
            Default False.
        start_frame: Inclusive start frame index. If set, overrides
            ``all_frames`` start.
        end_frame: Exclusive end frame index.
        include_scores: When False, omit ``point_scores``, ``instance_scores``,
            ``tracking_scores``, ``point_scores_3d``, and ``instance_scores_3d``.
            Default True.

    Raises:
        ValueError: If axis parameters are invalid, the frame range is empty,
            or the selected video has no labeled frames or annotations to export.

    See Also:
        read_labels: Load ``Labels`` from an Analysis HDF5 file.
    """
    filename = Path(filename)

    # Resolve axis ordering
    axis_order, preset_name = _get_axis_order(
        preset, frame_dim, track_dim, node_dim, xy_dim
    )

    # Resolve video
    resolved_video: Video | None
    if video is None:
        resolved_video = labels.videos[0] if labels.videos else None
    elif isinstance(video, int):
        resolved_video = labels.videos[video]
    else:
        resolved_video = video

    # Gather labeled frames, static annotations, events, and session for this video.
    lfs = labels.find(resolved_video) if resolved_video is not None else []
    static_rois = [
        r for r in labels.static_rois if r.video is None or r.video == resolved_video
    ]
    video_events = [
        e for e in labels.events if e.video is None or e.video == resolved_video
    ]
    session: RecordingSession | None = None
    if resolved_video is not None:
        for s in labels.sessions:
            if s.get_camera(resolved_video) is not None:
                session = s
                break

    if not (lfs or static_rois or video_events or session is not None):
        vname = (
            _redact_names(resolved_video.filename) if resolved_video is not None else ""
        )
        raise ValueError(f"No labeled frames in video: {vname}")

    # Resolve frame range [first_frame, last_frame] (inclusive)
    frame_idx_set = {lf.frame_idx for lf in lfs}
    if session is not None:
        frame_idx_set.update(session.frame_groups.keys())
    sorted_frame_idxs = sorted(frame_idx_set)

    if start_frame is not None:
        if start_frame < 0:
            raise ValueError(f"start_frame must be >= 0, got {start_frame}.")
        first_frame = int(start_frame)
    elif all_frames:
        first_frame = 0
    elif sorted_frame_idxs:
        if end_frame is not None:
            in_range = [idx for idx in sorted_frame_idxs if idx < end_frame]
            first_frame = in_range[0] if in_range else sorted_frame_idxs[0]
        else:
            first_frame = sorted_frame_idxs[0]
    else:
        first_frame = 0

    if end_frame is not None:
        last_frame = int(end_frame) - 1
    else:
        video_length = len(resolved_video) if resolved_video is not None else 0
        if sorted_frame_idxs:
            last_frame = sorted_frame_idxs[-1]
        elif video_length > 0:
            last_frame = video_length - 1
        else:
            last_frame = first_frame
        if video_length > 0:
            last_frame = max(last_frame, video_length - 1)

    if last_frame < first_frame:
        raise ValueError(
            f"Empty frame range: start_frame={first_frame}, end_frame={last_frame + 1}."
        )

    n_frames = last_frame - first_frame + 1

    # Filter frames and events to [first_frame, last_frame]
    lfs_in_range = [lf for lf in lfs if first_frame <= lf.frame_idx <= last_frame]
    lf_map = {lf.frame_idx: lf for lf in lfs_in_range}

    if start_frame is not None or end_frame is not None:
        exported_events = [
            ev
            for ev in video_events
            if (end_frame is None or ev.start_frame < end_frame)
            and (start_frame is None or ev.end_frame >= start_frame)
        ]
    else:
        exported_events = list(video_events)

    # Pose detection: build pose arrays only when pose instances exist in range.
    has_pose = any(len(lf.instances) > 0 for lf in lfs_in_range)
    pose: _AnalysisPoseData | None = None
    if has_pose:
        assert resolved_video is not None
        pose = _build_analysis_pose_data(
            labels,
            video=resolved_video,
            all_frames=all_frames,
            min_occupancy=min_occupancy,
            include_occluded=include_occluded,
            start_frame=first_frame,
            end_frame=last_frame + 1,
        )

    # Collect exported standalone detections (ordered by frame_idx).
    ordered_lfs = [lf_map[idx] for idx in sorted(lf_map)]
    exported_centroids: list[tuple[int, Centroid]] = [
        (lf.frame_idx, c) for lf in ordered_lfs for c in lf.centroids
    ]
    exported_bboxes: list[tuple[int, BoundingBox]] = [
        (lf.frame_idx, b) for lf in ordered_lfs for b in lf.bboxes
    ]
    exported_rois: list[tuple[int, ROI]] = [(-1, r) for r in static_rois] + [
        (lf.frame_idx, r) for lf in ordered_lfs for r in lf.rois
    ]
    exported_masks: list[tuple[int, SegmentationMask]] = [
        (lf.frame_idx, m) for lf in ordered_lfs for m in lf.masks
    ]
    exported_label_images: list[tuple[int, LabelImage]] = [
        (lf.frame_idx, li) for lf in ordered_lfs for li in lf.label_images
    ]

    # Build unified Track catalog: pose tracks first (matching pose track axis),
    # followed by any additional tracks referenced by standalone modalities/events.
    exported_track_names: list[str] = []
    track_to_idx: dict[int, int] = {}
    if pose is not None:
        exported_track_names = list(pose.track_names)
        for i, t in enumerate(pose.tracks):
            if t is not None:
                track_to_idx[id(t)] = i

    def _register_track(t: Track | None) -> None:
        if t is not None and id(t) not in track_to_idx:
            track_to_idx[id(t)] = len(exported_track_names)
            exported_track_names.append(t.name)

    for _, ann in (
        *exported_centroids,
        *exported_bboxes,
        *exported_rois,
        *exported_masks,
    ):
        _register_track(ann.track)
    for _, li in exported_label_images:
        for lid in sorted(li.objects):
            _register_track(li.objects[lid].track)
    for ev in exported_events:
        if isinstance(ev.subject, Track):
            _register_track(ev.subject)
        if isinstance(ev.target, Track):
            _register_track(ev.target)

    # Build Identity and Category catalogs (from labels + all exported items).
    exported_identities: list[Identity] = list(labels.identities)
    id_to_idx: dict[int, int] = {
        id(obj): i for i, obj in enumerate(exported_identities)
    }

    def _register_identity(obj: Identity | None) -> None:
        if obj is not None and id(obj) not in id_to_idx:
            id_to_idx[id(obj)] = len(exported_identities)
            exported_identities.append(obj)

    exported_categories: list[Category] = list(labels.categories)
    cat_to_idx: dict[int, int] = {
        id(obj): i for i, obj in enumerate(exported_categories)
    }

    def _register_category(obj: Category | None) -> None:
        if obj is not None and id(obj) not in cat_to_idx:
            cat_to_idx[id(obj)] = len(exported_categories)
            exported_categories.append(obj)

    if pose is not None:
        for inst in pose.slot_instances.values():
            _register_identity(inst.identity)
            _register_category(inst.category)
    for _, ann in (
        *exported_centroids,
        *exported_bboxes,
        *exported_rois,
        *exported_masks,
    ):
        _register_identity(ann.identity)
        _register_category(ann.category)
    for ev in exported_events:
        if isinstance(ev.subject, Identity):
            _register_identity(ev.subject)
        if isinstance(ev.target, Identity):
            _register_identity(ev.target)
    if session is not None:
        for fidx, fg in session.frame_groups.items():
            if first_frame <= fidx <= last_frame:
                for ig in fg.instance_groups:
                    _register_identity(ig.identity)
                    _register_category(ig.category)

    # Build EventType catalog
    exported_event_types: list[EventType] = list(labels.event_types)
    et_to_idx: dict[int, int] = {id(et): i for i, et in enumerate(exported_event_types)}
    et_name_to_idx: dict[str, int] = {
        et.name: i for i, et in enumerate(exported_event_types)
    }
    for ev in exported_events:
        if id(ev.type) not in et_to_idx:
            existing = et_name_to_idx.get(ev.type.name)
            if existing is not None:
                et_to_idx[id(ev.type)] = existing
            else:
                idx = len(exported_event_types)
                exported_event_types.append(ev.type)
                et_to_idx[id(ev.type)] = idx
                et_name_to_idx[ev.type.name] = idx

    # Compute target axis orders and transpose axes
    target_order_3d = _renumber_order(axis_order, ("frame", "track", "node"))
    target_order_2d = _renumber_order(axis_order, ("frame", "track"))
    # Preserve SLEAP's (frame, track) quirk for track_occupancy in matlab preset.
    target_order_occupancy = (
        {"frame": 0, "track": 1} if preset_name == "matlab" else target_order_2d
    )

    axes_4d = _get_transpose_axes(_CANONICAL_ORDER_4D, axis_order, 4)
    axes_3d = _get_transpose_axes(_CANONICAL_ORDER_3D, target_order_3d, 3)
    axes_2d = _get_transpose_axes(_CANONICAL_ORDER_2D, target_order_2d, 2)
    axes_occupancy = _get_transpose_axes(_CANONICAL_ORDER_2D, target_order_occupancy, 2)

    dims_4d = _get_dims_tuple(axis_order, 4)
    dims_3d = _get_dims_tuple(target_order_3d, 3)
    dims_2d = _get_dims_tuple(target_order_2d, 2)
    dims_occupancy = _get_dims_tuple(target_order_occupancy, 2)

    # Resolve skeleton (None for skeleton-less pose-free projects)
    skeleton: Skeleton | None = labels.skeletons[0] if labels.skeletons else None
    if skeleton is None and pose is not None:
        for inst in pose.slot_instances.values():
            skeleton = inst.skeleton
            break

    # Pre-validate record metadata before opening/creating the output file so a
    # mixed-type metadata error never leaves a half-written file behind.
    frame_slot_records = [
        ((fidx - first_frame,), lf) for fidx, lf in sorted(lf_map.items())
    ]
    frame_md_cols = _build_grid_metadata((n_frames,), frame_slot_records, "frames")

    instance_md_cols: dict[str, tuple[str, np.ndarray, np.ndarray | None]] = {}
    if pose is not None:
        inst_slot_records = [
            ((fi, ti), inst) for (fi, ti), inst in pose.slot_instances.items()
        ]
        instance_md_cols = _build_grid_metadata(
            pose.occupancy.shape, inst_slot_records, "instances"
        )
        point_md_keys = sorted(
            {k for inst in pose.slot_instances.values() for k in inst.point_metadata}
        )
        if point_md_keys:
            warnings.warn(
                "Point metadata can't be stored in analysis HDF5 files and was not "
                f"saved (keys: {', '.join(point_md_keys)}).",
                stacklevel=2,
            )

    bbox_md_cols: dict[str, tuple[str, np.ndarray, np.ndarray | None]] = {}
    if exported_bboxes:
        bbox_slot_records = [((i,), b) for i, (_, b) in enumerate(exported_bboxes)]
        bbox_md_cols = _build_grid_metadata(
            (len(exported_bboxes),), bbox_slot_records, "bboxes"
        )

    instance_to_slot = pose.instance_to_slot if pose is not None else {}

    # Write HDF5 file
    with h5py.File(filename, "w") as f:
        # -----------------------------------------------------------------
        # 1. Pose datasets (omitted cleanly for pose-free projects)
        # -----------------------------------------------------------------
        if pose is not None:
            tracks_ds = _write_array_dataset(
                f,
                "tracks",
                np.transpose(pose.locations, axes_4d),
                dim_names=dims_4d,
            )
            tracks_ds.attrs["include_occluded"] = bool(include_occluded)

            _write_array_dataset(
                f,
                "track_occupancy",
                np.transpose(pose.occupancy, axes_occupancy),
                dim_names=dims_occupancy,
            )

            if include_scores:
                _write_array_dataset(
                    f,
                    "point_scores",
                    np.transpose(pose.point_scores, axes_3d),
                    dim_names=dims_3d,
                )

            ps_ds = _write_array_dataset(
                f,
                "point_states",
                np.transpose(pose.point_states, axes_3d),
                dim_names=dims_3d,
            )
            ps_ds.attrs["state_names"] = json.dumps(_POINT_STATE_NAMES)

            _write_array_dataset(
                f,
                "point_labeled",
                np.transpose(pose.point_labeled, axes_3d),
                dim_names=dims_3d,
            )

            if np.any(pose.point_verified):
                _write_array_dataset(
                    f,
                    "point_verified",
                    np.transpose(pose.point_verified, axes_3d),
                    dim_names=dims_3d,
                )

            if include_scores:
                _write_array_dataset(
                    f,
                    "instance_scores",
                    np.transpose(pose.instance_scores, axes_2d),
                    dim_names=dims_2d,
                )
                _write_array_dataset(
                    f,
                    "tracking_scores",
                    np.transpose(pose.tracking_scores, axes_2d),
                    dim_names=dims_2d,
                )

            _write_array_dataset(
                f,
                "instance_is_predicted",
                np.transpose(pose.instance_is_predicted, axes_2d),
                dim_names=dims_2d,
            )

            # Pose-aligned identity & category dense 2D arrays (presence-guarded)
            has_pose_ident = any(
                inst.identity is not None for inst in pose.slot_instances.values()
            )
            if has_pose_ident:
                id_inds = np.full(pose.occupancy.shape, -1, dtype=np.int32)
                id_scores = np.full(pose.occupancy.shape, np.nan, dtype=np.float64)
                for (fi, ti), inst in pose.slot_instances.items():
                    if inst.identity is not None:
                        id_inds[fi, ti] = id_to_idx[id(inst.identity)]
                        if inst.identity_score is not None:
                            id_scores[fi, ti] = float(inst.identity_score)
                _write_array_dataset(
                    f,
                    "instance_identity_inds",
                    np.transpose(id_inds, axes_2d),
                    dim_names=dims_2d,
                )
                _write_array_dataset(
                    f,
                    "instance_identity_scores",
                    np.transpose(id_scores, axes_2d),
                    dim_names=dims_2d,
                )

            has_pose_cat = any(
                inst.category is not None for inst in pose.slot_instances.values()
            )
            if has_pose_cat:
                cat_inds = np.full(pose.occupancy.shape, -1, dtype=np.int32)
                cat_scores = np.full(pose.occupancy.shape, np.nan, dtype=np.float64)
                for (fi, ti), inst in pose.slot_instances.items():
                    if inst.category is not None:
                        cat_inds[fi, ti] = cat_to_idx[id(inst.category)]
                        if inst.category_score is not None:
                            cat_scores[fi, ti] = float(inst.category_score)
                _write_array_dataset(
                    f,
                    "instance_category_inds",
                    np.transpose(cat_inds, axes_2d),
                    dim_names=dims_2d,
                )
                _write_array_dataset(
                    f,
                    "instance_category_scores",
                    np.transpose(cat_scores, axes_2d),
                    dim_names=dims_2d,
                )

            # Per-instance record metadata
            _write_record_metadata_group(
                f,
                "instance_metadata",
                instance_md_cols,
                dim_names=dims_2d,
                transpose_axes=axes_2d,
            )

        # -----------------------------------------------------------------
        # 2. Track names & Skeleton datasets
        # -----------------------------------------------------------------
        if pose is not None or exported_track_names:
            _write_vlen_str_dataset(f, "track_names", exported_track_names)

        if skeleton is not None:
            node_names = [node.name for node in skeleton.nodes]
            edge_names = [(e.source.name, e.destination.name) for e in skeleton.edges]
            edge_inds = skeleton.edge_inds

            _write_vlen_str_dataset(f, "node_names", node_names)
            edge_names_arr = np.empty((len(edge_names), 2), dtype=object)
            for i, (s, d) in enumerate(edge_names):
                edge_names_arr[i, 0] = s
                edge_names_arr[i, 1] = d
            _write_vlen_str_dataset(f, "edge_names", edge_names_arr)
            edge_inds_arr = (
                np.array(edge_inds, dtype=np.int32).reshape(-1, 2)
                if edge_inds
                else np.empty((0, 2), dtype=np.int32)
            )
            _write_array_dataset(f, "edge_inds", edge_inds_arr)

        # -----------------------------------------------------------------
        # 3. Frame-level negative flags & record metadata
        # -----------------------------------------------------------------
        if any(lf.is_negative for lf in lf_map.values()):
            frame_neg = np.zeros(n_frames, dtype=np.uint8)
            for fidx, lf in lf_map.items():
                if lf.is_negative:
                    frame_neg[fidx - first_frame] = 1
            _write_array_dataset(f, "frame_is_negative", frame_neg, dim_names=["frame"])

        _write_record_metadata_group(
            f, "frame_metadata", frame_md_cols, dim_names=["frame"]
        )

        # -----------------------------------------------------------------
        # 4. Top-level Identity & Category catalogs (presence-guarded)
        # -----------------------------------------------------------------
        if exported_identities:
            _write_vlen_str_dataset(
                f, "identity_names", [ident.name for ident in exported_identities]
            )
            if any(ident.metadata for ident in exported_identities):
                _write_vlen_str_dataset(
                    f,
                    "identity_metadata",
                    [json.dumps(ident.metadata) for ident in exported_identities],
                )

        if exported_categories:
            _write_vlen_str_dataset(
                f, "category_names", [cat.name for cat in exported_categories]
            )
            if any(cat.metadata for cat in exported_categories):
                _write_vlen_str_dataset(
                    f,
                    "category_metadata",
                    [json.dumps(cat.metadata) for cat in exported_categories],
                )

        # -----------------------------------------------------------------
        # 5. Standalone Detection Groups (all presence-guarded)
        # -----------------------------------------------------------------
        if exported_centroids:
            c_grp = f.create_group("centroids")
            _write_array_dataset(
                c_grp,
                "x",
                np.array([c.x for _, c in exported_centroids], dtype=np.float64),
            )
            _write_array_dataset(
                c_grp,
                "y",
                np.array([c.y for _, c in exported_centroids], dtype=np.float64),
            )
            _write_array_dataset(
                c_grp,
                "z",
                np.array(
                    [
                        np.nan if c.z is None else float(c.z)
                        for _, c in exported_centroids
                    ],
                    dtype=np.float64,
                ),
            )
            _write_common_detection_cols(
                c_grp,
                exported_centroids,
                track_to_idx=track_to_idx,
                instance_to_slot=instance_to_slot,
                id_to_idx=id_to_idx,
                cat_to_idx=cat_to_idx,
            )

        if exported_bboxes:
            b_grp = f.create_group("bboxes")
            _write_array_dataset(
                b_grp,
                "x1",
                np.array([b.x1 for _, b in exported_bboxes], dtype=np.float64),
            )
            _write_array_dataset(
                b_grp,
                "y1",
                np.array([b.y1 for _, b in exported_bboxes], dtype=np.float64),
            )
            _write_array_dataset(
                b_grp,
                "x2",
                np.array([b.x2 for _, b in exported_bboxes], dtype=np.float64),
            )
            _write_array_dataset(
                b_grp,
                "y2",
                np.array([b.y2 for _, b in exported_bboxes], dtype=np.float64),
            )
            _write_array_dataset(
                b_grp,
                "angle",
                np.array([b.angle for _, b in exported_bboxes], dtype=np.float64),
            )
            _write_common_detection_cols(
                b_grp,
                exported_bboxes,
                track_to_idx=track_to_idx,
                instance_to_slot=instance_to_slot,
                id_to_idx=id_to_idx,
                cat_to_idx=cat_to_idx,
            )
            _write_record_metadata_group(b_grp, "metadata", bbox_md_cols)

        if exported_rois:
            from shapely.geometry import mapping

            r_grp = f.create_group("rois")
            _write_vlen_str_dataset(
                r_grp,
                "geojson",
                [json.dumps(mapping(r.geometry)) for _, r in exported_rois],
            )
            _write_common_detection_cols(
                r_grp,
                exported_rois,
                track_to_idx=track_to_idx,
                instance_to_slot=instance_to_slot,
                id_to_idx=id_to_idx,
                cat_to_idx=cat_to_idx,
            )

        if exported_masks:
            m_grp = f.create_group("masks")
            mask_id_to_row = {id(m): i for i, (_, m) in enumerate(exported_masks)}
            _write_raster_stack(
                m_grp,
                "data",
                [m.data.astype(np.uint8) for _, m in exported_masks],
                dtype=np.uint8,
                item_dim_name="mask",
            )
            _write_array_dataset(
                m_grp,
                "height",
                np.array([m.height for _, m in exported_masks], dtype=np.int32),
            )
            _write_array_dataset(
                m_grp,
                "width",
                np.array([m.width for _, m in exported_masks], dtype=np.int32),
            )
            from_pred_arr = np.full(len(exported_masks), -1, dtype=np.int32)
            for i, (_, m) in enumerate(exported_masks):
                if isinstance(m, UserSegmentationMask) and m.from_predicted is not None:
                    from_pred_arr[i] = mask_id_to_row.get(id(m.from_predicted), -1)
            _write_array_dataset(m_grp, "from_predicted", from_pred_arr)
            _write_array_dataset(
                m_grp,
                "scale_x",
                np.array([m.scale[0] for _, m in exported_masks], dtype=np.float64),
            )
            _write_array_dataset(
                m_grp,
                "scale_y",
                np.array([m.scale[1] for _, m in exported_masks], dtype=np.float64),
            )
            _write_array_dataset(
                m_grp,
                "offset_x",
                np.array([m.offset[0] for _, m in exported_masks], dtype=np.float64),
            )
            _write_array_dataset(
                m_grp,
                "offset_y",
                np.array([m.offset[1] for _, m in exported_masks], dtype=np.float64),
            )
            _write_common_detection_cols(
                m_grp,
                exported_masks,
                track_to_idx=track_to_idx,
                instance_to_slot=instance_to_slot,
                id_to_idx=id_to_idx,
                cat_to_idx=cat_to_idx,
            )

            # Optional mask score maps
            mask_score_maps: list[
                tuple[int, np.ndarray, tuple[float, float], tuple[float, float]]
            ] = []
            for i, (_, m) in enumerate(exported_masks):
                if isinstance(m, PredictedSegmentationMask) and m.score_map is not None:
                    mask_score_maps.append(
                        (i, m.score_map, m.score_map_scale, m.score_map_offset)
                    )
            if mask_score_maps:
                sm_grp = m_grp.create_group("score_maps")
                _write_array_dataset(
                    sm_grp,
                    "mask_idx",
                    np.array([x[0] for x in mask_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "height",
                    np.array([x[1].shape[0] for x in mask_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "width",
                    np.array([x[1].shape[1] for x in mask_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "scale_x",
                    np.array([x[2][0] for x in mask_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "scale_y",
                    np.array([x[2][1] for x in mask_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "offset_x",
                    np.array([x[3][0] for x in mask_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "offset_y",
                    np.array([x[3][1] for x in mask_score_maps], dtype=np.float64),
                )
                _write_raster_stack(
                    sm_grp,
                    "data",
                    [x[1] for x in mask_score_maps],
                    dtype=np.float32,
                    item_dim_name="score_map",
                )

        if exported_label_images:
            li_grp = f.create_group("label_images")
            _write_raster_stack(
                li_grp,
                "data",
                [li.data for _, li in exported_label_images],
                dtype=np.int32,
                item_dim_name="label_image",
            )
            n_li = len(exported_label_images)
            li_frame_idx = np.empty(n_li, dtype=np.int32)
            li_height = np.empty(n_li, dtype=np.int32)
            li_width = np.empty(n_li, dtype=np.int32)
            li_n_objects = np.empty(n_li, dtype=np.int32)
            li_objects_start = np.empty(n_li, dtype=np.int32)
            li_is_pred = np.zeros(n_li, dtype=np.uint8)
            li_score = np.full(n_li, np.nan, dtype=np.float64)
            li_scale_x = np.empty(n_li, dtype=np.float64)
            li_scale_y = np.empty(n_li, dtype=np.float64)
            li_offset_x = np.empty(n_li, dtype=np.float64)
            li_offset_y = np.empty(n_li, dtype=np.float64)
            li_sources: list[str] = []

            obj_label_ids: list[int] = []
            obj_track_idxs: list[int] = []
            obj_inst_slots: list[int] = []
            obj_scores: list[float] = []
            obj_tscores: list[float] = []
            obj_names: list[str] = []
            obj_cats: list[str] = []
            li_score_maps: list[
                tuple[int, np.ndarray, tuple[float, float], tuple[float, float]]
            ] = []

            for i, (fidx, li) in enumerate(exported_label_images):
                li_frame_idx[i] = fidx
                li_height[i] = li.height
                li_width[i] = li.width
                li_objects_start[i] = len(obj_label_ids)
                sorted_lids = sorted(li.objects.keys())
                li_n_objects[i] = len(sorted_lids)
                if li.is_predicted:
                    li_is_pred[i] = 1
                    if isinstance(li, PredictedLabelImage):
                        li_score[i] = float(li.score)
                        if li.score_map is not None:
                            li_score_maps.append(
                                (
                                    i,
                                    li.score_map,
                                    li.score_map_scale,
                                    li.score_map_offset,
                                )
                            )
                li_scale_x[i] = li.scale[0]
                li_scale_y[i] = li.scale[1]
                li_offset_x[i] = li.offset[0]
                li_offset_y[i] = li.offset[1]
                li_sources.append(li.source or "")

                for lid in sorted_lids:
                    info = li.objects[lid]
                    obj_label_ids.append(int(lid))
                    obj_track_idxs.append(
                        track_to_idx.get(id(info.track), -1)
                        if info.track is not None
                        else -1
                    )
                    slot_val = -1
                    if info.instance is not None:
                        s_info = instance_to_slot.get(id(info.instance))
                        if s_info is not None and s_info[0] == fidx:
                            slot_val = s_info[1]
                    obj_inst_slots.append(slot_val)
                    obj_scores.append(
                        np.nan if info.score is None else float(info.score)
                    )
                    obj_tscores.append(
                        np.nan
                        if info.tracking_score is None
                        else float(info.tracking_score)
                    )
                    obj_names.append(info.name or "")
                    obj_cats.append(info.category or "")

            _write_array_dataset(li_grp, "frame_idx", li_frame_idx)
            _write_array_dataset(li_grp, "height", li_height)
            _write_array_dataset(li_grp, "width", li_width)
            _write_array_dataset(li_grp, "n_objects", li_n_objects)
            _write_array_dataset(li_grp, "objects_start", li_objects_start)
            _write_array_dataset(li_grp, "is_predicted", li_is_pred)
            _write_array_dataset(li_grp, "score", li_score)
            _write_array_dataset(li_grp, "scale_x", li_scale_x)
            _write_array_dataset(li_grp, "scale_y", li_scale_y)
            _write_array_dataset(li_grp, "offset_x", li_offset_x)
            _write_array_dataset(li_grp, "offset_y", li_offset_y)
            _write_vlen_str_dataset(li_grp, "source", li_sources)

            o_grp = li_grp.create_group("objects")
            _write_array_dataset(
                o_grp, "label_id", np.array(obj_label_ids, dtype=np.int32)
            )
            _write_array_dataset(
                o_grp, "track_idx", np.array(obj_track_idxs, dtype=np.int32)
            )
            _write_array_dataset(
                o_grp, "instance_slot", np.array(obj_inst_slots, dtype=np.int32)
            )
            _write_array_dataset(o_grp, "score", np.array(obj_scores, dtype=np.float64))
            _write_array_dataset(
                o_grp, "tracking_score", np.array(obj_tscores, dtype=np.float64)
            )
            _write_vlen_str_dataset(o_grp, "name", obj_names)
            _write_vlen_str_dataset(o_grp, "category", obj_cats)

            if li_score_maps:
                sm_grp = li_grp.create_group("score_maps")
                _write_array_dataset(
                    sm_grp,
                    "li_idx",
                    np.array([x[0] for x in li_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "height",
                    np.array([x[1].shape[0] for x in li_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "width",
                    np.array([x[1].shape[1] for x in li_score_maps], dtype=np.int32),
                )
                _write_array_dataset(
                    sm_grp,
                    "scale_x",
                    np.array([x[2][0] for x in li_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "scale_y",
                    np.array([x[2][1] for x in li_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "offset_x",
                    np.array([x[3][0] for x in li_score_maps], dtype=np.float64),
                )
                _write_array_dataset(
                    sm_grp,
                    "offset_y",
                    np.array([x[3][1] for x in li_score_maps], dtype=np.float64),
                )
                _write_raster_stack(
                    sm_grp,
                    "data",
                    [x[1] for x in li_score_maps],
                    dtype=np.float32,
                    item_dim_name="score_map",
                )

        # -----------------------------------------------------------------
        # 6. Event Types & Events
        # -----------------------------------------------------------------
        if exported_event_types:
            et_grp = f.create_group("event_types")
            _write_vlen_str_dataset(
                et_grp, "name", [et.name for et in exported_event_types]
            )
            if any(et.description for et in exported_event_types):
                _write_vlen_str_dataset(
                    et_grp,
                    "description",
                    [et.description for et in exported_event_types],
                )
            if any(et.metadata for et in exported_event_types):
                _write_vlen_str_dataset(
                    et_grp,
                    "metadata",
                    [json.dumps(et.metadata) for et in exported_event_types],
                )

        if exported_events:
            ev_grp = f.create_group("events")
            n_ev = len(exported_events)
            ev_start = np.empty(n_ev, dtype=np.int32)
            ev_end = np.empty(n_ev, dtype=np.int32)
            ev_type_idx = np.empty(n_ev, dtype=np.int32)
            ev_subj_idx = np.full(n_ev, -1, dtype=np.int32)
            ev_targ_idx = np.full(n_ev, -1, dtype=np.int32)
            ev_subj_kind = np.zeros(n_ev, dtype=np.int8)
            ev_targ_kind = np.zeros(n_ev, dtype=np.int8)
            ev_is_pred = np.zeros(n_ev, dtype=np.uint8)
            ev_score = np.full(n_ev, np.nan, dtype=np.float64)
            ev_names: list[str] = []
            ev_sources: list[str] = []
            ev_metas: list[str] = []
            has_ev_meta = any(ev.metadata for ev in exported_events)
            has_ev_traces = any(
                isinstance(ev, PredictedEvent) and ev.scores is not None
                for ev in exported_events
            )
            trace_chunks: list[np.ndarray] = []
            score_offsets = np.zeros(n_ev + 1, dtype=np.int32)

            for i, ev in enumerate(exported_events):
                ev_start[i] = ev.start_frame
                ev_end[i] = ev.end_frame
                ev_type_idx[i] = et_to_idx[id(ev.type)]
                if isinstance(ev.subject, Track):
                    ev_subj_kind[i] = _PARTICIPANT_TRACK
                    ev_subj_idx[i] = track_to_idx[id(ev.subject)]
                elif isinstance(ev.subject, Identity):
                    ev_subj_kind[i] = _PARTICIPANT_IDENTITY
                    ev_subj_idx[i] = id_to_idx[id(ev.subject)]
                if isinstance(ev.target, Track):
                    ev_targ_kind[i] = _PARTICIPANT_TRACK
                    ev_targ_idx[i] = track_to_idx[id(ev.target)]
                elif isinstance(ev.target, Identity):
                    ev_targ_kind[i] = _PARTICIPANT_IDENTITY
                    ev_targ_idx[i] = id_to_idx[id(ev.target)]
                if isinstance(ev, PredictedEvent):
                    ev_is_pred[i] = 1
                    if ev.score is not None:
                        ev_score[i] = float(ev.score)
                    if has_ev_traces:
                        if ev.scores is not None:
                            tr = np.asarray(ev.scores, dtype=np.float32)
                            trace_chunks.append(tr)
                            score_offsets[i + 1] = score_offsets[i] + len(tr)
                        else:
                            score_offsets[i + 1] = score_offsets[i]
                elif has_ev_traces:
                    score_offsets[i + 1] = score_offsets[i]
                ev_names.append(ev.name or "")
                ev_sources.append(ev.source or "")
                if has_ev_meta:
                    ev_metas.append(json.dumps(ev.metadata))

            _write_array_dataset(ev_grp, "start_frame", ev_start)
            _write_array_dataset(ev_grp, "end_frame", ev_end)
            _write_array_dataset(ev_grp, "type_idx", ev_type_idx)
            _write_array_dataset(ev_grp, "subject_idx", ev_subj_idx)
            _write_array_dataset(ev_grp, "target_idx", ev_targ_idx)
            _write_array_dataset(ev_grp, "subject_kind", ev_subj_kind)
            _write_array_dataset(ev_grp, "target_kind", ev_targ_kind)
            _write_array_dataset(ev_grp, "is_predicted", ev_is_pred)
            _write_array_dataset(ev_grp, "score", ev_score)
            _write_vlen_str_dataset(ev_grp, "name", ev_names)
            _write_vlen_str_dataset(ev_grp, "source", ev_sources)
            if has_ev_traces:
                flat_scores = (
                    np.concatenate(trace_chunks).astype(np.float32)
                    if trace_chunks
                    else np.empty(0, dtype=np.float32)
                )
                _write_array_dataset(ev_grp, "scores", flat_scores)
                _write_array_dataset(ev_grp, "score_offsets", score_offsets)
            if has_ev_meta:
                _write_vlen_str_dataset(ev_grp, "metadata", ev_metas)

        # -----------------------------------------------------------------
        # 7. 3D / RecordingSession (presence-guarded)
        # -----------------------------------------------------------------
        if session is not None and resolved_video is not None:
            _write_cameras_and_3d(
                f,
                session,
                resolved_video,
                labels,
                first_frame=first_frame,
                last_frame=last_frame,
                n_frames=n_frames,
                skeleton=skeleton,
                id_to_idx=id_to_idx,
                include_scores=include_scores,
                axes_4d=axes_4d,
                axes_3d=axes_3d,
                axes_2d=axes_2d,
                axes_occupancy=axes_occupancy,
                dims_4d=dims_4d,
                dims_3d=dims_3d,
                dims_2d=dims_2d,
                dims_occupancy=dims_occupancy,
            )

        # -----------------------------------------------------------------
        # 8. Embeddings (opt-in, presence-guarded)
        # -----------------------------------------------------------------
        if save_embedding_vectors:
            id_entries: list[tuple[int, int, int, np.ndarray]] = []
            cat_entries: list[tuple[int, int, int, np.ndarray]] = []

            if pose is not None:
                for (fi, ti), inst in sorted(pose.slot_instances.items()):
                    fidx = first_frame + fi
                    if inst.identity_embedding is not None:
                        id_entries.append(
                            (_OWNER_INSTANCE, fidx, ti, inst.identity_embedding.vector)
                        )
                    if inst.category_embedding is not None:
                        cat_entries.append(
                            (_OWNER_INSTANCE, fidx, ti, inst.category_embedding.vector)
                        )

            for owner_code, ann_list in (
                (_OWNER_CENTROID, exported_centroids),
                (_OWNER_MASK, exported_masks),
                (_OWNER_BBOX, exported_bboxes),
                (_OWNER_ROI, exported_rois),
            ):
                for row_i, (_, ann) in enumerate(ann_list):
                    if ann.identity_embedding is not None:
                        id_entries.append(
                            (owner_code, -1, row_i, ann.identity_embedding.vector)
                        )
                    if ann.category_embedding is not None:
                        cat_entries.append(
                            (owner_code, -1, row_i, ann.category_embedding.vector)
                        )

            if id_entries or cat_entries:
                emb_grp = f.create_group("embeddings")
                _write_embedding_section(emb_grp, "identity", id_entries)
                _write_embedding_section(emb_grp, "category", cat_entries)

        # -----------------------------------------------------------------
        # 9. Scalar metadata datasets (always written)
        # -----------------------------------------------------------------
        f.create_dataset(
            "labels_path",
            data=_mask_url_credentials_deep(str(labels_path)) if labels_path else "",
        )
        f.create_dataset("video_path", data=_video_path_str(resolved_video))
        vid_ind = (
            labels.videos.index(resolved_video)
            if (resolved_video is not None and resolved_video in labels.videos)
            else -1
        )
        f.create_dataset("video_ind", data=np.int32(vid_ind))
        f.create_dataset(
            "provenance",
            data=json.dumps(
                _mask_url_credentials_deep(dict(labels.provenance)), default=str
            ),
        )
        f.create_dataset("first_frame", data=np.int32(first_frame))

        # -----------------------------------------------------------------
        # 10. File-level attributes
        # -----------------------------------------------------------------
        f.attrs["preset"] = preset_name
        f.attrs["format"] = "analysis"
        f.attrs["sleap_io_version"] = __version__

        if save_metadata:
            if skeleton is not None:
                symmetries = [
                    (list(s.nodes)[0].name, list(s.nodes)[1].name)
                    for s in skeleton.symmetries
                ]
                f.attrs["skeleton_name"] = skeleton.name or ""
                f.attrs["skeleton_symmetries"] = json.dumps(symmetries)
            f.attrs["video_backend_metadata"] = json.dumps(
                _mask_url_credentials_deep(resolved_video.backend_metadata)
                if resolved_video is not None
                else {},
                default=str,
            )
