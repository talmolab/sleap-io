"""Lightweight HDF5 format and state inspection for SLP and Analysis HDF5 files.

This module inspects ``.slp`` files (1.x/2.x compound, ``sleap-io.js``/h5wasm
flat-2D, mixed layouts, 3.0 columnar, and unreadable future files with
``format_id >= 4.0`` or unsupported ``required_features``) as well as SLEAP
Analysis HDF5 files directly from HDF5 metadata and raw arrays, without
materializing `LabeledFrame` objects or opening video decoders.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from sleap_io.io import slp
from sleap_io.io.format_defaults import get_v3_defaults
from sleap_io.model.preview import (
    PREVIEW_FORMAT_VERSION,
    preview_version_status,
)
from sleap_io.model.record_metadata import metadata_column_kinds
from sleap_io.version import __version__

if TYPE_CHECKING:
    from sleap_io.model.labels import Labels

# Core pose table paths (canonical slash-prefixed names).
_CORE_TABLE_NAMES: frozenset[str] = frozenset(
    {"/frames", "/instances", "/points", "/pred_points"}
)

# Tables whose on-disk format changed between SLP 2.x (compound/flat2d) and
# SLP 3.0 (columnar group). Note that /bboxes (2.0+), /centroids, and /events
# (2.6+) were already columnar in 2.x, so their columnar layout does not make a
# 2.x file "mixed".
_DISCRIMINATING_TABLE_NAMES: frozenset[str] = _CORE_TABLE_NAMES | frozenset(
    f"/{name}" for name in slp._TABLE_SPECS
)

# Known column sets for non-_TABLE_SPECS tables.
_BBOX_COLUMNAR_COLS: frozenset[str] = frozenset(
    {
        "x1",
        "y1",
        "x2",
        "y2",
        "angle",
        "video",
        "frame_idx",
        "track",
        "instance",
        "is_predicted",
        "score",
        "tracking_score",
        "category",
        "name",
        "source",
    }
)
_BBOX_LEGACY_COLS: frozenset[str] = frozenset(
    {
        "x_center",
        "y_center",
        "width",
        "height",
        "angle",
        "video",
        "frame_idx",
        "track",
        "instance",
        "is_predicted",
        "score",
        "tracking_score",
    }
)
_CENTROID_COLS: frozenset[str] = frozenset(
    {
        "x",
        "y",
        "z",
        "video",
        "frame_idx",
        "track",
        "instance",
        "is_predicted",
        "score",
        "tracking_score",
        "category",
        "name",
        "source",
    }
)
_EVENT_COLS: frozenset[str] = frozenset(
    {
        "video",
        "start_frame",
        "end_frame",
        "type",
        "subject_kind",
        "target_kind",
        "subject_idx",
        "target_idx",
        "is_predicted",
        "score",
        "name",
        "source",
    }
)
# Auxiliary datasets in /events that are not 1:1 row-aligned columns (CSR trace
# arrays and EAV metadata arrays).
_EVENT_AUX_DATASETS: frozenset[str] = frozenset(
    {"scores", "score_offsets", "meta_owner", "meta_key", "meta_val"}
)

# Top-level keys that identify an SLP file even if /metadata is absent.
_SLP_MARKER_KEYS: frozenset[str] = frozenset(
    {
        "points",
        "pred_points",
        "instances",
        "videos_json",
        "tracks_json",
        "sessions_json",
        "suggestions_json",
    }
)


def _decode_str(value: Any) -> str:
    """Decode bytes / numpy bytes to a Python ``str``."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _parse_bool_attr(value: Any) -> bool:
    """Convert an HDF5 attribute value (bool, int, bytes, or str) to ``bool``."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def _format_version_str(format_id: float) -> str:
    """Format an SLP ``format_id`` nicely, keeping ``.0`` for whole versions."""
    s = f"{format_id:g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _dtype_to_metadata_kind(dtype: np.dtype) -> str | None:
    """Map an HDF5 or NumPy dtype to a record metadata kind string."""
    if h5py.check_string_dtype(dtype) is not None or dtype.kind in ("O", "U", "S"):
        return "str"
    if dtype.kind == "b":
        return "bool"
    if dtype.kind in ("i", "u"):
        return "int"
    if dtype.kind == "f":
        return "float"
    return None


@dataclass
class TableInfo:
    """Inspection summary for a single table inside an SLP HDF5 file.

    Attributes:
        name: Canonical slash-prefixed table path (e.g. ``"/frames"``,
            ``"/points"``, ``"/identity/links"``).
        layout: On-disk storage layout: ``"columnar"`` (HDF5 group of 1D
            datasets), ``"compound"`` (structured dataset), ``"flat2d"`` (2D
            dataset with ``field_names`` attribute from ``sleap-io.js``/h5wasm),
            or ``"other"``.
        compression: Compression filter across the table's columns: ``"gzip"``,
            ``"lzf"``, ``"mixed"``, or ``None`` if uncompressed.
        rows: Number of rows in the table.
        unknown_columns: Sorted extra column/field names beyond the known schema
            for this table.
    """

    name: str
    layout: str
    compression: str | None
    rows: int
    unknown_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "layout": self.layout,
            "compression": self.compression,
            "rows": int(self.rows),
            "unknown_columns": list(self.unknown_columns),
        }


@dataclass
class SlpFileInfo:
    """Lightweight format, layout, and state summary for an SLP file.

    Attributes:
        format_id: Raw ``/metadata/@format_id`` attribute value, or ``None`` if
            missing.
        effective_format_id: Effective format version matching
            ``slp._loaded_format_id`` (infers ``1.0`` for legacy compound files
            missing ``format_id``).
        layout: Overall file table layout: ``"v3_columnar"``, ``"v2_compound"``,
            ``"v2_flat2d"``, ``"mixed"``, ``"empty"``, or ``"unknown"``.
        sleap_16_compatible: ``True`` if readable by ``sleap-io < 0.10`` / SLEAP
            1.6.
        readable: ``False`` if ``format_id >= SLP_FORMAT_ID_LIMIT`` (4.0) or any
            feature in ``required_features`` is unsupported by this version of
            ``sleap-io``.
        unreadable_reason: Human-readable explanation when ``readable`` is
            ``False``, otherwise ``None``.
        required_features: Feature flags listed in
            ``/metadata/@required_features``.
        unsupported_features: Sorted subset of ``required_features`` not
            supported by this ``sleap-io`` version.
        compression: Summary compression across core tables: ``"uncompressed"``,
            ``"gzip"``, ``"lzf"``, ``"mixed"``, or ``"none"``.
        tables: Per-table inspection summaries.
        unknown_toplevel: Sorted top-level HDF5 keys not recognized by
            ``slp._is_known_toplevel_name``.
        unknown_columns: Mapping of ``table_name -> [col, ...]`` for tables with
            unknown columns.
        has_embedded_videos: Whether the file contains embedded video frames.
        embedded_image_formats: Sorted unique image formats from
            ``/videoN/video/@format`` (e.g. ``["png"]``, ``["jpg"]``).
        preview: Summary dict for ``/preview`` if present, else ``None``.
        point_states: Vectorized counts across ``/points`` and ``/pred_points``:
            ``visible``, ``occluded``, ``absent``, ``unlabeled``, ``verified``,
            and ``total``.
        legacy_points: For ``effective_format_id < 3.0``, dict with
            ``stale_hidden_coords``, ``visible_nan``, and ``total_affected``;
            ``None`` for format ``>= 3.0`` or unknown format.
        record_metadata: Mapping of ``{"points": {...}, "pred_points": {...},
            "frames": {...}, "instances": {...}, "bboxes": {...}}`` giving each
            metadata key's scalar kind.
        v3_reasons: Human-readable descriptions of content requiring SLP 3.0.
        resave_layout: Layout (``"v2"`` or ``"v3"``) that
            ``save_slp(..., slp_version="auto")`` would write.
    """

    format_id: float | None
    effective_format_id: float | None
    layout: str
    sleap_16_compatible: bool
    readable: bool
    unreadable_reason: str | None
    required_features: list[str]
    unsupported_features: list[str]
    compression: str
    tables: list[TableInfo]
    unknown_toplevel: list[str]
    unknown_columns: dict[str, list[str]]
    has_embedded_videos: bool
    embedded_image_formats: list[str]
    preview: dict[str, Any] | None
    point_states: dict[str, int]
    legacy_points: dict[str, int] | None
    record_metadata: dict[str, dict[str, str]]
    v3_reasons: list[str]
    resave_layout: str

    def format_label(self) -> str:
        """Return a concise one-line human summary for CLI display."""
        if self.format_id is not None:
            ver = f"SLP {_format_version_str(self.format_id)}"
        elif self.effective_format_id is not None:
            ver = f"SLP {_format_version_str(self.effective_format_id)}"
        else:
            ver = "SLP (unknown version)"

        if not self.readable:
            if self.format_id is not None and self.format_id >= slp.SLP_FORMAT_ID_LIMIT:
                return (
                    f"{ver} (unsupported by sleap-io {__version__} — upgrade required)"
                )
            if self.unsupported_features:
                feats = ", ".join(self.unsupported_features)
                return f"{ver} (unsupported features: {feats} — upgrade required)"
            return f"{ver} (unsupported by sleap-io {__version__} — upgrade required)"

        layout_labels = {
            "v3_columnar": "columnar",
            "v2_compound": "2.x compound",
            "v2_flat2d": "2.x flat-2D / sleap-io.js",
            "mixed": "mixed layout",
            "empty": "empty",
            "unknown": "unknown layout",
        }
        parts = [layout_labels.get(self.layout, self.layout)]
        if self.compression and self.compression != "none":
            parts.append(self.compression)
        detail = ", ".join(parts)

        if self.sleap_16_compatible:
            if self.layout == "v2_compound":
                return f"{ver} ({detail} — SLEAP 1.6 compatible)"
            return f"{ver} ({detail})"

        if self.layout in ("v3_columnar", "mixed") or (
            self.effective_format_id is not None
            and self.effective_format_id >= slp.SLP_FORMAT_ID
        ):
            return f"{ver} ({detail} — requires sleap-io >= 0.10)"

        return f"{ver} ({detail})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "format_id": self.format_id,
            "effective_format_id": self.effective_format_id,
            "format_label": self.format_label(),
            "layout": self.layout,
            "sleap_16_compatible": bool(self.sleap_16_compatible),
            "readable": bool(self.readable),
            "unreadable_reason": self.unreadable_reason,
            "required_features": list(self.required_features),
            "unsupported_features": list(self.unsupported_features),
            "compression": self.compression,
            "tables": [t.to_dict() for t in self.tables],
            "unknown_toplevel": list(self.unknown_toplevel),
            "unknown_columns": {k: list(v) for k, v in self.unknown_columns.items()},
            "has_embedded_videos": bool(self.has_embedded_videos),
            "embedded_image_formats": list(self.embedded_image_formats),
            "preview": (
                {
                    "count": int(self.preview["count"]),
                    "format_version": self.preview["format_version"],
                    "status": self.preview.get("status", "ok"),
                    "total_bytes": int(self.preview["total_bytes"]),
                    "frames": [dict(fr) for fr in self.preview["frames"]],
                }
                if self.preview is not None
                else None
            ),
            "point_states": {k: int(v) for k, v in self.point_states.items()},
            "legacy_points": (
                {k: int(v) for k, v in self.legacy_points.items()}
                if self.legacy_points is not None
                else None
            ),
            "record_metadata": {k: dict(v) for k, v in self.record_metadata.items()},
            "v3_reasons": list(self.v3_reasons),
            "resave_layout": self.resave_layout,
        }


@dataclass
class AnalysisH5Info:
    """Lightweight format and dataset summary for a SLEAP Analysis HDF5 file.

    Attributes:
        preset: Value of root ``@preset`` attribute (e.g. ``"matlab"``,
            ``"standard"``, ``"custom"``), or ``None`` if absent.
        sleap_io_version: Value of root ``@sleap_io_version`` attribute, or
            ``None`` if absent.
        include_occluded: Whether ``tracks`` retains coordinates for occluded
            points (from ``tracks/@include_occluded``).
        datasets: Mapping of dataset path to ``{"shape", "dtype", "dims",
            "compression"}``.
        modalities: Detected data sections present in the file (e.g. ``"pose"``,
            ``"point_states"``, ``"identities"``, ``"bboxes"``, ``"3d"``).
    """

    preset: str | None
    sleap_io_version: str | None
    include_occluded: bool
    datasets: dict[str, dict[str, Any]]
    modalities: list[str]

    def format_label(self) -> str:
        """Return a concise one-line human summary for CLI display."""
        parts: list[str] = []
        if self.preset:
            parts.append(f"preset: {self.preset}")
        if self.sleap_io_version:
            parts.append(f"sleap-io {self.sleap_io_version}")
        if parts:
            return f"Analysis HDF5 ({', '.join(parts)})"
        return "Analysis HDF5"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "preset": self.preset,
            "sleap_io_version": self.sleap_io_version,
            "format_label": self.format_label(),
            "include_occluded": bool(self.include_occluded),
            "datasets": {
                k: {
                    "shape": [int(d) for d in v["shape"]],
                    "dtype": str(v["dtype"]),
                    "dims": list(v["dims"]) if v["dims"] is not None else None,
                    "compression": v["compression"],
                }
                for k, v in self.datasets.items()
            },
            "modalities": list(self.modalities),
        }


def _parse_field_names_attr(ds: h5py.Dataset) -> list[str] | None:
    """Parse the ``field_names`` JSON attribute from an h5wasm flat-2D dataset."""
    raw = ds.attrs.get("field_names")
    if raw is None:
        return None
    if isinstance(raw, (bytes, np.bytes_)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        return None
    if isinstance(raw, (list, tuple, np.ndarray)):
        return [_decode_str(x) for x in raw]
    return None


def _inspect_table_node(
    name: str,
    node: h5py.Group | h5py.Dataset,
    *,
    known_columnar: frozenset[str],
    known_legacy: frozenset[str] | None = None,
    exclude_datasets: frozenset[str] = frozenset(),
) -> TableInfo:
    """Inspect a single HDF5 table node (columnar group, compound, or flat-2D)."""
    legacy_cols = known_columnar if known_legacy is None else known_legacy

    if isinstance(node, h5py.Group):
        col_datasets: list[tuple[str, h5py.Dataset]] = [
            (col_name, member)
            for col_name, member in node.items()
            if isinstance(member, h5py.Dataset) and col_name not in exclude_datasets
        ]
        rows = 0
        for col_name, ds in col_datasets:
            if col_name in known_columnar and ds.ndim >= 1:
                rows = int(ds.shape[0])
                break
        else:
            for _, ds in col_datasets:
                if ds.ndim >= 1:
                    rows = int(ds.shape[0])
                    break

        comp_set = {ds.compression for _, ds in col_datasets}
        if not comp_set:
            compression: str | None = None
        elif len(comp_set) == 1:
            compression = next(iter(comp_set))
        else:
            compression = "mixed"

        unknown = sorted(
            col_name for col_name, _ in col_datasets if col_name not in known_columnar
        )
        return TableInfo(
            name=name,
            layout="columnar",
            compression=compression,
            rows=rows,
            unknown_columns=unknown,
        )

    # Dataset node
    if node.dtype.names is not None:
        rows = int(node.shape[0]) if node.ndim >= 1 else 0
        unknown = sorted(col for col in node.dtype.names if col not in legacy_cols)
        return TableInfo(
            name=name,
            layout="compound",
            compression=node.compression,
            rows=rows,
            unknown_columns=unknown,
        )

    if node.ndim == 2:
        field_names = _parse_field_names_attr(node)
        if field_names is not None:
            unknown = sorted(col for col in field_names if col not in legacy_cols)
            return TableInfo(
                name=name,
                layout="flat2d",
                compression=node.compression,
                rows=int(node.shape[0]),
                unknown_columns=unknown,
            )

    rows = int(node.shape[0]) if node.ndim >= 1 else 0
    return TableInfo(
        name=name,
        layout="other",
        compression=node.compression,
        rows=rows,
        unknown_columns=[],
    )


def _inspect_all_tables(f: h5py.File) -> list[TableInfo]:
    """Inspect all recognized tables present in an open SLP HDF5 file."""
    tables: list[TableInfo] = []

    # 1. Core pose tables.
    core_specs: list[tuple[str, frozenset[str], frozenset[str]]] = [
        (
            "frames",
            frozenset(slp.RAW_FRAME_DTYPE.names),
            frozenset(slp.RAW_FRAME_DTYPE.names),
        ),
        (
            "instances",
            frozenset(slp.RAW_INSTANCE_DTYPE.names),
            frozenset(slp.RAW_INSTANCE_DTYPE.names),
        ),
        (
            "points",
            frozenset(slp.RAW_POINT_DTYPE.names),
            frozenset(slp.RAW_POINT_DTYPE.names) | {"complete"},
        ),
        (
            "pred_points",
            frozenset(slp.RAW_PRED_POINT_DTYPE.names),
            frozenset(slp.RAW_PRED_POINT_DTYPE.names) | {"complete"},
        ),
    ]
    for path, known_col, known_leg in core_specs:
        if path in f:
            tables.append(
                _inspect_table_node(
                    f"/{path}",
                    f[path],
                    known_columnar=known_col,
                    known_legacy=known_leg,
                )
            )

    # 2. Standalone columnar/legacy annotation tables not in _TABLE_SPECS.
    if "bboxes" in f:
        tables.append(
            _inspect_table_node(
                "/bboxes",
                f["bboxes"],
                known_columnar=_BBOX_COLUMNAR_COLS,
                known_legacy=_BBOX_LEGACY_COLS,
            )
        )
    if "centroids" in f:
        tables.append(
            _inspect_table_node(
                "/centroids",
                f["centroids"],
                known_columnar=_CENTROID_COLS,
            )
        )

    # 3. Secondary tables defined in slp._TABLE_SPECS.
    for table_key, spec in slp._TABLE_SPECS.items():
        node = slp._find_node(f, spec.path)
        if node is None or (
            not isinstance(node, h5py.Group) and spec.path != spec.legacy_path
        ):
            node = slp._find_node(f, spec.legacy_path)
        if node is None:
            continue
        known = frozenset(spec.raw.names) | frozenset(spec.legacy.names)
        exclude = frozenset({spec.buffer}) if spec.buffer else frozenset()
        tables.append(
            _inspect_table_node(
                f"/{table_key}",
                node,
                known_columnar=known,
                known_legacy=known,
                exclude_datasets=exclude,
            )
        )

    # 4. Events table.
    if "events" in f:
        tables.append(
            _inspect_table_node(
                "/events",
                f["events"],
                known_columnar=_EVENT_COLS,
                exclude_datasets=_EVENT_AUX_DATASETS,
            )
        )

    return tables


def _summarize_layout(
    tables: list[TableInfo],
    effective_format_id: float | None,
) -> str:
    """Determine overall SLP file layout string from inspected tables."""
    if not tables:
        return "empty"

    disc = [t for t in tables if t.name in _DISCRIMINATING_TABLE_NAMES]
    if not disc:
        # Only non-discriminating tables (/bboxes, /centroids, /events) exist.
        layouts = {t.layout for t in tables}
        if layouts == {"compound"}:
            return "v2_compound"
        if layouts == {"flat2d"}:
            return "v2_flat2d"
        if layouts == {"columnar"}:
            if (
                effective_format_id is not None
                and effective_format_id >= slp.SLP_FORMAT_ID
            ):
                return "v3_columnar"
            if effective_format_id is not None:
                return "v2_compound"
        return "unknown"

    disc_layouts = {t.layout for t in disc}
    if disc_layouts == {"columnar"}:
        return "v3_columnar"
    if disc_layouts == {"compound"}:
        return "v2_compound"
    if disc_layouts == {"flat2d"}:
        return "v2_flat2d"
    if disc_layouts == {"other"}:
        return "unknown"
    return "mixed"


def _summarize_compression(tables: list[TableInfo]) -> str:
    """Summarize compression across core pose tables (ignoring empty tables)."""
    if not tables:
        return "none"

    core = [t for t in tables if t.name in _CORE_TABLE_NAMES]
    candidates = [t for t in core if t.rows > 0]
    if not candidates:
        candidates = [t for t in tables if t.rows > 0]
    if not candidates:
        candidates = core or tables

    modes = {t.compression for t in candidates}
    if "mixed" in modes or len(modes) > 1:
        return "mixed"
    only = next(iter(modes))
    return "uncompressed" if only is None else str(only)


def _accumulate_point_counts(
    x: np.ndarray,
    y: np.ndarray,
    visible: np.ndarray,
    labeled: np.ndarray,
    verified: np.ndarray,
    states_acc: dict[str, int],
    legacy_acc: dict[str, int],
) -> None:
    """Update ``states_acc`` and ``legacy_acc`` in place from 1D point arrays."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(x_arr)
    if n == 0:
        return

    raw_visible = np.asarray(visible, dtype=bool)
    labeled_b = np.asarray(labeled, dtype=bool) | raw_visible
    verified_b = np.asarray(verified, dtype=bool)

    finite_xy = np.isfinite(x_arr) & np.isfinite(y_arr)
    nan_xy = np.isnan(x_arr) | np.isnan(y_arr)

    states_acc["unlabeled"] += int(np.count_nonzero(~labeled_b))
    states_acc["visible"] += int(np.count_nonzero(raw_visible & finite_xy))
    states_acc["occluded"] += int(
        np.count_nonzero(labeled_b & ~raw_visible & finite_xy)
    )
    states_acc["absent"] += int(np.count_nonzero(labeled_b & ~finite_xy))
    states_acc["verified"] += int(np.count_nonzero(verified_b))
    states_acc["total"] += n

    stale = int(np.count_nonzero(~raw_visible & finite_xy))
    vis_nan = int(np.count_nonzero(raw_visible & nan_xy))
    legacy_acc["stale_hidden_coords"] += stale
    legacy_acc["visible_nan"] += vis_nan
    legacy_acc["total_affected"] += stale + vis_nan


def _inspect_points_from_hdf5(
    f: h5py.File,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute vectorized point states and legacy issue counts directly from HDF5."""
    states = {
        "visible": 0,
        "occluded": 0,
        "absent": 0,
        "unlabeled": 0,
        "verified": 0,
        "total": 0,
    }
    legacy = {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }

    for table_name in ("points", "pred_points"):
        if table_name not in f:
            continue
        node = f[table_name]
        try:
            if isinstance(node, h5py.Group):
                if "x" not in node or "y" not in node:
                    continue
                x = node["x"][()]
                y = node["y"][()]
                n = len(x)
                if n == 0 or len(y) != n:
                    continue
                vis = (
                    node["visible"][()]
                    if "visible" in node
                    else np.zeros(n, dtype=bool)
                )
                lab = (
                    node["labeled"][()] if "labeled" in node else np.ones(n, dtype=bool)
                )
                ver = (
                    node["verified"][()]
                    if "verified" in node
                    else np.zeros(n, dtype=bool)
                )
                _accumulate_point_counts(x, y, vis, lab, ver, states, legacy)
            elif isinstance(node, h5py.Dataset):
                if node.ndim == 0 or node.shape[0] == 0:
                    continue
                if node.dtype.names is not None:
                    names = node.dtype.names
                    if "x" not in names or "y" not in names:
                        continue
                    data = node[()]
                    n = len(data)
                    vis = (
                        data["visible"]
                        if "visible" in names
                        else np.zeros(n, dtype=bool)
                    )
                    lab = np.ones(n, dtype=bool)
                    if "verified" in names:
                        ver = data["verified"]
                    elif "complete" in names:
                        ver = data["complete"]
                    else:
                        ver = np.zeros(n, dtype=bool)
                    _accumulate_point_counts(
                        data["x"], data["y"], vis, lab, ver, states, legacy
                    )
                elif node.ndim == 2:
                    field_names = _parse_field_names_attr(node)
                    if not field_names:
                        continue
                    idx = {col: i for i, col in enumerate(field_names)}
                    if "x" not in idx or "y" not in idx:
                        continue
                    data = node[()]
                    n = data.shape[0]
                    vis = (
                        data[:, idx["visible"]]
                        if "visible" in idx
                        else np.zeros(n, dtype=bool)
                    )
                    lab = np.ones(n, dtype=bool)
                    if "verified" in idx:
                        ver = data[:, idx["verified"]]
                    elif "complete" in idx:
                        ver = data[:, idx["complete"]]
                    else:
                        ver = np.zeros(n, dtype=bool)
                    _accumulate_point_counts(
                        data[:, idx["x"]],
                        data[:, idx["y"]],
                        vis,
                        lab,
                        ver,
                        states,
                        legacy,
                    )
        except Exception:
            # Never crash when inspecting malformed or future >= 4.0 files.
            continue

    return states, legacy


def _inspect_record_metadata_from_hdf5(f: h5py.File) -> dict[str, dict[str, str]]:
    """Read per-record and per-point metadata column kinds directly from HDF5."""
    result: dict[str, dict[str, str]] = {
        "points": {},
        "pred_points": {},
        "frames": {},
        "instances": {},
        "bboxes": {},
    }
    for table in ("points", "pred_points", "frames", "instances", "bboxes"):
        if table not in f:
            continue
        node = f[table]
        if not isinstance(node, h5py.Group) or "metadata" not in node:
            continue
        md_grp = node["metadata"]
        if not isinstance(md_grp, h5py.Group):
            continue
        kinds: dict[str, str] = {}
        for key, member in md_grp.items():
            if not isinstance(member, h5py.Group) or "values" not in member:
                continue
            ds = member["values"]
            if not isinstance(ds, h5py.Dataset) or ds.ndim != 1:
                continue
            kind = _dtype_to_metadata_kind(ds.dtype)
            if kind == "int" and slp._declares_bool_kind(ds):
                kind = "bool"
            if kind is not None:
                kinds[key] = kind
        result[table] = kinds
    return result


def _inspect_embedded_videos_from_hdf5(
    f: h5py.File, labels: Labels | None = None
) -> tuple[bool, list[str]]:
    """Detect embedded videos and their image formats directly from HDF5."""
    has_embedded = False
    formats: set[str] = set()
    for key in f.keys():
        if key.startswith("video") and key[5:].isdigit():
            grp = f[key]
            if isinstance(grp, h5py.Group) and "video" in grp:
                has_embedded = True
                vid_node = grp["video"]
                if "format" in vid_node.attrs:
                    fmt = _decode_str(vid_node.attrs["format"]).strip().lower()
                    if fmt:
                        formats.add(fmt)

    if not has_embedded and labels is not None:
        has_embedded, fallback_formats = _inspect_embedded_videos_from_labels(labels)
        formats.update(fallback_formats)

    return has_embedded, sorted(formats)


def _inspect_embedded_videos_from_labels(labels: Labels) -> tuple[bool, list[str]]:
    """Detect embedded videos and image formats from `Labels` without opening files."""
    has_embedded = False
    formats: set[str] = set()
    for v in labels.videos:
        if slp._is_embedded_video(v) or slp._is_embedded_video_metadata(v):
            has_embedded = True
            meta = v.backend_metadata or {}
            fmt = meta.get("format") or meta.get("image_format")
            if not fmt:
                inner = slp._unwrap_video_backend(v)
                if inner is not None:
                    fmt = getattr(inner, "image_format", None)
            if fmt:
                fmt_s = _decode_str(fmt).strip().lower()
                if fmt_s:
                    formats.add(fmt_s)
    return has_embedded, sorted(formats)


def _inspect_preview_from_hdf5(f: h5py.File) -> dict[str, Any] | None:
    """Inspect ``/preview`` metadata without reading the JPEG payload bytes."""
    if "preview" not in f:
        return None
    grp = f["preview"]
    if not isinstance(grp, h5py.Group):
        return None

    fmt_ver, status = preview_version_status(grp.attrs)
    total_bytes = (
        int(grp["data"].size)
        if "data" in grp and isinstance(grp["data"], h5py.Dataset)
        else 0
    )

    frame_cols = ("video", "frame_idx", "width", "height", "orig_width", "orig_height")
    frames: list[dict[str, int]] = []
    if all(col in grp and isinstance(grp[col], h5py.Dataset) for col in frame_cols):
        try:
            vids = np.asarray(grp["video"][()], dtype=np.int64)
            fidxs = np.asarray(grp["frame_idx"][()], dtype=np.int64)
            ws = np.asarray(grp["width"][()], dtype=np.int32)
            hs = np.asarray(grp["height"][()], dtype=np.int32)
            ows = np.asarray(grp["orig_width"][()], dtype=np.int32)
            ohs = np.asarray(grp["orig_height"][()], dtype=np.int32)
            n = min(len(vids), len(fidxs), len(ws), len(hs), len(ows), len(ohs))
            frames = [
                {
                    "video": int(vids[i]),
                    "frame_idx": int(fidxs[i]),
                    "width": int(ws[i]),
                    "height": int(hs[i]),
                    "orig_width": int(ows[i]),
                    "orig_height": int(ohs[i]),
                }
                for i in range(n)
            ]
        except Exception:
            frames = []

    return {
        "count": len(frames),
        "format_version": fmt_ver,
        "status": status,
        "total_bytes": total_bytes,
        "frames": frames,
    }


def _inspect_preview_from_labels(labels: Labels) -> dict[str, Any] | None:
    """Build ``preview`` summary dict from ``labels.preview_frames``."""
    preview_frames = getattr(labels, "preview_frames", None) or []
    if not preview_frames:
        return None
    vid_idx = {id(v): i for i, v in enumerate(labels.videos)}
    frames = [
        {
            "video": vid_idx.get(id(pf.video), -1),
            "frame_idx": int(pf.frame_idx),
            "width": int(pf.width),
            "height": int(pf.height),
            "orig_width": int(pf.orig_width),
            "orig_height": int(pf.orig_height),
        }
        for pf in preview_frames
    ]
    total_bytes = sum(len(pf.data) for pf in preview_frames)
    return {
        "count": len(frames),
        "format_version": PREVIEW_FORMAT_VERSION,
        "status": "ok",
        "total_bytes": int(total_bytes),
        "frames": frames,
    }


def _is_analysis_h5(f: h5py.File) -> bool:
    """Return True if an open HDF5 file is a SLEAP Analysis HDF5 file."""
    fmt = f.attrs.get("format")
    if fmt is not None and _decode_str(fmt) == "analysis":
        return True
    return "track_occupancy" in f


def _looks_like_slp(f: h5py.File) -> bool:
    """Return True if an open HDF5 file looks like an SLP (or empty) HDF5 file."""
    # Exclude other known HDF5 formats.
    if _is_analysis_h5(f):
        return False
    if "poseest" in f:  # JABS
        return False
    if "nwb_version" in f.attrs:  # NWB
        return False

    keys = set(f.keys())
    if not keys:
        return True
    if "metadata" in keys and isinstance(f["metadata"], h5py.Group):
        return True
    if keys & _SLP_MARKER_KEYS:
        return True
    if "frames" in keys:
        node = f["frames"]
        if isinstance(node, h5py.Group):
            return True
        if isinstance(node, h5py.Dataset) and (
            node.dtype.names is not None or "field_names" in node.attrs
        ):
            return True
    return False


def _build_v3_reasons(
    point_states: dict[str, int],
    record_metadata: dict[str, dict[str, str]],
    unknown_columns: dict[str, list[str]],
) -> list[str]:
    """Build v3 content reason descriptions matching ``slp._v3_content``."""
    reasons: list[str] = []
    n_unlabeled = point_states.get("unlabeled", 0)
    if n_unlabeled:
        reasons.append(f"{n_unlabeled} point(s) marked as not labeled")
    if any(bool(cols) for cols in record_metadata.values()):
        reasons.append("metadata on points, instances, frames or bounding boxes")
    if unknown_columns:
        reasons.append(
            "unknown columns kept from a newer file ("
            + ", ".join(unknown_columns.keys())
            + ")"
        )
    return reasons


def _resolve_resave_layout(
    effective_format_id: float | None, v3_reasons: list[str]
) -> str:
    """Predict the layout ``save_slp(..., slp_version='auto')`` would write."""
    if get_v3_defaults():
        return "v3"
    if effective_format_id is not None and effective_format_id >= slp.SLP_FORMAT_ID:
        return "v3"
    if v3_reasons:
        return "v3"
    return "v2"


def _inspect_slp_hdf5(
    f: h5py.File, *, labels: Labels | None = None
) -> SlpFileInfo | None:
    """Inspect an already-open HDF5 file as an SLP file."""
    if not _looks_like_slp(f):
        return None

    format_id = slp._file_format_id(f)
    effective_format_id = slp._loaded_format_id(f)

    # Read required_features from /metadata.
    required_features: list[str] = []
    if "metadata" in f and isinstance(f["metadata"], h5py.Group):
        raw_req = f["metadata"].attrs.get("required_features")
        if raw_req is not None and not isinstance(raw_req, h5py.Empty):
            required_features = [_decode_str(r) for r in np.atleast_1d(raw_req)]
    unsupported_features = sorted(set(required_features) - slp.SLP_SUPPORTED_FEATURES)

    # Readability check (matching slp._check_format_id without raising).
    unreadable_reasons: list[str] = []
    if format_id is not None and format_id >= slp.SLP_FORMAT_ID_LIMIT:
        unreadable_reasons.append(
            f"SLP format {_format_version_str(format_id)} is newer than "
            f"sleap-io {__version__} supports "
            f"(max {int(slp.SLP_FORMAT_ID_LIMIT) - 1}.x); upgrade sleap-io to read it."
        )
    if unsupported_features:
        unreadable_reasons.append(
            "requires unsupported SLP feature(s): "
            f"{', '.join(unsupported_features)}; upgrade sleap-io to read it."
        )
    readable = len(unreadable_reasons) == 0
    unreadable_reason = "; ".join(unreadable_reasons) if unreadable_reasons else None

    tables = _inspect_all_tables(f)
    layout = _summarize_layout(tables, effective_format_id)
    compression = _summarize_compression(tables)

    sleap_16_compatible = bool(
        readable
        and not required_features
        and effective_format_id is not None
        and effective_format_id < slp.SLP_FORMAT_ID
        and layout in ("v2_compound", "v2_flat2d")
    )

    unknown_toplevel = sorted(
        key for key in f.keys() if not slp._is_known_toplevel_name(key)
    )
    unknown_columns = {
        t.name: list(t.unknown_columns) for t in tables if t.unknown_columns
    }

    has_embedded_videos, embedded_image_formats = _inspect_embedded_videos_from_hdf5(
        f, labels=labels
    )
    preview = _inspect_preview_from_hdf5(f)
    point_states, raw_legacy = _inspect_points_from_hdf5(f)
    legacy_points = (
        raw_legacy
        if effective_format_id is not None and effective_format_id < slp.SLP_FORMAT_ID
        else None
    )
    record_metadata = _inspect_record_metadata_from_hdf5(f)
    v3_reasons = _build_v3_reasons(point_states, record_metadata, unknown_columns)
    resave_layout = _resolve_resave_layout(effective_format_id, v3_reasons)

    return SlpFileInfo(
        format_id=format_id,
        effective_format_id=effective_format_id,
        layout=layout,
        sleap_16_compatible=sleap_16_compatible,
        readable=readable,
        unreadable_reason=unreadable_reason,
        required_features=required_features,
        unsupported_features=unsupported_features,
        compression=compression,
        tables=tables,
        unknown_toplevel=unknown_toplevel,
        unknown_columns=unknown_columns,
        has_embedded_videos=has_embedded_videos,
        embedded_image_formats=embedded_image_formats,
        preview=preview,
        point_states=point_states,
        legacy_points=legacy_points,
        record_metadata=record_metadata,
        v3_reasons=v3_reasons,
        resave_layout=resave_layout,
    )


def _synthesize_slp_info_from_labels(labels: Labels) -> SlpFileInfo:
    """Synthesize `SlpFileInfo` from an already-loaded `Labels` without disk I/O.

    Used for remote URLs when `labels` is already loaded so inspection never
    triggers a re-download and never materializes lazy frames.
    """
    source_fid = labels.source_format_id
    is_v3 = source_fid is not None and source_fid >= slp.SLP_FORMAT_ID
    if is_v3:
        layout = "v3_columnar"
    elif source_fid is not None:
        layout = "v2_compound"
    else:
        layout = "unknown"

    sleap_16_compatible = bool(
        source_fid is not None
        and source_fid < slp.SLP_FORMAT_ID
        and layout in ("v2_compound", "v2_flat2d")
    )

    states = {
        "visible": 0,
        "occluded": 0,
        "absent": 0,
        "unlabeled": 0,
        "verified": 0,
        "total": 0,
    }
    raw_legacy = {
        "stale_hidden_coords": 0,
        "visible_nan": 0,
        "total_affected": 0,
    }

    tables: list[TableInfo] = []
    unknown_columns: dict[str, list[str]] = {}
    record_metadata: dict[str, dict[str, str]] = {
        "points": {},
        "pred_points": {},
        "frames": {},
        "instances": {},
        "bboxes": {},
    }

    if labels.is_lazy:
        store = labels._lazy_store
        table_layout = "columnar" if is_v3 else "compound"
        for name, rows, base in (
            ("frames", store.frames_data, slp.RAW_FRAME_DTYPE),
            ("instances", store.instances_data, slp.RAW_INSTANCE_DTYPE),
            ("points", store.points_data, slp.RAW_POINT_DTYPE),
            ("pred_points", store.pred_points_data, slp.RAW_PRED_POINT_DTYPE),
        ):
            extra = slp._unknown_columns(rows, base)
            t_name = f"/{name}"
            tables.append(
                TableInfo(
                    name=t_name,
                    layout=table_layout,
                    compression=None,
                    rows=len(rows),
                    unknown_columns=sorted(extra),
                )
            )
            if extra:
                unknown_columns[t_name] = sorted(extra)

        session_data = getattr(store, "session_data", None) or {}
        for name, arr in session_data.items():
            table = f"session_data/{name}"
            if arr is not None and table in slp._TABLE_SPECS:
                extra = slp._unknown_columns(arr, slp._TABLE_SPECS[table].raw)
                if extra:
                    unknown_columns[f"/{table}"] = sorted(extra)

        carry = store.annotation_carry
        if carry is not None:
            for name, (_, cols) in carry.tables.items():
                if cols:
                    unknown_columns[f"/{name}"] = sorted(cols.keys())

        for rows in (store.points_data, store.pred_points_data):
            if rows is not None and len(rows) > 0:
                _accumulate_point_counts(
                    rows["x"],
                    rows["y"],
                    rows["visible"],
                    rows["labeled"],
                    rows["verified"],
                    states,
                    raw_legacy,
                )

        record_metadata["points"] = {
            k: kind
            for k, (vals, _) in store.point_metadata.items()
            if (kind := _dtype_to_metadata_kind(vals.dtype)) is not None
        }
        record_metadata["pred_points"] = {
            k: kind
            for k, (vals, _) in store.pred_point_metadata.items()
            if (kind := _dtype_to_metadata_kind(vals.dtype)) is not None
        }
        record_metadata["frames"] = {
            k: kind
            for k, (vals, _) in store.frame_metadata.items()
            if (kind := _dtype_to_metadata_kind(vals.dtype)) is not None
        }
        record_metadata["instances"] = {
            k: kind
            for k, (vals, _) in store.instance_metadata.items()
            if (kind := _dtype_to_metadata_kind(vals.dtype)) is not None
        }
        bboxes = [b for anns in store._bbox_by_frame.values() for b in anns] + list(
            store._undistributed_bboxes
        )
        try:
            record_metadata["bboxes"] = metadata_column_kinds(bboxes, "bboxes")
        except TypeError:
            record_metadata["bboxes"] = {}
    else:
        for inst in labels.instances:
            pts = inst.points
            if len(pts) > 0:
                _accumulate_point_counts(
                    pts["xy"][:, 0],
                    pts["xy"][:, 1],
                    pts["visible"],
                    pts["labeled"],
                    pts["verified"],
                    states,
                    raw_legacy,
                )

        carry = getattr(labels, "_carried_columns", None)
        if carry is not None:
            for name, (_, cols) in carry.tables.items():
                if cols:
                    unknown_columns[f"/{name}"] = sorted(cols.keys())

        try:
            md = labels.check_metadata()
            record_metadata = {
                "points": dict(md.get("points", {})),
                "pred_points": dict(md.get("pred_points", {})),
                "frames": dict(md.get("frames", {})),
                "instances": dict(md.get("instances", {})),
                "bboxes": dict(md.get("bboxes", {})),
            }
        except (TypeError, ValueError, OverflowError):
            record_metadata = {
                "points": {},
                "pred_points": {},
                "frames": {},
                "instances": {},
                "bboxes": {},
            }

    legacy_points = (
        raw_legacy
        if source_fid is not None and source_fid < slp.SLP_FORMAT_ID
        else None
    )

    try:
        v3_reasons = slp._v3_content(labels)
    except (TypeError, ValueError, OverflowError):
        v3_reasons = _build_v3_reasons(states, record_metadata, unknown_columns)

    resave_layout = _resolve_resave_layout(source_fid, v3_reasons)
    has_embedded, embedded_formats = _inspect_embedded_videos_from_labels(labels)
    preview = _inspect_preview_from_labels(labels)

    return SlpFileInfo(
        format_id=source_fid,
        effective_format_id=source_fid,
        layout=layout,
        sleap_16_compatible=sleap_16_compatible,
        readable=True,
        unreadable_reason=None,
        required_features=[],
        unsupported_features=[],
        compression="none",
        tables=tables,
        unknown_toplevel=[],
        unknown_columns=unknown_columns,
        has_embedded_videos=has_embedded,
        embedded_image_formats=embedded_formats,
        preview=preview,
        point_states=states,
        legacy_points=legacy_points,
        record_metadata=record_metadata,
        v3_reasons=v3_reasons,
        resave_layout=resave_layout,
    )


def inspect_slp_file(
    path: str | Path,
    *,
    labels: Labels | None = None,
    headers: dict[str, str] | None = None,
) -> SlpFileInfo | None:
    """Inspect an SLP file's format, layout, and state without decoding videos.

    Handles local ``.slp`` files directly via ``h5py.File`` — including older
    1.x/2.x compound files, ``sleap-io.js`` flat-2D files, mixed-layout files,
    3.0 columnar files, and unreadable future files (``format_id >= 4.0`` or
    unsupported ``required_features``).

    For remote URLs, if ``labels`` is already provided, synthesizes an
    `SlpFileInfo` directly from ``labels`` without re-downloading or
    materializing lazy frames; otherwise attempts a best-effort remote open via
    ``sleap_io.io._remote.open_url``.

    Args:
        path: Local path or remote URL to the ``.slp`` file.
        labels: Optional already-loaded `Labels` object (used as fallback for
            remote URLs and embedded video detection).
        headers: Optional HTTP headers when opening a remote URL without
            ``labels``.

    Returns:
        An `SlpFileInfo` summary, or ``None`` if ``path`` is not a readable
        HDF5/SLP file.
    """
    path_str = os.fspath(path)

    if slp._is_url(path_str):
        if labels is not None:
            return _synthesize_slp_info_from_labels(labels)
        try:
            from sleap_io.io._remote import open_url

            fh = open_url(path_str, headers=headers)
            try:
                with h5py.File(fh, "r") as f:
                    return _inspect_slp_hdf5(f, labels=None)
            finally:
                fh.close()
        except Exception:
            return None

    local_path = Path(path_str)
    if not local_path.is_file():
        return None

    try:
        with h5py.File(local_path, "r") as f:
            return _inspect_slp_hdf5(f, labels=labels)
    except OSError:
        return None


def inspect_analysis_h5_file(path: str | Path) -> AnalysisH5Info | None:
    """Inspect a SLEAP Analysis HDF5 file's schema, preset, and modalities.

    Reads only HDF5 metadata (attributes, shapes, dtypes, compression), never
    loading array payloads.

    Args:
        path: Local path to the HDF5 file.

    Returns:
        An `AnalysisH5Info` summary, or ``None`` if ``path`` is not an Analysis
        HDF5 file.
    """
    local_path = Path(os.fspath(path))
    if not local_path.is_file():
        return None

    try:
        with h5py.File(local_path, "r") as f:
            if not _is_analysis_h5(f):
                return None

            preset_raw = f.attrs.get("preset")
            preset = _decode_str(preset_raw) if preset_raw is not None else None

            ver_raw = f.attrs.get("sleap_io_version")
            sleap_io_version = _decode_str(ver_raw) if ver_raw is not None else None

            include_occluded = False
            if "tracks" in f and "include_occluded" in f["tracks"].attrs:
                include_occluded = _parse_bool_attr(
                    f["tracks"].attrs["include_occluded"]
                )
            elif "include_occluded" in f.attrs:
                include_occluded = _parse_bool_attr(f.attrs["include_occluded"])

            datasets: dict[str, dict[str, Any]] = {}

            def _visit(name: str, obj: Any) -> None:
                if not isinstance(obj, h5py.Dataset):
                    return
                dims_raw = obj.attrs.get("dims")
                dims: list[str] | None = None
                if dims_raw is not None:
                    if isinstance(dims_raw, (bytes, np.bytes_)):
                        dims_raw = dims_raw.decode("utf-8", errors="replace")
                    if isinstance(dims_raw, str):
                        try:
                            parsed = json.loads(dims_raw)
                            if isinstance(parsed, list):
                                dims = [str(x) for x in parsed]
                        except Exception:
                            dims = None
                    elif isinstance(dims_raw, (list, tuple, np.ndarray)):
                        dims = [_decode_str(x) for x in dims_raw]

                datasets[name] = {
                    "shape": [int(d) for d in obj.shape],
                    "dtype": str(obj.dtype),
                    "dims": dims,
                    "compression": obj.compression,
                }

            f.visititems(_visit)

            modalities: list[str] = []
            if "tracks" in f or "track_occupancy" in f:
                modalities.append("pose")
            if "point_states" in f:
                modalities.append("point_states")
            if "identity_names" in f or "instance_identity_inds" in f:
                modalities.append("identities")
            if "category_names" in f or "instance_category_inds" in f:
                modalities.append("categories")
            if "bboxes" in f:
                modalities.append("bboxes")
            if "centroids" in f:
                modalities.append("centroids")
            if "rois" in f:
                modalities.append("rois")
            if "masks" in f:
                modalities.append("masks")
            if "label_images" in f:
                modalities.append("label_images")
            if "events" in f or "event_types" in f:
                modalities.append("events")
            if "tracks_3d" in f or "cameras" in f:
                modalities.append("3d")
            if "embeddings" in f:
                modalities.append("embeddings")
            if (
                "frame_metadata" in f
                or "instance_metadata" in f
                or (
                    "bboxes" in f
                    and isinstance(f["bboxes"], h5py.Group)
                    and "metadata" in f["bboxes"]
                )
            ):
                modalities.append("record_metadata")

            return AnalysisH5Info(
                preset=preset,
                sleap_io_version=sleap_io_version,
                include_occluded=include_occluded,
                datasets=datasets,
                modalities=modalities,
            )
    except OSError:
        return None


def count_legacy_point_issues(labels: Labels) -> dict[str, int]:
    """Count stale hidden coordinates and visible-NaN points on pre-3.0 `Labels`.

    Works quickly on both lazy (vectorized over raw tables, without
    materializing frames) and eager `Labels`. Returns all zeros when
    ``labels.source_format_id`` is ``None`` or ``>= 3.0``, matching
    `Labels.clean_legacy_points`.

    Args:
        labels: Eager or lazily loaded `Labels` object.

    Returns:
        Dictionary with integer counts:
        ``{"stale_hidden_coords": int, "visible_nan": int, "total_affected": int}``.
    """
    source = labels.source_format_id
    if source is None or source >= slp.SLP_FORMAT_ID:
        return {"stale_hidden_coords": 0, "visible_nan": 0, "total_affected": 0}

    stale_hidden = 0
    vis_nan = 0

    if labels.is_lazy:
        store = labels._lazy_store
        for rows in (store.points_data, store.pred_points_data):
            if rows is None or len(rows) == 0:
                continue
            x = np.asarray(rows["x"], dtype=np.float64)
            y = np.asarray(rows["y"], dtype=np.float64)
            vis = np.asarray(rows["visible"], dtype=bool)
            finite_xy = np.isfinite(x) & np.isfinite(y)
            nan_xy = np.isnan(x) | np.isnan(y)
            stale_hidden += int(np.count_nonzero(~vis & finite_xy))
            vis_nan += int(np.count_nonzero(vis & nan_xy))
    else:
        for inst in labels.instances:
            pts = inst.points
            if len(pts) == 0:
                continue
            xy = np.asarray(pts["xy"], dtype=np.float64)
            vis = np.asarray(pts["visible"], dtype=bool)
            finite_xy = np.isfinite(xy).all(axis=1)
            nan_xy = np.isnan(xy).any(axis=1)
            stale_hidden += int(np.count_nonzero(~vis & finite_xy))
            vis_nan += int(np.count_nonzero(vis & nan_xy))

    return {
        "stale_hidden_coords": stale_hidden,
        "visible_nan": vis_nan,
        "total_affected": stale_hidden + vis_nan,
    }
