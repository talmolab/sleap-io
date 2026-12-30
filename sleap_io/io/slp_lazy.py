"""Lazy loading support for SLP files.

This module provides LazyDataStore and LazyFrameList classes that enable
deferred materialization of LabeledFrame and Instance objects when loading
SLP files with lazy=True.

These classes are implementation details - users interact with Labels objects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import attrs
import numpy as np

if TYPE_CHECKING:
    from sleap_io.model.category import Category
    from sleap_io.model.identity import Identity
    from sleap_io.model.instance import Instance, PredictedInstance, Track
    from sleap_io.model.labeled_frame import LabeledFrame
    from sleap_io.model.skeleton import Skeleton
    from sleap_io.model.video import Video

from sleap_io.io.slp import (
    RAW_FRAME_DTYPE,
    RAW_INSTANCE_DTYPE,
    RAW_POINT_DTYPE,
    RAW_PRED_POINT_DTYPE,
    InstanceType,
    _column_carry,
    _ColumnCarry,
    _metadata_record,
    _point_metadata_slice,
    _point_row_owners,
)
from sleap_io.model.instance import PointState, compute_point_states


def _copy_metadata_columns(columns: dict) -> dict:
    """Copy metadata columns (see `LazyDataStore.instance_metadata`)."""
    return {
        key: (values.copy(), None if present is None else present.copy())
        for key, (values, present) in columns.items()
    }


@attrs.define
class LazyDataStore:
    """Holds raw HDF5 data and provides lazy access methods.

    Attributes:
        frames_data: Normalised frame records (see
            `sleap_io.io.slp._normalize_frames`). Fields: frame_id (the row),
            video (the index into `videos`), frame_idx, instance_id_start,
            instance_id_end, is_negative, then any unknown columns.
        instances_data: Normalised instance records (see
            `sleap_io.io.slp._normalize_instances`). Fields: instance_id (the row),
            instance_type, frame_id, skeleton, track, from_predicted, score,
            point_id_start, point_id_end, tracking_score (NaN for `None`), then any
            unknown columns.
        pred_points_data: Normalised predicted point records (see
            `sleap_io.io.slp.read_pred_points`). Fields: x, y, visible, verified,
            labeled, score, then any unknown columns. Coordinates are already in the
            current convention and cleaned up for older files.
        points_data: Normalised user point records (see
            `sleap_io.io.slp.read_points`). Fields: x, y, visible, verified,
            labeled, then any unknown columns.
        videos: List of eagerly loaded Video objects.
        skeletons: List of eagerly loaded Skeleton objects.
        tracks: List of eagerly loaded Track objects.
        format_id: SLP format version.
        instance_metadata: Metadata columns of `/instances`, by key (see
            `sleap_io.io.slp._read_metadata_columns`).
        frame_metadata: Metadata columns of `/frames`, by key.
        point_metadata: Metadata columns of `/points`, by key.
        pred_point_metadata: Metadata columns of `/pred_points`, by key.
        annotation_carry: Unknown columns of the ROI, mask and label image tables
            and of the identity and category links, keyed by the annotation objects
            held here (see `sleap_io.io.slp._ColumnCarry`), or `None`.
        _source_path: Path to source SLP file (for debugging).
    """

    # Raw arrays
    frames_data: np.ndarray
    instances_data: np.ndarray
    pred_points_data: np.ndarray
    points_data: np.ndarray

    # References
    videos: list["Video"]
    skeletons: list["Skeleton"]
    tracks: list["Track"]

    # Metadata
    format_id: float
    _source_path: str | None = attrs.field(default=None, alias="source_path")

    # Per-record and per-point metadata columns, held beside the fixed raw layouts
    # so a lazy save keeps them: key -> (values, present or None).
    instance_metadata: dict = attrs.field(factory=dict, repr=False)
    frame_metadata: dict = attrs.field(factory=dict, repr=False)
    point_metadata: dict = attrs.field(factory=dict, repr=False)
    pred_point_metadata: dict = attrs.field(factory=dict, repr=False)

    # Per-frame annotation lookups: (video_idx, frame_idx) -> list[annotation]
    # These are eagerly loaded from HDF5 but attached to frames lazily.
    _centroid_by_frame: dict = attrs.field(
        factory=dict, repr=False, alias="centroid_by_frame"
    )
    _bbox_by_frame: dict = attrs.field(factory=dict, repr=False, alias="bbox_by_frame")
    _mask_by_frame: dict = attrs.field(factory=dict, repr=False, alias="mask_by_frame")
    _label_image_by_frame: dict = attrs.field(
        factory=dict, repr=False, alias="label_image_by_frame"
    )
    _roi_by_frame: dict = attrs.field(factory=dict, repr=False, alias="roi_by_frame")

    # Undistributed annotations (video=None or frame_idx=None, e.g. static ROIs)
    _undistributed_rois: list = attrs.field(factory=list, repr=False)
    _undistributed_masks: list = attrs.field(factory=list, repr=False)
    _undistributed_bboxes: list = attrs.field(factory=list, repr=False)
    _undistributed_centroids: list = attrs.field(factory=list, repr=False)
    _undistributed_label_images: list = attrs.field(factory=list, repr=False)

    # Global identity catalog and per-instance identity links (format 2.5+).
    # ``identities`` are canonical objects shared with Labels.identities;
    # ``_instance_identities`` maps global instance_id -> (identity_idx, score).
    identities: list["Identity"] = attrs.field(factory=list, repr=False)
    _instance_identities: dict = attrs.field(
        factory=dict, repr=False, alias="instance_identities"
    )
    # Per-instance re-ID embeddings (format 2.5+): instance_id -> Embedding.
    _instance_embeddings: dict = attrs.field(
        factory=dict, repr=False, alias="instance_embeddings"
    )

    # Global category catalog and per-instance category links (format 2.7+).
    # ``categories`` are canonical objects shared with Labels.categories;
    # ``_instance_categories`` maps global instance_id -> (category_idx, score).
    categories: list["Category"] = attrs.field(factory=list, repr=False)
    _instance_categories: dict = attrs.field(
        factory=dict, repr=False, alias="instance_categories"
    )
    # Per-instance category (classification) embeddings (format 2.7+):
    # instance_id -> Embedding.
    _instance_category_embeddings: dict = attrs.field(
        factory=dict, repr=False, alias="instance_category_embeddings"
    )

    # Raw RecordingSession payload for lossless lazy passthrough (format 2.8+).
    # ``sessions_json_raw`` is the verbatim variable-length ``sessions_json`` bytes
    # array; ``session_data`` is the dict of columnar ``/session_data`` arrays (see
    # slp._read_session_data). Held so a lazy re-save can copy the frame-group / 3D
    # tables verbatim without materializing frames -- the eager path drops them.
    sessions_json_raw: "np.ndarray | None" = attrs.field(
        default=None, repr=False, alias="sessions_json_raw"
    )
    session_data: "dict | None" = attrs.field(
        default=None, repr=False, alias="session_data"
    )
    # Unknown columns of the tables read into annotation objects (ROIs, masks,
    # label images) and of the identity and category links, carried through saves
    # (see slp._ColumnCarry). The pose tables carry theirs in the raw arrays above.
    annotation_carry: "_ColumnCarry | None" = attrs.field(default=None, repr=False)
    # Immutable snapshot of the video identity order at load time. The passthrough's
    # sessions_json encodes video indices, so it is only safe to copy verbatim when
    # the current video list matches this order (see slp._videos_unchanged).
    session_video_ids: tuple = attrs.field(
        default=(), repr=False, alias="session_video_ids"
    )

    def __attrs_post_init__(self) -> None:
        """Validate index bounds on construction."""
        self.validate()

    def validate(self) -> None:
        """Check that all indices are within bounds.

        Raises:
            ValueError: If any index is out of bounds.
        """
        n_frames = len(self.frames_data)
        n_instances = len(self.instances_data)
        n_points = len(self.points_data)
        n_pred_points = len(self.pred_points_data)

        if n_frames == 0:
            return  # Empty data is valid

        # Validate frame -> instance references
        max_inst_end = self.frames_data["instance_id_end"].max() if n_frames > 0 else 0
        if max_inst_end > n_instances:
            raise ValueError(
                f"Frame references instance index {max_inst_end} but only "
                f"{n_instances} instances exist."
            )

        if n_instances == 0:
            return  # No instances means no points to validate

        # Validate instance -> point references
        # Separate user instances and predicted instances
        user_mask = self.instances_data["instance_type"] == InstanceType.USER
        pred_mask = self.instances_data["instance_type"] == InstanceType.PREDICTED

        if np.any(user_mask):
            user_max_end = self.instances_data[user_mask]["point_id_end"].max()
            if user_max_end > n_points:
                raise ValueError(
                    f"User instance references point index {user_max_end} but only "
                    f"{n_points} points exist."
                )

        if np.any(pred_mask):
            pred_max_end = self.instances_data[pred_mask]["point_id_end"].max()
            if pred_max_end > n_pred_points:
                raise ValueError(
                    f"Predicted instance references pred_point index {pred_max_end} "
                    f"but only {n_pred_points} pred_points exist."
                )

    def __len__(self) -> int:
        """Return number of frames."""
        return len(self.frames_data)

    def copy(self) -> "LazyDataStore":
        """Create an independent copy with copied arrays.

        The returned copy has independent numpy arrays but shares references
        to Video, Skeleton, and Track objects. The metadata objects are shared
        because they are the canonical objects referenced by the Labels; copying
        them here would create inconsistency with Labels.videos/skeletons/tracks.

        Returns:
            A new LazyDataStore with copied arrays.
        """
        from copy import deepcopy

        new_store = LazyDataStore(
            frames_data=self.frames_data.copy(),
            instances_data=self.instances_data.copy(),
            pred_points_data=self.pred_points_data.copy(),
            points_data=self.points_data.copy(),
            videos=self.videos,  # Share references (canonical objects)
            skeletons=self.skeletons,  # Share references (canonical objects)
            tracks=self.tracks,  # Share references (canonical objects)
            identities=self.identities,  # Share references (canonical objects)
            instance_identities=dict(self._instance_identities),
            instance_embeddings=dict(self._instance_embeddings),
            categories=self.categories,  # Share references (canonical objects)
            instance_categories=dict(self._instance_categories),
            instance_category_embeddings=dict(self._instance_category_embeddings),
            format_id=self.format_id,
            source_path=self._source_path,
            instance_metadata=_copy_metadata_columns(self.instance_metadata),
            frame_metadata=_copy_metadata_columns(self.frame_metadata),
            point_metadata=_copy_metadata_columns(self.point_metadata),
            pred_point_metadata=_copy_metadata_columns(self.pred_point_metadata),
            # Keyed by the original annotation objects, so a save of the copy's
            # deep-copied annotations warns and drops these columns.
            annotation_carry=self.annotation_carry,
            centroid_by_frame={
                k: [deepcopy(c) for c in v] for k, v in self._centroid_by_frame.items()
            },
            bbox_by_frame={
                k: [deepcopy(b) for b in v] for k, v in self._bbox_by_frame.items()
            },
            mask_by_frame={
                k: [deepcopy(m) for m in v] for k, v in self._mask_by_frame.items()
            },
            label_image_by_frame={
                k: [deepcopy(li) for li in v]
                for k, v in self._label_image_by_frame.items()
            },
            roi_by_frame={
                k: [deepcopy(r) for r in v] for k, v in self._roi_by_frame.items()
            },
        )
        # Copy undistributed annotations
        new_store._undistributed_rois = [deepcopy(r) for r in self._undistributed_rois]
        new_store._undistributed_masks = [
            deepcopy(m) for m in self._undistributed_masks
        ]
        new_store._undistributed_bboxes = [
            deepcopy(b) for b in self._undistributed_bboxes
        ]
        new_store._undistributed_centroids = [
            deepcopy(c) for c in self._undistributed_centroids
        ]
        new_store._undistributed_label_images = [
            deepcopy(li) for li in self._undistributed_label_images
        ]
        return new_store

    def materialize_frame(self, idx: int) -> "LabeledFrame":
        """Create a fully materialized LabeledFrame.

        Args:
            idx: Index into frames_data array.

        Returns:
            A real LabeledFrame with real Instance objects.
        """
        from sleap_io.model.labeled_frame import LabeledFrame

        frame_row = self.frames_data[idx]
        video_id = int(frame_row["video"])
        frame_idx = int(frame_row["frame_idx"])
        inst_start = int(frame_row["instance_id_start"])
        inst_end = int(frame_row["instance_id_end"])

        instances = []
        for inst_idx in range(inst_start, inst_end):
            inst = self._materialize_instance(inst_idx)
            instances.append(inst)
        # Link user instances to the predictions in this frame they came from.
        for inst, source in zip(
            instances,
            self.instances_data["from_predicted"][inst_start:inst_end].tolist(),
        ):
            if inst_start <= source < inst_end:
                inst.from_predicted = instances[source - inst_start]

        is_negative = bool(frame_row["is_negative"])

        # Attach per-frame annotations from eagerly-loaded dicts
        key = (video_id, frame_idx)
        centroids = self._centroid_by_frame.get(key, [])
        bboxes = self._bbox_by_frame.get(key, [])
        masks = self._mask_by_frame.get(key, [])
        label_images = self._label_image_by_frame.get(key, [])
        rois = self._roi_by_frame.get(key, [])

        return LabeledFrame(
            video=self.videos[video_id],
            frame_idx=frame_idx,
            instances=instances,
            is_negative=is_negative,
            centroids=centroids,
            bboxes=bboxes,
            masks=masks,
            label_images=label_images,
            rois=rois,
            metadata=(
                _metadata_record(self.frame_metadata, idx)
                if self.frame_metadata
                else None
            ),
        )

    def _materialize_instance(self, idx: int) -> "Instance | PredictedInstance":
        """Create a single Instance from raw data.

        Args:
            idx: Index into instances_data array.

        Returns:
            Instance or PredictedInstance with populated points.
        """
        from sleap_io.model.instance import Instance, PredictedInstance

        inst_row = self.instances_data[idx]

        instance_id = idx
        instance_type = int(inst_row["instance_type"])
        skeleton_id = int(inst_row["skeleton"])
        track_id = int(inst_row["track"])
        instance_score = float(inst_row["score"])
        point_id_start = int(inst_row["point_id_start"])
        point_id_end = int(inst_row["point_id_end"])
        tracking_score = float(inst_row["tracking_score"])
        if np.isnan(tracking_score):
            tracking_score = None
        metadata = (
            _metadata_record(self.instance_metadata, idx)
            if self.instance_metadata
            else None
        )

        skeleton = self.skeletons[skeleton_id]
        track = self.tracks[track_id] if track_id >= 0 else None

        # Resolve optional per-instance global identity (format 2.5+). Joined on
        # the global instance_id; absent for older files (empty mapping -> None).
        identity = None
        identity_score = None
        if self._instance_identities:
            entry = self._instance_identities.get(instance_id)
            if entry is not None:
                identity_idx, id_score = entry
                if 0 <= identity_idx < len(self.identities):
                    identity = self.identities[identity_idx]
                    identity_score = id_score

        # Resolve the optional per-instance re-ID embedding (format 2.5+). The
        # stored `Embedding` is shared by reference; its vector array is treated as
        # immutable.
        identity_embedding = self._instance_embeddings.get(instance_id)

        # Resolve the optional per-instance global category (format 2.7+). Joined on
        # the global instance_id, mirroring identity; absent for older files.
        category = None
        category_score = None
        if self._instance_categories:
            entry = self._instance_categories.get(instance_id)
            if entry is not None:
                category_idx, cat_score = entry
                if 0 <= category_idx < len(self.categories):
                    category = self.categories[category_idx]
                    category_score = cat_score

        # Resolve the optional per-instance classification embedding (format 2.7+).
        category_embedding = self._instance_category_embeddings.get(instance_id)

        if instance_type == InstanceType.USER:
            pts_data = self.points_data[point_id_start:point_id_end]
            points_array = self._make_points_array(pts_data, skeleton)
            point_metadata = (
                _point_metadata_slice(self.point_metadata, point_id_start, point_id_end)
                if self.point_metadata
                else None
            )
            return Instance(
                points=points_array,
                skeleton=skeleton,
                track=track,
                tracking_score=tracking_score,
                identity=identity,
                identity_score=identity_score,
                identity_embedding=identity_embedding,
                category=category,
                category_score=category_score,
                category_embedding=category_embedding,
                metadata=metadata,
                point_metadata=point_metadata,
            )
        else:  # PREDICTED
            pts_data = self.pred_points_data[point_id_start:point_id_end]
            points_array = self._make_predicted_points_array(pts_data, skeleton)
            point_metadata = (
                _point_metadata_slice(
                    self.pred_point_metadata, point_id_start, point_id_end
                )
                if self.pred_point_metadata
                else None
            )
            return PredictedInstance(
                points=points_array,
                skeleton=skeleton,
                track=track,
                score=instance_score,
                tracking_score=tracking_score,
                identity=identity,
                identity_score=identity_score,
                identity_embedding=identity_embedding,
                category=category,
                category_score=category_score,
                category_embedding=category_embedding,
                metadata=metadata,
                point_metadata=point_metadata,
            )

    def _make_points_array(
        self, pts_data: np.ndarray, skeleton: "Skeleton"
    ) -> np.ndarray:
        """Create PointsArray from raw point data.

        Args:
            pts_data: Normalised point records (see `points_data`).
            skeleton: Skeleton defining node structure.

        Returns:
            Populated PointsArray.
        """
        from sleap_io.model.instance import PointsArray

        n = len(pts_data)
        points = PointsArray.empty(n)
        points["xy"][:, 0] = pts_data["x"]
        points["xy"][:, 1] = pts_data["y"]
        points["visible"] = pts_data["visible"]
        points["verified"] = pts_data["verified"]
        points["labeled"] = pts_data["labeled"]
        points["name"] = skeleton.node_names
        return points

    def _make_predicted_points_array(
        self, pts_data: np.ndarray, skeleton: "Skeleton"
    ) -> np.ndarray:
        """Create PredictedPointsArray from raw point data.

        Args:
            pts_data: Normalised predicted point records (see `pred_points_data`).
            skeleton: Skeleton defining node structure.

        Returns:
            Populated PredictedPointsArray.
        """
        from sleap_io.model.instance import PredictedPointsArray

        n = len(pts_data)
        points = PredictedPointsArray.empty(n)
        points["xy"][:, 0] = pts_data["x"]
        points["xy"][:, 1] = pts_data["y"]
        points["visible"] = pts_data["visible"]
        points["verified"] = pts_data["verified"]
        points["labeled"] = pts_data["labeled"]
        points["score"] = pts_data["score"]
        points["name"] = skeleton.node_names
        return points

    def _instances_by_row(self, frames: list["LabeledFrame"]) -> list:
        """Return the instances of materialized frames by `instances_data` row.

        Args:
            frames: The frames returned by `materialize_all`, one per row of
                `frames_data`.

        Returns:
            One entry per row of `instances_data`: the instance materialized for it,
            or `None` if no frame's range holds the row.
        """
        by_row: list = [None] * len(self.instances_data)
        starts = self.frames_data["instance_id_start"].tolist()
        for start, lf in zip(starts, frames):
            by_row[start : start + len(lf.instances)] = lf.instances
        return by_row

    def column_carry(
        self, frames: list["LabeledFrame"], replaced: dict | None = None
    ) -> "_ColumnCarry | None":
        """Collect unknown columns to carry through a save of materialized frames.

        Args:
            frames: The frames returned by `materialize_all`, one per row of
                `frames_data`.
            replaced: Maps the `id` of an annotation held here to the copy that
                replaces it in the materialized labels (for example a static ROI),
                so the copy owns its rows.

        Returns:
            A `_ColumnCarry` for the frames and their instances, and for the
            annotations and links (see `annotation_carry`), or `None` if no table
            has unknown columns.
        """
        replaced = replaced or {}
        annotation_tables = {
            name: (
                None
                if owners is None
                else tuple(
                    tuple(replaced.get(id(obj), obj) for obj in key) for key in owners
                ),
                columns,
            )
            for name, (owners, columns) in (
                self.annotation_carry.tables
                if self.annotation_carry is not None
                else {}
            ).items()
        }
        if (
            self.points_data.dtype.names == RAW_POINT_DTYPE.names
            and self.pred_points_data.dtype.names == RAW_PRED_POINT_DTYPE.names
            and self.instances_data.dtype.names == RAW_INSTANCE_DTYPE.names
            and self.frames_data.dtype.names == RAW_FRAME_DTYPE.names
        ):
            return _ColumnCarry(dict(annotation_tables)) if annotation_tables else None
        by_row = self._instances_by_row(frames)

        def point_owners() -> list:
            # Rows that no frame holds (`None`) own no points.
            return list(
                zip(
                    self.instances_data["point_id_start"].tolist(),
                    self.instances_data["point_id_end"].tolist(),
                    by_row,
                )
            )

        from sleap_io.model.instance import Instance, PredictedInstance

        pose = _column_carry(
            {
                "points": (
                    self.points_data,
                    RAW_POINT_DTYPE,
                    lambda: _point_row_owners(
                        point_owners(), Instance, len(self.points_data)
                    ),
                ),
                "pred_points": (
                    self.pred_points_data,
                    RAW_PRED_POINT_DTYPE,
                    lambda: _point_row_owners(
                        point_owners(), PredictedInstance, len(self.pred_points_data)
                    ),
                ),
                "instances": (
                    self.instances_data,
                    RAW_INSTANCE_DTYPE,
                    lambda: None if any(i is None for i in by_row) else by_row,
                ),
                "frames": (self.frames_data, RAW_FRAME_DTYPE, lambda: list(frames)),
            }
        )
        return _ColumnCarry({**pose.tables, **annotation_tables})

    def materialize_all(self) -> list["LabeledFrame"]:
        """Materialize all frames.

        Returns:
            List of all LabeledFrame objects, with `from_predicted` links resolved
            across frames.
        """
        frames = [self.materialize_frame(i) for i in range(len(self))]
        by_row = self._instances_by_row(frames)
        for inst, source in zip(by_row, self.instances_data["from_predicted"].tolist()):
            if inst is not None and 0 <= source < len(by_row):
                inst.from_predicted = by_row[source]
        return frames

    def get_user_frame_indices(self) -> list[int]:
        """Find indices of frames containing user (non-predicted) instances.

        This also includes frames marked as negative (is_negative=True), since
        those are considered user-labeled even though they have no instances.

        Returns:
            List of frame indices (into frames_data) that have at least one user
            instance or are marked as negative.
        """
        from sleap_io.io.slp import InstanceType

        result_indices: set[int] = set()

        # Find all user instances
        user_mask = self.instances_data["instance_type"] == InstanceType.USER
        if np.any(user_mask):
            # Get frame boundaries for binary search
            frame_ends = self.frames_data["instance_id_end"]

            # Use binary search to find frame for each user instance - O(n log m)
            user_instance_indices = np.where(user_mask)[0]

            # searchsorted finds insertion point; instance i is in frame fi where
            # frame_ends[fi-1] <= i < frame_ends[fi] (with frame_ends[-1] = 0)
            frame_indices = np.searchsorted(
                frame_ends, user_instance_indices, side="right"
            )

            # Get unique frame indices (already sorted by searchsorted)
            unique_frames = np.unique(frame_indices)

            # Filter out any out-of-bounds indices
            valid_mask = unique_frames < len(self.frames_data)
            result_indices.update(unique_frames[valid_mask].tolist())

        # Also include negative frames
        result_indices.update(np.flatnonzero(self.frames_data["is_negative"]).tolist())

        return sorted(result_indices)

    def to_numpy(
        self,
        video: "Video | None" = None,
        untracked: bool = False,
        return_confidence: bool = False,
        user_instances: bool = True,
        return_states: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Build numpy array directly from raw data (fast path).

        This method builds the output array directly from raw HDF5 data without
        creating any Instance or LabeledFrame objects, providing significant
        performance improvement for workflows that only need numpy output.

        Args:
            video: Video to filter by. If None, uses the first video.
            untracked: If True, index by instance order instead of tracks.
                If False (default), organize instances by their track assignment.
            return_confidence: If True, include confidence as third coordinate.
                For user instances, confidence is set to 1.0.
            user_instances: If True (default), prefer user instances over predicted
                instances. If False, only include predicted instances.
            return_states: If True, also return an `int8` array of shape
                (n_frames, n_tracks, n_nodes) with the `PointState` of every point.

        Returns:
            Array of shape (n_frames, n_tracks, n_nodes, 2) or
            (n_frames, n_tracks, n_nodes, 3) if return_confidence is True.
            Missing data is filled with np.nan. If return_states is True, a tuple
            `(points, states)`.
        """
        # Step 1: Determine video_id to filter
        if video is None:
            video_id = 0
        else:
            video_id = self.videos.index(video)

        # Step 2: Filter frames by video and get frame range
        frames_data = self.frames_data
        video_mask = frames_data["video"] == video_id
        video_frame_data = frames_data[video_mask]

        # Get frame index range for this video. The frame axis always starts at
        # frame 0 so that row `i` is frame `i` (matches eager).
        first_frame, last_frame = 0, 0
        if len(video_frame_data) > 0:
            frame_indices = video_frame_data["frame_idx"]
            first_frame = min(first_frame, int(frame_indices.min()))
            last_frame = int(frame_indices.max())

        # Use video length when available so output spans the full video.
        video_obj = (
            video
            if video is not None
            else (self.videos[video_id] if video_id < len(self.videos) else None)
        )
        if video_obj is not None:
            video_length = len(video_obj)
            if video_length > 0:
                last_frame = max(last_frame, video_length - 1)

        n_frames = last_frame - first_frame + 1

        # Step 3: Determine output dimensions
        skeleton = self.skeletons[-1]  # Use last skeleton (consistent with eager)
        n_nodes = len(skeleton.nodes)

        # Count max instances across frames (matches eager behavior)
        n_instances = self._count_max_instances_per_frame(
            video_frame_data, user_instances
        )

        # Single instance case with at most one track forces untracked mode
        # (matches eager behavior)
        is_single_instance = n_instances == 1
        untracked = untracked or (is_single_instance and len(self.tracks) <= 1)

        if untracked:
            n_tracks = n_instances
        else:
            # Use track count (can be 0 if no tracks)
            n_tracks = len(self.tracks)

        n_coords = 3 if return_confidence else 2

        # Step 4: Allocate output array
        output = np.full(
            (n_frames, n_tracks, n_nodes, n_coords), np.nan, dtype="float32"
        )
        states = np.full(
            (n_frames, n_tracks, n_nodes), PointState.UNLABELED, dtype="int8"
        )

        # Step 5: Build frame_idx to data index mapping
        frame_idx_to_data = {}
        for data_idx, row in enumerate(video_frame_data):
            frame_idx_to_data[int(row["frame_idx"])] = (row, data_idx)

        # Step 6: Fill from raw data
        for frame_idx in range(first_frame, last_frame + 1):
            if frame_idx not in frame_idx_to_data:
                continue

            frame_row, _ = frame_idx_to_data[frame_idx]
            out_idx = frame_idx - first_frame
            self._fill_frame_numpy(
                output[out_idx],
                frame_row,
                untracked=untracked,
                return_confidence=return_confidence,
                user_instances=user_instances,
                states=states[out_idx],
            )

        if return_states:
            return output, states
        return output

    def _count_max_instances_per_frame(
        self,
        video_frame_data: np.ndarray,
        user_instances: bool,
    ) -> int:
        """Count maximum instances across frames for untracked mode.

        This matches the eager implementation: when user_instances=True,
        counts max(n_user, n_predicted); when user_instances=False, counts
        only predicted instances.

        Args:
            video_frame_data: Filtered frame data for a single video.
            user_instances: Whether to include user instances.

        Returns:
            Maximum number of instances in any frame.
        """
        max_count = 0
        for frame_row in video_frame_data:
            inst_start = int(frame_row["instance_id_start"])
            inst_end = int(frame_row["instance_id_end"])

            n_user = 0
            n_pred = 0
            for i in range(inst_start, inst_end):
                if self.instances_data[i]["instance_type"] == InstanceType.USER:
                    n_user += 1
                else:
                    n_pred += 1

            if user_instances:
                # When user_instances=True (and predicted_instances=True implicitly),
                # count max of either user or predicted (matches eager behavior)
                frame_count = max(n_user, n_pred)
            else:
                # When user_instances=False, only count predicted instances
                frame_count = n_pred

            max_count = max(max_count, frame_count)

        return max_count

    def _fill_frame_numpy(
        self,
        output: np.ndarray,
        frame_row: np.ndarray,
        untracked: bool,
        return_confidence: bool,
        user_instances: bool,
        states: np.ndarray,
    ) -> None:
        """Fill a single frame's slice of the output array.

        Args:
            output: Output array slice of shape (n_tracks, n_nodes, n_coords).
            frame_row: Row from frames_data for this frame.
            untracked: Whether to use untracked (arbitrary order) indexing.
            return_confidence: Whether to include confidence scores.
            user_instances: Whether to prefer user instances.
            states: `int8` array slice of shape (n_tracks, n_nodes) to fill with
                the `PointState` of each point.
        """
        inst_start = int(frame_row["instance_id_start"])
        inst_end = int(frame_row["instance_id_end"])

        if untracked:
            # Fill instances in arbitrary order
            # When user_instances=True: prefer user instances, then add predicted
            #   instances that don't overlap
            # When user_instances=False: only include predicted instances
            j = 0
            instances_to_process = []

            # Separate instances by type
            user_insts = []
            pred_insts = []
            for i in range(inst_start, inst_end):
                if self.instances_data[i]["instance_type"] == InstanceType.USER:
                    user_insts.append(i)
                else:
                    pred_insts.append(i)

            if user_instances:
                # First collect user instances
                if user_insts:
                    instances_to_process.extend(user_insts)

                    # Check if this is single-instance case (n_instances == 1)
                    # In that case, we don't add predicted instances
                    is_single_instance = output.shape[0] == 1
                    if not is_single_instance:
                        # Add predicted instances that don't overlap with user instances
                        for pred_idx in pred_insts:
                            pred_row = self.instances_data[pred_idx]
                            skip = False

                            for user_idx in user_insts:
                                user_row = self.instances_data[user_idx]
                                # Skip if user and predicted share same track
                                user_track = int(user_row["track"])
                                pred_track = int(pred_row["track"])
                                if (
                                    user_track >= 0
                                    and pred_track >= 0
                                    and user_track == pred_track
                                ):
                                    skip = True
                                    break
                                # Skip if linked via from_predicted
                                from_pred = int(user_row["from_predicted"])
                                inst_id = int(pred_row["instance_id"])
                                if from_pred == inst_id:
                                    skip = True
                                    break

                            if not skip:
                                instances_to_process.append(pred_idx)
                else:
                    # No user instances, use predicted
                    instances_to_process.extend(pred_insts)
            else:
                # Only include predicted instances
                instances_to_process.extend(pred_insts)

            # Fill output
            for inst_idx in instances_to_process:
                if j >= output.shape[0]:
                    break
                self._fill_instance_numpy(
                    output[j],
                    inst_idx,
                    return_confidence,
                    states[j],
                )
                j += 1
        else:
            # Organize by track
            # Build track -> instance mapping, preferring user instances
            track_to_inst = {}

            # First pass: add predicted instances
            for i in range(inst_start, inst_end):
                inst_row = self.instances_data[i]
                if inst_row["instance_type"] == InstanceType.PREDICTED:
                    track_id = int(inst_row["track"])
                    if track_id >= 0:
                        track_to_inst[track_id] = i

            # Second pass: add user instances (overwriting predicted if same track)
            if user_instances:
                for i in range(inst_start, inst_end):
                    inst_row = self.instances_data[i]
                    if inst_row["instance_type"] == InstanceType.USER:
                        track_id = int(inst_row["track"])
                        if track_id >= 0:
                            track_to_inst[track_id] = i

            # Fill output by track
            for track_id, inst_idx in track_to_inst.items():
                if track_id < output.shape[0]:
                    self._fill_instance_numpy(
                        output[track_id],
                        inst_idx,
                        return_confidence,
                        states[track_id],
                    )

    def _fill_instance_numpy(
        self,
        output: np.ndarray,
        inst_idx: int,
        return_confidence: bool,
        states: np.ndarray,
    ) -> None:
        """Fill instance points into output array.

        Args:
            output: Output array slice of shape (n_nodes, n_coords).
            inst_idx: Index into instances_data.
            return_confidence: Whether to include confidence scores.
            states: `int8` array slice of shape (n_nodes,) to fill with the
                `PointState` of each point.
        """
        inst_row = self.instances_data[inst_idx]
        point_id_start = int(inst_row["point_id_start"])
        point_id_end = int(inst_row["point_id_end"])

        if int(inst_row["instance_type"]) == InstanceType.USER:
            pts_data = self.points_data[point_id_start:point_id_end]
            if return_confidence:
                # User instances have confidence of 1.0
                output[:, 2] = 1.0
        else:  # PREDICTED
            pts_data = self.pred_points_data[point_id_start:point_id_end]
            if return_confidence:
                output[:, 2] = pts_data["score"]

        # Hidden points have no location in the output, as in `Instance.numpy()`.
        xy = np.column_stack([pts_data["x"], pts_data["y"]])
        visible = pts_data["visible"]
        output[:, :2] = np.where(visible[:, None], xy, np.nan)
        states[:] = compute_point_states(xy, visible, pts_data["labeled"])


class LazyFrameList:
    """List-like proxy that materializes LabeledFrame objects on access.

    This provides backward compatibility for code that accesses
    labels.labeled_frames directly. Frames are created on-demand when
    accessed via indexing or iteration.

    Mutations are blocked with helpful error messages suggesting to call
    labels.materialize() first.
    """

    def __init__(self, store: LazyDataStore) -> None:
        """Initialize with a LazyDataStore.

        Args:
            store: The LazyDataStore containing raw frame data.
        """
        self._store = store
        self._supplementary: list["LabeledFrame"] = []

    def __len__(self) -> int:
        """Return number of frames."""
        return len(self._store) + len(self._supplementary)

    def __getitem__(self, idx: int | slice) -> "LabeledFrame | list[LabeledFrame]":
        """Get frame(s) by index or slice.

        Args:
            idx: Integer index or slice object.

        Returns:
            A single LabeledFrame for integer indexing, or a list of
            LabeledFrames for slicing.

        Raises:
            IndexError: If index is out of range.
        """
        n = len(self)
        n_store = len(self._store)

        if isinstance(idx, slice):
            # Handle slice
            indices = range(*idx.indices(n))
            results = []
            for i in indices:
                if i < n_store:
                    results.append(self._store.materialize_frame(i))
                else:
                    results.append(self._supplementary[i - n_store])
            return results

        # Handle negative indexing
        if idx < 0:
            idx = n + idx

        # Bounds check
        if idx < 0 or idx >= n:
            raise IndexError(f"Index {idx} out of range for {n} frames")

        if idx < n_store:
            return self._store.materialize_frame(idx)
        return self._supplementary[idx - n_store]

    def __iter__(self) -> Iterator["LabeledFrame"]:
        """Iterate over frames, materializing each."""
        for i in range(len(self._store)):
            yield self._store.materialize_frame(i)
        yield from self._supplementary

    def __repr__(self) -> str:
        """Return informative representation."""
        return f"LazyFrameList(n_frames={len(self)})"

    def _mutation_error(self, operation: str) -> RuntimeError:
        """Create a RuntimeError with helpful guidance for blocked mutations.

        Args:
            operation: Name of the blocked operation.

        Returns:
            RuntimeError with guidance message.
        """
        return RuntimeError(
            f"Cannot {operation} on LazyFrameList (lazy-loaded Labels).\n\n"
            f"To modify, first materialize the Labels:\n"
            f"    labels = labels.materialize()\n"
            f"    labels.labeled_frames.{operation}(...)"
        )

    def append(self, item: "LabeledFrame") -> None:
        """Block append with helpful error.

        Raises:
            RuntimeError: Always, with guidance to materialize first.
        """
        raise self._mutation_error("append")

    def extend(self, items: list["LabeledFrame"]) -> None:
        """Block extend with helpful error.

        Raises:
            RuntimeError: Always, with guidance to materialize first.
        """
        raise self._mutation_error("extend")

    def insert(self, idx: int, item: "LabeledFrame") -> None:
        """Block insert with helpful error.

        Raises:
            RuntimeError: Always, with guidance to materialize first.
        """
        raise self._mutation_error("insert")

    def __setitem__(self, idx: int, value: "LabeledFrame") -> None:
        """Block item assignment with helpful error.

        Raises:
            RuntimeError: Always, with guidance to materialize first.
        """
        raise self._mutation_error("__setitem__")

    def __delitem__(self, idx: int) -> None:
        """Block item deletion with helpful error.

        Raises:
            RuntimeError: Always, with guidance to materialize first.
        """
        raise self._mutation_error("__delitem__")
