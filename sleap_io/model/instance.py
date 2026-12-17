"""Data structures for data associated with a single instance such as an animal.

The `Instance` class is a SLEAP data structure that contains a collection of points that
correspond to landmarks within a `Skeleton`.

`PredictedInstance` additionally contains metadata associated with how the instance was
estimated, such as confidence scores.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import attrs
import numpy as np

from sleap_io.model.category import Category, to_category
from sleap_io.model.embedding import Embedding
from sleap_io.model.identity import Identity
from sleap_io.model.record_metadata import (
    PointMetadata,
    RecordMetadata,
    get_attrs_state,
    remap_point_metadata,
    set_attrs_state,
    to_metadata,
    to_point_metadata,
)
from sleap_io.model.skeleton import Node, NodeOrIndex, Skeleton, Symmetry

if TYPE_CHECKING:
    from sleap_io.model.bbox import BoundingBox
    from sleap_io.model.centroid import Centroid
    from sleap_io.model.mask import SegmentationMask
    from sleap_io.model.roi import ROI


class PointState(IntEnum):
    """The state of a single point, derived from its flags and coordinates.

    The numbering matches COCO's keypoint visibility `v` (mapping `ABSENT` to 0).

    Attributes:
        UNLABELED: The source said nothing about this node (not `labeled` and not
            `visible`). Training should ignore it.
        OCCLUDED: Labeled and not visible, with an estimated location (COCO `v=1`).
        VISIBLE: Visible, with a location (COCO `v=2`).
        ABSENT: Labeled and not visible, with no location (occluded at an unknown
            position, out of view, or absent).
    """

    UNLABELED = 0
    OCCLUDED = 1
    VISIBLE = 2
    ABSENT = 3


def compute_point_states(
    xy: np.ndarray, visible: np.ndarray, labeled: np.ndarray
) -> np.ndarray:
    """Derive the `PointState` of each point from its flags and coordinates.

    Args:
        xy: Coordinates of shape `(..., 2)`. NaN means "no location".
        visible: Boolean `visible` flags of shape `(...)`.
        labeled: Boolean `labeled` flags of shape `(...)`.

    Returns:
        An `int8` array of shape `(...)` holding `PointState` values.

    Notes:
        A visible point is always labeled (`labeled | visible`), and a visible point
        without a location is treated as hidden (`ABSENT`).
    """
    visible = np.asarray(visible, dtype=bool)
    labeled = np.asarray(labeled, dtype=bool) | visible
    located = np.isfinite(xy).all(axis=-1)
    states = np.full(visible.shape, PointState.ABSENT, dtype="int8")
    states[located] = PointState.OCCLUDED
    states[located & visible] = PointState.VISIBLE
    states[~labeled] = PointState.UNLABELED
    return states


def _renamed_field(key, stacklevel: int = 3):
    """Map the field name used before sleap-io 0.10 onto its new name, with a warning.

    `complete` was renamed `verified` in sleap-io 0.10. It keeps working as an alias
    of `verified` when indexing a points array, so code written against older
    releases (such as the SLEAP app) runs unchanged.

    Args:
        key: An index into a points array.
        stacklevel: The `stacklevel` of the warning, to name the caller's line.

    Returns:
        `key`, with `"complete"` (alone or in a list of field names) replaced by
        `"verified"`.
    """
    if isinstance(key, str):
        if key != "complete":
            return key
    elif not (
        isinstance(key, list)
        and any(isinstance(k, str) and k == "complete" for k in key)
    ):
        return key
    warnings.warn(
        'The points field "complete" is now called "verified" (sleap-io 0.10); '
        '"complete" is an alias that will be removed in a future release.',
        DeprecationWarning,
        stacklevel=stacklevel,
    )
    if isinstance(key, str):
        return "verified"
    return ["verified" if k == "complete" else k for k in key]


class _PointRecord(np.record):
    """One point of a points array, accepting `"complete"` as an alias of `"verified"`.

    `points[i]` and iterating over a points array give these records, so code that
    reads `points[i]["complete"]` (written against sleap-io < 0.10) keeps working.
    """

    def __getitem__(self, key):
        """Read a field, accepting `"complete"` as an alias of `"verified"`."""
        # Fast path, as in `PointsArray.__getitem__`.
        if not isinstance(key, (str, list)) or (type(key) is str and key != "complete"):
            return super().__getitem__(key)
        if self.dtype.names and "complete" not in self.dtype.names:
            key = _renamed_field(key, stacklevel=3)
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        """Set a field, accepting `"complete"` as an alias of `"verified"`."""
        if not isinstance(key, (str, list)) or (type(key) is str and key != "complete"):
            super().__setitem__(key, value)
            return
        if self.dtype.names and "complete" not in self.dtype.names:
            key = _renamed_field(key, stacklevel=3)
        super().__setitem__(key, value)


def _point_record_dtype(fields: list) -> np.dtype:
    """Return a points dtype whose single elements are `_PointRecord`s.

    It compares equal to the plain structured dtype of the same fields.
    """
    return np.dtype((_PointRecord, np.dtype(fields)))


class PointsArray(np.ndarray):
    """A specialized array for storing instance points data.

    This class ensures that the array always uses the correct dtype and provides
    convenience methods for working with point data.

    The structured dtype includes the following fields:
        - xy: A float64 array of shape (2,) containing the x, y coordinates. NaN means
          the point has no location.
        - visible: A boolean indicating if the point is visible in the image. `False`
          covers both occluded and out-of-view points.
        - verified: A boolean set by the SLEAP GUI when a human placed, moved, or
          toggled the visibility of this point. Stored but not interpreted by
          sleap-io. Named `complete` before sleap-io 0.10.
        - labeled: A boolean indicating that the source annotated this node. `False`
          means the point is unlabeled and should be ignored by training. Defaults
          to `True`; a visible point is always treated as labeled.
        - name: An object dtype containing the name of the node

    `points["complete"]` reads and writes `verified`, with a `DeprecationWarning`.
    """

    def __getitem__(self, key):
        """Index the array, accepting `"complete"` as an alias of `"verified"`."""
        # Fast path: only a `str` (or subclass) equal to "complete", or a list, can
        # be renamed. Testing the type first never compares an array key with `!=`.
        if not isinstance(key, (str, list)) or (type(key) is str and key != "complete"):
            return super().__getitem__(key)
        return super().__getitem__(self._field_key(key))

    def __setitem__(self, key, value):
        """Set values, accepting `"complete"` as an alias of `"verified"`."""
        if not isinstance(key, (str, list)) or (type(key) is str and key != "complete"):
            super().__setitem__(key, value)
            return
        super().__setitem__(self._field_key(key), value)

    def _field_key(self, key):
        """Return `key` with the `complete` alias resolved (see `_renamed_field`).

        An array that still has a real `complete` field (the dtype used before
        sleap-io 0.10, while it is being upgraded) is indexed as it is.
        """
        names = self.dtype.names
        if names is None or "complete" in names:
            return key
        return _renamed_field(key, stacklevel=4)

    @classmethod
    def _get_dtype(cls):
        """Get the dtype for points array.

        Returns:
            np.dtype: A structured numpy dtype with fields for xy coordinates,
                visible, verified and labeled flags, and node names.
        """
        # Cache the dtype at the class level for performance
        # Use cls.__dict__ to check if defined on this class (not inherited)
        if "_cached_dtype" not in cls.__dict__:
            cls._cached_dtype = _point_record_dtype(
                [
                    ("xy", "<f8", (2,)),  # 64-bit (8-byte) little-endian double, ndim=2
                    ("visible", "bool"),
                    ("verified", "bool"),
                    ("labeled", "bool"),
                    (
                        "name",
                        "O",
                    ),  # object dtype to store pointers to python string objects
                ]
            )
        return cls._cached_dtype

    @classmethod
    def empty(cls, length: int) -> "PointsArray":
        """Create an empty points array with the appropriate dtype.

        Args:
            length: The number of points (nodes) to allocate in the array.

        Returns:
            PointsArray: An array of the specified length where every point is labeled,
                not visible, not verified and has no location (NaN coordinates).
        """
        dtype = cls._get_dtype()
        arr = np.zeros(length, dtype=dtype).view(cls)
        arr["xy"] = np.nan
        arr["labeled"] = True
        arr["name"] = None
        return arr

    @classmethod
    def from_array(cls, array: np.ndarray) -> "PointsArray":
        """Convert an existing array to a PointsArray with the appropriate dtype.

        Args:
            array: A numpy array to convert. Can be a structured array or a regular
                array. If a regular array, it is assumed to have columns for x, y
                coordinates and optionally visible, verified and labeled flags.

        Returns:
            PointsArray: A structured array view of the input data with the appropriate
                dtype.

        Notes:
            If the input is a structured array with fields matching the target dtype,
            those fields will be copied. A legacy `complete` field is copied into
            `verified`, and a missing `labeled` field defaults to `True`. Otherwise, a
            best-effort conversion is made:

            - First two columns (or first 2D element) are interpreted as x, y coords
            - Third column (if present) is interpreted as visible flag
            - Fourth column (if present) is interpreted as verified flag
            - Fifth column (if present) is interpreted as labeled flag

            If visibility is not provided, it is inferred from NaN values in the x
            coordinate.
        """
        dtype = cls._get_dtype()

        # If already the right type, just view as PointsArray
        if isinstance(array, np.ndarray) and array.dtype == dtype:
            return array.view(cls)

        # Otherwise, create a new array with the right dtype
        new_array = cls.empty(len(array))

        # Copy available fields
        if isinstance(array, np.ndarray) and array.dtype.fields is not None:
            # Structured array, copy matching fields
            _copy_point_fields(new_array, array)
        elif isinstance(array, np.ndarray):
            # Regular array, assume x, y coordinates
            new_array["xy"] = array[:, 0:2]

            # Default visibility based on NaN
            new_array["visible"] = ~np.isnan(array[:, 0])

            # If there are more columns, assume they are visible, verified, labeled
            if array.shape[1] >= 3:
                new_array["visible"] = array[:, 2].astype(bool)

            if array.shape[1] >= 4:
                new_array["verified"] = array[:, 3].astype(bool)

            if array.shape[1] >= 5:
                new_array["labeled"] = array[:, 4].astype(bool)

        return new_array

    @classmethod
    def from_dict(cls, points_dict: dict, skeleton: Skeleton) -> "PointsArray":
        """Create a PointsArray from a dictionary of node points.

        Args:
            points_dict: A dictionary mapping nodes (as Node objects, indices, or
                strings) to point data. Each point should be an array-like with at least
                2 elements for x, y coordinates, and optionally visible, verified and
                labeled flags.
            skeleton: The Skeleton object that defines the nodes.

        Returns:
            PointsArray: A structured array with the appropriate dtype containing the
                point data from the dictionary.

        Notes:
            For each entry in the points_dict:
            - First two values are treated as x, y coordinates
            - Third value (if present) is treated as visible flag
            - Fourth value (if present) is treated as verified flag
            - Fifth value (if present) is treated as labeled flag

            If visibility is not provided, it is inferred from NaN values in the x
            coordinate. Nodes missing from the dictionary are labeled, not visible and
            have no location (NaN coordinates).
        """
        points = cls.empty(len(skeleton))

        for node, data in points_dict.items():
            if isinstance(node, (Node, str)):
                node = skeleton.index(node)

            points[node]["xy"] = data[:2]

            idx = 2
            if len(data) > idx:
                points[node]["visible"] = data[idx]
            else:
                points[node]["visible"] = ~np.isnan(data[0])

            idx += 1
            if len(data) > idx:
                points[node]["verified"] = data[idx]

            idx += 1
            if len(data) > idx:
                points[node]["labeled"] = data[idx]

        return points


def _copy_point_fields(target: PointsArray, source: np.ndarray) -> None:
    """Copy fields by name from a structured array into a points array.

    A legacy `complete` field (sleap-io < 0.10) is copied into `verified`. Fields that
    the source lacks keep the defaults of `PointsArray.empty`.

    Args:
        target: The points array to fill, with the current dtype.
        source: A structured array with any subset of the point fields.
    """
    names = source.dtype.names
    for field_name in target.dtype.names:
        if field_name in names:
            target[field_name] = source[field_name]
    if "complete" in names and "verified" not in names:
        target["verified"] = source["complete"]


class PredictedPointsArray(PointsArray):
    """A specialized array for storing predicted instance points data with scores.

    This extends the PointsArray class to include score information for each point.

    The structured dtype includes the following fields:
        - xy: A float64 array of shape (2,) containing the x, y coordinates. NaN means
          the point has no location.
        - score: A float64 containing the confidence score for the point
        - visible: A boolean indicating if the point is visible in the image.
        - verified: A boolean set by the SLEAP GUI when a human placed, moved, or
          toggled the visibility of this point. Stored but not interpreted by
          sleap-io. Named `complete` before sleap-io 0.10.
        - labeled: A boolean indicating that the model produced an output for this
          node. `False` marks nodes a partial-skeleton model has no output for.
          Defaults to `True`.
        - name: An object dtype containing the name of the node
    """

    @classmethod
    def _get_dtype(cls):
        """Get the dtype for predicted points array with scores.

        Returns:
            np.dtype: A structured numpy dtype with fields for xy coordinates,
                score, visible, verified and labeled flags, and node names.
        """
        # Cache the dtype at the class level for performance
        # Use cls.__dict__ to check if defined on this class (not inherited)
        if "_cached_dtype" not in cls.__dict__:
            cls._cached_dtype = _point_record_dtype(
                [
                    ("xy", "<f8", (2,)),  # 64-bit (8-byte) little-endian double, ndim=2
                    ("score", "<f8"),  # 64-bit (8-byte) little-endian double
                    ("visible", "bool"),
                    ("verified", "bool"),
                    ("labeled", "bool"),
                    (
                        "name",
                        "O",
                    ),  # object dtype to store pointers to python string objects
                ]
            )
        return cls._cached_dtype

    @classmethod
    def from_array(cls, array: np.ndarray) -> "PredictedPointsArray":
        """Convert an existing array to a PredictedPointsArray with appropriate dtype.

        Args:
            array: A numpy array to convert. Can be a structured array or a regular
                array. If a regular array, it is assumed to have columns for x, y
                coordinates, scores, and optionally visible, verified and labeled
                flags.

        Returns:
            PredictedPointsArray: A structured array view of the input data with the
                appropriate dtype.

        Notes:
            If the input is a structured array with fields matching the target dtype,
            those fields will be copied. A legacy `complete` field is copied into
            `verified`, and a missing `labeled` field defaults to `True`. Otherwise, a
            best-effort conversion is made:

            - First two columns (or first 2D element) are interpreted as x, y coords
            - Third column (if present) is interpreted as the score
            - Fourth column (if present) is interpreted as visible flag
            - Fifth column (if present) is interpreted as verified flag
            - Sixth column (if present) is interpreted as labeled flag

            If visibility is not provided, it is inferred from NaN values in the x
            coordinate.
        """
        dtype = cls._get_dtype()

        # If already the right type, just view as PredictedPointsArray
        if isinstance(array, np.ndarray) and array.dtype == dtype:
            return array.view(cls)

        # Otherwise, create a new array with the right dtype
        new_array = cls.empty(len(array))

        # Copy available fields
        if isinstance(array, np.ndarray) and array.dtype.fields is not None:
            # Structured array, copy matching fields
            _copy_point_fields(new_array, array)
        elif isinstance(array, np.ndarray):
            # Regular array, assume x, y coordinates
            new_array["xy"] = array[:, 0:2]

            # Default visibility based on NaN
            new_array["visible"] = ~np.isnan(array[:, 0])

            # If there's a third column, assume it's the score
            if array.shape[1] >= 3:
                new_array["score"] = array[:, 2]

            # If there are more columns, assume they are visible, verified, labeled
            if array.shape[1] >= 4:
                new_array["visible"] = array[:, 3].astype(bool)

            if array.shape[1] >= 5:
                new_array["verified"] = array[:, 4].astype(bool)

            if array.shape[1] >= 6:
                new_array["labeled"] = array[:, 5].astype(bool)

        return new_array

    @classmethod
    def from_dict(cls, points_dict: dict, skeleton: Skeleton) -> "PredictedPointsArray":
        """Create a PredictedPointsArray from a dictionary of node points.

        Args:
            points_dict: A dictionary mapping nodes (as Node objects, indices, or
                strings) to point data. Each point should be an array-like with at least
                2 elements for x, y coordinates, and optionally score, visible,
                verified and labeled flags.
            skeleton: The Skeleton object that defines the nodes.

        Returns:
            PredictedPointsArray: A structured array with the appropriate dtype
                containing the point data from the dictionary.

        Notes:
            For each entry in the points_dict:
            - First two values are treated as x, y coordinates
            - Third value (if present) is treated as score
            - Fourth value (if present) is treated as visible flag
            - Fifth value (if present) is treated as verified flag
            - Sixth value (if present) is treated as labeled flag

            If visibility is not provided, it is inferred from NaN values in the x
            coordinate. Nodes missing from the dictionary are labeled, not visible and
            have no location (NaN coordinates).
        """
        points = cls.empty(len(skeleton))

        for node, data in points_dict.items():
            if isinstance(node, (Node, str)):
                node = skeleton.index(node)

            points[node]["xy"] = data[:2]

            # Score is the third element
            idx = 2
            if len(data) > idx:
                points[node]["score"] = data[idx]
                idx += 1

            # Visibility is the fourth element (or third if no score)
            if len(data) > idx:
                points[node]["visible"] = data[idx]
            else:
                points[node]["visible"] = ~np.isnan(data[0])

            idx += 1
            # Verification is the fifth element
            if len(data) > idx:
                points[node]["verified"] = data[idx]

            idx += 1
            # Labeled is the sixth element
            if len(data) > idx:
                points[node]["labeled"] = data[idx]

        return points


_UNMAPPED_MODES = ("unlabeled", "absent")


def _check_unmapped(unmapped: str | None) -> str:
    """Validate the `unmapped` argument of the skeleton-changing methods.

    Args:
        unmapped: How to fill nodes without a source point: `"unlabeled"`,
            `"absent"`, or `None` for the default: `"absent"` (hidden, as sleap-io
            < 0.10 did), or `"unlabeled"` when the format 3.0 defaults are on (see
            `sleap_io.set_v3_defaults`).

    Returns:
        `"unlabeled"` or `"absent"`.

    Raises:
        ValueError: If `unmapped` is not one of the supported values.
    """
    if unmapped is None:
        from sleap_io.io.format_defaults import get_v3_defaults

        return "unlabeled" if get_v3_defaults() else "absent"
    if unmapped not in _UNMAPPED_MODES:
        raise ValueError(
            f"unmapped must be one of {_UNMAPPED_MODES}, got {unmapped!r}."
        )
    return unmapped


def _has_flags(*flags: np.ndarray | bool | None) -> bool:
    """Return whether any of the optional flag arguments was given."""
    return any(flag is not None for flag in flags)


def _xy_with_unlabeled_as_nan(points: PointsArray) -> np.ndarray:
    """Return a copy of the coordinates with NaN for unlabeled points.

    Args:
        points: A points array.

    Returns:
        A `(n_nodes, 2)` array of coordinates. Points that are neither labeled nor
        visible carry no information, so their coordinates are NaN.
    """
    unlabeled = ~(points["labeled"] | points["visible"])
    return np.where(unlabeled.reshape(-1, 1), np.nan, points["xy"])


def _apply_point_flags(
    points: PointsArray,
    visible: np.ndarray | bool | None,
    labeled: np.ndarray | bool | None,
    verified: np.ndarray | bool | None,
) -> None:
    """Set the flag fields of a points array where values are given.

    Args:
        points: The points array to modify in place.
        visible: Values for the `visible` field, or `None` to leave it unchanged.
        labeled: Values for the `labeled` field, or `None` to leave it unchanged.
        verified: Values for the `verified` field, or `None` to leave it unchanged.

    Raises:
        ValueError: If a value can't be broadcast to `(n_nodes,)`.
    """
    for name, value in (
        ("visible", visible),
        ("labeled", labeled),
        ("verified", verified),
    ):
        if value is not None:
            points[name] = np.broadcast_to(np.asarray(value, dtype=bool), points.shape)


def _is_node_spec(obj: Any) -> bool:
    """Return whether `obj` is a single node specifier (`int`, `str`, or `Node`)."""
    return isinstance(obj, (str, Node)) or (
        isinstance(obj, (int, np.integer)) and not isinstance(obj, bool)
    )


def _resolve_node_index(skeleton: Skeleton, node: NodeOrIndex) -> int:
    """Resolve a node index, name, or `Node` to a non-negative skeleton index.

    Args:
        skeleton: The `Skeleton` to resolve `node` against.
        node: A node index (positive or negative integer), string name, or `Node`.

    Returns:
        A non-negative index in `range(len(skeleton))`.

    Raises:
        ValueError: If `node` is not a valid node specification, is not found in
            `skeleton`, or is an out-of-range index.
    """
    n_nodes = len(skeleton)
    if isinstance(node, (int, np.integer)) and not isinstance(node, bool):
        idx = int(node)
        if idx < 0:
            idx += n_nodes
        if not (0 <= idx < n_nodes):
            raise ValueError(
                f"Node index {int(node)} is out of range for skeleton with "
                f"{n_nodes} nodes."
            )
        return idx
    if isinstance(node, (str, Node)):
        try:
            return skeleton.index(node)
        except KeyError as err:
            raise ValueError(f"Node {node!r} not found in skeleton.") from err
    raise ValueError(
        f"Invalid node specification {node!r}; expected int, str, or Node."
    )


def _pairs_to_permutation(
    skeleton: Skeleton,
    pairs: (
        tuple[NodeOrIndex, NodeOrIndex]
        | Symmetry
        | Iterable[tuple[NodeOrIndex, NodeOrIndex] | Symmetry]
        | None
    ),
) -> list[int]:
    """Build a pull-index permutation list from swap pairs or skeleton symmetries.

    Args:
        skeleton: The `Skeleton` defining the nodes and symmetries.
        pairs: A single 2-tuple pair, a single `Symmetry`, an iterable of pairs or
            `Symmetry` objects, or `None` to use `skeleton.symmetries`.

    Returns:
        A list `perm` of length `len(skeleton)` where `new[i] = old[perm[i]]`.

    Raises:
        ValueError: If `pairs is None` and `skeleton.symmetries` is empty, if any
            pair is malformed, if any node is unknown or out of range, or if any
            node appears in more than one pair.
    """
    if pairs is None:
        if not skeleton.symmetries:
            raise ValueError(
                "Skeleton has no symmetries defined; pass explicit `pairs` to swap."
            )
        raw_pairs: Iterable[Any] = skeleton.symmetry_inds
    elif isinstance(pairs, Symmetry):
        raw_pairs = [pairs]
    elif (
        isinstance(pairs, tuple)
        and len(pairs) == 2
        and all(_is_node_spec(item) for item in pairs)
    ):
        raw_pairs = [pairs]
    elif isinstance(pairs, (str, bytes, Mapping)) or not isinstance(pairs, Iterable):
        raise ValueError(
            f"Invalid `pairs` argument {pairs!r}; expected a 2-tuple, Symmetry, "
            "or iterable of pairs."
        )
    else:
        raw_pairs = pairs

    perm = list(range(len(skeleton)))
    seen: set[int] = set()
    for pair in raw_pairs:
        if isinstance(pair, Symmetry):
            a_spec, b_spec = pair
        else:
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Iterable):
                raise ValueError(
                    "Each swap pair must be a 2-element pair or Symmetry, "
                    f"got {pair!r}."
                )
            pair_items = list(pair)
            if len(pair_items) != 2:
                raise ValueError(
                    f"Each swap pair must contain exactly 2 nodes, got {pair!r}."
                )
            a_spec, b_spec = pair_items

        a = _resolve_node_index(skeleton, a_spec)
        b = _resolve_node_index(skeleton, b_spec)

        if a == b:
            if a in seen:
                raise ValueError(
                    f"Node {skeleton.nodes[a].name!r} (index {a}) appears in "
                    "multiple swap pairs."
                )
            seen.add(a)
            continue

        if a in seen or b in seen:
            dup = a if a in seen else b
            raise ValueError(
                f"Node {skeleton.nodes[dup].name!r} (index {dup}) appears in "
                "multiple swap pairs."
            )
        seen.add(a)
        seen.add(b)
        perm[a] = b
        perm[b] = a

    return perm


def _mapping_to_permutation(
    skeleton: Skeleton,
    mapping: Mapping[NodeOrIndex, NodeOrIndex] | Sequence[int] | np.ndarray,
) -> list[int]:
    """Build a pull-index permutation list from a node mapping or index sequence.

    Args:
        skeleton: The `Skeleton` defining the nodes.
        mapping: Either a dictionary `{src_node: dst_node}` specifying a bijection
            on a subset of nodes (moving data at `src_node` into `dst_node`), or a
            1D sequence/array of length `len(skeleton)` containing a permutation of
            `range(len(skeleton))` where `new[i] = old[mapping[i]]`.

    Returns:
        A list `perm` of length `len(skeleton)` where `new[i] = old[perm[i]]`.

    Raises:
        ValueError: If `mapping` is malformed, non-bijective, wrong length, or
            references unknown or out-of-range nodes.
    """
    n_nodes = len(skeleton)
    if isinstance(mapping, Mapping):
        resolved: dict[int, int] = {}
        for src, dst in mapping.items():
            src_idx = _resolve_node_index(skeleton, src)
            dst_idx = _resolve_node_index(skeleton, dst)
            if src_idx in resolved:
                raise ValueError(
                    f"Duplicate source node in mapping: "
                    f"{skeleton.nodes[src_idx].name!r} (index {src_idx})."
                )
            resolved[src_idx] = dst_idx
        if set(resolved.keys()) != set(resolved.values()):
            raise ValueError(
                "Mapping must be a bijection on the mapped nodes "
                "(source and destination node sets must match)."
            )
        perm = list(range(n_nodes))
        for src_idx, dst_idx in resolved.items():
            perm[dst_idx] = src_idx
        return perm

    if isinstance(mapping, (str, bytes)) or not isinstance(
        mapping, (Sequence, np.ndarray)
    ):
        raise ValueError(
            f"Invalid `mapping` argument {mapping!r}; expected a dict mapping "
            "nodes or a sequence of node indices."
        )

    if isinstance(mapping, np.ndarray) and mapping.ndim != 1:
        raise ValueError(
            f"Permutation array must be 1-dimensional, got shape {mapping.shape}."
        )

    if len(mapping) != n_nodes:
        raise ValueError(
            f"Permutation length ({len(mapping)}) must match skeleton node count "
            f"({n_nodes})."
        )

    perm = []
    for elem in mapping:
        if not isinstance(elem, (int, np.integer)) or isinstance(elem, bool):
            raise ValueError(
                f"Permutation entries must be integers, got {elem!r} "
                f"({type(elem).__name__})."
            )
        perm.append(int(elem))

    if set(perm) != set(range(n_nodes)):
        raise ValueError(
            f"Permutation must contain each index in range({n_nodes}) exactly "
            f"once, got {perm}."
        )
    return perm


@attrs.define(eq=False)
class Track:
    """An object that represents the same animal/object across multiple detections.

    This allows tracking of unique entities in the video over time and space.

    A `Track` may also be used to refer to unique identity classes that span multiple
    videos, such as `"female mouse"`.

    Attributes:
        name: A name given to this track for identification purposes.

    Notes:
        `Track`s are compared by identity. This means that unique track objects with the
        same name are considered to be different.
    """

    name: str = ""

    def matches(self, other: "Track", method: str = "name") -> bool:
        """Check if this track matches another track.

        Args:
            other: Another track to compare with.
            method: Matching method - "name" (match by name) or "identity"
                (match by object identity).

        Returns:
            True if the tracks match according to the specified method.
        """
        if method == "name":
            return self.name == other.name
        elif method == "identity":
            return self is other
        else:
            raise ValueError(f"Unknown matching method: {method}")

    def similarity_to(self, other: "Track") -> dict[str, any]:
        """Calculate similarity metrics with another track.

        Args:
            other: Another track to compare with.

        Returns:
            A dictionary with similarity metrics:
            - 'same_name': Whether the tracks have the same name
            - 'same_identity': Whether the tracks are the same object
            - 'name_similarity': Simple string similarity score (0-1)
        """
        # Calculate simple string similarity
        if self.name and other.name:
            # Simple character overlap similarity
            common_chars = set(self.name.lower()) & set(other.name.lower())
            all_chars = set(self.name.lower()) | set(other.name.lower())
            name_similarity = len(common_chars) / len(all_chars) if all_chars else 0
        else:
            name_similarity = 1.0 if self.name == other.name else 0.0

        return {
            "same_name": self.name == other.name,
            "same_identity": self is other,
            "name_similarity": name_similarity,
        }


def _on_setattr_point_metadata(
    instance: "Instance", attribute: attrs.Attribute, value: Any
) -> PointMetadata:
    """Convert and bind `point_metadata` to the instance's point count on set."""
    return to_point_metadata(value, n_points=len(instance.points))


def _on_setattr_points(instance: "Instance", attribute: attrs.Attribute, value: Any):
    """Rebind `point_metadata` to the new point count when `points` is replaced.

    Columns of the old length are kept, so a save still refuses them, but columns
    set afterwards are checked against the new number of points.
    """
    point_metadata = getattr(instance, "point_metadata", None)
    if point_metadata is not None and point_metadata.n_points not in (
        None,
        len(value),
    ):
        object.__setattr__(
            instance,
            "point_metadata",
            PointMetadata._from_validated(dict(point_metadata), n_points=len(value)),
        )
    return value


@attrs.define(auto_attribs=True, slots=True, eq=False)
class Instance:
    """This class represents a ground truth instance such as an animal.

    An `Instance` has a set of landmarks (points) that correspond to a `Skeleton`. Each
    point is associated with a `Node` in the skeleton. The points are stored in a
    structured numpy array with columns for x, y, visible, verified, labeled and name.

    Each point carries two independent flags plus its coordinates (see `PointState`):
    `visible` (visible in the image), `labeled` (the source annotated this node;
    `False` means unlabeled), and coordinates where NaN means "no location". A
    visible point is always treated as labeled. `verified` records that a human acted
    on the node and is not interpreted by sleap-io.

    The `Instance` may also be associated with a `Track` which links multiple instances
    together across frames or videos.

    Attributes:
        points: A numpy structured array with columns for xy, visible, verified,
            labeled and name. The array should have shape `(n_nodes,)`. This
            representation is useful for performance efficiency when working with
            large datasets.
        skeleton: The `Skeleton` that describes the `Node`s and `Edge`s associated with
            this instance.
        track: An optional `Track` associated with a unique animal/object across frames
            or videos.
        tracking_score: The score associated with the `Track` assignment. This is
            typically the value from the score matrix used in an identity assignment.
            This is `None` if the instance is not associated with a track or if the
            track was assigned manually.
        identity: An optional `Identity` representing the global, ground-truth animal
            this instance belongs to (persistent across videos/sessions). Unlike
            `track` (an ephemeral, video-local tracklet), `Identity` is the cross-file
            re-identification key. `None` if no global identity is assigned.
        identity_score: The score associated with the `identity` assignment (e.g. the
            cosine similarity to a re-ID gallery prototype). This is `None` if the
            instance has no identity or the identity was assigned manually. Kept
            separate from `tracking_score` (short-term tracklet vs long-term identity).
        from_predicted: The `PredictedInstance` (if any) that this instance was
            initialized from. This is used with human-in-the-loop workflows.
        identity_embedding: An optional `Embedding` describing this instance's
            appearance for re-identification (e.g. a vector produced by a re-ID
            model). ``None`` by default.
        category: An optional `Category` representing the *class* this instance
            belongs to (e.g. ``"female_fly"``, ``"fur_shaved"``), typically
            assigned by classification or re-ID. Mirrors `identity` but groups by
            class rather than individual. `None` if no category is assigned.
        category_score: The score associated with the `category` assignment (e.g.
            the classifier confidence). `None` if the instance has no category or
            the category was assigned manually.
        category_embedding: An optional `Embedding` describing this instance's
            appearance for classification (the vector the `category` was
            classified from). ``None`` by default.
        metadata: A dictionary of per-instance values (for example COCO's
            ``iscrowd`` or annotation id). Values must be ``bool``, ``int``,
            ``float``, ``str`` or ``None`` (missing); see
            `sleap_io.model.record_metadata`. Empty by default.
        point_metadata: A mapping from metadata keys to 1-D arrays aligned to
            the instance's skeleton nodes (length ``len(skeleton)``). Values may
            be ``bool``, ``int``, ``float`` or ``str`` with ``None`` (or ``NaN``
            for floats) for missing points; see
            `sleap_io.model.record_metadata`. Empty by default.
    """

    points: PointsArray = attrs.field(
        eq=attrs.cmp_using(eq=np.array_equal), on_setattr=_on_setattr_points
    )
    skeleton: Skeleton
    track: Track | None = None
    tracking_score: float | None = None
    identity: Identity | None = None
    identity_score: float | None = None
    category: Category | None = attrs.field(default=None, converter=to_category)
    category_score: float | None = None
    from_predicted: "PredictedInstance | None" = None
    identity_embedding: Embedding | None = attrs.field(default=None, repr=False)
    category_embedding: Embedding | None = attrs.field(default=None, repr=False)
    metadata: RecordMetadata = attrs.field(
        factory=RecordMetadata, converter=to_metadata, repr=False
    )
    point_metadata: PointMetadata = attrs.field(
        factory=PointMetadata,
        converter=to_point_metadata,
        on_setattr=_on_setattr_point_metadata,
        repr=False,
    )

    @classmethod
    def empty(
        cls,
        skeleton: Skeleton,
        track: Track | None = None,
        tracking_score: float | None = None,
        identity: Identity | None = None,
        identity_score: float | None = None,
        category: Category | None = None,
        category_score: float | None = None,
        identity_embedding: Embedding | None = None,
        category_embedding: Embedding | None = None,
        from_predicted: "PredictedInstance | None" = None,
    ) -> "Instance":
        """Create an empty instance with no points.

        Args:
            skeleton: The `Skeleton` that this `Instance` is associated with.
            track: An optional `Track` associated with a unique animal/object across
                frames or videos.
            tracking_score: The score associated with the `Track` assignment. This is
                typically the value from the score matrix used in an identity
                assignment. This is `None` if the instance is not associated with a
                track or if the track was assigned manually.
            identity: An optional global `Identity` for this instance.
            identity_score: The score associated with the `identity` assignment.
            category: An optional `Category` (class) for this instance.
            category_score: The score associated with the `category` assignment.
            identity_embedding: An optional re-ID `Embedding` for this instance.
            category_embedding: An optional classification `Embedding` for this
                instance.
            from_predicted: The `PredictedInstance` (if any) that this instance was
                initialized from. This is used with human-in-the-loop workflows.

        Returns:
            An `Instance` with a points array of shape `(n_nodes,)` where every point
            is labeled, not visible and has no location (NaN coordinates).
        """
        points = PointsArray.empty(len(skeleton))
        points["name"] = skeleton.node_names

        return cls(
            points=points,
            skeleton=skeleton,
            track=track,
            tracking_score=tracking_score,
            identity=identity,
            identity_score=identity_score,
            category=category,
            category_score=category_score,
            identity_embedding=identity_embedding,
            category_embedding=category_embedding,
            from_predicted=from_predicted,
        )

    @classmethod
    def _convert_points(
        cls, points_data: np.ndarray | dict | list, skeleton: Skeleton
    ) -> PointsArray:
        """Convert points to a structured numpy array if needed."""
        if isinstance(points_data, dict):
            return PointsArray.from_dict(points_data, skeleton)
        elif isinstance(points_data, (list, np.ndarray)):
            if isinstance(points_data, list):
                points_data = np.array(points_data)

            points = PointsArray.from_array(points_data)
            points["name"] = skeleton.node_names
            return points
        else:
            raise ValueError("points must be a numpy array or dictionary.")

    @classmethod
    def from_numpy(
        cls,
        points_data: np.ndarray,
        skeleton: Skeleton,
        track: Track | None = None,
        tracking_score: float | None = None,
        identity: Identity | None = None,
        identity_score: float | None = None,
        category: Category | None = None,
        category_score: float | None = None,
        identity_embedding: Embedding | None = None,
        category_embedding: Embedding | None = None,
        from_predicted: "PredictedInstance | None" = None,
        *,
        visible: np.ndarray | bool | None = None,
        labeled: np.ndarray | bool | None = None,
        verified: np.ndarray | bool | None = None,
        point_metadata: Mapping | None = None,
    ) -> "Instance":
        """Create an instance object from a numpy array.

        Args:
            points_data: A numpy array of shape `(n_nodes, D)` corresponding to the
                points of the skeleton. Values of `np.nan` indicate "missing" nodes and
                will be reflected in the "visible" field.

                If `D == 2`, the array should have columns for x and y.
                If `D == 3`, the array should have columns for x, y and visible.
                If `D == 4`, the array should have columns for x, y, visible and
                verified.
                If `D == 5`, the array should have columns for x, y, visible,
                verified and labeled.

                If this is provided as a structured array, it will be used without copy
                if it has the correct dtype. Otherwise, a new structured array will be
                created reusing the provided data.
            skeleton: The `Skeleton` that this `Instance` is associated with. It should
                have `n_nodes` nodes.
            track: An optional `Track` associated with a unique animal/object across
                frames or videos.
            tracking_score: The score associated with the `Track` assignment. This is
                typically the value from the score matrix used in an identity
                assignment. This is `None` if the instance is not associated with a
                track or if the track was assigned manually.
            identity: An optional global `Identity` for this instance.
            identity_score: The score associated with the `identity` assignment.
            category: An optional `Category` (class) for this instance.
            category_score: The score associated with the `category` assignment.
            identity_embedding: An optional re-ID `Embedding` for this instance.
            category_embedding: An optional classification `Embedding` for this
                instance.
            from_predicted: The `PredictedInstance` (if any) that this instance was
                initialized from. This is used with human-in-the-loop workflows.
            visible: Optional boolean `visible` flags of shape `(n_nodes,)` (or a
                scalar). If `None` (the default), visibility comes from `points_data`
                (NaN coordinates are not visible). Pass `visible=False` with finite
                coordinates to store occluded points with an estimated location.
            labeled: Optional boolean `labeled` flags of shape `(n_nodes,)` (or a
                scalar). If `None` (the default), every point is labeled.
            verified: Optional boolean `verified` flags of shape `(n_nodes,)` (or a
                scalar). If `None` (the default), no point is verified.
            point_metadata: Optional mapping of per-point metadata keys to 1-D
                arrays or sequences of length `n_nodes`. The arrays are copied.

        Returns:
            An `Instance` object with the specified points.
        """
        inst = cls(
            points=points_data,
            skeleton=skeleton,
            track=track,
            tracking_score=tracking_score,
            identity=identity,
            identity_score=identity_score,
            category=category,
            category_score=category_score,
            identity_embedding=identity_embedding,
            category_embedding=category_embedding,
            from_predicted=from_predicted,
            # Don't share another instance's `PointMetadata` (its copies are deep).
            point_metadata=copy.copy(point_metadata),
        )
        if _has_flags(visible, labeled, verified):
            if np.may_share_memory(inst.points, points_data):
                # Don't modify the caller's array, which is used without a copy.
                inst.points = inst.points.copy()
            _apply_point_flags(inst.points, visible, labeled, verified)
        return inst

    def __attrs_post_init__(self):
        """Convert the points array and bind point metadata after initialization."""
        self._upgrade_points()

        # Ensure points have node names
        if "name" in self.points.dtype.names and not all(self.points["name"]):
            self.points["name"] = self.skeleton.node_names

        self._bind_point_metadata()

    def _bind_point_metadata(self) -> None:
        """Validate `point_metadata` lengths against `self.points` and bind it."""
        point_metadata = self.point_metadata
        if not point_metadata and point_metadata.n_points is None:
            # Fast path for the usual empty mapping: nothing to validate.
            point_metadata._n_points = len(self.points)
            return
        bound = to_point_metadata(point_metadata, n_points=len(self.points))
        object.__setattr__(self, "point_metadata", bound)

    def _upgrade_points(self):
        """Convert the points to the current structured dtype if needed.

        This converts lists, plain arrays and dictionaries, and upgrades points arrays
        with the dtype used before sleap-io 0.10 (`complete` instead of `verified`
        and no `labeled` field), for example from an old pickle.
        """
        if (
            not isinstance(self.points, PointsArray)
            or "labeled" not in self.points.dtype.names
        ):
            self.points = self._convert_points(self.points, self.skeleton)

    def __getstate__(self) -> dict[str, Any]:
        """Return the state for pickling and copying."""
        return get_attrs_state(self)

    def __setstate__(self, state: dict[str, Any] | tuple) -> None:
        """Restore the state when unpickling or copying.

        Unpickling doesn't call `__init__` (or `__attrs_post_init__`), so this also
        fills fields missing from older pickles with their defaults and upgrades
        points arrays saved with an older dtype.

        Args:
            state: A dictionary of field values, or a tuple in field order (pickles
                made with attrs < 22.2).
        """
        set_attrs_state(self, state)
        self._upgrade_points()
        self._bind_point_metadata()

    def numpy(
        self,
        invisible_as_nan: bool = True,
    ) -> np.ndarray:
        """Return the instance points as a `(n_nodes, 2)` numpy array.

        Args:
            invisible_as_nan: If `True` (the default), points that are not visible will
                be set to `np.nan`. If `False`, hidden points keep their stored
                coordinates (an occluded estimate, or NaN if they have no location),
                and unlabeled points are `np.nan`.

        Returns:
            A numpy array of shape `(n_nodes, 2)` corresponding to the points of the
            skeleton. Values of `np.nan` indicate "missing" nodes.

        Notes:
            This will always return a copy of the array.

            If you need to avoid making a copy, just access the `Instance.points["xy"]`
            attribute directly. This will not replace invisible points with `np.nan`.
        """
        if invisible_as_nan:
            return np.where(
                self.points["visible"].reshape(-1, 1), self.points["xy"], np.nan
            )
        else:
            return _xy_with_unlabeled_as_nan(self.points)

    @property
    def centroid_xy(self) -> tuple[float, float] | None:
        """Mean of visible point coordinates as ``(x, y)``, or ``None``.

        Returns:
            A tuple ``(x, y)`` representing the center of mass of all visible
            points, or ``None`` if no points are visible.
        """
        pts = self.numpy(invisible_as_nan=True)
        visible = ~np.isnan(pts[:, 0])
        if not visible.any():
            return None
        return float(pts[visible, 0].mean()), float(pts[visible, 1].mean())

    def to_centroid(
        self,
        method: str = "center_of_mass",
        node: int | str | None = None,
        fallback: str | None = None,
        error_on_empty: bool = False,
        **kwargs,
    ) -> "Centroid":
        """Create a ``Centroid`` from this instance.

        Delegates to ``Centroid.from_pose()``. A ``PredictedInstance`` yields a
        ``PredictedCentroid`` carrying its ``score``; any other instance yields a
        ``UserCentroid``. Metadata (``track``, ``tracking_score``, ``identity``,
        ``identity_score``, ``identity_embedding``, ``category``,
        ``category_score``, ``category_embedding``, ``instance=self``) is
        propagated.

        Args:
            method: Computation method (``"center_of_mass"``, ``"bbox_center"``,
                ``"geometric_median"``, or ``"anchor"``).
            node: Node specification for the ``"anchor"`` method. Can be a node
                name (str) or index (int).
            fallback: For the ``"anchor"`` method, a non-anchor method to fall
                back to when the anchor node is occluded.
            error_on_empty: If ``True``, raise ``ValueError`` when there are no
                visible points instead of returning a degenerate (NaN) centroid.
            **kwargs: Additional keyword arguments passed to the centroid
                constructor.

        Returns:
            A ``UserCentroid`` or ``PredictedCentroid`` depending on the
            instance type.

        Raises:
            ValueError: For an unknown ``method``, a missing ``node`` for the
                ``"anchor"`` method, an invalid ``node`` type, or (when
                ``error_on_empty`` is ``True``) when there are no visible points.
        """
        from sleap_io.model.centroid import Centroid

        return Centroid.from_pose(
            self,
            method=method,
            node=node,
            fallback=fallback,
            error_on_empty=error_on_empty,
            **kwargs,
        )

    def to_bbox(
        self,
        mode: str = "tight",
        size: float | tuple[float, float] | None = None,
        padding: float | tuple[float, float] = 0.0,
        node: int | str | None = None,
        center_method: str = "center_of_mass",
        rotated: bool = False,
        error_on_empty: bool = False,
    ) -> "BoundingBox":
        """Create a bounding box from this instance.

        A ``PredictedInstance`` yields a ``PredictedBoundingBox`` carrying its
        ``score``; any other instance yields a ``UserBoundingBox``. Metadata
        (``track``, ``tracking_score``, ``identity``, ``identity_score``,
        ``identity_embedding``, ``category``, ``category_score``,
        ``category_embedding``, ``instance=self``) is propagated.

        Args:
            mode: ``"tight"`` to fit the visible points, or ``"centered"`` to
                build a fixed-``size`` box centered on a computed centroid.
            size: Box size for ``mode="centered"``. A scalar yields a square box;
                a ``(w, h)`` tuple sets width and height independently. Required
                for ``mode="centered"``.
            padding: Amount to inflate the box outward. Scalar applies to both
                axes; a ``(px, py)`` tuple applies per-axis. Negative values
                shrink the box.
            node: Node specification passed to the centroid computation for
                ``mode="centered"`` with ``center_method="anchor"``.
            center_method: Centroid method used to locate the box center for
                ``mode="centered"`` (see :meth:`to_centroid`).
            rotated: For ``mode="tight"``, if ``True`` fit a minimum-area oriented
                box from the convex hull of visible points; otherwise fit an
                axis-aligned box.
            error_on_empty: If ``True``, raise ``ValueError`` when there are no
                visible points instead of returning a degenerate (NaN) box.

        Returns:
            A ``BoundingBox`` enclosing the instance (or NaN corners if empty).

        Raises:
            ValueError: For an unknown ``mode``, a missing ``size`` for
                ``mode="centered"``, or (when ``error_on_empty`` is ``True``)
                when there are no visible points.
        """
        from sleap_io.model.bbox import PredictedBoundingBox, UserBoundingBox
        from sleap_io.model.roi import (
            _apply_padding,
            _geometry_to_bbox_coords,
            _pose_to_geometry,
        )

        nan = float("nan")
        angle = 0.0

        if mode == "tight":
            pts = self.numpy(invisible_as_nan=True)
            visible = ~np.isnan(pts[:, 0])
            if not visible.any():
                if error_on_empty:
                    raise ValueError("No visible points to compute bounding box.")
                x1 = y1 = x2 = y2 = nan
            elif rotated:
                hull = _pose_to_geometry(
                    pts, self.skeleton.edge_inds, method="convex_hull"
                )
                x1, y1, x2, y2, angle = _geometry_to_bbox_coords(hull, rotated=True)
                x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, padding)
            else:
                vis = pts[visible]
                x1 = float(vis[:, 0].min())
                y1 = float(vis[:, 1].min())
                x2 = float(vis[:, 0].max())
                y2 = float(vis[:, 1].max())
                x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, padding)
        elif mode == "centered":
            if size is None:
                raise ValueError("'size' is required for mode='centered'.")
            centroid = self.to_centroid(
                method=center_method, node=node, error_on_empty=error_on_empty
            )
            if centroid.is_empty:
                x1 = y1 = x2 = y2 = nan
            else:
                cx, cy = centroid.xy
                if isinstance(size, (tuple, list)):
                    w, h = size
                else:
                    w = h = size
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                x1, y1, x2, y2 = _apply_padding(x1, y1, x2, y2, padding)
        else:
            raise ValueError(f"Unknown mode {mode!r}. Expected 'tight' or 'centered'.")

        kwargs = dict(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            angle=angle,
            track=self.track,
            tracking_score=self.tracking_score,
            identity=self.identity,
            identity_score=self.identity_score,
            identity_embedding=self.identity_embedding,
            category=self.category,
            category_score=self.category_score,
            category_embedding=self.category_embedding,
            instance=self,
        )
        if isinstance(self, PredictedInstance):
            return PredictedBoundingBox(score=self.score, **kwargs)
        return UserBoundingBox(**kwargs)

    def to_roi(
        self,
        method: str = "shapes",
        node_radius: float = 0.0,
        edge_radius: float = 0.0,
        radius: float = 0.0,
        quad_segs: int = 8,
        error_on_empty: bool = False,
    ) -> "ROI":
        """Create a region-of-interest geometry from this instance.

        A ``PredictedInstance`` yields a ``PredictedROI`` carrying its ``score``;
        any other instance yields a ``UserROI``. Metadata (``track``,
        ``tracking_score``, ``identity``, ``identity_score``,
        ``identity_embedding``, ``category``, ``category_score``,
        ``category_embedding``, ``instance=self``) is propagated.

        Args:
            method: ``"shapes"`` to union buffered node points and/or edge
                segments, or ``"convex_hull"`` to take the convex hull of the
                visible points.
            node_radius: Buffer radius around each visible node (``"shapes"``
                only).
            edge_radius: Buffer radius around each fully-visible edge segment
                (``"shapes"`` only).
            radius: Optional buffer applied to the convex hull
                (``"convex_hull"`` only).
            quad_segs: Number of segments used to approximate a quarter circle
                when buffering.
            error_on_empty: If ``True``, raise ``ValueError`` when the resulting
                geometry is empty instead of returning an empty-geometry ROI.

        Returns:
            A ``ROI`` whose geometry encloses the instance (an empty ``Polygon``
            if there are no visible points).

        Raises:
            ValueError: If ``method="shapes"`` with both ``node_radius`` and
                ``edge_radius`` equal to 0 (a misconfiguration, always raised),
                for an unknown ``method``, or (when ``error_on_empty`` is
                ``True``) when the resulting geometry is empty.
        """
        from sleap_io.model.roi import PredictedROI, UserROI, _pose_to_geometry

        # Misconfiguration: raise before the empty-points check so that an empty
        # instance still surfaces the error.
        if method == "shapes" and node_radius == 0 and edge_radius == 0:
            raise ValueError(
                "method='shapes' requires at least one of node_radius or "
                "edge_radius to be > 0."
            )

        geom = _pose_to_geometry(
            self.numpy(invisible_as_nan=True),
            self.skeleton.edge_inds,
            method=method,
            node_radius=node_radius,
            edge_radius=edge_radius,
            radius=radius,
            quad_segs=quad_segs,
        )

        if geom.is_empty and error_on_empty:
            raise ValueError("No visible points to compute ROI geometry.")

        kwargs = dict(
            geometry=geom,
            track=self.track,
            tracking_score=self.tracking_score,
            identity=self.identity,
            identity_score=self.identity_score,
            identity_embedding=self.identity_embedding,
            category=self.category,
            category_score=self.category_score,
            category_embedding=self.category_embedding,
            instance=self,
        )
        if isinstance(self, PredictedInstance):
            return PredictedROI(score=self.score, **kwargs)
        return UserROI(**kwargs)

    def to_mask(self, height: int, width: int, **roi_kwargs) -> "SegmentationMask":
        """Rasterize this instance's ROI geometry into a segmentation mask.

        Equivalent to ``self.to_roi(**roi_kwargs).to_mask(height, width)``,
        except that a zero-area hull (``method="convex_hull"`` over fewer than
        three visible points yields a ``Point`` or ``LineString``) rasterizes to
        an all-background mask here instead of raising. A ``PredictedInstance``
        yields a ``PredictedSegmentationMask`` carrying its ``score``; any other
        instance yields a ``UserSegmentationMask``. Metadata is propagated.

        Args:
            height: Height of the output mask in pixels.
            width: Width of the output mask in pixels.
            **roi_kwargs: Keyword arguments forwarded to :meth:`to_roi` (e.g.
                ``method``, ``node_radius``, ``edge_radius``, ``radius``,
                ``quad_segs``, ``error_on_empty``).

        Returns:
            A ``SegmentationMask`` with the rasterized geometry (all background
            if the geometry is empty or has zero area).

        Raises:
            ValueError: Propagated from :meth:`to_roi` for a ``"shapes"``
                misconfiguration, an unknown method, or (when
                ``error_on_empty`` is ``True``) an empty geometry.
        """
        from shapely.geometry import MultiPolygon, Polygon

        error_on_empty = roi_kwargs.pop("error_on_empty", False)
        roi = self.to_roi(error_on_empty=error_on_empty, **roi_kwargs)

        # A non-empty but non-fillable geometry (e.g. convex_hull of <3 visible
        # points -> Point/LineString) has zero area; rasterize it as all
        # background rather than letting _rasterize_geometry raise a TypeError.
        rasterizable = isinstance(roi.geometry, (Polygon, MultiPolygon))
        if roi.geometry.is_empty or not rasterizable:
            from sleap_io.model.mask import (
                PredictedSegmentationMask,
                UserSegmentationMask,
            )

            empty = np.zeros((height, width), dtype=bool)
            kwargs = dict(
                track=self.track,
                tracking_score=self.tracking_score,
                identity=self.identity,
                identity_score=self.identity_score,
                category=self.category,
                instance=self,
            )
            if isinstance(self, PredictedInstance):
                return PredictedSegmentationMask.from_numpy(
                    empty, score=self.score, **kwargs
                )
            return UserSegmentationMask.from_numpy(empty, **kwargs)

        return roi.to_mask(height, width)

    def __getitem__(self, node: int | str | Node) -> np.ndarray:
        """Return the point associated with a node."""
        if type(node) is not int:
            node = self.skeleton.index(node)

        return self.points[node]

    def __setitem__(self, node: int | str | Node, value):
        """Set the point associated with a node.

        Args:
            node: The node to set the point for. Can be an integer index, string name,
                or Node object.
            value: A tuple or array-like of length 2 containing (x, y) coordinates.

        Notes:
            This sets the point coordinates and marks the point as visible and
            labeled. It doesn't change `verified`.
        """
        if type(node) is not int:
            node = self.skeleton.index(node)

        if len(value) < 2:
            raise ValueError("Value must have at least 2 elements (x, y)")

        self.points[node]["xy"] = value[:2]
        self.points[node]["visible"] = True
        self.points[node]["labeled"] = True

    def __len__(self) -> int:
        """Return the number of points in the instance."""
        return len(self.points)

    def __repr__(self) -> str:
        """Return a readable representation of the instance."""
        pts = self.numpy().tolist()
        track = f'"{self.track.name}"' if self.track is not None else self.track

        return f"Instance(points={pts}, track={track})"

    @property
    def n_visible(self) -> int:
        """Return the number of visible points in the instance."""
        return sum(self.points["visible"])

    @property
    def n_labeled(self) -> int:
        """Return the number of labeled points in the instance.

        A visible point always counts as labeled.
        """
        return int(np.count_nonzero(self.points["labeled"] | self.points["visible"]))

    @property
    def point_states(self) -> np.ndarray:
        """Return the `PointState` of each point as an `int8` array of `(n_nodes,)`.

        The states are derived from the `visible` and `labeled` flags and whether
        the coordinates are finite; see `compute_point_states`.
        """
        return compute_point_states(
            self.points["xy"], self.points["visible"], self.points["labeled"]
        )

    @property
    def is_empty(self) -> bool:
        """Return `True` if no labeled point on the instance has a location.

        An instance whose points are all occluded with estimated locations is not
        empty, while one whose points are all unlabeled or without a location is.
        """
        located = np.isfinite(self.points["xy"]).all(axis=1)
        labeled = self.points["labeled"] | self.points["visible"]
        return not bool((labeled & located).any())

    def _node_indices(self, nodes: int | str | Node | Iterable) -> list[int]:
        """Resolve one node or several nodes to indices into the points array.

        Args:
            nodes: A node index, name or `Node`, or an iterable of those.

        Returns:
            A list of node indices.
        """
        if isinstance(nodes, (int, np.integer, str, Node)):
            nodes = [nodes]
        return [
            int(node)
            if isinstance(node, (int, np.integer))
            else self.skeleton.index(node)
            for node in nodes
        ]

    def set_unlabeled(self, nodes: int | str | Node | Iterable) -> None:
        """Mark points as unlabeled: not labeled, not visible, and no location.

        Unlabeled points carry no information and are ignored by training.

        Args:
            nodes: A node index, name or `Node`, or an iterable of those.
        """
        inds = self._node_indices(nodes)
        self.points["labeled"][inds] = False
        self.points["visible"][inds] = False
        self.points["xy"][inds] = np.nan

    def set_hidden(
        self, nodes: int | str | Node | Iterable, keep_location: bool = False
    ) -> None:
        """Mark points as labeled but not visible.

        Args:
            nodes: A node index, name or `Node`, or an iterable of those.
            keep_location: If `False` (the default), the coordinates are cleared to
                NaN ("hidden, no location"). If `True`, the current coordinates are
                kept as an estimate of the occluded location.

        Notes:
            Code that sets `points["visible"] = False` directly should clear the
            coordinates itself unless they are a real estimate, since finite
            coordinates on a hidden point are used as an occluded location.
        """
        inds = self._node_indices(nodes)
        self.points["labeled"][inds] = True
        self.points["visible"][inds] = False
        if not keep_location:
            self.points["xy"][inds] = np.nan

    def _apply_point_permutation(self, perm: list[int]) -> None:
        """Permute all non-`name` fields of `self.points` and `point_metadata` in place.

        Args:
            perm: A validated permutation of `range(len(self.skeleton))` such that
                `new[i] = old[perm[i]]`.
        """
        for field_name in self.points.dtype.names:
            if field_name != "name":
                self.points[field_name] = self.points[field_name][perm]
        for key, values in list(self.point_metadata.items()):
            self.point_metadata._set_raw(key, values[perm])

    def swap_points(
        self,
        pairs: (
            tuple[NodeOrIndex, NodeOrIndex]
            | Symmetry
            | Iterable[tuple[NodeOrIndex, NodeOrIndex] | Symmetry]
            | None
        ) = None,
    ) -> None:
        """Swap keypoint data between pairs of nodes in place.

        Swaps all point fields (`xy`, `visible`, `verified`, `labeled`, `score`
        on `PredictedInstance`, and every column in `point_metadata`) while
        keeping `points["name"]` aligned with `skeleton.node_names`.

        Args:
            pairs: Which pairs of nodes to swap:
                - `None` (default): swap every symmetric pair in
                  `self.skeleton.symmetries`.
                - A single 2-tuple `(node_a, node_b)` of node indices, names, or
                  `Node` objects, or a single `Symmetry`.
                - An iterable of 2-tuples and/or `Symmetry` objects. An empty
                  iterable is a no-op.

                Pairs must be disjoint (no node may appear in more than one pair).
                Self-pairs `(node, node)` are treated as a no-op (the node still
                cannot appear in another pair).

        Raises:
            ValueError: If `pairs is None` and `self.skeleton.symmetries` is empty,
                if any pair is malformed, if any node is unknown or out of range,
                or if any node appears in more than one pair.

        See Also:
            `permute_points`, `Skeleton.get_flipped_node_inds`
        """
        perm = _pairs_to_permutation(self.skeleton, pairs)
        if perm != list(range(len(perm))):
            self._apply_point_permutation(perm)

    def permute_points(
        self,
        mapping: Mapping[NodeOrIndex, NodeOrIndex] | Sequence[int] | np.ndarray,
    ) -> None:
        """Permute keypoint data across nodes in place.

        Permutes all point fields (`xy`, `visible`, `verified`, `labeled`,
        `score` on `PredictedInstance`, and every column in `point_metadata`)
        atomically while keeping `points["name"]` aligned with
        `skeleton.node_names`.

        Args:
            mapping: Either:
                - A dictionary `{src_node: dst_node}` moving the point data
                  currently at `src_node` into slot `dst_node` simultaneously
                  (not sequentially). Keys and values may be node indices, names,
                  or `Node` objects and must form a bijection on the touched subset
                  of nodes (`set(resolved_keys) == set(resolved_values)`);
                  untouched nodes remain in place.
                - A sequence (or 1D numpy array) of length `len(self.skeleton)`
                  containing a permutation of `range(len(self.skeleton))` with
                  `new[i] = old[mapping[i]]`, matching
                  `Skeleton.get_flipped_node_inds()`.

        Raises:
            ValueError: If `mapping` is malformed, non-bijective, wrong length, or
                references unknown or out-of-range nodes.

        See Also:
            `swap_points`, `Skeleton.get_flipped_node_inds`
        """
        perm = _mapping_to_permutation(self.skeleton, mapping)
        if perm != list(range(len(perm))):
            self._apply_point_permutation(perm)

    def update_skeleton(self, names_only: bool = False, unmapped: str | None = None):
        """Update or replace the skeleton associated with the instance.

        Args:
            names_only: If `True`, only update the node names in the points array. If
                `False`, the points array will be updated to match the new skeleton.
            unmapped: How to fill nodes of the skeleton that have no point in the
                instance (for example, newly added nodes). `"absent"` marks them as
                labeled but not visible, with no location (hidden, as sleap-io < 0.10
                did). `"unlabeled"` marks them as unlabeled, which only SLP format
                3.0 stores. `None` (the default) is `"absent"`, or `"unlabeled"`
                when the format 3.0 defaults are on (`sleap_io.set_v3_defaults`).
        """
        unmapped = _check_unmapped(unmapped)
        if names_only:
            # Update the node names.
            self.points["name"] = self.skeleton.node_names
            return

        # Find correspondences.
        new_node_inds, old_node_inds = self.skeleton.match_nodes(self.points["name"])

        # Update the points and per-point metadata.
        self.points = self._remap_points(new_node_inds, old_node_inds, unmapped)
        self.point_metadata = remap_point_metadata(
            self.point_metadata, new_node_inds, old_node_inds, len(self.skeleton)
        )

    def replace_skeleton(
        self,
        new_skeleton: Skeleton,
        node_names_map: dict[str, str] | None = None,
        unmapped: str | None = None,
    ):
        """Replace the skeleton associated with the instance.

        Args:
            new_skeleton: The new `Skeleton` to associate with the instance.
            node_names_map: Dictionary mapping nodes in the old skeleton to nodes in the
                new skeleton. Keys and values should be specified as lists of strings.
                If not provided, only nodes with identical names will be mapped. Points
                associated with unmapped nodes will be removed.
            unmapped: How to fill nodes of the new skeleton that no old node maps to.
                `"absent"` marks them as labeled but not visible, with no location
                (hidden, as sleap-io < 0.10 did). `"unlabeled"` marks them as
                unlabeled, which only SLP format 3.0 stores. `None` (the default)
                is `"absent"`, or `"unlabeled"` when the format 3.0 defaults are on
                (`sleap_io.set_v3_defaults`).

        Notes:
            This method will update the `Instance.skeleton` attribute and the
            `Instance.points` attribute in place (a copy is made of the points array).

            It is recommended to use `Labels.replace_skeleton` instead of this method if
            more flexible node mapping is required.
        """
        unmapped = _check_unmapped(unmapped)

        # Update skeleton object.
        self.skeleton = new_skeleton

        # Get node names with replacements from node map if possible.
        old_node_names = self.points["name"].tolist()
        if node_names_map is not None:
            old_node_names = [node_names_map.get(node, node) for node in old_node_names]

        # Find correspondences.
        new_node_inds, old_node_inds = self.skeleton.match_nodes(old_node_names)

        # Update the points and per-point metadata.
        self.points = self._remap_points(new_node_inds, old_node_inds, unmapped)
        self.point_metadata = remap_point_metadata(
            self.point_metadata, new_node_inds, old_node_inds, len(self.skeleton)
        )

    def _remap_points(
        self, new_node_inds: list[int], old_node_inds: list[int], unmapped: str
    ) -> PointsArray:
        """Build a points array for the current skeleton from matched nodes.

        Args:
            new_node_inds: Indices of matched nodes in the current skeleton.
            old_node_inds: Indices of the same nodes in the existing points array.
            unmapped: `"unlabeled"` or `"absent"`; see `replace_skeleton`.

        Returns:
            A new points array of the same type, with the matched points copied over
            and the remaining nodes filled according to `unmapped`.
        """
        new_points = type(self.points).empty(len(self.skeleton))
        if unmapped == "unlabeled":
            new_points["labeled"] = False
        new_points[new_node_inds] = self.points[old_node_inds]
        new_points["name"] = self.skeleton.node_names
        return new_points

    def same_pose_as(self, other: "Instance", tolerance: float = None) -> bool:
        """Check if this instance has the same pose as another instance.

        Args:
            other: Another instance to compare with.
            tolerance: Maximum distance (in pixels) between corresponding points
                for them to be considered the same. If None (default), uses exact
                comparison including proper NaN handling.

        Returns:
            True if the instances have the same pose within tolerance, False otherwise.

        Notes:
            Two instances are considered to have the same pose if:
            - They have the same skeleton structure
            - When tolerance is None: All coordinates match exactly (including NaN)
            - When tolerance is specified: All visible points are within tolerance
              distance and NaN patterns match exactly
        """
        # Check skeleton compatibility
        if not self.skeleton.matches(other.skeleton):
            return False

        if tolerance is None:
            # Exact comparison using numpy arrays with proper NaN handling
            return np.array_equal(self.numpy(), other.numpy(), equal_nan=True)
        else:
            # Tolerance-based comparison with proper NaN handling
            self_array = self.numpy()
            other_array = other.numpy()

            # First, check if NaN patterns match exactly
            self_nan_mask = np.isnan(self_array)
            other_nan_mask = np.isnan(other_array)
            if not np.array_equal(self_nan_mask, other_nan_mask):
                return False

            # Get mask for non-NaN values
            non_nan_mask = ~self_nan_mask

            # If all values are NaN, they're considered equal
            if not non_nan_mask.any():
                return True

            # Calculate distances only for non-NaN points
            self_pts = self_array[non_nan_mask]
            other_pts = other_array[non_nan_mask]

            # Reshape to handle the coordinate pairs properly
            self_pts = self_pts.reshape(-1, 2)
            other_pts = other_pts.reshape(-1, 2)

            distances = np.linalg.norm(self_pts - other_pts, axis=1)

            return np.all(distances <= tolerance)

    def same_identity_as(self, other: "Instance") -> bool:
        """Check if this instance has the same identity as another instance.

        Args:
            other: Another instance to compare with.

        Returns:
            True if both instances share the same identity, False otherwise.

        Notes:
            Global `Identity` takes precedence: if both instances carry an
            `Identity`, they match when their `name`s match (which survives
            serialization and cross-file merges). Otherwise this falls back to
            the ephemeral `Track`, where instances match only when they share the
            same `Track` object (by object identity, not just by name).
        """
        if self.identity is not None and other.identity is not None:
            return self.identity.matches(other.identity, method="name")
        if self.track is None or other.track is None:
            return False
        return self.track is other.track

    def overlaps_with(self, other: "Instance", iou_threshold: float = 0.5) -> bool:
        """Check if this instance overlaps with another based on bounding box IoU.

        Args:
            other: Another instance to compare with.
            iou_threshold: Minimum IoU (Intersection over Union) value to consider
                the instances as overlapping.

        Returns:
            True if the instances overlap above the threshold, False otherwise.

        Notes:
            Overlap is computed using the bounding boxes of visible points.
            If either instance has no visible points, they don't overlap.
        """
        # Get visible points for both instances
        self_visible = self.points["visible"]
        other_visible = other.points["visible"]

        if not self_visible.any() or not other_visible.any():
            return False

        # Calculate bounding boxes
        self_pts = self.points["xy"][self_visible]
        other_pts = other.points["xy"][other_visible]

        self_bbox = np.array(
            [
                [np.min(self_pts[:, 0]), np.min(self_pts[:, 1])],  # min x, y
                [np.max(self_pts[:, 0]), np.max(self_pts[:, 1])],  # max x, y
            ]
        )

        other_bbox = np.array(
            [
                [np.min(other_pts[:, 0]), np.min(other_pts[:, 1])],
                [np.max(other_pts[:, 0]), np.max(other_pts[:, 1])],
            ]
        )

        # Calculate intersection
        intersection_min = np.maximum(self_bbox[0], other_bbox[0])
        intersection_max = np.minimum(self_bbox[1], other_bbox[1])

        if np.any(intersection_min >= intersection_max):
            # No intersection
            return False

        intersection_area = np.prod(intersection_max - intersection_min)

        # Calculate union
        self_area = np.prod(self_bbox[1] - self_bbox[0])
        other_area = np.prod(other_bbox[1] - other_bbox[0])
        union_area = self_area + other_area - intersection_area

        # Calculate IoU
        iou = intersection_area / union_area if union_area > 0 else 0

        return iou >= iou_threshold

    def bounding_box(self) -> np.ndarray | None:
        """Get the bounding box of visible points.

        Returns:
            A numpy array of shape (2, 2) with [[min_x, min_y], [max_x, max_y]],
            or None if there are no visible points.
        """
        visible = self.points["visible"]
        if not visible.any():
            return None

        pts = self.points["xy"][visible]
        return np.array(
            [
                [np.min(pts[:, 0]), np.min(pts[:, 1])],
                [np.max(pts[:, 0]), np.max(pts[:, 1])],
            ]
        )


@attrs.define(eq=False, getstate_setstate=False)
class PredictedInstance(Instance):
    """A `PredictedInstance` is an `Instance` that was predicted using a model.

    Attributes:
        skeleton: The `Skeleton` that this `Instance` is associated with.
        points: A dictionary where keys are `Skeleton` nodes and values are `Point`s.
        track: An optional `Track` associated with a unique animal/object across frames
            or videos.
        from_predicted: Not applicable in `PredictedInstance`s (must be set to `None`).
        score: The instance detection or part grouping prediction score. This is a
            scalar that represents the confidence with which this entire instance was
            predicted. This may not always be applicable depending on the model type.
        tracking_score: The score associated with the `Track` assignment. This is
            typically the value from the score matrix used in an identity assignment.
        identity: An optional global `Identity` (see `Instance.identity`).
        identity_score: The score associated with the `identity` assignment (see
            `Instance.identity_score`).
        identity_embedding: An optional re-ID `Embedding` (see
            `Instance.identity_embedding`).
        category: An optional `Category` (class) (see `Instance.category`).
        category_score: The score associated with the `category` assignment (see
            `Instance.category_score`).
        category_embedding: An optional classification `Embedding` (see
            `Instance.category_embedding`).
        metadata: A dictionary of per-instance values (see `Instance.metadata`).
        point_metadata: A mapping of per-point metadata columns aligned to the
            skeleton nodes (see `Instance.point_metadata`).
    """

    points: PredictedPointsArray = attrs.field(
        eq=attrs.cmp_using(eq=np.array_equal), on_setattr=_on_setattr_points
    )
    skeleton: Skeleton
    score: float = 0.0
    track: Track | None = None
    tracking_score: float | None = 0
    identity: Identity | None = None
    identity_score: float | None = None
    category: Category | None = attrs.field(default=None, converter=to_category)
    category_score: float | None = None
    from_predicted: "PredictedInstance | None" = None
    identity_embedding: Embedding | None = attrs.field(default=None, repr=False)
    category_embedding: Embedding | None = attrs.field(default=None, repr=False)
    metadata: RecordMetadata = attrs.field(
        factory=RecordMetadata, converter=to_metadata, repr=False
    )
    point_metadata: PointMetadata = attrs.field(
        factory=PointMetadata,
        converter=to_point_metadata,
        on_setattr=_on_setattr_point_metadata,
        repr=False,
    )

    def __repr__(self) -> str:
        """Return a readable representation of the instance."""
        pts = self.numpy().tolist()
        track = f'"{self.track.name}"' if self.track is not None else self.track

        score = str(self.score) if self.score is None else f"{self.score:.2f}"
        tracking_score = (
            str(self.tracking_score)
            if self.tracking_score is None
            else f"{self.tracking_score:.2f}"
        )
        return (
            f"PredictedInstance(points={pts}, track={track}, "
            f"score={score}, tracking_score={tracking_score})"
        )

    @classmethod
    def empty(
        cls,
        skeleton: Skeleton,
        score: float = 0.0,
        track: Track | None = None,
        tracking_score: float | None = None,
        identity: Identity | None = None,
        identity_score: float | None = None,
        category: Category | None = None,
        category_score: float | None = None,
        identity_embedding: Embedding | None = None,
        category_embedding: Embedding | None = None,
        from_predicted: "PredictedInstance | None" = None,
    ) -> "PredictedInstance":
        """Create an empty instance with no points.

        Every point is labeled, not visible and has no location (NaN coordinates).
        """
        points = PredictedPointsArray.empty(len(skeleton))
        points["name"] = skeleton.node_names

        return cls(
            points=points,
            skeleton=skeleton,
            score=score,
            track=track,
            tracking_score=tracking_score,
            identity=identity,
            identity_score=identity_score,
            category=category,
            category_score=category_score,
            identity_embedding=identity_embedding,
            category_embedding=category_embedding,
            from_predicted=from_predicted,
        )

    @classmethod
    def _convert_points(
        cls, points_data: np.ndarray | dict | list, skeleton: Skeleton
    ) -> PredictedPointsArray:
        """Convert points to a structured numpy array if needed."""
        if isinstance(points_data, dict):
            return PredictedPointsArray.from_dict(points_data, skeleton)
        elif isinstance(points_data, (list, np.ndarray)):
            if isinstance(points_data, list):
                points_data = np.array(points_data)

            points = PredictedPointsArray.from_array(points_data)
            points["name"] = skeleton.node_names
            return points
        else:
            raise ValueError("points must be a numpy array or dictionary.")

    @classmethod
    def from_numpy(
        cls,
        points_data: np.ndarray,
        skeleton: Skeleton,
        point_scores: np.ndarray | None = None,
        score: float = 0.0,
        track: Track | None = None,
        tracking_score: float | None = None,
        identity: Identity | None = None,
        identity_score: float | None = None,
        category: Category | None = None,
        category_score: float | None = None,
        identity_embedding: Embedding | None = None,
        category_embedding: Embedding | None = None,
        from_predicted: "PredictedInstance | None" = None,
        *,
        visible: np.ndarray | bool | None = None,
        labeled: np.ndarray | bool | None = None,
        verified: np.ndarray | bool | None = None,
        point_metadata: Mapping | None = None,
    ) -> "PredictedInstance":
        """Create a predicted instance object from a numpy array.

        Args:
            points_data: A numpy array of shape `(n_nodes, D)` with columns for x, y
                and optionally score, visible, verified and labeled (see
                `PredictedPointsArray.from_array`). NaN coordinates are not visible.
            skeleton: The `Skeleton` that this instance is associated with.
            point_scores: Optional per-point scores of shape `(n_nodes,)`.
            score: The instance score.
            track: An optional `Track`.
            tracking_score: The score associated with the `Track` assignment.
            identity: An optional global `Identity`.
            identity_score: The score associated with the `identity` assignment.
            category: An optional `Category` (class).
            category_score: The score associated with the `category` assignment.
            identity_embedding: An optional re-ID `Embedding`.
            category_embedding: An optional classification `Embedding`.
            from_predicted: Not applicable to predicted instances.
            visible: Optional `visible` flags (see `Instance.from_numpy`).
            labeled: Optional `labeled` flags. Set `False` for nodes the model has no
                output for (for example, a partial-skeleton model).
            verified: Optional `verified` flags.
            point_metadata: Optional mapping of per-point metadata keys to 1-D
                arrays or sequences of length `n_nodes`. The arrays are copied.

        Returns:
            A `PredictedInstance` with the specified points.
        """
        points = cls._convert_points(points_data, skeleton)
        if point_scores is not None:
            points["score"] = point_scores
        if _has_flags(visible, labeled, verified):
            if np.may_share_memory(points, points_data):
                # Don't modify the caller's array, which is used without a copy.
                points = points.copy()
            _apply_point_flags(points, visible, labeled, verified)

        return cls(
            points=points,
            skeleton=skeleton,
            score=score,
            track=track,
            tracking_score=tracking_score,
            identity=identity,
            identity_score=identity_score,
            category=category,
            category_score=category_score,
            identity_embedding=identity_embedding,
            category_embedding=category_embedding,
            from_predicted=from_predicted,
            # Don't share another instance's `PointMetadata` (its copies are deep).
            point_metadata=copy.copy(point_metadata),
        )

    def numpy(
        self,
        invisible_as_nan: bool = True,
        scores: bool = False,
    ) -> np.ndarray:
        """Return the instance points as a `(n_nodes, 2)` numpy array.

        Args:
            invisible_as_nan: If `True` (the default), points that are not visible will
                be set to `np.nan`. If `False`, hidden points keep their stored
                coordinates, and unlabeled points are `np.nan`.
            scores: If `True`, the score associated with each point will be
                included in the output.

        Returns:
            A numpy array of shape `(n_nodes, 2)` corresponding to the points of the
            skeleton. Values of `np.nan` indicate "missing" nodes.

            If `scores` is `True`, the array will have shape `(n_nodes, 3)` with the
            third column containing the score associated with each point.

        Notes:
            This will always return a copy of the array.

            If you need to avoid making a copy, just access the
            `PredictedInstance.points["xy"]` attribute directly. This will not replace
            invisible points with `np.nan`.
        """
        if invisible_as_nan:
            pts = np.where(
                self.points["visible"].reshape(-1, 1), self.points["xy"], np.nan
            )
        else:
            pts = _xy_with_unlabeled_as_nan(self.points)

        if scores:
            return np.column_stack((pts, self.points["score"]))
        else:
            return pts

    def __getitem__(self, node: int | str | Node) -> np.ndarray:
        """Return the point associated with a node."""
        # Inherit from Instance.__getitem__
        return super().__getitem__(node)

    def __setitem__(self, node: int | str | Node, value):
        """Set the point associated with a node.

        Args:
            node: The node to set the point for. Can be an integer index, string name,
                or Node object.
            value: A tuple or array-like of length 2 or 3 containing (x, y) coordinates
                and optionally a confidence score. If the score is not provided, it
                defaults to 1.0.

        Notes:
            This sets the point coordinates and score, and marks the point as visible
            and labeled.
        """
        if type(node) is not int:
            node = self.skeleton.index(node)

        if len(value) < 2:
            raise ValueError("Value must have at least 2 elements (x, y)")

        self.points[node]["xy"] = value[:2]

        # Set score if provided, otherwise default to 1.0
        if len(value) >= 3:
            self.points[node]["score"] = value[2]
        else:
            self.points[node]["score"] = 1.0

        self.points[node]["visible"] = True
        self.points[node]["labeled"] = True


@attrs.define(eq=False)
class Instance3D:
    """A 3D pose instance with keypoints in world coordinates.

    Stores triangulated (or otherwise derived) 3D keypoints. Always associated
    with an InstanceGroup that contains the source 2D instances.

    Attributes:
        points: 3D keypoint coordinates as (N, 3) float64 array.
            NaN values indicate missing/unresolved keypoints.
        skeleton: The skeleton defining keypoint semantics.
        score: Optional instance-level confidence score.
        metadata: Arbitrary metadata dictionary.
    """

    points: np.ndarray = attrs.field(
        converter=lambda x: np.array(x, dtype="float64") if x is not None else None
    )
    skeleton: Skeleton = attrs.field()
    score: float | None = attrs.field(
        default=None, converter=attrs.converters.optional(float)
    )
    metadata: dict = attrs.field(
        factory=dict, validator=attrs.validators.instance_of(dict)
    )

    def __repr__(self) -> str:
        """Return a readable representation of the 3D instance."""
        n_valid = 0
        if self.points is not None:
            n_valid = int(np.sum(~np.isnan(self.points).any(axis=1)))
        n_total = len(self.skeleton.nodes)
        return f"Instance3D(n_points={n_valid}/{n_total})"

    @property
    def n_visible(self) -> int:
        """Number of non-NaN 3D keypoints."""
        if self.points is None:
            return 0
        return int(np.sum(~np.isnan(self.points).any(axis=1)))

    @property
    def is_empty(self) -> bool:
        """Whether all keypoints are NaN or points is None."""
        return self.n_visible == 0

    def numpy(self) -> np.ndarray:
        """Return 3D points as (N, 3) float64 array."""
        if self.points is None:
            return np.full((len(self.skeleton.nodes), 3), np.nan, dtype="float64")
        return self.points.copy()

    def _apply_point_permutation(self, perm: list[int]) -> None:
        """Permute 3D coordinates in place according to `perm`."""
        if self.points is not None:
            self.points[:] = self.points[perm]

    def swap_points(
        self,
        pairs: (
            tuple[NodeOrIndex, NodeOrIndex]
            | Symmetry
            | Iterable[tuple[NodeOrIndex, NodeOrIndex] | Symmetry]
            | None
        ) = None,
    ) -> None:
        """Swap 3D keypoint data between pairs of nodes in place.

        Permutes `points` (when not `None`) and, on `PredictedInstance3D`, also
        permutes `point_scores` (when not `None`) so scores stay aligned with
        coordinates.

        Args:
            pairs: Which pairs of nodes to swap:
                - `None` (default): swap every symmetric pair in
                  `self.skeleton.symmetries`.
                - A single 2-tuple `(node_a, node_b)` of node indices, names, or
                  `Node` objects, or a single `Symmetry`.
                - An iterable of 2-tuples and/or `Symmetry` objects. An empty
                  iterable is a no-op.

                Pairs must be disjoint (no node may appear in more than one pair).
                Self-pairs `(node, node)` are treated as a no-op (the node still
                cannot appear in another pair).

        Raises:
            ValueError: If `pairs is None` and `self.skeleton.symmetries` is empty,
                if any pair is malformed, if any node is unknown or out of range,
                or if any node appears in more than one pair.

        See Also:
            `permute_points`, `Instance.swap_points`
        """
        perm = _pairs_to_permutation(self.skeleton, pairs)
        if perm != list(range(len(perm))):
            self._apply_point_permutation(perm)

    def permute_points(
        self,
        mapping: Mapping[NodeOrIndex, NodeOrIndex] | Sequence[int] | np.ndarray,
    ) -> None:
        """Permute 3D keypoint data across nodes in place.

        Permutes `points` (when not `None`) and, on `PredictedInstance3D`, also
        permutes `point_scores` (when not `None`) atomically so scores stay aligned
        with coordinates.

        Args:
            mapping: Either:
                - A dictionary `{src_node: dst_node}` moving the point data
                  currently at `src_node` into slot `dst_node` simultaneously.
                  Keys and values must form a bijection on the touched subset of
                  nodes; untouched nodes remain in place.
                - A sequence (or 1D numpy array) of length `len(self.skeleton)`
                  containing a permutation of `range(len(self.skeleton))` with
                  `new[i] = old[mapping[i]]`, matching
                  `Skeleton.get_flipped_node_inds()`.

        Raises:
            ValueError: If `mapping` is malformed, non-bijective, wrong length, or
                references unknown or out-of-range nodes.

        See Also:
            `swap_points`, `Instance.permute_points`
        """
        perm = _mapping_to_permutation(self.skeleton, mapping)
        if perm != list(range(len(perm))):
            self._apply_point_permutation(perm)


@attrs.define(eq=False)
class PredictedInstance3D(Instance3D):
    """A predicted 3D pose instance with per-keypoint confidence scores.

    Extends Instance3D with per-point scores from triangulation confidence
    or other prediction methods.

    Attributes:
        point_scores: Per-keypoint confidence scores as (N,) float64 array.
            NaN values for missing keypoints.
    """

    point_scores: np.ndarray = attrs.field(
        default=None,
        converter=lambda x: np.array(x, dtype="float64") if x is not None else None,
    )

    def __repr__(self) -> str:
        """Return a readable representation of the predicted 3D instance."""
        n_valid = 0
        if self.points is not None:
            n_valid = int(np.sum(~np.isnan(self.points).any(axis=1)))
        n_total = len(self.skeleton.nodes)
        score_str = f", score={self.score:.3f}" if self.score is not None else ""
        return f"PredictedInstance3D(n_points={n_valid}/{n_total}{score_str})"

    def _apply_point_permutation(self, perm: list[int]) -> None:
        """Permute 3D coordinates and per-point scores in place according to `perm`."""
        super()._apply_point_permutation(perm)
        if self.point_scores is not None:
            self.point_scores[:] = self.point_scores[perm]
