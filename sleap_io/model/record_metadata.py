"""Per-record and per-point metadata for instances, frames, boxes and points.

`Instance`, `LabeledFrame` and `BoundingBox` each carry a `metadata` dictionary of
scalar values, for example COCO's `iscrowd`, `area` or annotation ids. `Instance`
and `PredictedInstance` also carry a `point_metadata` mapping from string keys to
1-D arrays aligned to the instance's skeleton nodes, stored under `/points/metadata/`
and `/pred_points/metadata/` in SLP format 3.0.

Values are restricted so that each key can be stored as one typed column per table
on disk:

- Scalar values are `bool`, `int`, `float` or `str`. Numpy scalars are converted to
  the matching Python type. `None` (and `NaN` for float point metadata) means
  "missing".
- Nested values (lists, dicts, arrays) are rejected in `RecordMetadata` (JSON-encode
  them into a `str`). `PointMetadata` accepts 1-D arrays or sequences of those same
  scalar values, one entry per skeleton node.
- Keys are non-empty strings without `/` or NUL characters, and not `.` or `..`, so
  that each one can be stored as an HDF5 group name.
- All records (or points) of one table share a kind per key (`bool`, `int`, `float`
  or `str`). `int` and `float` mix as `float`, except that integers beyond 2^53
  can't be widened to `float` without losing precision, so mixing them with floats
  raises.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import attrs
import numpy as np

# Largest integer that a float64 represents exactly.
_MAX_EXACT_FLOAT_INT = 2**53
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _check_key(key: Any) -> str:
    """Validate a metadata key.

    Args:
        key: The key to check.

    Returns:
        The key, unchanged.

    Raises:
        TypeError: If the key is not a string.
        ValueError: If the key is empty, contains `/` or a NUL character, or is `.`
            or `..`.
    """
    if not isinstance(key, str):
        raise TypeError(f"Metadata keys must be strings, got {type(key).__name__}.")
    if not key:
        raise ValueError("Metadata keys must be non-empty.")
    if "/" in key:
        raise ValueError(f"Metadata keys can't contain '/': {key!r}.")
    if "\x00" in key:
        raise ValueError(f"Metadata keys can't contain NUL characters: {key!r}.")
    if key in (".", ".."):
        raise ValueError(f"Metadata keys can't be '.' or '..': {key!r}.")
    return key


def normalize_metadata_value(value: Any) -> bool | int | float | str | None:
    """Convert a metadata value to a plain Python scalar.

    Args:
        value: A `bool`, `int`, `float`, `str` (or the numpy equivalents), or `None`.

    Returns:
        The value as a Python `bool`, `int`, `float`, `str`, or `None`.

    Raises:
        TypeError: If the value is not a supported scalar.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    raise TypeError(
        f"Metadata values must be bool, int, float, str or None, got "
        f"{type(value).__name__}. JSON-encode nested values into a str."
    )


def metadata_kind(value: bool | int | float | str) -> str:
    """Return the kind of a normalized metadata value.

    Args:
        value: A normalized (non-`None`) metadata value.

    Returns:
        One of `"bool"`, `"int"`, `"float"` or `"str"`.
    """
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


class RecordMetadata(dict):
    """A `dict` that only accepts valid metadata keys and scalar values.

    Values are validated (and numpy scalars converted) whenever they are set, so an
    invalid value raises at the point it's assigned rather than at save time.
    """

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Create from a mapping or iterable of pairs, validating every item."""
        super().__init__()
        self.update(*args, **kwargs)

    def __setitem__(self, key: str, value: Any) -> None:
        """Validate and set an item."""
        super().__setitem__(_check_key(key), normalize_metadata_value(value))

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Validate and set several items, like `dict.update`."""
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Validate and set an item if missing, like `dict.setdefault`."""
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other: Any) -> "RecordMetadata":
        """Validate and merge items in place (`|=`)."""
        self.update(other)
        return self

    def copy(self) -> "RecordMetadata":
        """Return a copy.

        The values are immutable scalars that were validated when set, so a shallow
        copy is also a deep copy and needs no revalidation.
        """
        new = RecordMetadata.__new__(RecordMetadata)
        dict.update(new, self)
        return new

    def __copy__(self) -> "RecordMetadata":
        """Return a copy (see `copy`)."""
        return self.copy()

    def __deepcopy__(self, memo: dict) -> "RecordMetadata":
        """Return a copy (see `copy`); the scalar values need no deep copy."""
        return self.copy()

    def __reduce__(self) -> tuple:
        """Pickle as a plain mapping so unpickling revalidates nothing twice."""
        return (RecordMetadata, (dict(self),))


def to_metadata(value: Mapping | None) -> RecordMetadata:
    """Convert a mapping to a validated `RecordMetadata`.

    This is used as the attrs converter for the `metadata` field.

    Args:
        value: A mapping of metadata, or `None` for an empty one.

    Returns:
        A `RecordMetadata` holding the validated items. An existing `RecordMetadata` is
        returned as is.

    Raises:
        TypeError: If `value` is not a mapping, or holds an invalid key or value.
    """
    if isinstance(value, RecordMetadata):
        return value
    if value is None:
        return RecordMetadata()
    if not isinstance(value, Mapping):
        raise TypeError(f"metadata must be a dict, got {type(value).__name__}.")
    return RecordMetadata(value)


def merge_metadata(target: Mapping, source: Mapping) -> RecordMetadata:
    """Combine two records' metadata key by key, the target winning ties.

    Args:
        target: The metadata that takes precedence.
        source: The metadata whose keys are added where the target lacks them.

    Returns:
        A new `RecordMetadata` with the combined items.
    """
    merged = RecordMetadata(source)
    merged.update(target)
    return merged


def metadata_column_kinds(records: Iterable[Any], table: str) -> dict[str, str]:
    """Check that every key has one kind across a table's records.

    Args:
        records: Objects with a `metadata` attribute (for example all instances of a
            `Labels`).
        table: The table name used in error messages (for example `"instances"`).

    Returns:
        A dictionary mapping each key to its kind (`"bool"`, `"int"`, `"float"` or
        `"str"`). Keys whose values are all `None` are omitted.

    Raises:
        TypeError: If the records mix kinds under one key, other than `int` with
            `float`, or mix floats with integers beyond 2^53.
    """
    kinds: dict[str, str] = {}
    big_ints: set[str] = set()
    for record in records:
        for key, value in record.metadata.items():
            if value is None:
                continue
            kind = metadata_kind(value)
            if kind == "int" and abs(value) > _MAX_EXACT_FLOAT_INT:
                big_ints.add(key)
            current = kinds.get(key)
            if current is None or current == kind:
                kinds[key] = kind
            elif {current, kind} == {"int", "float"}:
                kinds[key] = "float"
            else:
                raise TypeError(
                    f"Metadata key {key!r} mixes {current} and {kind} values across "
                    f"{table}. Every record must use one kind per key."
                )
            if kinds[key] == "float" and key in big_ints:
                raise TypeError(
                    f"Metadata key {key!r} mixes floats with integers beyond 2^53 "
                    f"across {table}; they can't be widened to float exactly."
                )
    return kinds


def _check_n_points(n_points: int | None) -> int | None:
    """Validate an optional expected point count for `PointMetadata`."""
    if n_points is None:
        return None
    if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
        raise TypeError(
            f"n_points must be a non-negative int or None, got "
            f"{type(n_points).__name__}."
        )
    n = int(n_points)
    if n < 0:
        raise ValueError(f"n_points must be non-negative, got {n}.")
    return n


def normalize_point_metadata_values(
    value: Any, n_points: int | None = None
) -> np.ndarray:
    """Validate and normalize a 1-D per-point metadata column.

    Args:
        value: A 1-D numpy array or sequence of `bool`, `int`, `float`, `str`, or
            `None` values (one per skeleton node). `None` (and `NaN` for float
            columns) indicates a missing value.
        n_points: Expected length (number of skeleton nodes), or `None` to accept
            any 1-D length.

    Returns:
        A newly allocated 1-D numpy array of length `n_points`:
        - `bool` dtype for complete boolean columns
        - `int64` dtype for complete integer columns
        - `float64` dtype for float columns (with `np.nan` for missing entries)
        - `object` dtype for string columns, sparse `bool`/`int` columns (holding
          Python scalars and `None`), or all-`None` columns.

    Raises:
        TypeError: If `value` is not a 1-D array or sequence, contains unsupported
            element types, or mixes incompatible kinds (other than `int` with
            `float`, or `float` with integers beyond 2^53).
        ValueError: If `value` is not 1-D or its length doesn't match `n_points`.
        OverflowError: If an integer value does not fit in signed `int64`.
    """
    n_points = _check_n_points(n_points)
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, (np.ndarray, Sequence)
    ):
        raise TypeError(
            "Point metadata values must be a 1-D numpy array or sequence of "
            f"bool, int, float, str or None, got {type(value).__name__}."
        )

    if isinstance(value, np.ndarray):
        if value.ndim != 1:
            raise ValueError(
                f"Point metadata values must be 1-D, got shape {value.shape}."
            )
        if n_points is not None and len(value) != n_points:
            raise ValueError(
                f"Point metadata length ({len(value)}) must match the number of "
                f"skeleton nodes ({n_points})."
            )
        kind_char = value.dtype.kind
        if kind_char == "b":
            return np.array(value, dtype=bool, copy=True)
        if kind_char == "i":
            return np.array(value, dtype=np.int64, copy=True)
        if kind_char == "u":
            if (
                value.dtype == np.uint64
                and value.size
                and int(value.max()) > _INT64_MAX
            ):
                raise OverflowError("Point metadata integers must fit in signed int64.")
            return np.array(value, dtype=np.int64, copy=True)
        if kind_char == "f":
            return np.array(value, dtype=np.float64, copy=True)
        if kind_char == "U":
            out = np.empty(len(value), dtype=object)
            out[:] = value.tolist()
            return out
        if kind_char != "O":
            raise TypeError(
                f"Point metadata array dtype {value.dtype} is not supported; "
                "expected bool, int, float, str or object."
            )
        items = value.tolist()
    else:
        items = list(value)
        if n_points is not None and len(items) != n_points:
            raise ValueError(
                f"Point metadata length ({len(items)}) must match the number of "
                f"skeleton nodes ({n_points})."
            )

    normalized: list[bool | int | float | str | None] = []
    kind: str | None = None
    has_none = False
    has_big_int = False
    for item in items:
        val = normalize_metadata_value(item)
        if val is None:
            has_none = True
            normalized.append(None)
            continue
        val_kind = metadata_kind(val)
        if val_kind == "int":
            if not (_INT64_MIN <= val <= _INT64_MAX):
                raise OverflowError(
                    f"Point metadata integer {val} does not fit in signed int64."
                )
            if abs(val) > _MAX_EXACT_FLOAT_INT:
                has_big_int = True
        if kind is None or kind == val_kind:
            kind = val_kind
        elif {kind, val_kind} == {"int", "float"}:
            kind = "float"
        else:
            raise TypeError(
                f"Point metadata mixes {kind} and {val_kind} values; every point "
                "must use one kind per key."
            )
        if kind == "float" and has_big_int:
            raise TypeError(
                "Point metadata mixes floats with integers beyond 2^53; they can't "
                "be widened to float exactly."
            )
        normalized.append(val)

    n = len(normalized)
    if kind is None:
        out = np.empty(n, dtype=object)
        out[:] = None
        return out
    if kind == "float":
        return np.array(
            [np.nan if v is None else float(v) for v in normalized], dtype=np.float64
        )
    if kind == "bool" and not has_none:
        return np.array(normalized, dtype=bool)
    if kind == "int" and not has_none:
        return np.array(normalized, dtype=np.int64)
    out = np.empty(n, dtype=object)
    out[:] = normalized
    return out


def _point_values_equal(a: Any, b: Any) -> bool:
    """Compare two 1-D point metadata arrays with NaN equality and strict bools."""
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        return False
    if a.shape != b.shape:
        return False
    if a.dtype == object or b.dtype == object:
        for x, y in zip(a.tolist(), b.tolist()):
            if x is None or y is None:
                if x is not y:
                    return False
            elif isinstance(x, (bool, np.bool_)) != isinstance(y, (bool, np.bool_)):
                return False
            elif (
                isinstance(x, (float, np.floating))
                and isinstance(y, (float, np.floating))
                and np.isnan(x)
                and np.isnan(y)
            ):
                continue
            elif x != y:
                return False
        return True
    if (a.dtype.kind == "b") != (b.dtype.kind == "b"):
        return False
    return bool(np.array_equal(a, b, equal_nan=True))


def _unpickle_point_metadata(
    items: dict[str, np.ndarray], n_points: int | None
) -> "PointMetadata":
    """Restore a pickled `PointMetadata` keeping its expected length."""
    return PointMetadata(items, n_points=n_points)


class PointMetadata(dict):
    """A `dict` mapping metadata keys to 1-D arrays aligned to skeleton nodes.

    Each key maps to a 1-D numpy array of length `n_points` (matching the owning
    instance's skeleton). Keys and values are validated whenever they are set,
    mirroring `RecordMetadata` so invalid entries raise at assignment time rather
    than at save time.
    """

    __slots__ = ("_n_points",)

    def __init__(self, *args: Any, n_points: int | None = None, **kwargs: Any) -> None:
        """Create from a mapping or iterable of pairs, validating every item."""
        super().__init__()
        self._n_points: int | None = _check_n_points(n_points)
        if args or kwargs:
            self.update(*args, **kwargs)

    @classmethod
    def _from_validated(
        cls, items: dict[str, np.ndarray], n_points: int | None
    ) -> "PointMetadata":
        """Build a `PointMetadata` from already-validated keys and arrays."""
        obj = cls.__new__(cls)
        obj._n_points = n_points
        dict.update(obj, items)
        return obj

    @property
    def n_points(self) -> int | None:
        """Expected length of each column, or `None` if unbound."""
        return self._n_points

    def _set_raw(self, key: str, array: np.ndarray) -> None:
        """Set an already-validated array without re-normalizing."""
        super().__setitem__(key, array)

    def __setitem__(self, key: str, value: Any) -> None:
        """Validate and set a per-point metadata column."""
        checked_key = _check_key(key)
        arr = normalize_point_metadata_values(value, n_points=self._n_points)
        super().__setitem__(checked_key, arr)

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Validate and set several columns atomically, like `dict.update`."""
        validated = {
            _check_key(k): normalize_point_metadata_values(v, n_points=self._n_points)
            for k, v in dict(*args, **kwargs).items()
        }
        super().update(validated)

    def setdefault(self, key: str, default: Any = None) -> np.ndarray:
        """Validate and set a column if missing, like `dict.setdefault`."""
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other: Any) -> "PointMetadata":
        """Validate and merge columns in place (`|=`)."""
        self.update(other)
        return self

    def __or__(self, other: Any) -> "PointMetadata":
        """Return a new `PointMetadata` with columns from both mappings."""
        if not isinstance(other, Mapping):
            return NotImplemented
        merged = self.copy()
        merged.update(other)
        return merged

    def __ror__(self, other: Any) -> "PointMetadata":
        """Return a new `PointMetadata` with columns from `other` then `self`."""
        if not isinstance(other, Mapping):
            return NotImplemented
        merged = PointMetadata(other, n_points=self._n_points)
        for key, arr in self.items():
            super(PointMetadata, merged).__setitem__(key, arr.copy())
        return merged

    def __eq__(self, other: object) -> bool:
        """Compare columns using NaN-aware, strict-kind array equality."""
        if not isinstance(other, dict):
            return NotImplemented
        if self.keys() != other.keys():
            return False
        return all(_point_values_equal(self[k], other[k]) for k in self)

    def __ne__(self, other: object) -> bool:
        """Return the negation of `__eq__`."""
        eq = self.__eq__(other)
        if eq is NotImplemented:
            return NotImplemented
        return not eq

    def copy(self) -> "PointMetadata":
        """Return a deep copy of every column array."""
        return PointMetadata._from_validated(
            {k: v.copy() for k, v in self.items()},
            n_points=self._n_points,
        )

    def __copy__(self) -> "PointMetadata":
        """Return a copy with independent arrays (see `copy`)."""
        return self.copy()

    def __deepcopy__(self, memo: dict) -> "PointMetadata":
        """Return a copy with independent arrays (see `copy`)."""
        return self.copy()

    def __reduce__(self) -> tuple:
        """Pickle keeping the expected point count and arrays."""
        return (_unpickle_point_metadata, (dict(self), self._n_points))


def to_point_metadata(
    value: Mapping | None, n_points: int | None = None
) -> PointMetadata:
    """Convert a mapping to a validated `PointMetadata`.

    This is used as the attrs converter/setter for `Instance.point_metadata`.

    Args:
        value: A mapping of key -> 1-D values, or `None` for an empty one.
        n_points: Expected length of each column, or `None` if not yet known.

    Returns:
        A validated `PointMetadata` bound to `n_points` when given.

    Raises:
        TypeError: If `value` is not a mapping, or holds an invalid key or value.
        ValueError: If any column length doesn't match `n_points`.
    """
    n_points = _check_n_points(n_points)
    if value is None:
        return PointMetadata(n_points=n_points)
    if isinstance(value, PointMetadata):
        if n_points is None:
            return value
        for key, arr in value.items():
            if len(arr) != n_points:
                raise ValueError(
                    f"Point metadata key {key!r} has length {len(arr)}, expected "
                    f"{n_points} to match the skeleton."
                )
        if value._n_points == n_points:
            return value
        if value._n_points is None:
            value._n_points = n_points
            return value
        # Empty PointMetadata previously bound to another skeleton length: return
        # a fresh instance bound to `n_points` without mutating the caller's object.
        return PointMetadata(n_points=n_points)
    if not isinstance(value, Mapping):
        raise TypeError(f"point_metadata must be a dict, got {type(value).__name__}.")
    return PointMetadata(value, n_points=n_points)


def point_metadata_column_kinds(instances: Iterable[Any], table: str) -> dict[str, str]:
    """Check that every per-point metadata key has one kind across a point table.

    Args:
        instances: `Instance` or `PredictedInstance` objects owning the rows of
            `table` (`"points"` or `"pred_points"`).
        table: The table name used in error messages (for example `"points"` or
            `"pred_points"`).

    Returns:
        A dictionary mapping each key to its kind (`"bool"`, `"int"`, `"float"` or
        `"str"`). Keys whose values are all missing (`None` or `NaN`) are omitted.

    Raises:
        TypeError: If the points mix kinds under one key, other than `int` with
            `float`, or mix floats with integers beyond 2^53, or hold invalid
            values after in-place mutation of an object array.
        ValueError: If a column doesn't match its instance's point count.
        OverflowError: If an integer exceeds signed `int64`.
    """
    kinds: dict[str, str] = {}
    big_ints: set[str] = set()
    for inst in instances:
        n_pts = len(inst.points)
        for key, arr in inst.point_metadata.items():
            if not isinstance(arr, np.ndarray) or arr.ndim != 1 or len(arr) != n_pts:
                raise ValueError(
                    f"Point metadata key {key!r} has shape "
                    f"{getattr(arr, 'shape', None)}, expected ({n_pts},)."
                )
            if n_pts == 0:
                continue
            arr_kind: str | None = None
            arr_has_big_int = False
            kind_char = arr.dtype.kind
            if kind_char == "b":
                arr_kind = "bool"
            elif kind_char == "i":
                arr_kind = "int"
                arr_has_big_int = bool(
                    np.any((arr > _MAX_EXACT_FLOAT_INT) | (arr < -_MAX_EXACT_FLOAT_INT))
                )
            elif kind_char == "u":
                if arr.dtype == np.uint64 and int(arr.max()) > _INT64_MAX:
                    raise OverflowError(
                        f"Metadata key {key!r} in {table} has integers beyond int64."
                    )
                arr_kind = "int"
                arr_has_big_int = bool(np.any(arr > _MAX_EXACT_FLOAT_INT))
            elif kind_char == "f":
                if np.isnan(arr).all():
                    continue
                arr_kind = "float"
            elif kind_char == "U":
                arr_kind = "str"
            elif kind_char == "O":
                has_present = False
                for raw_val in arr.tolist():
                    val = normalize_metadata_value(raw_val)
                    if val is None:
                        continue
                    vkind = metadata_kind(val)
                    if vkind == "int":
                        if not (_INT64_MIN <= val <= _INT64_MAX):
                            raise OverflowError(
                                f"Metadata key {key!r} in {table} has integer {val} "
                                "beyond signed int64."
                            )
                        if abs(val) > _MAX_EXACT_FLOAT_INT:
                            arr_has_big_int = True
                        has_present = True
                    elif vkind == "float":
                        if not np.isnan(val):
                            has_present = True
                    else:
                        has_present = True
                    if arr_kind is None or arr_kind == vkind:
                        arr_kind = vkind
                    elif {arr_kind, vkind} == {"int", "float"}:
                        arr_kind = "float"
                    else:
                        raise TypeError(
                            f"Metadata key {key!r} mixes {arr_kind} and {vkind} "
                            f"values across {table}. Every record must use one kind "
                            "per key."
                        )
                    if arr_kind == "float" and arr_has_big_int:
                        raise TypeError(
                            f"Metadata key {key!r} mixes floats with integers beyond "
                            f"2^53 across {table}; they can't be widened to float "
                            "exactly."
                        )
                if not has_present or arr_kind is None:
                    continue
            else:
                raise TypeError(
                    f"Metadata key {key!r} in {table} has unsupported dtype "
                    f"{arr.dtype}."
                )

            if arr_has_big_int:
                big_ints.add(key)
            current = kinds.get(key)
            if current is None or current == arr_kind:
                kinds[key] = arr_kind
            elif {current, arr_kind} == {"int", "float"}:
                kinds[key] = "float"
            else:
                raise TypeError(
                    f"Metadata key {key!r} mixes {current} and {arr_kind} values "
                    f"across {table}. Every record must use one kind per key."
                )
            if kinds[key] == "float" and key in big_ints:
                raise TypeError(
                    f"Metadata key {key!r} mixes floats with integers beyond 2^53 "
                    f"across {table}; they can't be widened to float exactly."
                )
    return kinds


def remap_point_metadata(
    point_metadata: PointMetadata,
    new_node_inds: Sequence[int],
    old_node_inds: Sequence[int],
    new_n: int,
) -> PointMetadata:
    """Remap per-point metadata columns to a new skeleton's node ordering.

    Matched nodes copy their metadata from `old_node_inds` to `new_node_inds`.
    Unmapped nodes become missing (`np.nan` for float columns, `None` for other
    kinds). Columns with no remaining present values are omitted.

    Args:
        point_metadata: Source per-point metadata.
        new_node_inds: Destination node indices in the new skeleton.
        old_node_inds: Corresponding source node indices in the old skeleton.
        new_n: Number of nodes in the new skeleton.

    Returns:
        A new `PointMetadata` aligned to the new skeleton of length `new_n`.
    """
    if not point_metadata:
        return PointMetadata(n_points=new_n)
    if new_n == 0 or len(new_node_inds) == 0:
        return PointMetadata(n_points=new_n)

    all_mapped = len(new_node_inds) == new_n
    remapped: dict[str, np.ndarray] = {}
    for key, old_arr in point_metadata.items():
        if old_arr.dtype.kind == "f":
            new_arr = np.full(new_n, np.nan, dtype=np.float64)
            new_arr[new_node_inds] = old_arr[old_node_inds]
            if np.isnan(new_arr).all():
                continue
            remapped[key] = new_arr
        elif old_arr.dtype.kind in ("b", "i", "u"):
            if all_mapped:
                new_arr = np.empty(new_n, dtype=old_arr.dtype)
                new_arr[new_node_inds] = old_arr[old_node_inds]
                remapped[key] = new_arr
            else:
                new_arr = np.full(new_n, None, dtype=object)
                for dst, val in zip(new_node_inds, old_arr[old_node_inds].tolist()):
                    new_arr[dst] = val
                remapped[key] = new_arr
        else:
            new_arr = np.full(new_n, None, dtype=object)
            has_present = False
            for dst, val in zip(new_node_inds, old_arr[old_node_inds].tolist()):
                new_arr[dst] = val
                if val is not None and not (
                    isinstance(val, (float, np.floating)) and np.isnan(val)
                ):
                    has_present = True
            if not has_present:
                continue
            remapped[key] = normalize_point_metadata_values(new_arr, n_points=new_n)
    return PointMetadata._from_validated(remapped, n_points=new_n)


# Field names of slotted attrs classes, cached per class for the pickle hooks.
_STATE_NAMES: dict[type, tuple[str, ...]] = {}


def _state_names(cls: type) -> tuple[str, ...]:
    """Return the attrs field names of a class, in field order (cached)."""
    names = _STATE_NAMES.get(cls)
    if names is None:
        names = _STATE_NAMES[cls] = tuple(a.name for a in attrs.fields(cls))
    return names


def get_attrs_state(obj: Any) -> dict[str, Any]:
    """Return the pickle state of a slotted attrs object as a field dictionary.

    Args:
        obj: An instance of a slotted attrs class.

    Returns:
        A dictionary mapping field names to values, matching the format attrs uses.
    """
    return {name: getattr(obj, name) for name in _state_names(type(obj))}


def set_attrs_state(obj: Any, state: dict[str, Any] | tuple) -> None:
    """Restore a slotted attrs object from its pickle state.

    Unlike the method attrs generates, fields missing from the state (for example
    `metadata` in pickles made before sleap-io 0.10) are set to their defaults instead
    of being left unset.

    Args:
        obj: The object being unpickled or copied.
        state: A dictionary of field values, or a tuple in field order (pickles made
            with attrs < 22.2).
    """
    names = _state_names(type(obj))
    if isinstance(state, tuple):
        state = dict(zip(names, state))
    for name in names:
        if name in state:
            object.__setattr__(obj, name, state[name])
            continue
        default = attrs.fields_dict(type(obj))[name].default
        if isinstance(default, attrs.Factory):
            default = default.factory()
        object.__setattr__(obj, name, default)
