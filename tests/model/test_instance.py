"""Tests for methods in the sleap_io.model.instance file."""

import copy
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal, assert_equal

from sleap_io import LabeledFrame, Labels, Node, Skeleton, Symmetry, Video, load_slp
from sleap_io.model.bbox import PredictedBoundingBox, UserBoundingBox
from sleap_io.model.centroid import PredictedCentroid, UserCentroid
from sleap_io.model.identity import Identity
from sleap_io.model.instance import (
    Instance,
    Instance3D,
    PointsArray,
    PointState,
    PredictedInstance,
    PredictedInstance3D,
    PredictedPointsArray,
    Track,
    compute_point_states,
)
from sleap_io.model.mask import PredictedSegmentationMask, UserSegmentationMask
from sleap_io.model.record_metadata import PointMetadata
from sleap_io.model.roi import PredictedROI, UserROI


def test_track():
    """Test `Track` hashing by id."""
    assert Track("A") != Track("A")


def test_instance():
    """Test initialization and methods of `Instance` object."""
    inst = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[0, 1], [2, 3]])
    assert str(inst) == "Instance(points=[[0.0, 1.0], [2.0, 3.0]], track=None)"

    inst.track = Track("trk")
    assert str(inst) == 'Instance(points=[[0.0, 1.0], [2.0, 3.0]], track="trk")'

    inst = Instance({"A": [0, 1]}, skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[0, 1], [np.nan, np.nan]])

    inst = Instance([[1, 2], [3, 4]], skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[1, 2], [3, 4]])
    assert len(inst) == 2
    assert inst.n_visible == 2
    assert_equal(inst[0]["xy"], [1, 2])
    assert_equal(inst[1]["xy"], [3, 4])
    assert_equal(inst["A"]["xy"], [1, 2])
    assert_equal(inst["B"]["xy"], [3, 4])
    assert_equal(inst[inst.skeleton.nodes[0]]["xy"], [1, 2])
    assert_equal(inst[inst.skeleton.nodes[1]]["xy"], [3, 4])

    inst = Instance(np.array([[1, 2], [3, 4]]), skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[1, 2], [3, 4]])

    inst = Instance.from_numpy([[1, 2], [3, 4]], skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[1, 2], [3, 4]])
    inst["A"]["visible"] = False
    assert_equal(inst.numpy(), [[np.nan, np.nan], [3, 4]])
    assert_equal(inst.numpy(invisible_as_nan=False), [[1, 2], [3, 4]])

    inst = Instance([[np.nan, np.nan], [3, 4]], skeleton=Skeleton(["A", "B"]))
    assert not inst[0]["visible"]
    assert inst[1]["visible"]
    assert inst.n_visible == 1
    assert not inst.is_empty

    inst = Instance([[np.nan, np.nan], [np.nan, np.nan]], skeleton=Skeleton(["A", "B"]))
    assert inst.n_visible == 0
    assert inst.is_empty

    inst = Instance.empty(skeleton=Skeleton(["A", "B", "C"]))
    assert len(inst) == 3
    assert inst.n_visible == 0
    assert_equal(inst.numpy(), [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]])

    with pytest.raises(ValueError):
        Instance([[1, 2]], skeleton=Skeleton(["A", "B"]))

    with pytest.raises(IndexError):
        inst[None]


def test_instance_convert_points():
    # Unequal number of points and skeleton nodes
    with pytest.raises(ValueError):
        Instance._convert_points([[1, 2], [3, 4]], skeleton=Skeleton(["A", "B", "C"]))

    # Provide xy
    points = Instance._convert_points(
        [[1, 2], [np.nan, np.nan], [4, 5]], skeleton=Skeleton(["A", "B", "C"])
    )
    assert_equal(points["xy"], [[1, 2], [np.nan, np.nan], [4, 5]])
    assert_equal(points["visible"], [True, False, True])

    # Provide xy, visibility and verification
    points = Instance._convert_points(
        [[1, 2, True, False], [3, 4, False, False], [4, 5, True, False]],
        skeleton=Skeleton(["A", "B", "C"]),
    )
    assert_equal(points["xy"], [[1, 2], [3, 4], [4, 5]])
    assert_equal(points["visible"], [True, False, True])
    assert_equal(points["verified"], [False, False, False])

    # Provide xy, visibility and verification (as dict)
    points = Instance._convert_points(
        {"A": [1, 2, True, False], "B": [3, 4, False, False], "C": [4, 5, True, False]},
        skeleton=Skeleton(["A", "B", "C"]),
    )
    assert_equal(points["xy"], [[1, 2], [3, 4], [4, 5]])
    assert_equal(points["visible"], [True, False, True])
    assert_equal(points["verified"], [False, False, False])

    # Else case
    with pytest.raises(ValueError):
        points = Instance._convert_points(None, skeleton=Skeleton(["A", "B"]))

    # Provide partial fields as structured array
    points = Instance._convert_points(
        np.array(
            [([1, 2], True), ([3, 4], False), ([4, 5], True)],
            dtype=[("xy", float, (2,)), ("visible", bool)],
        ),
        skeleton=Skeleton(["A", "B", "C"]),
    )
    assert_equal(points["xy"], [[1, 2], [3, 4], [4, 5]])
    assert_equal(points["visible"], [True, False, True])


def test_instance_comparison():
    """Test some properties of `Instance` equality semantics."""
    # test that instances with different skeletons are not considered equal
    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=Skeleton(["A", "B"]))
    inst2 = Instance({"A": [0, 1], "C": [2, 3]}, skeleton=Skeleton(["A", "C"]))
    assert not inst1 == inst2

    # test that instances with the same skeleton but different point coordinates
    # are not considered equal
    inst1 = Instance({"A": [0, 1], "B": [2, 3]}, skeleton=Skeleton(["A", "B"]))
    inst2 = Instance({"A": [2, 3], "B": [0, 1]}, skeleton=Skeleton(["A", "B"]))
    assert not inst1 == inst2


def test_predicted_instance():
    """Test initialization and creation of `PredictedInstance` object."""
    inst = PredictedInstance({"A": [0, 1], "B": [2, 3]}, skeleton=Skeleton(["A", "B"]))
    assert_equal(inst.numpy(), [[0, 1], [2, 3]])
    assert_equal(inst.numpy(scores=True), [[0, 1, 0], [2, 3, 0]])
    inst["A"]["visible"] = False
    assert_equal(inst.numpy(), [[np.nan, np.nan], [2, 3]])
    assert_equal(inst.numpy(invisible_as_nan=False), [[0, 1], [2, 3]])

    inst = PredictedInstance.from_numpy(
        [[0, 1, 0.4], [2, 3, 0.5]], skeleton=Skeleton(["A", "B"]), score=0.6
    )
    assert_equal(inst.numpy(), [[0, 1], [2, 3]])
    assert_equal(inst.numpy(scores=True), [[0, 1, 0.4], [2, 3, 0.5]])
    assert inst[0]["score"] == 0.4
    assert inst[1]["score"] == 0.5
    assert inst.score == 0.6

    assert (
        str(inst) == "PredictedInstance(points=[[0.0, 1.0], [2.0, 3.0]], track=None, "
        "score=0.60, tracking_score=None)"
    )

    inst = PredictedInstance.empty(skeleton=Skeleton(["A", "B", "C"]))
    assert len(inst) == 3
    assert inst.n_visible == 0
    assert_equal(
        inst.numpy(scores=True),
        [[np.nan, np.nan, 0], [np.nan, np.nan, 0], [np.nan, np.nan, 0]],
    )


def test_predicted_instance_convert_points():
    # Unequal number of points and skeleton nodes
    with pytest.raises(ValueError):
        PredictedInstance._convert_points(
            [[1, 2], [3, 4]], skeleton=Skeleton(["A", "B", "C"])
        )

    # Provide xy
    points = PredictedInstance._convert_points(
        [[1, 2], [np.nan, np.nan], [4, 5]], skeleton=Skeleton(["A", "B", "C"])
    )
    assert_equal(points["xy"], [[1, 2], [np.nan, np.nan], [4, 5]])
    assert_equal(points["visible"], [True, False, True])

    # Provide xy, scores, visibility and verification
    points = PredictedInstance._convert_points(
        [
            [1, 2, 0.9, True, False],
            [3, 4, 0.8, False, False],
            [4, 5, 0.99, True, False],
        ],
        skeleton=Skeleton(["A", "B", "C"]),
    )
    assert_equal(points["xy"], [[1, 2], [3, 4], [4, 5]])
    assert_equal(points["score"], [0.9, 0.8, 0.99])
    assert_equal(points["visible"], [True, False, True])
    assert_equal(points["verified"], [False, False, False])

    # Provide xy, score, visibility and verification (as dict)
    points = PredictedInstance._convert_points(
        {
            "A": [1, 2, 0.9, True, False],
            "B": [3, 4, 0.8, False, False],
            "C": [4, 5, 0.99, True, False],
        },
        skeleton=Skeleton(["A", "B", "C"]),
    )
    assert_equal(points["xy"], [[1, 2], [3, 4], [4, 5]])
    assert_equal(points["score"], [0.9, 0.8, 0.99])
    assert_equal(points["visible"], [True, False, True])
    assert_equal(points["verified"], [False, False, False])

    # Else case
    with pytest.raises(ValueError):
        points = PredictedInstance._convert_points(None, skeleton=Skeleton(["A", "B"]))


def test_instance_update_skeleton():
    skel = Skeleton(["A", "B", "C"])
    inst = Instance.from_numpy([[0, 0], [1, 1], [2, 2]], skeleton=skel)

    # Need to update on rename
    skel.rename_nodes({"A": "X", "B": "Y", "C": "Z"})
    assert inst.points["name"].tolist() == ["A", "B", "C"]
    inst.update_skeleton(names_only=True)
    assert inst.points["name"].tolist() == ["X", "Y", "Z"]
    assert inst["X"]["xy"][0] == 0
    assert inst["Y"]["xy"][0] == 1
    assert inst["Z"]["xy"][0] == 2
    assert_equal(inst.numpy(), [[0, 0], [1, 1], [2, 2]])

    # Remove a node from the skeleton
    Y = skel["Y"]
    skel.remove_node("Y")
    assert Y not in skel
    assert inst.points["name"].tolist() == ["X", "Y", "Z"]
    inst.update_skeleton()
    assert inst.points["name"].tolist() == ["X", "Z"]
    assert_equal(inst.numpy(), [[0, 0], [2, 2]])

    # Reorder nodes
    skel.reorder_nodes(["Z", "X"])
    assert_equal(inst.numpy(), [[0, 0], [2, 2]])
    assert list(inst.points["name"]) != skel.node_names
    inst.update_skeleton()
    assert (
        list(inst.points["name"]) == skel.node_names
    )  # after update, the order is correct
    assert_equal(inst.numpy(), [[2, 2], [0, 0]])


def test_instance_replace_skeleton():
    # Full replacement
    old_skel = Skeleton(["A", "B", "C"])
    inst = Instance.from_numpy([[0, 0], [1, 1], [2, 2]], skeleton=old_skel)
    new_skel = Skeleton(["X", "Y", "Z"])
    inst.replace_skeleton(new_skel, node_names_map={"A": "X", "B": "Y", "C": "Z"})
    assert inst.skeleton == new_skel
    assert_equal(inst.numpy(), [[0, 0], [1, 1], [2, 2]])
    assert list(inst.points["name"]) == new_skel.node_names

    # Partial replacement
    old_skel = Skeleton(["A", "B", "C"])
    inst = Instance.from_numpy([[0, 0], [1, 1], [2, 2]], skeleton=old_skel)
    new_skel = Skeleton(["X", "C", "Y"])
    inst.replace_skeleton(new_skel)
    assert inst.skeleton == new_skel
    assert_equal(inst.numpy(), [[np.nan, np.nan], [2, 2], [np.nan, np.nan]])
    assert inst.points["name"].tolist() == ["X", "C", "Y"]


def test_instance_setitem():
    """Test the __setitem__ method of the Instance class."""
    skel = Skeleton(["A", "B", "C"])
    inst = Instance.empty(skeleton=skel)

    # Set point by index
    inst[0] = [1, 2]
    assert_equal(inst[0]["xy"], [1, 2])
    assert inst[0]["visible"]

    # Set point by node name
    inst["B"] = [3, 4]
    assert_equal(inst["B"]["xy"], [3, 4])
    assert inst["B"]["visible"]

    # Set point by Node object
    node = inst.skeleton.nodes[2]
    inst[node] = [5, 6]
    assert_equal(inst[node]["xy"], [5, 6])
    assert inst[node]["visible"]

    # Check all points were set correctly
    assert_equal(inst.numpy(), [[1, 2], [3, 4], [5, 6]])

    # Test with value that has extra elements (should only use first two)
    inst["A"] = [7, 8, 9, 10]
    assert_equal(inst["A"]["xy"], [7, 8])

    # Test with too few elements
    with pytest.raises(ValueError):
        inst["A"] = [1]


def test_predicted_instance_setitem():
    """Test the __setitem__ method of the PredictedInstance class."""
    skel = Skeleton(["A", "B", "C"])
    inst = PredictedInstance.empty(skeleton=skel)

    # Set point by index without score (should default to 1.0)
    inst[0] = [1, 2]
    assert_equal(inst[0]["xy"], [1, 2])
    assert inst[0]["visible"]
    assert inst[0]["score"] == 1.0

    # Set point by node name with score
    inst["B"] = [3, 4, 0.75]
    assert_equal(inst["B"]["xy"], [3, 4])
    assert inst["B"]["score"] == 0.75
    assert inst["B"]["visible"]

    # Set point by Node object with score
    node = inst.skeleton.nodes[2]
    inst[node] = [5, 6, 0.9]
    assert_equal(inst[node]["xy"], [5, 6])
    assert inst[node]["score"] == 0.9
    assert inst[node]["visible"]

    # Check numpy output with scores
    expected = np.array([[1, 2, 1.0], [3, 4, 0.75], [5, 6, 0.9]])
    assert_equal(inst.numpy(scores=True), expected)

    # Test with value that has extra elements (should only use first three)
    inst["A"] = [7, 8, 0.6, 10]
    assert_equal(inst["A"]["xy"], [7, 8])
    assert inst["A"]["score"] == 0.6

    # Test with too few elements
    with pytest.raises(ValueError):
        inst["A"] = [1]


def test_instance_same_pose_as():
    """Test Instance.same_pose_as() method."""
    skeleton = Skeleton(["head", "tail"])

    # Create instances with similar poses
    inst1 = Instance.from_numpy(
        np.array([[10.0, 10.0], [20.0, 20.0]]), skeleton=skeleton
    )
    inst2 = Instance.from_numpy(
        np.array([[11.0, 11.0], [21.0, 21.0]]), skeleton=skeleton
    )
    inst3 = Instance.from_numpy(
        np.array([[50.0, 50.0], [60.0, 60.0]]), skeleton=skeleton
    )

    # Test with specified tolerance
    assert inst1.same_pose_as(inst2, tolerance=5.0)
    assert not inst1.same_pose_as(inst3, tolerance=5.0)

    # Test with different tolerance
    assert inst1.same_pose_as(inst2, tolerance=2.0)
    assert not inst1.same_pose_as(inst2, tolerance=1.0)

    # Test with different skeletons
    skeleton2 = Skeleton(["head", "thorax", "tail"])
    inst4 = Instance.from_numpy(
        np.array([[10.0, 10.0], [15.0, 15.0], [20.0, 20.0]]), skeleton=skeleton2
    )
    assert not inst1.same_pose_as(inst4)  # Different skeletons

    # Test with different visibility patterns
    inst5 = Instance.from_numpy(
        np.array([[10.0, 10.0], [np.nan, np.nan]]), skeleton=skeleton
    )
    inst6 = Instance.from_numpy(
        np.array([[10.0, 10.0], [20.0, 20.0]]), skeleton=skeleton
    )
    assert not inst5.same_pose_as(inst6)  # Different visibility

    # Test with both having no visible points
    inst7 = Instance.from_numpy(
        np.array([[np.nan, np.nan], [np.nan, np.nan]]), skeleton=skeleton
    )
    inst8 = Instance.from_numpy(
        np.array([[np.nan, np.nan], [np.nan, np.nan]]), skeleton=skeleton
    )
    assert inst7.same_pose_as(inst8)  # Both have all NaN - should be equal


def test_instance_same_pose_as_identical_with_nan():
    """Test Instance.same_pose_as() bug with identical instances containing NaN values.

    This test demonstrates a bug where identical instances with some NaN coordinates
    that are marked as visible are incorrectly identified as having different poses
    due to NaN distance calculations.
    """
    skeleton = Skeleton(["head", "thorax", "tail"])

    # Create two identical instances
    inst1 = Instance.from_numpy(
        np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]]), skeleton=skeleton
    )
    inst2 = Instance.from_numpy(
        np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]]), skeleton=skeleton
    )

    # Manually set identical NaN coordinates but keep them marked as visible
    # This simulates the scenario where tracking data has NaN coordinates but
    # points are still considered "visible"
    inst1.points["xy"][1] = [np.nan, np.nan]  # thorax has NaN coords
    inst2.points["xy"][1] = [np.nan, np.nan]  # thorax has NaN coords
    inst1.points["visible"][1] = True
    inst2.points["visible"][1] = True

    # These instances are identical and should return True
    # Test both exact comparison and tolerance-based comparison
    assert inst1.same_pose_as(inst2), (
        "Identical instances with NaN values should be considered the same pose (exact)"
    )
    assert inst1.same_pose_as(inst2, tolerance=5.0), (
        "Identical instances with NaN values should be considered the same pose "
        "(tolerance)"
    )


def test_instance_same_identity_as():
    """Test Instance.same_identity_as() method."""
    skeleton = Skeleton(["head", "tail"])
    track1 = Track(name="mouse1")
    track2 = Track(name="mouse2")

    inst1 = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]), skeleton=skeleton, track=track1
    )
    inst2 = Instance.from_numpy(
        np.array([[50, 50], [60, 60]]), skeleton=skeleton, track=track1
    )
    inst3 = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]), skeleton=skeleton, track=track2
    )
    inst4 = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]),
        skeleton=skeleton,  # No track
    )

    # Same track object
    assert inst1.same_identity_as(inst2)

    # Different track objects
    assert not inst1.same_identity_as(inst3)

    # One or both without tracks
    assert not inst1.same_identity_as(inst4)
    assert not inst4.same_identity_as(inst1)

    # Both without tracks
    inst5 = Instance.from_numpy(np.array([[10, 10], [20, 20]]), skeleton=skeleton)
    assert not inst4.same_identity_as(inst5)


def test_instance_identity_fields():
    """Test that Instance/PredictedInstance carry identity and identity_score."""
    skeleton = Skeleton(["head", "tail"])
    identity = Identity(name="mouse_A")

    inst = Instance.from_numpy(
        np.array([[10, 10], [20, 20]]),
        skeleton=skeleton,
        identity=identity,
        identity_score=0.9,
    )
    assert inst.identity is identity
    assert inst.identity_score == 0.9

    pred = PredictedInstance.from_numpy(
        np.array([[10, 10], [20, 20]]),
        skeleton=skeleton,
        score=0.8,
        identity=identity,
        identity_score=0.7,
    )
    assert pred.identity is identity
    assert pred.identity_score == 0.7

    # Defaults are None.
    bare = Instance.from_numpy(np.array([[10, 10], [20, 20]]), skeleton=skeleton)
    assert bare.identity is None
    assert bare.identity_score is None

    # empty() also threads identity.
    empty = Instance.empty(skeleton, identity=identity, identity_score=0.5)
    assert empty.identity is identity
    assert empty.identity_score == 0.5


def test_instance_same_identity_as_global_identity():
    """Test that same_identity_as prefers global Identity (by name) over track."""
    skeleton = Skeleton(["head", "tail"])
    track1 = Track(name="t1")
    track2 = Track(name="t2")

    # Same name (e.g. two reloads of one animal) -> same identity even across
    # different track objects.
    idA1 = Identity(name="mouse_A")
    idA2 = Identity(name="mouse_A")
    inst1 = Instance.from_numpy(
        np.array([[1, 1], [2, 2]]), skeleton=skeleton, track=track1, identity=idA1
    )
    inst2 = Instance.from_numpy(
        np.array([[3, 3], [4, 4]]), skeleton=skeleton, track=track2, identity=idA2
    )
    assert inst1.same_identity_as(inst2)  # uuid matches despite different tracks

    # Different uuid -> not the same identity even if tracks are the same object.
    idB = Identity(name="mouse_B")
    inst3 = Instance.from_numpy(
        np.array([[5, 5], [6, 6]]), skeleton=skeleton, track=track1, identity=idB
    )
    assert not inst1.same_identity_as(inst3)

    # When only one has an identity, fall back to track comparison.
    inst4 = Instance.from_numpy(
        np.array([[7, 7], [8, 8]]), skeleton=skeleton, track=track1
    )
    assert inst1.same_identity_as(inst4)  # idA1 has no identity peer -> track t1
    inst5 = Instance.from_numpy(
        np.array([[9, 9], [0, 0]]), skeleton=skeleton, track=track2
    )
    assert not inst1.same_identity_as(inst5)  # falls back to track, t1 != t2


def test_instance_overlaps_with():
    """Test Instance.overlaps_with() method."""
    skeleton = Skeleton(["p1", "p2", "p3", "p4"])

    # Create instances with known bounding boxes
    # Box 1: (0,0) to (10,10)
    inst1 = Instance.from_numpy(
        np.array([[0, 0], [10, 0], [10, 10], [0, 10]]), skeleton=skeleton
    )

    # Box 2: (5,5) to (15,15) - overlaps with box 1
    inst2 = Instance.from_numpy(
        np.array([[5, 5], [15, 5], [15, 15], [5, 15]]), skeleton=skeleton
    )

    # Box 3: (20,20) to (30,30) - no overlap with box 1
    inst3 = Instance.from_numpy(
        np.array([[20, 20], [30, 20], [30, 30], [20, 30]]), skeleton=skeleton
    )

    # Test overlapping instances
    assert inst1.overlaps_with(inst2, iou_threshold=0.1)

    # Calculate expected IoU for inst1 and inst2
    # Intersection: (5,5) to (10,10) = 25
    # Union: 100 + 100 - 25 = 175
    # IoU = 25/175 = 0.143
    assert inst1.overlaps_with(inst2, iou_threshold=0.14)
    assert not inst1.overlaps_with(inst2, iou_threshold=0.15)

    # Test non-overlapping instances
    assert not inst1.overlaps_with(inst3, iou_threshold=0.0)

    # Test with invisible points
    inst4 = Instance.from_numpy(
        np.array([[np.nan, np.nan], [10, 0], [10, 10], [0, 10]]), skeleton=skeleton
    )
    inst5 = Instance.from_numpy(
        np.array(
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
        ),
        skeleton=skeleton,
    )

    # Should still work with some invisible points
    assert inst4.overlaps_with(inst2, iou_threshold=0.1)

    # Should return False if either has no visible points
    assert not inst5.overlaps_with(inst1)
    assert not inst1.overlaps_with(inst5)


def test_instance_bounding_box():
    """Test Instance.bounding_box() method."""
    skeleton = Skeleton(["p1", "p2", "p3", "p4"])

    # Test normal case
    inst1 = Instance.from_numpy(
        np.array([[5, 10], [15, 20], [10, 30], [0, 25]]), skeleton=skeleton
    )
    bbox = inst1.bounding_box()
    assert_array_equal(bbox, np.array([[0, 10], [15, 30]]))

    # Test with some invisible points
    inst2 = Instance.from_numpy(
        np.array([[5, 10], [np.nan, np.nan], [10, 30], [0, 25]]), skeleton=skeleton
    )
    bbox = inst2.bounding_box()
    assert_array_equal(bbox, np.array([[0, 10], [10, 30]]))

    # Test with no visible points
    inst3 = Instance.from_numpy(
        np.array(
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]]
        ),
        skeleton=skeleton,
    )
    assert inst3.bounding_box() is None


def test_track_matches():
    """Test Track.matches() method."""
    track1 = Track(name="mouse1")
    track2 = Track(name="mouse1")  # Same name, different object
    track3 = Track(name="mouse2")

    # Test name matching
    assert track1.matches(track2, method="name")
    assert not track1.matches(track3, method="name")

    # Test identity matching
    assert not track1.matches(track2, method="identity")
    assert track1.matches(track1, method="identity")

    # Test invalid method
    with pytest.raises(ValueError):
        track1.matches(track2, method="invalid")


def test_track_similarity_to():
    """Test Track.similarity_to() method."""
    track1 = Track(name="mouse1")
    track2 = Track(name="mouse1")  # Same name, different object
    track3 = Track(name="mouse2")
    track4 = Track(name="")  # Empty name

    # Test with same names
    sim = track1.similarity_to(track2)
    assert sim["same_name"] is True
    assert sim["same_identity"] is False
    assert sim["name_similarity"] == 1.0

    # Test with different names
    sim = track1.similarity_to(track3)
    assert sim["same_name"] is False
    assert sim["same_identity"] is False
    assert 0 <= sim["name_similarity"] <= 1.0

    # Test with same object
    sim = track1.similarity_to(track1)
    assert sim["same_name"] is True
    assert sim["same_identity"] is True
    assert sim["name_similarity"] == 1.0

    # Test with empty names
    sim = track4.similarity_to(track4)
    assert sim["same_name"] is True
    assert sim["name_similarity"] == 1.0


# ---------------------------------------------------------------------------
# Modality conversions (issue #529): to_centroid / to_bbox / to_roi / to_mask
# ---------------------------------------------------------------------------


def _tri_skeleton() -> Skeleton:
    """Return a simple 3-node skeleton with two edges."""
    skel = Skeleton(["a", "b", "c"])
    skel.add_edge("a", "b")
    skel.add_edge("a", "c")
    return skel


def test_instance_to_centroid_delegates_default():
    """Instance.to_centroid delegates to Centroid.from_pose (center_of_mass)."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [9, 0], [0, 9]]), skeleton=skel)

    cent = inst.to_centroid()

    assert isinstance(cent, UserCentroid)
    assert cent.source == "center_of_mass"
    assert cent.instance is inst
    assert cent.xy == pytest.approx((3.0, 3.0))


def test_instance_to_centroid_anchor_with_fallback():
    """Occluded anchor falls back and records the fallback in the source tag."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(
        np.array([[np.nan, np.nan], [10, 0], [0, 10]]), skeleton=skel
    )

    cent = inst.to_centroid(method="anchor", node="a", fallback="center_of_mass")

    assert cent.source == "anchor:a->center_of_mass"
    assert cent.xy == pytest.approx((5.0, 5.0))


def test_instance_to_centroid_predicted_carries_score():
    """A PredictedInstance yields a PredictedCentroid carrying its score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.array([[0, 0], [4, 0], [0, 4]]), skeleton=skel, score=0.8
    )

    cent = inst.to_centroid()

    assert isinstance(cent, PredictedCentroid)
    assert cent.score == pytest.approx(0.8)
    assert cent.instance is inst


def test_instance_to_bbox_tight():
    """Tight axis-aligned bbox encloses all visible points."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[5, 10], [15, 20], [10, 30]]), skeleton=skel)

    bbox = inst.to_bbox()

    assert isinstance(bbox, UserBoundingBox)
    assert bbox.angle == 0.0
    assert bbox.xyxy == pytest.approx((5.0, 10.0, 15.0, 30.0))
    assert bbox.instance is inst


def test_instance_to_bbox_tight_ignores_invisible():
    """Tight bbox ignores invisible (NaN) points."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(
        np.array([[5, 10], [np.nan, np.nan], [10, 30]]), skeleton=skel
    )

    bbox = inst.to_bbox()

    assert bbox.xyxy == pytest.approx((5.0, 10.0, 10.0, 30.0))


def test_instance_to_bbox_tight_padding():
    """Padding inflates the tight bbox; tuple padding is per-axis."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    bbox = inst.to_bbox(padding=(2, 3))

    assert bbox.xyxy == pytest.approx((-2.0, -3.0, 12.0, 13.0))


def test_instance_to_bbox_tight_rotated():
    """Rotated tight bbox fits an oriented box from the convex hull."""
    skel = Skeleton(["a", "b", "c", "d"])
    # Axis-aligned square rotated 45 degrees about the origin.
    inst = Instance.from_numpy(
        np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]), skeleton=skel
    )

    bbox = inst.to_bbox(rotated=True)

    # The minimum-area rectangle of a diamond is a square of side sqrt(2).
    assert bbox.is_rotated
    assert bbox.width == pytest.approx(np.sqrt(2), abs=1e-6)
    assert bbox.height == pytest.approx(np.sqrt(2), abs=1e-6)


def test_instance_to_bbox_tight_rotated_padding():
    """Padding on a rotated tight bbox enlarges the pre-rotation extent."""
    skel = Skeleton(["a", "b", "c", "d"])
    inst = Instance.from_numpy(
        np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]), skeleton=skel
    )

    base = inst.to_bbox(rotated=True)
    padded = inst.to_bbox(rotated=True, padding=1.0)

    assert padded.width == pytest.approx(base.width + 2.0, abs=1e-6)
    assert padded.height == pytest.approx(base.height + 2.0, abs=1e-6)
    assert padded.angle == pytest.approx(base.angle)


def test_instance_to_bbox_centered_scalar():
    """Centered bbox builds a fixed square box around the centroid."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [9, 0], [0, 9]]), skeleton=skel)

    bbox = inst.to_bbox(mode="centered", size=4)

    # Centroid is (3, 3); a size-4 box spans +/- 2.
    assert bbox.xyxy == pytest.approx((1.0, 1.0, 5.0, 5.0))


def test_instance_to_bbox_centered_size_tuple():
    """Centered bbox accepts a (w, h) tuple for size."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[2, 2], [2, 2], [2, 2]]), skeleton=skel)

    bbox = inst.to_bbox(mode="centered", size=(4, 6))

    assert bbox.xyxy == pytest.approx((0.0, -1.0, 4.0, 5.0))


def test_instance_to_bbox_centered_anchor_node():
    """Centered bbox can center on an anchor node."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[10, 20], [0, 0], [0, 0]]), skeleton=skel)

    bbox = inst.to_bbox(mode="centered", size=2, center_method="anchor", node="a")

    assert bbox.xyxy == pytest.approx((9.0, 19.0, 11.0, 21.0))


def test_instance_to_bbox_centered_requires_size():
    """mode='centered' without a size is a misconfiguration."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [9, 0], [0, 9]]), skeleton=skel)

    with pytest.raises(ValueError, match="size"):
        inst.to_bbox(mode="centered")


def test_instance_to_bbox_unknown_mode_raises():
    """An unknown bbox mode raises ValueError."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [9, 0], [0, 9]]), skeleton=skel)

    with pytest.raises(ValueError, match="Unknown mode"):
        inst.to_bbox(mode="bogus")


def test_instance_to_bbox_empty_degenerate():
    """No visible points yields a degenerate (NaN) bbox."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    bbox = inst.to_bbox()

    assert bbox.is_empty
    assert np.isnan(bbox.x1)


def test_instance_to_bbox_empty_error_on_empty():
    """error_on_empty raises for an empty tight bbox."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    with pytest.raises(ValueError, match="No visible points"):
        inst.to_bbox(error_on_empty=True)


def test_instance_to_bbox_centered_empty_degenerate():
    """Centered mode with no visible points yields a degenerate bbox."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    bbox = inst.to_bbox(mode="centered", size=4)

    assert bbox.is_empty


def test_instance_to_bbox_centered_empty_error_on_empty():
    """Centered mode propagates error_on_empty through the centroid step."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    with pytest.raises(ValueError):
        inst.to_bbox(mode="centered", size=4, error_on_empty=True)


def test_instance_to_bbox_predicted_carries_score():
    """A PredictedInstance yields a PredictedBoundingBox carrying its score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.array([[0, 0], [9, 0], [0, 9]]), skeleton=skel, score=0.6
    )

    bbox = inst.to_bbox()

    assert isinstance(bbox, PredictedBoundingBox)
    assert bbox.score == pytest.approx(0.6)
    assert bbox.instance is inst


def test_instance_to_roi_shapes_nodes():
    """method='shapes' with node_radius unions buffered node disks."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    roi = inst.to_roi(node_radius=2)

    assert isinstance(roi, UserROI)
    assert not roi.is_empty
    assert roi.instance is inst


def test_instance_to_roi_shapes_edges():
    """method='shapes' with edge_radius buffers fully-visible edge segments."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    roi = inst.to_roi(edge_radius=1.0)

    assert not roi.is_empty
    # Two edges (a-b, a-c) each of length 10 buffered by 1 -> area roughly
    # the union of two capsules.
    assert roi.geometry.area > 0


def test_instance_to_roi_convex_hull():
    """method='convex_hull' returns the hull polygon of visible points."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    roi = inst.to_roi(method="convex_hull")

    assert roi.geometry.geom_type == "Polygon"
    assert roi.geometry.area == pytest.approx(50.0)


def test_instance_to_roi_convex_hull_radius_quad_segs():
    """convex_hull radius buffers the hull; quad_segs controls smoothness."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    coarse = inst.to_roi(method="convex_hull", radius=2.0, quad_segs=1)
    fine = inst.to_roi(method="convex_hull", radius=2.0, quad_segs=16)

    # Both enclose the bare hull (area 50); finer rounding has larger area.
    assert coarse.geometry.area > 50.0
    assert fine.geometry.area > coarse.geometry.area


def test_instance_to_roi_shapes_misconfig_always_raises():
    """Both radii zero is a misconfiguration that raises even with empty input."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)
    empty = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    with pytest.raises(ValueError, match="at least one"):
        inst.to_roi()
    # Misconfiguration raises even when error_on_empty=True and no points.
    with pytest.raises(ValueError, match="at least one"):
        empty.to_roi(error_on_empty=True)


def test_instance_to_roi_unknown_method_raises():
    """An unknown ROI method raises ValueError."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel)

    with pytest.raises(ValueError, match="Unknown method"):
        inst.to_roi(method="bogus")


def test_instance_to_roi_empty_degenerate():
    """No visible points yields an empty-geometry ROI."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    roi = inst.to_roi(node_radius=2)

    assert roi.is_empty


def test_instance_to_roi_empty_error_on_empty():
    """error_on_empty raises for an empty ROI geometry."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    with pytest.raises(ValueError, match="No visible points"):
        inst.to_roi(node_radius=2, error_on_empty=True)


def test_instance_to_roi_predicted_carries_score():
    """A PredictedInstance yields a PredictedROI carrying its score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.array([[0, 0], [10, 0], [0, 10]]), skeleton=skel, score=0.9
    )

    roi = inst.to_roi(node_radius=2)

    assert isinstance(roi, PredictedROI)
    assert roi.score == pytest.approx(0.9)
    assert roi.instance is inst


def test_instance_to_mask_matches_roi_to_mask():
    """to_mask equals to_roi(...).to_mask(h, w) for the same kwargs."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.array([[2, 2], [12, 2], [2, 12]]), skeleton=skel)

    via_mask = inst.to_mask(20, 20, node_radius=3)
    via_roi = inst.to_roi(node_radius=3).to_mask(20, 20)

    assert isinstance(via_mask, UserSegmentationMask)
    assert via_mask.area == via_roi.area
    np.testing.assert_array_equal(via_mask.data, via_roi.data)
    assert via_mask.instance is inst


def test_instance_to_mask_empty_all_background():
    """An empty instance rasterizes to an all-background mask."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    mask = inst.to_mask(8, 12, node_radius=2)

    assert isinstance(mask, UserSegmentationMask)
    assert mask.area == 0
    assert mask.data.shape == (8, 12)
    assert mask.instance is inst


def test_instance_to_mask_empty_error_on_empty():
    """error_on_empty raises for an empty instance to_mask."""
    skel = _tri_skeleton()
    inst = Instance.from_numpy(np.full((3, 2), np.nan), skeleton=skel)

    with pytest.raises(ValueError, match="No visible points"):
        inst.to_mask(8, 8, node_radius=2, error_on_empty=True)


def test_instance_to_mask_convex_hull_degenerate_all_background():
    """A zero-area convex hull (<3 visible points) rasterizes to all background.

    With fewer than three visible points the convex hull is a Point/LineString,
    which is non-empty but non-fillable; ``to_mask`` returns an all-background
    mask instead of leaking the rasterizer's ``TypeError``.
    """
    skel = _tri_skeleton()
    # Only two visible points -> hull is a LineString (zero area).
    inst = Instance.from_numpy(
        np.array([[0.0, 0.0], [10.0, 10.0], [np.nan, np.nan]]), skeleton=skel
    )

    mask = inst.to_mask(20, 20, method="convex_hull", radius=0.0)

    assert isinstance(mask, UserSegmentationMask)
    assert mask.is_empty
    assert mask.area == 0
    assert mask.data.shape == (20, 20)
    assert mask.instance is inst


def test_instance_to_mask_convex_hull_degenerate_predicted_carries_score():
    """The degenerate convex-hull path preserves the predicted variant + score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.array([[0.0, 0.0], [10.0, 10.0], [np.nan, np.nan]]),
        skeleton=skel,
        score=0.8,
    )

    mask = inst.to_mask(20, 20, method="convex_hull", radius=0.0)

    assert isinstance(mask, PredictedSegmentationMask)
    assert mask.score == pytest.approx(0.8)
    assert mask.is_empty


def test_instance_to_mask_predicted_carries_score():
    """A PredictedInstance yields a PredictedSegmentationMask carrying its score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.array([[2, 2], [12, 2], [2, 12]]), skeleton=skel, score=0.75
    )

    mask = inst.to_mask(20, 20, node_radius=3)

    assert isinstance(mask, PredictedSegmentationMask)
    assert mask.score == pytest.approx(0.75)
    assert mask.area > 0
    assert mask.instance is inst


def test_instance_to_mask_predicted_empty_carries_score():
    """An empty PredictedInstance to_mask is all-background but keeps its score."""
    skel = _tri_skeleton()
    inst = PredictedInstance.from_numpy(
        np.full((3, 2), np.nan), skeleton=skel, score=0.3
    )

    mask = inst.to_mask(6, 6, node_radius=2)

    assert isinstance(mask, PredictedSegmentationMask)
    assert mask.score == pytest.approx(0.3)
    assert mask.area == 0


# The point dtypes used before sleap-io 0.10 (`complete`, no `labeled`).
OLD_POINTS_DTYPE = np.dtype(
    [("xy", "<f8", (2,)), ("visible", "bool"), ("complete", "bool"), ("name", "O")]
)
OLD_PRED_POINTS_DTYPE = np.dtype(
    [
        ("xy", "<f8", (2,)),
        ("score", "<f8"),
        ("visible", "bool"),
        ("complete", "bool"),
        ("name", "O"),
    ]
)


def _assert_unplaced(points, inds):
    """Assert that the given points are labeled, hidden and without a location."""
    assert np.isnan(points["xy"][inds]).all()
    assert points["labeled"][inds].all()
    assert not points["visible"][inds].any()
    assert not points["verified"][inds].any()


@pytest.mark.parametrize("cls", [PointsArray, PredictedPointsArray])
def test_points_array_empty_is_labeled_nan(cls):
    """`empty` gives labeled, hidden, unverified points with NaN coordinates."""
    points = cls.empty(3)
    _assert_unplaced(points, slice(None))
    assert list(points["name"]) == [None, None, None]


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_instance_empty_is_labeled_nan(cls):
    """`Instance.empty` points are labeled, hidden and without a location."""
    inst = cls.empty(Skeleton(["A", "B"]))
    _assert_unplaced(inst.points, slice(None))
    assert_equal(inst.point_states, [PointState.ABSENT] * 2)
    assert inst.is_empty


def test_from_dict_fills_missing_nodes():
    """Nodes missing from a points dict are labeled, hidden and NaN."""
    skel = Skeleton(["A", "B", "C"])
    inst = Instance({"A": [1, 2]}, skeleton=skel)
    assert_equal(inst.points["xy"][0], [1, 2])
    assert inst.points["visible"][0] and inst.points["labeled"][0]
    _assert_unplaced(inst.points, [1, 2])

    pred = PredictedInstance({"B": [1, 2, 0.5]}, skeleton=skel)
    assert pred.points["score"][1] == 0.5
    _assert_unplaced(pred.points, [0, 2])


def test_from_dict_verified_and_labeled_values():
    """The fourth and fifth values of a points dict entry are verified and labeled."""
    skel = Skeleton(["A", "B"])
    inst = Instance(
        {"A": [1, 2, True, True, True], "B": [np.nan, np.nan, False, False, False]},
        skeleton=skel,
    )
    assert_equal(inst.points["verified"], [True, False])
    assert_equal(inst.points["labeled"], [True, False])

    pred = PredictedInstance(
        {"A": [1, 2, 0.9, True, True, True], "B": [np.nan, np.nan, 0, 0, 0, 0]},
        skeleton=skel,
    )
    assert_equal(pred.points["verified"], [True, False])
    assert_equal(pred.points["labeled"], [True, False])


def test_from_array_columns():
    """Plain arrays map columns to visible, verified and labeled."""
    points = PointsArray.from_array(
        np.array([[1, 2, 1, 1, 1], [np.nan, np.nan, 0, 0, 0]], dtype=float)
    )
    assert_equal(points["visible"], [True, False])
    assert_equal(points["verified"], [True, False])
    assert_equal(points["labeled"], [True, False])

    # Two columns: labeled defaults to True, not verified.
    points = PointsArray.from_array(np.array([[1, 2], [np.nan, np.nan]]))
    assert_equal(points["labeled"], [True, True])
    assert_equal(points["verified"], [False, False])

    pred = PredictedPointsArray.from_array(
        np.array([[1, 2, 0.5, 1, 1, 0], [3, 4, 0.6, 1, 0, 1]], dtype=float)
    )
    assert_equal(pred["score"], [0.5, 0.6])
    assert_equal(pred["verified"], [True, False])
    assert_equal(pred["labeled"], [False, True])


@pytest.mark.parametrize(
    "cls,old_dtype", [(PointsArray, OLD_POINTS_DTYPE), (PredictedPointsArray, None)]
)
def test_from_array_upgrades_old_dtype(cls, old_dtype):
    """A structured array with the old dtype is upgraded: complete -> verified."""
    old_dtype = old_dtype or OLD_PRED_POINTS_DTYPE
    old = np.zeros(2, dtype=old_dtype)
    old["xy"] = [[1, 2], [3, 4]]
    old["visible"] = [True, False]
    old["complete"] = [True, False]
    points = cls.from_array(old)
    assert points.dtype == cls._get_dtype()
    assert_equal(points["xy"], [[1, 2], [3, 4]])
    assert_equal(points["visible"], [True, False])
    assert_equal(points["verified"], [True, False])
    assert_equal(points["labeled"], [True, True])


def test_from_array_partial_structured_defaults():
    """Fields missing from a structured array keep the `empty` defaults."""
    points = PointsArray.from_array(np.array([([1, 2],)], dtype=[("xy", float, (2,))]))
    assert_equal(points["xy"], [[1, 2]])
    assert_equal(points["labeled"], [True])
    assert_equal(points["visible"], [False])
    assert_equal(points["verified"], [False])


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_from_numpy_defaults(cls):
    """`from_numpy` without flags: NaN is labeled and hidden; nothing is verified."""
    inst = cls.from_numpy(
        np.array([[1, 2], [np.nan, np.nan]]), skeleton=Skeleton(["A", "B"])
    )
    assert_equal(inst.points["visible"], [True, False])
    assert_equal(inst.points["labeled"], [True, True])
    assert_equal(inst.points["verified"], [False, False])
    assert_equal(inst.point_states, [PointState.VISIBLE, PointState.ABSENT])


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_from_numpy_flags(cls):
    """`from_numpy` sets the visible, labeled and verified flags when given."""
    xy = np.array([[1, 2], [3, 4], [np.nan, np.nan], [np.nan, np.nan]])
    inst = cls.from_numpy(
        xy,
        skeleton=Skeleton(["A", "B", "C", "D"]),
        visible=[True, False, False, False],
        labeled=[True, True, True, False],
        verified=True,
    )
    assert_equal(inst.points["verified"], [True] * 4)
    assert_equal(
        inst.point_states,
        [
            PointState.VISIBLE,
            PointState.OCCLUDED,
            PointState.ABSENT,
            PointState.UNLABELED,
        ],
    )

    with pytest.raises(ValueError):
        cls.from_numpy(
            xy, skeleton=Skeleton(["A", "B", "C", "D"]), visible=[True, False]
        )


def test_compute_point_states_rules():
    """States follow rule 1 (visible implies labeled) and rule 2 (NaN = no location)."""
    xy = np.array([[1, 2], [1, 2], [np.nan, np.nan], [np.nan, np.nan], [1, 2]])
    visible = np.array([True, False, False, True, False])
    labeled = np.array([False, True, True, True, False])
    assert_equal(
        compute_point_states(xy, visible, labeled),
        [
            PointState.VISIBLE,  # visible implies labeled
            PointState.OCCLUDED,  # hidden with an estimate
            PointState.ABSENT,  # hidden, no location
            PointState.ABSENT,  # visible but NaN is treated as hidden
            PointState.UNLABELED,  # unlabeled even with coordinates
        ],
    )
    assert compute_point_states(xy, visible, labeled).dtype == np.int8

    # Scalar `labeled` broadcasts.
    assert_equal(
        compute_point_states(xy[:2], visible[:2], True),
        [PointState.VISIBLE, PointState.OCCLUDED],
    )


def test_point_state_coco_numbering():
    """The numbering matches COCO `v`, with ABSENT mapping to 0."""
    assert PointState.UNLABELED == 0
    assert PointState.OCCLUDED == 1
    assert PointState.VISIBLE == 2
    assert PointState.ABSENT == 3


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_setitem_sets_visible_and_labeled(cls):
    """Setting a point marks it visible and labeled but not verified."""
    inst = cls.empty(Skeleton(["A", "B"]))
    inst.set_unlabeled("A")
    inst["A"] = [1, 2]
    assert inst.points["visible"][0]
    assert inst.points["labeled"][0]
    assert not inst.points["verified"][0]
    assert inst.point_states[0] == PointState.VISIBLE


def test_set_unlabeled():
    """`set_unlabeled` clears the flags and the location."""
    skel = Skeleton(["A", "B", "C"])
    inst = Instance.from_numpy(np.array([[1, 2], [3, 4], [5, 6]]), skeleton=skel)
    inst.set_unlabeled(["A", skel.nodes[1]])
    assert_equal(inst.points["labeled"], [False, False, True])
    assert_equal(inst.points["visible"], [False, False, True])
    assert np.isnan(inst.points["xy"][:2]).all()
    assert inst.n_labeled == 1

    inst.set_unlabeled(2)
    assert inst.n_labeled == 0
    assert inst.is_empty


def test_set_hidden():
    """`set_hidden` clears the location unless asked to keep it."""
    skel = Skeleton(["A", "B", "C"])
    inst = Instance.from_numpy(np.array([[1, 2], [3, 4], [5, 6]]), skeleton=skel)
    inst.set_unlabeled("C")

    inst.set_hidden("A")
    assert inst.point_states[0] == PointState.ABSENT
    assert np.isnan(inst.points["xy"][0]).all()

    inst.set_hidden([1, "C"], keep_location=True)
    assert_equal(inst.points["xy"][1], [3, 4])
    assert inst.point_states[1] == PointState.OCCLUDED
    # Hiding an unlabeled point labels it (it has no location to keep).
    assert inst.point_states[2] == PointState.ABSENT
    assert inst.n_labeled == 3
    assert inst.n_visible == 0


def test_n_labeled_counts_visible_as_labeled():
    """A visible point always counts as labeled."""
    inst = Instance.from_numpy(
        np.array([[1, 2], [np.nan, np.nan]]),
        skeleton=Skeleton(["A", "B"]),
        labeled=False,
    )
    assert inst.n_labeled == 1


def test_is_empty_all_occluded_is_not_empty():
    """An instance whose points are all occluded estimates is not empty."""
    inst = Instance.from_numpy(
        np.array([[1, 2], [3, 4]]), skeleton=Skeleton(["A", "B"]), visible=False
    )
    assert inst.n_visible == 0
    assert not inst.is_empty


def test_is_empty_cases():
    """Empty means no labeled point with a location."""
    skel = Skeleton(["A", "B"])
    # Unlabeled points with coordinates don't count.
    inst = Instance.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=skel, labeled=False)
    inst.points["visible"] = False
    assert inst.is_empty
    # Visible but NaN points don't count.
    inst = Instance.from_numpy(np.full((2, 2), np.nan), skeleton=skel, visible=True)
    assert inst.is_empty
    assert isinstance(inst.is_empty, bool)


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
@pytest.mark.usefixtures("v3_defaults")
def test_replace_skeleton_unmapped(cls):
    """Nodes without a source point become unlabeled, or absent if asked."""
    inst = cls.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=Skeleton(["A", "B"]))
    inst.replace_skeleton(Skeleton(["B", "C"]))
    assert_equal(inst.points["xy"][0], [3, 4])
    assert_equal(inst.point_states, [PointState.VISIBLE, PointState.UNLABELED])
    assert np.isnan(inst.points["xy"][1]).all()
    assert type(inst.points) is type(cls.empty(Skeleton(["A"])).points)

    inst = cls.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=Skeleton(["A", "B"]))
    inst.replace_skeleton(Skeleton(["B", "C"]), unmapped="absent")
    assert_equal(inst.point_states, [PointState.VISIBLE, PointState.ABSENT])


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
@pytest.mark.usefixtures("v3_defaults")
def test_update_skeleton_unmapped(cls):
    """Nodes added to the skeleton become unlabeled, or absent if asked."""
    skel = Skeleton(["A", "B"])
    inst = cls.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=skel)
    other = cls.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=skel)
    skel.add_node("C")

    inst.update_skeleton()
    assert inst.points["name"][2] == "C"
    assert_equal(
        inst.point_states,
        [PointState.VISIBLE, PointState.VISIBLE, PointState.UNLABELED],
    )

    other.update_skeleton(unmapped="absent")
    assert other.point_states[2] == PointState.ABSENT


def test_skeleton_change_invalid_unmapped():
    """An unknown `unmapped` value raises before anything changes."""
    skel = Skeleton(["A", "B"])
    inst = Instance.from_numpy(np.array([[1, 2], [3, 4]]), skeleton=skel)
    with pytest.raises(ValueError, match="unmapped"):
        inst.replace_skeleton(Skeleton(["A"]), unmapped="nan")
    assert inst.skeleton is skel
    with pytest.raises(ValueError, match="unmapped"):
        inst.update_skeleton(names_only=True, unmapped="nan")


def test_replace_skeleton_keeps_metadata():
    """Metadata travels with the instance through a skeleton change."""
    inst = Instance.empty(Skeleton(["A"]))
    inst.metadata["ann_id"] = 3
    inst.replace_skeleton(Skeleton(["A", "B"]))
    assert inst.metadata == {"ann_id": 3}


def _old_dtype_instance(cls, old_dtype):
    """Build an instance holding points with the pre-0.10 dtype."""
    skel = Skeleton(["A", "B"])
    old = np.zeros(2, dtype=old_dtype).view(
        PredictedPointsArray if cls is PredictedInstance else PointsArray
    )
    old["xy"] = [[1, 2], [3, 4]]
    old["visible"] = [True, False]
    old["complete"] = [True, False]
    old["name"] = skel.node_names
    inst = cls.empty(skel)
    object.__setattr__(inst, "points", old)
    return inst


@pytest.mark.parametrize(
    "cls,old_dtype",
    [(Instance, OLD_POINTS_DTYPE), (PredictedInstance, OLD_PRED_POINTS_DTYPE)],
)
def test_old_dtype_pickle_round_trip(cls, old_dtype):
    """Unpickling points saved with the old dtype upgrades them."""
    inst = _old_dtype_instance(cls, old_dtype)
    assert "complete" in inst.points.dtype.names

    restored = pickle.loads(pickle.dumps(inst))
    assert type(restored) is cls
    assert restored.points.dtype == type(cls.empty(Skeleton(["A"])).points)._get_dtype()
    assert_equal(restored.points["xy"], [[1, 2], [3, 4]])
    assert_equal(restored.points["visible"], [True, False])
    assert_equal(restored.points["verified"], [True, False])
    assert_equal(restored.points["labeled"], [True, True])
    assert list(restored.points["name"]) == ["A", "B"]


def test_old_dtype_upgraded_on_init():
    """Constructing an instance from old-dtype points upgrades them."""
    old = np.zeros(1, dtype=OLD_POINTS_DTYPE).view(PointsArray)
    old["complete"] = True
    inst = Instance(points=old, skeleton=Skeleton(["A"]))
    assert inst.points["verified"][0]
    assert inst.points["labeled"][0]


class _StrKey(str):
    """A `str` subclass used as an index key."""


# Index keys for a 3-point array: (key, the same key with the `complete` alias
# resolved, whether the alias is used).
_POINTS_KEYS = [
    (1, 1, False),
    (-1, -1, False),
    (np.int64(1), 1, False),
    (slice(0, 2), slice(0, 2), False),
    (slice(None, None, -1), slice(None, None, -1), False),
    (Ellipsis, Ellipsis, False),
    ((0,), (0,), False),
    ((slice(None),), (slice(None),), False),
    ((Ellipsis, 0), (Ellipsis, 0), False),
    (([0, 2],), ([0, 2],), False),
    (np.array([0, 2]), np.array([0, 2]), False),
    (np.array([True, False, True]), np.array([True, False, True]), False),
    ([0, 2], [0, 2], False),
    ([True, False, True], [True, False, True], False),
    ([], [], False),
    ("xy", "xy", False),
    ("visible", "visible", False),
    ("name", "name", False),
    (np.str_("xy"), "xy", False),
    (_StrKey("xy"), "xy", False),
    (["xy", "visible"], ["xy", "visible"], False),
    ("complete", "verified", True),
    (np.str_("complete"), "verified", True),
    (_StrKey("complete"), "verified", True),
    (["xy", "complete"], ["xy", "verified"], True),
]


def _key_id(key) -> str:
    """Name a parametrized index key by its type and value."""
    return f"{type(key).__name__}-{key!r}"


def _filled_points(cls) -> PointsArray:
    """Return 3 points of `cls` with distinct, finite values in every field."""
    n_cols = 6 if cls is PredictedPointsArray else 5
    points = cls.from_array(np.arange(3 * n_cols, dtype=float).reshape(3, n_cols))
    points["name"] = ["a", "b", "c"]
    return points


def _plain(points: np.ndarray) -> np.ndarray:
    """Return a plain structured `ndarray` copy of `points`, with no field alias."""
    return np.asarray(points).copy().view(np.ndarray).view(points.dtype.descr)


def _alias_warnings(fn) -> list:
    """Call `fn` and return the categories of the warnings it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    return [w.category for w in caught]


@pytest.mark.parametrize("cls", [PointsArray, PredictedPointsArray])
@pytest.mark.parametrize("key,plain_key,warns", _POINTS_KEYS, ids=_key_id)
def test_points_getitem_matches_plain_array(cls, key, plain_key, warns):
    """Indexing a points array matches a plain array indexed by the resolved key."""
    points = _filled_points(cls)
    result = []
    categories = _alias_warnings(lambda: result.append(points[key]))
    assert categories == ([DeprecationWarning] if warns else [])
    assert_equal(result[0], _plain(points)[plain_key])
    assert type(result[0]) is type(np.ndarray.__getitem__(points, plain_key))


@pytest.mark.parametrize("cls", [PointsArray, PredictedPointsArray])
@pytest.mark.parametrize("key,plain_key,warns", _POINTS_KEYS, ids=_key_id)
def test_points_setitem_matches_plain_array(cls, key, plain_key, warns):
    """Setting a points array matches a plain array set with the resolved key."""
    points = _filled_points(cls)
    expected = _plain(points)
    value = _plain(points)[::-1].copy()[plain_key]

    def assign():
        points[key] = value

    categories = _alias_warnings(assign)
    assert categories == ([DeprecationWarning] if warns else [])
    expected[plain_key] = value
    assert_equal(_plain(points), expected)


@pytest.mark.parametrize(
    "key",
    [
        1,
        slice(None),
        np.array([0, 2]),
        "complete",
        np.str_("complete"),
        ["xy", "complete"],
        "xy",
    ],
    ids=_key_id,
)
def test_points_old_dtype_indexes_complete_field(key):
    """An array that still has a `complete` field is indexed as it is."""
    old = np.zeros(3, dtype=OLD_POINTS_DTYPE)
    old["xy"] = [[1, 2], [3, 4], [5, 6]]
    old["complete"] = [True, False, True]
    points = old.view(PointsArray)
    result = []
    assert _alias_warnings(lambda: result.append(points[key])) == []
    assert_equal(result[0], old[key])

    expected = old.copy()
    expected[key] = old[::-1].copy()[key]
    assert _alias_warnings(lambda: points.__setitem__(key, old[::-1].copy()[key])) == []
    assert_equal(np.asarray(points).view(np.ndarray), expected)


@pytest.mark.parametrize("key", [("xy", 0), (0, "xy"), (["xy"],)], ids=_key_id)
def test_points_invalid_keys_raise_as_plain_array(key):
    """Keys that a plain structured array rejects raise the same error."""
    points = _filled_points(PredictedPointsArray)
    with pytest.raises(IndexError) as plain_error:
        _plain(points)[key]
    with pytest.raises(IndexError) as error:
        points[key]
    assert str(error.value) == str(plain_error.value)
    with pytest.raises(IndexError):
        points[key] = 0


@pytest.mark.parametrize("cls", [PointsArray, PredictedPointsArray])
@pytest.mark.parametrize(
    "key,plain_key,warns",
    [
        ("xy", "xy", False),
        ("labeled", "labeled", False),
        (0, 0, False),
        (-1, -1, False),
        (np.int64(1), 1, False),
        (np.str_("xy"), "xy", False),
        (_StrKey("xy"), "xy", False),
        (["xy", "visible"], ["xy", "visible"], False),
        ("complete", "verified", True),
        (np.str_("complete"), "verified", True),
        (_StrKey("complete"), "verified", True),
        (["xy", "complete"], ["xy", "verified"], True),
    ],
    ids=_key_id,
)
def test_point_record_matches_plain_record(cls, key, plain_key, warns):
    """Indexing one point matches a plain record indexed by the resolved key."""
    points = _filled_points(cls)
    plain = _plain(points)
    result = []
    categories = _alias_warnings(lambda: result.append(points[1][key]))
    assert categories == ([DeprecationWarning] if warns else [])
    assert_equal(result[0], plain[1][plain_key])

    if isinstance(plain_key, list):
        return  # A record does not take assignment to several fields at once.
    value = plain[2][plain_key]
    record = points[1]

    def assign():
        record[key] = value

    categories = _alias_warnings(assign)
    assert categories == ([DeprecationWarning] if warns else [])
    plain[1][plain_key] = value
    assert_equal(_plain(points), plain)


@pytest.mark.parametrize("state_as_tuple", [False, True])
def test_setstate_defaults_missing_fields(state_as_tuple):
    """Pickles from before `metadata` existed restore it as empty."""
    inst = _old_dtype_instance(Instance, OLD_POINTS_DTYPE)
    state = inst.__getstate__()
    del state["metadata"]
    if state_as_tuple:
        # attrs < 22.2 stored a tuple in field order (here without `metadata`).
        state = tuple(state.values())

    restored = Instance.__new__(Instance)
    restored.__setstate__(state)
    assert restored.metadata == {}
    assert restored.tracking_score is None
    assert restored.points["verified"][0]


def test_instance_metadata_copy_and_pickle():
    """Metadata survives pickling and copying."""
    pred = PredictedInstance.empty(Skeleton(["A"]), score=0.5)
    pred.metadata["iscrowd"] = False
    for restored in (pickle.loads(pickle.dumps(pred)), copy.deepcopy(pred)):
        assert restored.metadata == {"iscrowd": False}
        assert restored.metadata is not pred.metadata
        assert restored.score == 0.5


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_numpy_unlabeled_is_nan(cls):
    """`numpy(invisible_as_nan=False)` keeps estimates and NaNs unlabeled points."""
    inst = cls.from_numpy(
        np.array([[1, 2], [3, 4], [5, 6]]),
        skeleton=Skeleton(["A", "B", "C"]),
        visible=[True, False, False],
        labeled=[True, True, False],
    )
    assert_equal(inst.numpy(invisible_as_nan=False), [[1, 2], [3, 4], [np.nan] * 2])
    assert_equal(inst.numpy(), [[1, 2], [np.nan] * 2, [np.nan] * 2])
    # The stored coordinates are left as they are.
    assert_equal(inst.points["xy"][2], [5, 6])


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_from_numpy_flags_do_not_modify_input(cls):
    """Flags are applied to a copy when the input array would be used as is."""
    points = cls.empty(Skeleton(["A", "B"])).points
    inst = cls.from_numpy(points, skeleton=Skeleton(["A", "B"]), labeled=False)
    assert not inst.points["labeled"].any()
    assert points["labeled"].all()


def _make_symmetric_skeleton() -> Skeleton:
    return Skeleton(
        nodes=["nose", "ear_L", "ear_R", "paw_L", "paw_R", "tail"],
        symmetries=[("ear_L", "ear_R"), ("paw_L", "paw_R")],
    )


def test_swap_points_default_symmetries():
    """`swap_points()` with `pairs=None` swaps all skeleton symmetries in place."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    inst = Instance.from_numpy(xy, skeleton=skel)
    points_ref = inst.points

    ret = inst.swap_points()
    assert ret is None
    assert inst.points is points_ref
    assert_equal(inst.points["xy"], [[0, 0], [2, 2], [1, 1], [4, 4], [3, 3], [5, 5]])
    assert list(inst.points["name"]) == skel.node_names


@pytest.mark.parametrize(
    "pair_factory",
    [
        lambda skel: ("ear_L", "ear_R"),
        lambda skel: (skel.nodes[1], skel.nodes[2]),
        lambda skel: (1, 2),
        lambda skel: (-5, -4),
        lambda skel: (np.int64(1), np.int32(2)),
        lambda skel: ("ear_L", 2),
        lambda skel: Symmetry({skel.nodes[1], skel.nodes[2]}),
    ],
)
def test_swap_points_single_pair_forms(pair_factory):
    """`swap_points` accepts a single 2-tuple or `Symmetry` in any node format."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    inst = Instance.from_numpy(xy, skeleton=skel)

    inst.swap_points(pair_factory(skel))
    assert_equal(inst.points["xy"], [[0, 0], [2, 2], [1, 1], [3, 3], [4, 4], [5, 5]])
    assert list(inst.points["name"]) == skel.node_names


def test_swap_points_iterable_forms():
    """`swap_points` accepts lists, pair tuples, generators, arrays, and Symmetries."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    expected = [[0, 0], [2, 2], [1, 1], [4, 4], [3, 3], [5, 5]]

    # Tuple of 2 pairs (must not be confused with a single 2-tuple pair).
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst.swap_points((("ear_L", "ear_R"), ("paw_L", "paw_R")))
    assert_equal(inst.points["xy"], expected)

    # Generator mixing Symmetry and index tuple.
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    gen = (item for item in [skel.symmetries[0], (3, 4)])
    inst.swap_points(gen)
    assert_equal(inst.points["xy"], expected)

    # 2D numpy array of index pairs.
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst.swap_points(np.array([[1, 2], [3, 4]]))
    assert_equal(inst.points["xy"], expected)

    # Subset of pairs leaves other symmetric pair untouched.
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst.swap_points([("paw_L", "paw_R")])
    assert_equal(inst.points["xy"], [[0, 0], [1, 1], [2, 2], [4, 4], [3, 3], [5, 5]])
    assert list(inst.points["name"]) == skel.node_names


def test_swap_points_empty_and_self_pairs():
    """Empty `pairs` and self-pairs are clean no-ops even without symmetries."""
    skel = Skeleton(["A", "B", "C"])
    xy = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
    inst = Instance.from_numpy(xy, skeleton=skel)

    inst.swap_points([])
    inst.swap_points(())
    inst.swap_points(("A", "A"))
    assert_equal(inst.points["xy"], xy)

    # Self-pair alongside a real pair only swaps the real pair.
    inst.swap_points([("A", "A"), ("B", "C")])
    assert_equal(inst.points["xy"], [[1, 2], [5, 6], [3, 4]])
    assert list(inst.points["name"]) == skel.node_names


def test_swap_points_errors():
    """`swap_points` validates symmetries, disjointness, node lookup, and types."""
    skel_no_sym = Skeleton(["A", "B", "C"])
    inst_no_sym = Instance.from_numpy(
        np.array([[1, 2], [3, 4], [5, 6]], dtype=float), skeleton=skel_no_sym
    )

    with pytest.raises(ValueError, match="no symmetries"):
        inst_no_sym.swap_points()

    # Overlapping / duplicate pairs.
    for bad_pairs in [
        [("A", "B"), ("B", "C")],
        [("A", "B"), ("A", "B")],
        [("A", "B"), ("B", "A")],
        [("A", "A"), ("A", "B")],
        [("A", "B"), ("A", "A")],
        [(0, 1), (-2, 2)],
    ]:
        with pytest.raises(ValueError, match="multiple swap pairs"):
            inst_no_sym.swap_points(bad_pairs)

    # Unknown node / Node from another skeleton / out-of-bounds index.
    with pytest.raises(ValueError, match="not found"):
        inst_no_sym.swap_points(("A", "missing"))
    with pytest.raises(ValueError, match="not found"):
        inst_no_sym.swap_points((skel_no_sym.nodes[0], Node("A")))
    with pytest.raises(ValueError, match="out of range"):
        inst_no_sym.swap_points((0, 3))
    with pytest.raises(ValueError, match="out of range"):
        inst_no_sym.swap_points((0, -4))

    # Malformed pairs or node specs.
    for malformed in [
        "AB",
        b"AB",
        {"A": "B"},
        123,
        [(0, 1, 2)],
        [0, 1],
        ["AB"],
        [(True, 0)],
        [(0, 1.5)],
    ]:
        with pytest.raises(ValueError):
            inst_no_sym.swap_points(malformed)

    # Overlapping symmetries on the skeleton itself are also caught.
    skel_bad_sym = Skeleton(["A", "B", "C"], symmetries=[("A", "B"), ("B", "C")])
    inst_bad_sym = Instance.from_numpy(
        np.array([[1, 2], [3, 4], [5, 6]], dtype=float), skeleton=skel_bad_sym
    )
    with pytest.raises(ValueError, match="multiple swap pairs"):
        inst_bad_sym.swap_points()


def test_swap_and_permute_preserve_all_point_states():
    """All `PointState`s and `verified` flags move together with coordinates."""
    skel = Skeleton(["vis", "occ", "abs", "unl"])
    xy = np.array([[10, 20], [30, 40], [np.nan, np.nan], [np.nan, np.nan]])
    inst = Instance.from_numpy(
        xy,
        skeleton=skel,
        visible=[True, False, False, False],
        labeled=[True, True, True, False],
        verified=[True, False, True, False],
    )
    assert_equal(
        inst.point_states,
        [
            PointState.VISIBLE,
            PointState.OCCLUDED,
            PointState.ABSENT,
            PointState.UNLABELED,
        ],
    )

    inst.swap_points([("vis", "occ"), ("abs", "unl")])
    assert_equal(
        inst.points["xy"],
        [[30, 40], [10, 20], [np.nan, np.nan], [np.nan, np.nan]],
    )
    assert_equal(inst.points["visible"], [False, True, False, False])
    assert_equal(inst.points["labeled"], [True, True, False, True])
    assert_equal(inst.points["verified"], [False, True, False, True])
    assert_equal(
        inst.point_states,
        [
            PointState.OCCLUDED,
            PointState.VISIBLE,
            PointState.UNLABELED,
            PointState.ABSENT,
        ],
    )
    assert list(inst.points["name"]) == skel.node_names

    # Cyclic permutation rotates all four states cleanly.
    inst.permute_points({"vis": "occ", "occ": "abs", "abs": "unl", "unl": "vis"})
    assert_equal(
        inst.points["xy"],
        [[np.nan, np.nan], [30, 40], [10, 20], [np.nan, np.nan]],
    )
    assert_equal(inst.points["visible"], [False, False, True, False])
    assert_equal(inst.points["labeled"], [True, True, True, False])
    assert_equal(inst.points["verified"], [True, False, True, False])
    assert_equal(
        inst.point_states,
        [
            PointState.ABSENT,
            PointState.OCCLUDED,
            PointState.VISIBLE,
            PointState.UNLABELED,
        ],
    )
    assert list(inst.points["name"]) == skel.node_names


def test_predicted_instance_swap_and_permute_scores():
    """Per-point scores move with coordinates while instance score is unchanged."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    scores = np.array([0.91, 0.82, 0.73, 0.64, 0.55, 0.46])
    pred = PredictedInstance.from_numpy(
        xy,
        skeleton=skel,
        point_scores=scores,
        score=0.99,
        visible=[True, True, False, True, False, True],
        verified=[True, False, True, False, True, False],
    )

    pred.swap_points()
    assert pred.score == 0.99
    assert_equal(pred.points["xy"], [[0, 0], [2, 2], [1, 1], [4, 4], [3, 3], [5, 5]])
    assert_equal(pred.points["score"], [0.91, 0.73, 0.82, 0.55, 0.64, 0.46])
    assert_equal(pred.points["visible"], [True, False, True, False, True, True])
    assert_equal(pred.points["verified"], [True, True, False, True, False, False])
    assert list(pred.points["name"]) == skel.node_names

    pred.permute_points({"nose": "ear_L", "ear_L": "tail", "tail": "nose"})
    assert pred.score == 0.99
    assert_equal(pred.points["xy"][0], [5, 5])
    assert_equal(pred.points["xy"][1], [0, 0])
    assert_equal(pred.points["xy"][5], [2, 2])
    assert_equal(pred.points["score"][0], 0.46)
    assert_equal(pred.points["score"][1], 0.91)
    assert_equal(pred.points["score"][5], 0.73)
    assert list(pred.points["name"]) == skel.node_names


def test_permute_points_dict_cycles_and_partial():
    """`permute_points` applies 3-cycle, 4-cycle, and partial dicts atomically."""
    skel = Skeleton(["nose", "ear_R", "tail_base", "ear_L", "center"])
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], dtype=float)
    inst = Instance.from_numpy(xy, skeleton=skel)

    # 4-cycle: nose -> ear_R -> tail_base -> ear_L -> nose; center stays put.
    ret = inst.permute_points(
        {
            "nose": "ear_R",
            "ear_R": "tail_base",
            "tail_base": "ear_L",
            "ear_L": "nose",
        }
    )
    assert ret is None
    assert_equal(inst.points["xy"], [[3, 3], [0, 0], [1, 1], [2, 2], [4, 4]])
    assert list(inst.points["name"]) == skel.node_names

    # 3-cycle using mixed node specs (Node, str, negative int, np.integer).
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst.permute_points({skel.nodes[0]: "ear_R", np.int64(1): -3, 2: 0})
    assert_equal(inst.points["xy"], [[2, 2], [0, 0], [1, 1], [3, 3], [4, 4]])
    assert list(inst.points["name"]) == skel.node_names

    # Empty and identity dicts are clean no-ops.
    inst_before = inst.points["xy"].copy()
    inst.permute_points({})
    inst.permute_points({"nose": "nose"})
    assert_equal(inst.points["xy"], inst_before)


def test_permute_points_sequence_and_flipped_inds():
    """`permute_points` supports index sequences matching `get_flipped_node_inds()`."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)

    inst_perm = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst_swap = Instance.from_numpy(xy.copy(), skeleton=skel)

    inst_perm.permute_points(skel.get_flipped_node_inds())
    inst_swap.swap_points()
    assert_array_equal(inst_perm.points, inst_swap.points)
    assert list(inst_perm.points["name"]) == skel.node_names

    # Non-involution sequence and 1D numpy array: new[i] = old[perm[i]].
    inst = Instance.from_numpy(xy.copy(), skeleton=skel)
    inst.permute_points(np.array([5, 0, 1, 2, 3, 4]))
    assert_equal(inst.points["xy"], [[5, 5], [0, 0], [1, 1], [2, 2], [3, 3], [4, 4]])
    assert list(inst.points["name"]) == skel.node_names

    # Identity permutation sequence is a no-op.
    before = inst.points["xy"].copy()
    inst.permute_points([0, 1, 2, 3, 4, 5])
    assert_equal(inst.points["xy"], before)


def test_permute_points_errors():
    """`permute_points` rejects non-bijective dicts and invalid index sequences."""
    skel = Skeleton(["A", "B", "C", "D"])
    inst = Instance.from_numpy(
        np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=float), skeleton=skel
    )

    # Non-bijective dicts.
    with pytest.raises(ValueError, match="bijection"):
        inst.permute_points({"A": "B", "B": "C"})
    with pytest.raises(ValueError, match="bijection"):
        inst.permute_points({"A": "B", "B": "B"})

    # Duplicate resolved source key via mixed key representations.
    with pytest.raises(ValueError, match="Duplicate source node"):
        inst.permute_points({"A": "B", 0: "B", "B": "A"})

    # Unknown node or out-of-range index in dict.
    with pytest.raises(ValueError, match="not found"):
        inst.permute_points({"A": "X", "X": "A"})
    with pytest.raises(ValueError, match="out of range"):
        inst.permute_points({0: 9, 9: 0})

    # Invalid index sequences / arrays / types.
    for bad in [
        [0, 1, 2],  # too short
        [0, 1, 2, 3, 4],  # too long
        [0, 1, 1, 3],  # duplicate
        [0, 1, 2, 4],  # out of range
        [0, 1, 2, -1],  # negative not in range(n)
        [True, False, 2, 3],  # bools
        ["A", "B", "C", "D"],  # strings instead of ints
        [0.0, 1, 2, 3],  # float
        np.array([[0, 1], [2, 3]]),  # 2D array
        "ABCD",  # string
        123,  # non-sequence
        None,
    ]:
        with pytest.raises(ValueError):
            inst.permute_points(bad)


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
@pytest.mark.parametrize("method", ["swap_points", "permute_points"])
def test_name_invariant_survives_downstream_operations(cls, method, tmp_path):
    """Swapped/permuted points keep `points['name']` intact across name-based ops."""

    def _make_inst(skel: Skeleton):
        xy = np.array([[10, 1], [20, 2], [30, 3], [40, 4]], dtype=float)
        kwargs = dict(
            skeleton=skel,
            visible=[True, True, False, True],
            verified=[True, False, True, False],
        )
        if cls is PredictedInstance:
            return cls.from_numpy(
                xy, point_scores=np.array([0.9, 0.8, 0.7, 0.6]), score=0.95, **kwargs
            )
        return cls.from_numpy(xy, **kwargs)

    def _apply(inst):
        if method == "swap_points":
            inst.swap_points()
            # ear_L(1) <-> ear_R(2)
            return {
                "nose": ([10, 1], True, True, 0.9),
                "ear_L": ([30, 3], False, True, 0.7),
                "ear_R": ([20, 2], True, False, 0.8),
                "tail": ([40, 4], True, False, 0.6),
            }
        inst.permute_points({"nose": "ear_L", "ear_L": "ear_R", "ear_R": "nose"})
        return {
            "nose": ([30, 3], False, True, 0.7),
            "ear_L": ([10, 1], True, True, 0.9),
            "ear_R": ([20, 2], True, False, 0.8),
            "tail": ([40, 4], True, False, 0.6),
        }

    def _assert_matches(inst, expected):
        assert list(inst.points["name"]) == inst.skeleton.node_names
        for node_name, (xy_exp, vis_exp, ver_exp, score_exp) in expected.items():
            pt = inst[node_name]
            assert_equal(pt["xy"], xy_exp)
            assert bool(pt["visible"]) is vis_exp
            assert bool(pt["verified"]) is ver_exp
            if cls is PredictedInstance:
                assert pt["score"] == pytest.approx(score_exp)

    # 1. `Instance.update_skeleton()`
    skel = Skeleton(["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")])
    inst = _make_inst(skel)
    expected = _apply(inst)
    _assert_matches(inst, expected)
    inst.update_skeleton()
    _assert_matches(inst, expected)

    # 2. `Instance.replace_skeleton()` (reordered nodes + extra node)
    new_skel = Skeleton(["tail", "ear_R", "nose", "ear_L", "extra"])
    inst.replace_skeleton(new_skel)
    _assert_matches(inst, expected)

    # 3. `Labels.reorder_nodes()`
    skel2 = Skeleton(
        ["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")]
    )
    inst2 = _make_inst(skel2)
    expected2 = _apply(inst2)
    video = Video.from_filename("dummy.mp4")
    labels = Labels(
        labeled_frames=[LabeledFrame(video=video, frame_idx=0, instances=[inst2])],
        skeletons=[skel2],
    )
    labels.reorder_nodes(["tail", "ear_R", "ear_L", "nose"])
    _assert_matches(labels[0][0], expected2)

    # 4. `Labels.merge()` (both same-order and different-order target skeleton)
    for target_nodes in [
        ["nose", "ear_L", "ear_R", "tail"],
        ["tail", "ear_R", "ear_L", "nose"],
    ]:
        src_skel = Skeleton(
            ["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")]
        )
        src_inst = _make_inst(src_skel)
        expected_src = _apply(src_inst)
        src_labels = Labels(
            labeled_frames=[
                LabeledFrame(
                    video=Video.from_filename("vid.mp4"),
                    frame_idx=0,
                    instances=[src_inst],
                )
            ],
            skeletons=[src_skel],
        )
        dst_skel = Skeleton(target_nodes, symmetries=[("ear_L", "ear_R")])
        dst_labels = Labels(skeletons=[dst_skel])
        dst_labels.merge(src_labels)
        _assert_matches(dst_labels[0][0], expected_src)

    # 5. SLP save / load round-trip (format 3.0 preserves occluded coordinates)
    skel_slp = Skeleton(
        ["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")]
    )
    inst_slp = _make_inst(skel_slp)
    expected_slp = _apply(inst_slp)
    labels_slp = Labels(
        labeled_frames=[
            LabeledFrame(
                video=Video.from_filename("roundtrip.mp4"),
                frame_idx=0,
                instances=[inst_slp],
            )
        ],
        skeletons=[skel_slp],
    )
    slp_path = tmp_path / f"swapped_{cls.__name__}_{method}.slp"
    labels_slp.save(slp_path, slp_version="v3")
    loaded = load_slp(slp_path)
    _assert_matches(loaded[0][0], expected_slp)


def test_instance3d_swap_and_permute():
    """`Instance3D.swap_points` and `permute_points` mutate 3D points in place."""
    skel = Skeleton(["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")])
    pts = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]]
    )
    inst = Instance3D(points=pts, skeleton=skel, score=0.9)
    pts_ref = inst.points

    assert inst.swap_points() is None
    assert inst.points is pts_ref
    assert_equal(
        inst.points,
        [[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [-1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]],
    )
    assert inst.score == 0.9

    # Explicit empty pairs and identity perm are no-ops.
    before = inst.points.copy()
    inst.swap_points([])
    inst.permute_points({})
    assert_equal(inst.points, before)

    # Cyclic dict permutation and index-list permutation.
    inst.permute_points({"nose": "ear_L", "ear_L": "tail", "tail": "nose"})
    assert_equal(
        inst.points,
        [[np.nan, np.nan, np.nan], [0.0, 0.0, 1.0], [-1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
    )

    inst.permute_points(skel.get_flipped_node_inds())
    assert_equal(
        inst.points,
        [[np.nan, np.nan, np.nan], [-1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0]],
    )


def test_predicted_instance3d_swap_and_permute_lockstep():
    """`PredictedInstance3D` keeps `points` and `point_scores` in lockstep."""
    skel = Skeleton(["nose", "ear_L", "ear_R", "tail"], symmetries=[("ear_L", "ear_R")])
    pts = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]]
    )
    scores = np.array([0.95, 0.85, 0.75, np.nan])
    pred = PredictedInstance3D(
        points=pts, skeleton=skel, score=0.88, point_scores=scores
    )
    pts_ref = pred.points
    scores_ref = pred.point_scores

    pred.swap_points()
    assert pred.points is pts_ref
    assert pred.point_scores is scores_ref
    assert pred.score == 0.88
    assert_equal(
        pred.points,
        [[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [-1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]],
    )
    assert_equal(pred.point_scores, [0.95, 0.75, 0.85, np.nan])

    pred.permute_points({"nose": "ear_L", "ear_L": "ear_R", "ear_R": "nose"})
    assert pred.score == 0.88
    assert_equal(
        pred.points,
        [[-1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]],
    )
    assert_equal(pred.point_scores, [0.85, 0.95, 0.75, np.nan])


def test_instance3d_none_edge_cases():
    """`Instance3D` and `PredictedInstance3D` handle `None` points/point_scores."""
    skel = Skeleton(["A", "B", "C"], symmetries=[("A", "B")])

    # Instance3D with points=None still validates inputs and stays None on valid swap.
    inst_none = Instance3D(points=None, skeleton=skel)
    inst_none.swap_points()
    inst_none.permute_points([1, 0, 2])
    assert inst_none.points is None
    with pytest.raises(ValueError, match="not found"):
        inst_none.swap_points(("A", "missing"))

    # PredictedInstance3D with point_scores=None swaps points without crashing.
    pred_no_scores = PredictedInstance3D(
        points=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
        skeleton=skel,
        point_scores=None,
    )
    pred_no_scores.swap_points(("A", "B"))
    assert_equal(
        pred_no_scores.points,
        [[4.0, 5.0, 6.0], [1.0, 2.0, 3.0], [7.0, 8.0, 9.0]],
    )
    assert pred_no_scores.point_scores is None

    # PredictedInstance3D with points=None but point_scores present permutes scores.
    pred_only_scores = PredictedInstance3D(
        points=None, skeleton=skel, point_scores=np.array([0.1, 0.2, 0.3])
    )
    pred_only_scores.swap_points(("A", "C"))
    assert pred_only_scores.points is None
    assert_equal(pred_only_scores.point_scores, [0.3, 0.2, 0.1])

    # PredictedInstance3D with both None.
    pred_both_none = PredictedInstance3D(points=None, skeleton=skel, point_scores=None)
    pred_both_none.swap_points()
    pred_both_none.permute_points({"A": "B", "B": "A"})
    assert pred_both_none.points is None
    assert pred_both_none.point_scores is None


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_instance_point_metadata_lifecycle(cls):
    """Per-point metadata validates length, permutes, remaps, copies, and pickles."""
    skel = _make_symmetric_skeleton()
    xy = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=float)
    pm_in = {
        "p_vis": np.array([0.9, 0.1, 0.8, 0.2, np.nan, 0.5], dtype=np.float32),
        "in_crop": np.array([True, True, False, True, False, True]),
        "tag": ["nose", "eL", "eR", None, "pR", "tail"],
    }
    inst = cls.from_numpy(xy, skeleton=skel, point_metadata=pm_in)
    assert inst.point_metadata.n_points == len(skel)
    assert inst.point_metadata["p_vis"].dtype == np.float64
    assert inst.point_metadata["in_crop"].dtype == bool
    assert inst.point_metadata["tag"].tolist() == [
        "nose",
        "eL",
        "eR",
        None,
        "pR",
        "tail",
    ]

    # Wrong length raises immediately on item set or whole-dict replacement.
    with pytest.raises(ValueError, match="skeleton nodes"):
        inst.point_metadata["bad"] = [1, 2]
    with pytest.raises(ValueError, match="skeleton nodes"):
        inst.point_metadata = {"bad": [1, 2]}

    # swap_points() swaps point_metadata in lockstep with points.
    inst.swap_points()
    assert inst.point_metadata["tag"].tolist() == [
        "nose",
        "eR",
        "eL",
        "pR",
        None,
        "tail",
    ]
    assert np.isclose(inst.point_metadata["p_vis"][1], 0.8)
    assert np.isclose(inst.point_metadata["p_vis"][2], 0.1)
    assert np.isnan(inst.point_metadata["p_vis"][3])
    assert np.isclose(inst.point_metadata["p_vis"][4], 0.2)
    assert inst.point_metadata["in_crop"].tolist() == [
        True,
        False,
        True,
        False,
        True,
        True,
    ]

    # permute_points() permutes point_metadata too.
    inst.permute_points({"nose": "tail", "tail": "nose"})
    assert inst.point_metadata["tag"][0] == "tail"
    assert inst.point_metadata["tag"][5] == "nose"

    # copy and pickle preserve point_metadata with independent arrays.
    for restored in (copy.deepcopy(inst), pickle.loads(pickle.dumps(inst))):
        assert restored.point_metadata == inst.point_metadata
        assert restored.point_metadata is not inst.point_metadata
        assert restored.point_metadata["p_vis"] is not inst.point_metadata["p_vis"]
        assert restored.point_metadata.n_points == len(skel)

    # Old pickle state without `point_metadata` restores empty and bound.
    state = inst.__getstate__()
    del state["point_metadata"]
    old_restored = cls.__new__(cls)
    old_restored.__setstate__(state)
    assert old_restored.point_metadata == {}
    assert old_restored.point_metadata.n_points == len(skel)

    # replace_skeleton remaps matching nodes and leaves unmapped nodes missing.
    new_skel = Skeleton(["tail", "ear_L", "new_node"])
    inst.replace_skeleton(new_skel)
    assert inst.point_metadata.n_points == 3
    assert inst.point_metadata["tag"].tolist() == ["nose", "eR", None]
    assert inst.point_metadata["in_crop"].tolist() == [True, False, None]
    assert np.isnan(inst.point_metadata["p_vis"][2])

    # update_skeleton(names_only=False) updates n_points even when initially empty.
    empty_inst = cls.empty(Skeleton(["A", "B"]))
    empty_inst.replace_skeleton(Skeleton(["A", "B", "C"]))
    assert empty_inst.point_metadata.n_points == 3
    empty_inst.point_metadata["v"] = [1, 2, 3]
    assert empty_inst.point_metadata["v"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("cls", [Instance, PredictedInstance])
def test_from_numpy_copies_point_metadata(cls):
    """An instance made from another's `point_metadata` doesn't share it."""
    skel = Skeleton(["A", "B"])
    xy = np.array([[1.0, 2.0], [3.0, 4.0]])
    source = PredictedInstance.from_numpy(
        xy, skeleton=skel, point_metadata={"k": [1, 2]}
    )
    inst = cls.from_numpy(xy, skeleton=skel, point_metadata=source.point_metadata)
    inst.swap_points([("A", "B")])
    inst.point_metadata["new"] = [True, False]
    inst.point_metadata["k"][0] = 10
    assert inst.point_metadata["k"].tolist() == [10, 1]
    assert source.point_metadata == PointMetadata({"k": [1, 2]})


def test_point_metadata_rebinds_when_points_replaced():
    """Replacing `points` checks later columns against the new point count."""
    skel = Skeleton(["a", "b"])
    inst = Instance.from_numpy(np.ones((2, 2)), skel, point_metadata={"k": [1, 2]})
    assert inst.point_metadata.n_points == 2
    skel.add_node("c")
    inst.points = Instance.from_numpy(np.ones((3, 2)), skel).points
    inst.point_metadata["new"] = [1, 2, 3]
    with pytest.raises(ValueError, match="must match"):
        inst.point_metadata["bad"] = [1, 2]
    # Columns of the old length are kept, for the save to refuse.
    assert inst.point_metadata["k"].tolist() == [1, 2]


def test_empty_point_metadata_is_bound_to_skeleton():
    """An instance without point metadata still checks the length of new columns."""
    inst = PredictedInstance.from_numpy(
        np.ones((3, 2)), Skeleton(["a", "b", "c"]), point_scores=np.ones(3)
    )
    assert inst.point_metadata == {} and inst.point_metadata.n_points == 3
    with pytest.raises(ValueError, match="must match"):
        inst.point_metadata["k"] = [1, 2]
