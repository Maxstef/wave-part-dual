import numpy as np
import pytest

from wave_part_dual.tracking import (
    CentroidTracker,
    greedy_assignment,
    optimal_assignment,
    pairwise_distances,
)


def test_pairwise_distances_has_expected_geometry():
    distances = pairwise_distances([(0, 0), (3, 4)], [(0, 4), (3, 0)])
    np.testing.assert_allclose(distances, [[4, 3], [3, 4]])


def test_optimal_assignment_beats_greedy_trap():
    costs = np.array([[1.0, 2.0], [1.1, 100.0]])
    greedy = greedy_assignment(costs)
    optimal = optimal_assignment(costs)

    assert greedy == [(0, 0), (1, 1)]
    assert optimal == [(0, 1), (1, 0)]
    assert sum(costs[pair] for pair in optimal) < sum(costs[pair] for pair in greedy)


def test_max_cost_leaves_expensive_track_unmatched():
    costs = np.array([[2.0, 80.0], [70.0, 90.0]])
    assert optimal_assignment(costs, max_cost=20) == [(0, 0)]


def test_centroid_tracker_preserves_ids_through_linear_motion():
    tracker = CentroidTracker(max_distance=10, max_missed=1)
    first = tracker.update([(0, 0), (20, 0)])
    second = tracker.update([(3, 0), (17, 0)])
    third = tracker.update([(6, 0), (14, 0)])

    assert [track.track_id for track in first] == [0, 1]
    assert [track.track_id for track in second] == [0, 1]
    np.testing.assert_allclose([track.position for track in third], [(6, 0), (14, 0)])


def test_track_survives_one_miss_then_expires():
    tracker = CentroidTracker(max_distance=10, max_missed=1)
    tracker.update([(0, 0)])
    missing_once = tracker.update([])
    missing_twice = tracker.update([])

    assert len(missing_once) == 1
    assert missing_once[0].missed == 1
    assert missing_twice == []


def test_invalid_detection_shape_is_rejected():
    tracker = CentroidTracker()
    with pytest.raises(ValueError, match="shape"):
        tracker.update([1, 2])
