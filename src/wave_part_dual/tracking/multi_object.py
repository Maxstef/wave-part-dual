"""Small reusable utilities for detection-to-track association."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TrackSnapshot:
    """Public state of one centroid track after an update."""

    track_id: int
    position: FloatArray
    velocity: FloatArray
    age: int
    missed: int


@dataclass
class _Track:
    track_id: int
    position: FloatArray
    velocity: FloatArray
    age: int = 1
    missed: int = 0


def pairwise_distances(first: ArrayLike, second: ArrayLike) -> FloatArray:
    """Return Euclidean distances between two collections of 2D points."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.ndim != 2 or second.ndim != 2 or first.shape[1:] != (2,) or second.shape[1:] != (2,):
        raise ValueError("Both inputs must have shape (count, 2).")
    return np.linalg.norm(first[:, None, :] - second[None, :, :], axis=2)


def greedy_assignment(
    cost_matrix: ArrayLike,
    max_cost: float = np.inf,
) -> list[tuple[int, int]]:
    """Assign the cheapest remaining pair repeatedly."""
    costs = _validated_cost_matrix(cost_matrix)
    candidates = np.argsort(costs, axis=None)
    used_rows: set[int] = set()
    used_columns: set[int] = set()
    matches = []
    for flat_index in candidates:
        row, column = np.unravel_index(flat_index, costs.shape)
        if costs[row, column] > max_cost:
            break
        if row not in used_rows and column not in used_columns:
            matches.append((int(row), int(column)))
            used_rows.add(int(row))
            used_columns.add(int(column))
    return matches


def optimal_assignment(
    cost_matrix: ArrayLike,
    max_cost: float = np.inf,
) -> list[tuple[int, int]]:
    """Return a minimum-total-cost one-to-one assignment using Hungarian matching."""
    costs = _validated_cost_matrix(cost_matrix)
    if costs.size == 0:
        return []

    real_columns = costs.shape[1]
    if np.isfinite(max_cost):
        # One private dummy column per row lets a track remain unmatched.
        high = max(float(costs.max(initial=0)), max_cost) * 1_000 + 1
        gated = np.where(costs <= max_cost, costs, high)
        dummy = np.full((costs.shape[0], costs.shape[0]), high)
        np.fill_diagonal(dummy, max_cost)
        working = np.column_stack((gated, dummy))
    else:
        working = costs

    matches = _hungarian(working)
    return [
        (row, column)
        for row, column in matches
        if column < real_columns and costs[row, column] <= max_cost
    ]


def _validated_cost_matrix(cost_matrix: ArrayLike) -> FloatArray:
    costs = np.asarray(cost_matrix, dtype=float)
    if costs.ndim != 2:
        raise ValueError("cost_matrix must be two-dimensional.")
    if not np.all(np.isfinite(costs)) or np.any(costs < 0):
        raise ValueError("cost_matrix must contain finite non-negative values.")
    return costs


def _hungarian(costs: FloatArray) -> list[tuple[int, int]]:
    """Solve rectangular linear assignment using the shortest augmenting path form."""
    rows, columns = costs.shape
    if rows == 0 or columns == 0:
        return []
    transposed = rows > columns
    if transposed:
        costs = costs.T
        rows, columns = costs.shape

    row_potential = np.zeros(rows + 1)
    column_potential = np.zeros(columns + 1)
    column_match = np.zeros(columns + 1, dtype=int)
    previous_column = np.zeros(columns + 1, dtype=int)

    for row in range(1, rows + 1):
        column_match[0] = row
        current_column = 0
        minimum = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[current_column] = True
            current_row = column_match[current_column]
            delta = np.inf
            next_column = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                reduced = (
                    costs[current_row - 1, column - 1]
                    - row_potential[current_row]
                    - column_potential[column]
                )
                if reduced < minimum[column]:
                    minimum[column] = reduced
                    previous_column[column] = current_column
                if minimum[column] < delta:
                    delta = minimum[column]
                    next_column = column
            for column in range(columns + 1):
                if used[column]:
                    row_potential[column_match[column]] += delta
                    column_potential[column] -= delta
                else:
                    minimum[column] -= delta
            current_column = next_column
            if column_match[current_column] == 0:
                break

        while True:
            previous = previous_column[current_column]
            column_match[current_column] = column_match[previous]
            current_column = previous
            if current_column == 0:
                break

    result = [
        (int(column_match[column] - 1), column - 1)
        for column in range(1, columns + 1)
        if column_match[column] != 0
    ]
    if transposed:
        result = [(column, row) for row, column in result]
    return sorted(result)


class CentroidTracker:
    """Track point detections using constant-velocity prediction and assignment."""

    def __init__(self, max_distance: float = 50.0, max_missed: int = 2):
        if max_distance <= 0 or max_missed < 0:
            raise ValueError("max_distance must be positive and max_missed non-negative.")
        self.max_distance = float(max_distance)
        self.max_missed = int(max_missed)
        self._tracks: list[_Track] = []
        self._next_id = 0

    def update(self, detections: ArrayLike) -> list[TrackSnapshot]:
        """Associate detections, update existing tracks, and manage births and deaths."""
        detections = np.asarray(detections, dtype=float)
        if detections.size == 0:
            detections = np.empty((0, 2), dtype=float)
        if detections.ndim != 2 or detections.shape[1:] != (2,):
            raise ValueError("detections must have shape (count, 2).")

        predictions = np.array(
            [track.position + track.velocity for track in self._tracks], dtype=float
        ).reshape(-1, 2)
        costs = pairwise_distances(predictions, detections)
        matches = optimal_assignment(costs, self.max_distance)
        matched_tracks = {row for row, _ in matches}
        matched_detections = {column for _, column in matches}

        for row, column in matches:
            track = self._tracks[row]
            new_position = detections[column].copy()
            track.velocity = new_position - track.position
            track.position = new_position
            track.age += 1
            track.missed = 0

        for row, track in enumerate(self._tracks):
            if row not in matched_tracks:
                track.position = track.position + track.velocity
                track.age += 1
                track.missed += 1

        self._tracks = [track for track in self._tracks if track.missed <= self.max_missed]

        for column, detection in enumerate(detections):
            if column not in matched_detections:
                self._tracks.append(
                    _Track(
                        track_id=self._next_id,
                        position=detection.copy(),
                        velocity=np.zeros(2),
                    )
                )
                self._next_id += 1

        return [
            TrackSnapshot(
                track.track_id,
                track.position.copy(),
                track.velocity.copy(),
                track.age,
                track.missed,
            )
            for track in self._tracks
        ]
