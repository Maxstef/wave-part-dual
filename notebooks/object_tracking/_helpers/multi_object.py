"""Synthetic scenes and presentation helpers for tracking notebook 05."""

import matplotlib.pyplot as plt
import cv2
import numpy as np
from matplotlib.patches import Rectangle

from wave_part_dual.tracking import (
    CentroidTracker,
    foreground_boxes,
    greedy_assignment,
    optimal_assignment,
    pairwise_distances,
)


IDENTITY_COLORS = {"Ada": "#3776AB", "Bert": "#F04E45", "Cleo": "#34A853"}


def make_multi_object_sequence(frame_count=26, noise_sigma=2.2, seed=32):
    """Create crossing objects, shuffled detections, and one temporary disappearance."""
    rng = np.random.default_rng(seed)
    truth_frames, detection_frames = [], []
    for frame in range(frame_count):
        truth = {
            "Ada": np.array([42 + 11 * frame, 92 + 0.7 * frame]),
            "Bert": np.array([358 - 11 * frame, 113 - 0.7 * frame]),
        }
        if 6 <= frame <= 23:
            truth["Cleo"] = np.array([72 + 7 * (frame - 6), 184 - 1.5 * (frame - 6)])

        visible = []
        for name, position in truth.items():
            # Cleo is hidden long enough for a conservative tracker to retire the track.
            if name == "Cleo" and 14 <= frame <= 17:
                continue
            visible.append(position + rng.normal(0, noise_sigma, 2))
        rng.shuffle(visible)
        truth_frames.append(truth)
        detection_frames.append(np.asarray(visible, dtype=float).reshape(-1, 2))
    return truth_frames, detection_frames


def _scene_axis(ax, title):
    ax.set_facecolor("#E7ECF0")
    ax.axhspan(70, 205, color="#CED5DA", alpha=0.75)
    ax.axhline(137, color="white", linewidth=2, linestyle="--", alpha=0.8)
    ax.set(xlim=(15, 390), ylim=(220, 45), title=title)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_truth(ax, truth, alpha=1.0):
    for name, position in truth.items():
        color = IDENTITY_COLORS[name]
        ax.scatter(*position, s=250, color=color, edgecolor="white", linewidth=2, alpha=alpha, zorder=2)
        ax.text(position[0], position[1] - 13, name, ha="center", color=color, fontsize=8, weight="bold")


def plot_detections_have_no_names(truth_frames, detection_frames, indices=(2, 11, 19, 23)):
    """Contrast persistent true identities with anonymous shuffled detections."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, frame in zip(axes.flat, indices):
        _scene_axis(ax, f"Frame {frame}")
        _draw_truth(ax, truth_frames[frame], alpha=0.55)
        for number, detection in enumerate(detection_frames[frame]):
            ax.scatter(*detection, marker="x", s=90, color="black", linewidth=2.2, zorder=3)
            ax.text(detection[0] + 5, detection[1] + 8, f"d{number}", fontsize=8, color="black")
    fig.suptitle("Objects have identities; detections arrive as anonymous dots")
    plt.tight_layout()
    plt.show()


def plot_cost_matrix(track_positions, detections, track_labels=None):
    """Visualize pairwise distance as a detection-to-track cost matrix."""
    costs = pairwise_distances(track_positions, detections)
    if track_labels is None:
        track_labels = [f"track {index}" for index in range(len(track_positions))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    _scene_axis(axes[0], "Candidates before association")
    for index, point in enumerate(track_positions):
        axes[0].scatter(*point, s=170, facecolor="none", edgecolor="#3776AB", linewidth=2)
        axes[0].text(point[0], point[1] - 12, track_labels[index], ha="center", color="#24557A")
    for index, point in enumerate(detections):
        axes[0].scatter(*point, marker="x", s=90, color="#F04E45", linewidth=2)
        axes[0].text(point[0] + 5, point[1] + 8, f"d{index}", color="#A9322B")

    image = axes[1].imshow(costs, cmap="magma_r")
    for row in range(costs.shape[0]):
        for column in range(costs.shape[1]):
            axes[1].text(column, row, f"{costs[row, column]:.1f}", ha="center", va="center", color="white" if costs[row, column] > costs.max() * 0.55 else "black")
    axes[1].set(
        title="Cost matrix: smaller means less travel",
        xlabel="new detection",
        ylabel="existing track prediction",
        xticks=range(costs.shape[1]),
        yticks=range(costs.shape[0]),
        xticklabels=[f"d{i}" for i in range(costs.shape[1])],
        yticklabels=track_labels,
    )
    fig.colorbar(image, ax=axes[1], label="distance (px)", fraction=0.046)
    plt.tight_layout()
    plt.show()
    return costs


def plot_greedy_vs_optimal(costs=np.array([[1.0, 2.0], [1.1, 100.0]])):
    """Show a small cost matrix where the cheapest first choice is globally terrible."""
    greedy = greedy_assignment(costs)
    optimal = optimal_assignment(costs)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, matches, title in (
        (axes[0], greedy, "Greedy: grab the cheapest pair first"),
        (axes[1], optimal, "Hungarian: minimize the complete bill"),
    ):
        ax.imshow(costs, cmap="Blues")
        for row in range(costs.shape[0]):
            for column in range(costs.shape[1]):
                chosen = (row, column) in matches
                ax.text(column, row, f"{costs[row, column]:g}" + (" ✓" if chosen else ""), ha="center", va="center", fontsize=12, color="#B22222" if chosen else "black", weight="bold" if chosen else "normal")
        total = sum(costs[row, column] for row, column in matches)
        ax.set(title=f"{title}\ntotal cost = {total:g}", xlabel="detection", ylabel="track", xticks=(0, 1), yticks=(0, 1))
    plt.tight_layout()
    plt.show()


def plot_prediction_prevents_switch():
    """Show how motion prediction avoids swapping two crossing identities."""
    current = np.array([[100.0, 90.0], [140.0, 90.0]])
    velocity = np.array([[23.0, 12.0], [-23.0, 12.0]])
    detections = np.array([[125.0, 105.0], [115.0, 105.0]])  # Ada, Bert
    predicted = current + velocity
    scenarios = ((current, "Match from old positions\nidentities swap"), (predicted, "Match from predicted positions\nidentities survive"))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5))
    colors = (IDENTITY_COLORS["Ada"], IDENTITY_COLORS["Bert"])
    for ax, origins, title in zip(axes, *zip(*scenarios)):
        _scene_axis(ax, title)
        ax.set_xlim(82, 158)
        ax.set_ylim(126, 72)
        matches = optimal_assignment(pairwise_distances(origins, detections))
        for index, origin in enumerate(origins):
            ax.scatter(*origin, s=180, facecolor="none", edgecolor=colors[index], linewidth=2)
            direction = 1 if index == 0 else -1
            ax.text(
                origin[0] + 4 * direction,
                origin[1] - 8,
                f"track {index}",
                ha="left" if direction > 0 else "right",
                color=colors[index],
            )
        for detection_index, detection in enumerate(detections):
            ax.scatter(*detection, marker="x", s=100, color="black", linewidth=2)
            direction = 1 if detection_index == 0 else -1
            ax.text(
                detection[0] + 4 * direction,
                detection[1] + 9,
                ("Ada detection", "Bert detection")[detection_index],
                ha="left" if direction > 0 else "right",
                fontsize=8,
            )
        for track_index, detection_index in matches:
            start, end = origins[track_index], detections[detection_index]
            ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": colors[track_index], "lw": 2})
    fig.suptitle("Nearest is meaningful only after asking: nearest to where we expected?")
    plt.tight_layout()
    plt.show()


def run_centroid_tracker(detection_frames, max_distance=38, max_missed=2):
    """Run the reusable centroid tracker and retain every frame's snapshots."""
    tracker = CentroidTracker(max_distance=max_distance, max_missed=max_missed)
    return [tracker.update(detections) for detections in detection_frames]


def plot_tracker_story(truth_frames, detection_frames, history, indices=(0, 7, 13, 15, 18, 24)):
    """Show detections, truths, and maintained track IDs over selected frames."""
    fig, axes = plt.subplots(3, 2, figsize=(11, 9))
    for ax, frame in zip(axes.flat, indices):
        _scene_axis(ax, f"Frame {frame}")
        _draw_truth(ax, truth_frames[frame], alpha=0.25)
        ax.scatter(*detection_frames[frame].T, marker="x", s=55, color="black", label="detections")
        for track in history[frame]:
            faded = track.missed > 0
            ax.scatter(*track.position, s=180, facecolor="none", edgecolor="#7E57C2" if not faded else "#999999", linewidth=2, linestyle="--" if faded else "-")
            ax.text(track.position[0], track.position[1] + 17, f"T{track.track_id}" + (f" · missed {track.missed}" if faded else ""), ha="center", fontsize=8, color="#5E3C99" if not faded else "#666666")
    fig.suptitle("One tracker, several lives, and an administrative policy for disappearance")
    plt.tight_layout()
    plt.show()


def plot_track_lifetimes(history):
    """Visualize track birth, observed updates, predicted gaps, and deletion."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for frame, snapshots in enumerate(history):
        for track in snapshots:
            color = "#7E57C2" if track.missed == 0 else "#BDBDBD"
            marker = "o" if track.missed == 0 else "x"
            ax.scatter(frame, track.track_id, color=color, marker=marker, s=50)
    ax.set(title="Track lifetimes: IDs are born, tolerated briefly, then retired", xlabel="frame", ylabel="track ID")
    ax.set_yticks(sorted({track.track_id for snapshots in history for track in snapshots}))
    ax.grid(axis="x", alpha=0.2)
    ax.scatter([], [], color="#7E57C2", label="matched to a detection")
    ax.scatter([], [], color="#BDBDBD", marker="x", label="prediction only / missed")
    ax.legend()
    plt.tight_layout()
    plt.show()


def run_real_mot_experiment(
    frames,
    background_history=120,
    var_threshold=28,
    minimum_area=250,
    max_distance=45,
    max_missed=4,
    warmup_frames=25,
):
    """Create MOG2 detections and associate their centroids across real frames."""
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=background_history,
        varThreshold=var_threshold,
        detectShadows=True,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    tracker = CentroidTracker(max_distance=max_distance, max_missed=max_missed)
    box_frames, track_history = [], []
    for frame_index, frame in enumerate(frames):
        mask = subtractor.apply(frame)
        if frame_index < warmup_frames:
            box_frames.append([])
            track_history.append([])
            continue
        foreground = np.where(mask == 255, 255, 0).astype(np.uint8)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
        boxes = [
            box
            for box in foreground_boxes(foreground, minimum_area=minimum_area)
            if 10 <= box[2] <= 90 and 28 <= box[3] <= 140
        ]
        detections = np.array(
            [(x + width / 2, y + height / 2) for x, y, width, height in boxes],
            dtype=float,
        ).reshape(-1, 2)
        box_frames.append(boxes)
        track_history.append(tracker.update(detections))
    return box_frames, track_history


def plot_real_mot_experiment(
    frames,
    box_frames,
    track_history,
    frame_indices=(40, 65, 90, 115, 140, 165),
):
    """Show foreground detections and maintained IDs on selected real frames."""
    columns = 3
    rows = int(np.ceil(len(frame_indices) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(13, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    palette = plt.get_cmap("tab10")
    for ax, frame_index in zip(axes, frame_indices):
        ax.imshow(frames[frame_index])
        for x, y, width, height in box_frames[frame_index]:
            ax.add_patch(
                Rectangle(
                    (x, y),
                    width,
                    height,
                    fill=False,
                    edgecolor="white",
                    linewidth=1,
                    alpha=0.75,
                )
            )
        for track in track_history[frame_index]:
            color = "#AAAAAA" if track.missed else palette(track.track_id % 10)
            ax.scatter(
                *track.position,
                s=85,
                facecolor="none",
                edgecolor=color,
                linewidth=2,
            )
            ax.text(
                track.position[0] + 5,
                track.position[1] - 5,
                f"T{track.track_id}",
                color="white",
                fontsize=8,
                bbox={"facecolor": color, "alpha": 0.8, "pad": 1, "edgecolor": "none"},
            )
        ax.set_title(f"Real frame {frame_index}")
        ax.axis("off")
    for ax in axes[len(frame_indices) :]:
        ax.axis("off")
    fig.suptitle("MOG2 detections become tracks—plus several opportunities for paperwork errors")
    plt.tight_layout()
    plt.show()
