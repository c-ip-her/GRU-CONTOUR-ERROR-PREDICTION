"""Phase 5 verification: convert raw TCP data into geometric contouring labels."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from data_collection.calculate_contouring_error import calculate_trajectory_contouring_errors
from data_collection.dataset_manager import load_raw_dataset_directory, save_processed_dataset
from visualization.plot_contouring_error import plot_contouring_error


def group_rows_by_trajectory(rows):
    """Keep each reference curve separate while calculating closest points."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["trajectory_id"]].append(row)
    return groups


def run_phase5_calculation():
    """Create processed true/sensor contouring-error labels from Phase 4 raw data."""
    project_root = Path(__file__).resolve().parent
    raw_directory = project_root / "data" / "raw" / "paper_800_s_nurbs_500hz"
    if not raw_directory.exists():
        raise FileNotFoundError(
            "Paper-aligned Phase 4 data is missing. Run phase4_collect_dataset.py first."
        )

    raw_rows = load_raw_dataset_directory(raw_directory)
    if not raw_rows:
        raise FileNotFoundError("No completed raw trajectory CSV files were found.")
    trajectory_groups = group_rows_by_trajectory(raw_rows)
    processed_rows = []
    first_trajectory_rows = None
    first_trajectory_id = None
    for trajectory_id, trajectory_rows in trajectory_groups.items():
        labelled_rows = calculate_trajectory_contouring_errors(trajectory_rows)
        processed_rows.extend(labelled_rows)
        if first_trajectory_rows is None:
            first_trajectory_rows = labelled_rows
            first_trajectory_id = trajectory_id
        print(f"Calculated contouring labels for {trajectory_id}: {len(labelled_rows)} samples")

    contouring_values = np.array(
        [float(row["contouring_error_magnitude"]) for row in processed_rows]
    )
    tracking_values = np.array(
        [float(row["tracking_error_magnitude"]) for row in processed_rows]
    )
    if np.max(contouring_values) <= 1e-6:
        raise AssertionError("No measurable contouring error was calculated.")
    if np.allclose(contouring_values, tracking_values, atol=1e-10):
        raise AssertionError("Contouring labels unexpectedly equal same-time tracking errors.")

    output_path = project_root / "data" / "processed" / "phase5_contouring_error_dataset.csv"
    graph_path = project_root / "results" / "graphs" / "phase5_contouring_error_verification.png"
    save_processed_dataset(processed_rows, output_path)
    plot_contouring_error(first_trajectory_rows, graph_path, first_trajectory_id)
    print(f"Saved processed contouring-label dataset to: {output_path}")
    print(f"Saved contouring-error graph to: {graph_path}")
    print(f"Mean true contouring error: {np.mean(contouring_values) * 1000:.3f} mm")
    print(f"Maximum true contouring error: {np.max(contouring_values) * 1000:.3f} mm")
    print("PHASE 5 CONTOURING-ERROR VERIFICATION PASSED")


if __name__ == "__main__":
    run_phase5_calculation()
