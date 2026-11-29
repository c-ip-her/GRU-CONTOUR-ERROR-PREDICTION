"""Phase 4: resumably collect the paper-aligned 800 S-NURBS trajectories."""

import argparse
from pathlib import Path

from config.machine_config import ERROR_MODEL_SAMPLE_TIME, PAPER_TRAJECTORY_COUNT
from data_collection.collect_dataset import execute_trajectory_and_collect
from data_collection.dataset_manager import raw_dataset_is_complete, save_raw_dataset
from simulation.cnc_machine_setup import build_cnc_machine, save_phase1_scene
from simulation.simulation_connection import (
    connect_to_simulation,
    get_machine_handles,
    set_simulation_time_step,
)
from trajectory.trajectory_generator import generate_random_bspline


def trajectory_seed(trajectory_index):
    """Return a deterministic, distinct random seed for one trajectory number."""
    return 10000 + trajectory_index * 97


def run_phase4_collection(trajectory_count, start_index, end_index):
    """Collect a range and save every S-NURBS immediately to its own CSV.

    Existing valid files are skipped. This makes the full CoppeliaSim experiment
    resumable after an interruption without losing completed trajectories.
    """
    if start_index < 1 or end_index > trajectory_count or start_index > end_index:
        raise ValueError("Choose a valid one-based collection range within trajectory_count.")
    client, sim = connect_to_simulation()
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError("Stop the current CoppeliaSim simulation, then run this script again.")

    project_root = Path(__file__).resolve().parent
    output_directory = project_root / "data" / "raw" / "paper_800_s_nurbs_500hz"
    output_directory.mkdir(parents=True, exist_ok=True)
    build_cnc_machine(sim)
    save_phase1_scene(sim, project_root)
    handles = get_machine_handles(sim)
    set_simulation_time_step(sim, ERROR_MODEL_SAMPLE_TIME)

    newly_collected = 0
    newly_collected_samples = 0
    maximum_sensor_difference = 0.0
    for trajectory_index in range(start_index, end_index + 1):
        output_path = output_directory / f"trajectory_{trajectory_index:04d}.csv"
        if raw_dataset_is_complete(output_path):
            print(f"Skipping existing trajectory {trajectory_index:04d}")
            continue
        random_seed = trajectory_seed(trajectory_index)
        trajectory = generate_random_bspline(random_seed=random_seed)
        trajectory_id = f"paper_s_nurbs_{trajectory_index:04d}"
        rows = execute_trajectory_and_collect(
            client, sim, handles, trajectory, trajectory_id, random_seed
        )
        save_raw_dataset(rows, output_path)
        sensor_difference = max(
            abs(row["x_sensor"] - row["x_actual_true"])
            + abs(row["y_sensor"] - row["y_actual_true"])
            for row in rows
        )
        if sensor_difference <= 0.0:
            raise AssertionError("Sensor data is identical to true TCP data; sensor model was not applied.")
        newly_collected += 1
        newly_collected_samples += len(rows)
        maximum_sensor_difference = max(maximum_sensor_difference, sensor_difference)
        print(f"Collected {len(rows)} samples for {trajectory_id}")

    completed_count = sum(
        1 for path in output_directory.glob("trajectory_*.csv") if raw_dataset_is_complete(path)
    )
    print(f"Raw data directory: {output_directory}")
    print(f"New trajectories: {newly_collected}; new samples: {newly_collected_samples}")
    if newly_collected:
        print(f"Maximum combined sensor difference: {maximum_sensor_difference * 1000:.3f} mm")
    print(f"Completed paper trajectories: {completed_count}/{trajectory_count}")
    if completed_count == trajectory_count:
        print("PHASE 4 PAPER-DATASET COLLECTION PASSED")


def parse_arguments():
    """Allow a long physical simulation collection to run in resumable ranges."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-count", type=int, default=PAPER_TRAJECTORY_COUNT)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=None)
    arguments = parser.parse_args()
    if arguments.end_index is None:
        arguments.end_index = arguments.trajectory_count
    return arguments


if __name__ == "__main__":
    arguments = parse_arguments()
    run_phase4_collection(
        arguments.trajectory_count, arguments.start_index, arguments.end_index
    )
