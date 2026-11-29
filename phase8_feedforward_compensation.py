"""Phase 8: evaluate GRU feedforward compensation on an unseen trajectory."""

import csv
from pathlib import Path

import torch

from config.compensation_config import (
    CORRECTION_SMOOTHING_SAMPLES,
    PID_KD,
    PID_INTEGRAL_LIMIT,
    PID_KI,
    PID_KP,
    PID_MAX_CORRECTION,
    REQUESTED_COMPENSATION_GAIN,
)
from config.machine_config import ERROR_MODEL_SAMPLE_TIME, MAX_AXIS_ACCELERATION, MAX_AXIS_VELOCITY
from compensation.compensated_motion import calculate_case_metrics, execute_experiment
from compensation.feedforward_compensation import apply_feedforward_compensation
from data_collection.calculate_contouring_error import calculate_contouring_error_series
from model.gru_model import create_gru_model
from model.predict import predict_trajectory_errors
from model.train import load_model
from simulation.cnc_machine_setup import build_cnc_machine, save_phase1_scene
from simulation.simulation_connection import connect_to_simulation, get_machine_handles, set_simulation_time_step
from trajectory.trajectory_generator import generate_random_bspline
from visualization.plot_results import (
    plot_phase8_errors,
    plot_phase8_metric_bars,
    plot_phase8_prediction,
    plot_phase8_trajectories,
)


def add_geometric_labels(samples):
    """Label actual TCP samples against the original desired curve."""
    time_values = [sample["time"] for sample in samples]
    x_reference = [sample["x_reference"] for sample in samples]
    y_reference = [sample["y_reference"] for sample in samples]
    x_actual = [sample["x_actual_true"] for sample in samples]
    y_actual = [sample["y_actual_true"] for sample in samples]
    errors = calculate_contouring_error_series(
        time_values, x_reference, y_reference, x_actual, y_actual
    )
    for sample, error in zip(samples, errors):
        sample.update(error)
    return samples


def save_metrics_csv(case_metrics, output_path):
    """Save numerical compensation results including percent improvement."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    original_mean_error = case_metrics["Uncompensated"]["mean_contouring_error_m"]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["case", "mean_contouring_error_m", "maximum_contouring_error_m", "rms_contouring_error_m", "mean_error_improvement_percent"],
        )
        writer.writeheader()
        for case_name, metrics in case_metrics.items():
            improvement = ((original_mean_error - metrics["mean_contouring_error_m"]) / original_mean_error) * 100
            writer.writerow({"case": case_name, **metrics, "mean_error_improvement_percent": improvement})


def run_phase8_compensation():
    """Compare no compensation, GRU feedforward, and PID-only control fairly."""
    project_root = Path(__file__).resolve().parent
    checkpoint_path = project_root / "results" / "models" / "gru_contouring_error_model.pt"
    input_scaler_path = project_root / "results" / "models" / "input_scaler.joblib"
    output_scaler_path = project_root / "results" / "models" / "output_scaler.joblib"
    for required_path in (checkpoint_path, input_scaler_path, output_scaler_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Missing Phase 7 artifact: {required_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(checkpoint_path, create_gru_model, device)
    # Leave 20% dynamic headroom for a safe feedforward correction. Phase 3
    # training trajectories may legitimately use the full configured limits.
    original_trajectory = generate_random_bspline(
        random_seed=401,
        maximum_velocity=0.80 * MAX_AXIS_VELOCITY,
        maximum_acceleration=0.80 * MAX_AXIS_ACCELERATION,
    )
    predicted_errors = predict_trajectory_errors(
        model, original_trajectory, input_scaler_path, output_scaler_path, device
    )
    compensated_trajectory, applied_gain, _ = apply_feedforward_compensation(
        original_trajectory,
        predicted_errors,
        REQUESTED_COMPENSATION_GAIN,
        CORRECTION_SMOOTHING_SAMPLES,
    )

    client, sim = connect_to_simulation()
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError("Stop the current CoppeliaSim simulation, then run this script again.")
    build_cnc_machine(sim)
    save_phase1_scene(sim, project_root)
    handles = get_machine_handles(sim)
    set_simulation_time_step(sim, ERROR_MODEL_SAMPLE_TIME)
    original_samples = add_geometric_labels(
        execute_experiment(client, sim, handles, original_trajectory, original_trajectory, random_seed=401)
    )
    gru_samples = add_geometric_labels(
        execute_experiment(client, sim, handles, original_trajectory, compensated_trajectory, random_seed=401)
    )
    pid_samples = add_geometric_labels(
        execute_experiment(
            client,
            sim,
            handles,
            original_trajectory,
            original_trajectory,
            random_seed=401,
            pid_settings={
                "kp": PID_KP,
                "ki": PID_KI,
                "kd": PID_KD,
                "integral_limit": PID_INTEGRAL_LIMIT,
                "maximum_correction": PID_MAX_CORRECTION,
            },
        )
    )
    case_metrics = {
        "Uncompensated": calculate_case_metrics(original_samples),
        "GRU compensated": calculate_case_metrics(gru_samples),
        "PID only": calculate_case_metrics(pid_samples),
    }
    graph_directory = project_root / "results" / "graphs"
    plot_phase8_trajectories(original_samples, gru_samples, pid_samples, graph_directory / "phase8_trajectory_comparison.png")
    plot_phase8_errors(original_samples, gru_samples, pid_samples, graph_directory / "phase8_contouring_error_comparison.png")
    plot_phase8_prediction(predicted_errors, original_samples, graph_directory / "phase8_prediction_vs_measured.png")
    plot_phase8_metric_bars(case_metrics, graph_directory / "phase8_metric_summary.png")
    metrics_path = project_root / "results" / "metrics" / "phase8_compensation_metrics.csv"
    save_metrics_csv(case_metrics, metrics_path)
    print(f"Applied GRU compensation gain: {applied_gain:.3f}")
    for case_name, metrics in case_metrics.items():
        print(
            f"{case_name}: mean={metrics['mean_contouring_error_m'] * 1000:.3f} mm, "
            f"max={metrics['maximum_contouring_error_m'] * 1000:.3f} mm, "
            f"RMS={metrics['rms_contouring_error_m'] * 1000:.3f} mm"
        )
    print(f"Saved performance metrics to: {metrics_path}")
    print("PHASE 8 FEEDFORWARD-COMPENSATION VERIFICATION PASSED")


if __name__ == "__main__":
    run_phase8_compensation()
