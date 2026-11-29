"""Verify standard and randomized Phase 3 reference trajectories."""

from pathlib import Path

import numpy as np

from config.machine_config import MAX_AXIS_ACCELERATION, MAX_AXIS_VELOCITY, X_AXIS_MAX, X_AXIS_MIN, Y_AXIS_MAX, Y_AXIS_MIN
from trajectory.bspline_generator import save_trajectory_csv
from trajectory.trajectory_generator import (
    generate_circle,
    generate_ellipse,
    generate_random_bspline,
    generate_rectangle,
    generate_s_curve,
    generate_spiral,
    generate_straight_line,
)
from visualization.plot_trajectories import plot_trajectory


def verify_workspace(trajectory):
    """Ensure every generated reference point respects the safe machine limits."""
    x_values, y_values = trajectory["x_reference"], trajectory["y_reference"]
    if not (np.all((x_values >= X_AXIS_MIN) & (x_values <= X_AXIS_MAX)) and np.all((y_values >= Y_AXIS_MIN) & (y_values <= Y_AXIS_MAX))):
        raise AssertionError("A trajectory point fell outside the CNC working area.")


def verify_motion_limits(trajectory):
    """Ensure randomized B-spline features stay within configured limits."""
    peak_velocity = max(np.max(np.abs(trajectory["vx_reference"])), np.max(np.abs(trajectory["vy_reference"])))
    peak_acceleration = max(np.max(np.abs(trajectory["ax_reference"])), np.max(np.abs(trajectory["ay_reference"])))
    if peak_velocity > MAX_AXIS_VELOCITY * 1.01:
        raise AssertionError(f"Velocity limit exceeded: {peak_velocity:.4f} m/s")
    if peak_acceleration > MAX_AXIS_ACCELERATION * 1.01:
        raise AssertionError(f"Acceleration limit exceeded: {peak_acceleration:.4f} m/s²")
    return peak_velocity, peak_acceleration


def run_phase3_verification():
    """Build all requested path families and fully verify a randomized spline."""
    project_root = Path(__file__).resolve().parent
    generators = [
        generate_straight_line,
        generate_circle,
        generate_rectangle,
        generate_ellipse,
        generate_s_curve,
        generate_spiral,
    ]
    for generator in generators:
        trajectory = generator()
        verify_workspace(trajectory)
        print(f"Verified {trajectory['trajectory_type']}: {len(trajectory['time'])} samples")

    spline_trajectory = generate_random_bspline(random_seed=23)
    verify_workspace(spline_trajectory)
    peak_velocity, peak_acceleration = verify_motion_limits(spline_trajectory)
    graph_path = project_root / "results" / "graphs" / "phase3_random_bspline_verification.png"
    csv_path = project_root / "data" / "testing" / "phase3_random_bspline_reference.csv"
    plot_trajectory(spline_trajectory, graph_path, "Phase 3: randomized fifth-order B-spline")
    save_trajectory_csv(spline_trajectory, csv_path)
    print(f"Random B-spline graph saved to: {graph_path}")
    print(f"Random B-spline CSV saved to: {csv_path}")
    print(f"B-spline peak velocity: {peak_velocity:.4f} m/s")
    print(f"B-spline peak acceleration: {peak_acceleration:.4f} m/s²")
    print("PHASE 3 TRAJECTORY VERIFICATION PASSED")


if __name__ == "__main__":
    run_phase3_verification()
