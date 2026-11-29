"""Run the Phase 2 straight-line motion-error verification experiment."""

from pathlib import Path

from config.machine_config import ERROR_MODEL_SAMPLE_TIME, SCENE_FILE
from simulation.cnc_machine_setup import build_cnc_machine, save_phase1_scene
from simulation.motion_controller import create_motion_controller, execute_reference_step
from simulation.position_sensor import read_machine_state
from simulation.simulation_connection import (
    connect_to_simulation,
    get_machine_handles,
    start_simulation,
    step_simulation,
    stop_simulation,
)
from visualization.plot_errors import plot_phase2_error_verification


def generate_straight_line_reference(sample_index, total_samples):
    """Return a smooth reference point on a line from (-0.4, -0.25) to (0.4, 0.25)."""
    start_x, start_y = -0.40, -0.25
    end_x, end_y = 0.40, 0.25
    progress = sample_index / (total_samples - 1)
    return (
        start_x + progress * (end_x - start_x),
        start_y + progress * (end_y - start_y),
    )


def run_phase2_verification():
    """Execute a straight line, plot the error, and prove it is measurable."""
    client, sim = connect_to_simulation()
    simulation_started = False
    try:
        if sim.getSimulationState() != sim.simulation_stopped:
            raise RuntimeError("Stop the current CoppeliaSim simulation, then run this script again.")

        project_root = Path(__file__).resolve().parent
        build_cnc_machine(sim)
        save_phase1_scene(sim, project_root)
        handles = get_machine_handles(sim)

        total_samples = 401
        start_x, start_y = generate_straight_line_reference(0, total_samples)
        controller = create_motion_controller(start_x, start_y, random_seed=7)
        sim.setJointPosition(handles["x_joint"], start_x)
        sim.setJointPosition(handles["y_joint"], start_y)

        start_simulation(client, sim)
        simulation_started = True
        samples = []
        for sample_index in range(total_samples):
            x_reference, y_reference = generate_straight_line_reference(sample_index, total_samples)
            execute_reference_step(
                sim,
                handles,
                controller,
                x_reference,
                y_reference,
                ERROR_MODEL_SAMPLE_TIME,
            )
            step_simulation(client)
            true_state = read_machine_state(sim, handles)
            true_state["x_reference"] = x_reference
            true_state["y_reference"] = y_reference
            samples.append(true_state)

        graph_path = project_root / "results" / "graphs" / "phase2_error_model_verification.png"
        plot_phase2_error_verification(samples, graph_path)
        x_errors = [abs(sample["x_reference"] - sample["x_actual_true"]) for sample in samples]
        y_errors = [abs(sample["y_reference"] - sample["y_actual_true"]) for sample in samples]
        maximum_error = max(max(x_errors), max(y_errors))
        if maximum_error < 0.0001:
            raise AssertionError("The error model produced no measurable tracking error.")

        print(f"Phase 2 verification graph saved to: {graph_path}")
        print(f"Maximum axis tracking error: {maximum_error * 1000:.3f} mm")
        print("PHASE 2 ERROR-MODEL VERIFICATION PASSED")
    finally:
        if simulation_started:
            stop_simulation(client, sim)


if __name__ == "__main__":
    run_phase2_verification()
