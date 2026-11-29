"""Run the verified Phase 1 CNC construction and motion test."""

from pathlib import Path

from config.machine_config import POSITION_TOLERANCE
from simulation.cnc_machine_setup import build_cnc_machine, save_phase1_scene
from simulation.position_sensor import read_machine_state
from simulation.simulation_connection import (
    connect_to_simulation,
    get_machine_handles,
    move_to_xy,
    reset_machine,
    start_simulation,
    stop_simulation,
)


TEST_TARGETS = [
    (0.20, 0.15),
    (-0.35, 0.22),
    (0.42, -0.25),
    (0.00, 0.00),
]


def verify_tcp_matches_joint_positions(machine_state):
    """Check that the TCP is genuinely attached to the two translating joints."""
    x_difference = abs(machine_state["x_actual_true"] - machine_state["x_joint"])
    y_difference = abs(machine_state["y_actual_true"] - machine_state["y_joint"])
    if x_difference > POSITION_TOLERANCE or y_difference > POSITION_TOLERANCE:
        raise AssertionError(
            "TCP position does not match the joint displacement. "
            f"Differences: X={x_difference:.5f} m, Y={y_difference:.5f} m."
        )


def run_phase1_verification():
    """Build the scene, exercise both axes, and prove that the TCP is measured."""
    client, sim = connect_to_simulation()
    simulation_started = False
    try:
        if sim.getSimulationState() != sim.simulation_stopped:
            raise RuntimeError("Stop the current CoppeliaSim simulation, then run main.py again.")

        build_cnc_machine(sim)
        scene_path = save_phase1_scene(sim, Path(__file__).resolve().parent)
        handles = get_machine_handles(sim)
        reset_machine(sim, handles)
        start_simulation(client, sim)
        simulation_started = True

        print("Phase 1 CNC machine built.")
        print(f"Scene saved to: {scene_path}")
        for x_target, y_target in TEST_TARGETS:
            move_to_xy(client, sim, handles, x_target, y_target)
            machine_state = read_machine_state(sim, handles)
            verify_tcp_matches_joint_positions(machine_state)
            print(
                "Target = ({:.3f}, {:.3f}) m | True TCP = ({:.3f}, {:.3f}, {:.3f}) m "
                "| Joints = ({:.3f}, {:.3f}) m".format(
                    x_target,
                    y_target,
                    machine_state["x_actual_true"],
                    machine_state["y_actual_true"],
                    machine_state["z_actual_true"],
                    machine_state["x_joint"],
                    machine_state["y_joint"],
                )
            )

        print("PHASE 1 VERIFICATION PASSED")
    finally:
        if simulation_started:
            stop_simulation(client, sim)


if __name__ == "__main__":
    run_phase1_verification()
