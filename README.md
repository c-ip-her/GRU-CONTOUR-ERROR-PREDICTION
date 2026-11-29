# CNC GRU Contouring Error Project

This repository is being built in verified phases. Phase 1 is complete. Phase 2 implements and verifies a repeatable physical motion-error model.

## Phase 1 objective

Build a realistic-looking gantry CNC machine in CoppeliaSim, command its X and Y axes from Python, and verify that the measured TCP position changes with the joints.

The machine coordinate system is right handed:

| Quantity | Meaning |
| --- | --- |
| X | Gantry travel along the long bed direction (m) |
| Y | Spindle travel across the gantry (m) |
| Z | Upward, used only for the fixed spindle/tool geometry in Phase 1 (m) |

The usable XY travel is X = -0.55 to 0.55 m and Y = -0.35 to 0.35 m.  The TCP height is fixed at approximately 0.48 m in this two-axis model.

## Install Python dependencies

Use a working Python 3.10+ installation. From this folder:

```powershell
py -3 -m pip install -r requirements.txt
```

If `py -3` reports that its configured Python cannot be found, repair or install Python first, then repeat the command.

## Start CoppeliaSim

1. Start CoppeliaSim Edu 4.1 or newer.
2. Confirm that **Add-ons > ZMQ remote API server** is running. It normally starts automatically and listens on port `23000`.
3. Leave CoppeliaSim open. It may contain a new, empty scene.

## Build and test the Phase 1 machine

Run this command from the project root while CoppeliaSim is open:

```powershell
py -3 main.py
```

The script removes only a previous object named `CNC_GRU_Machine`, builds the machine, saves `simulation/scenes/gru_cnc_phase1.ttt`, starts stepping simulation, moves to several XY points, and checks the true TCP reading after every move.

Successful output ends with `PHASE 1 VERIFICATION PASSED`.  The saved scene can be opened in CoppeliaSim for visual inspection.

## Phase 1 files

- `config/machine_config.py`: physical sizes, travel bounds, and motion limits.
- `simulation/cnc_machine_setup.py`: scene construction using CoppeliaSim primitives and prismatic joints.
- `simulation/simulation_connection.py`: ZeroMQ connection, simulation lifecycle, and axis commands.
- `simulation/position_sensor.py`: true TCP and joint measurements.
- `main.py`: controlled movement-and-measurement verification.

## Phase 2: motion-error model

The error model calculates the actual physical axis motion before that position is sent to the CoppeliaSim joints. Its error sources are understandable mechanisms, not arbitrary position noise:

- finite drive response and acceleration/velocity limits;
- Coulomb-friction equivalent acceleration;
- 1.5 mm backlash consumed after a reversal;
- small seeded process disturbances; and
- acceleration coupling between X and Y.

For one update period `dt`, the velocity controller uses:

```text
desired_velocity = Kp * (reference_position - actual_position)
acceleration = (desired_velocity - actual_velocity) / time_constant
```

Both quantities are limited by the configured physical capabilities. The reference position remains separate from the simulated true TCP position.

Run the required straight-line verification after Phase 1:

```powershell
python phase2_error_verification.py
```

It produces `results/graphs/phase2_error_model_verification.png` containing reference-versus-actual X/Y positions, per-axis tracking errors, the XY path, and planar error magnitude. A successful run ends with `PHASE 2 ERROR-MODEL VERIFICATION PASSED`.

Phase 2 code lives in `simulation/error_model.py`, `simulation/motion_controller.py`, `visualization/plot_errors.py`, and `phase2_error_verification.py`.

## Phase 3: trajectory generator

Phase 3 provides straight-line, circle, rectangle, ellipse, S-shaped, spiral, and randomized fifth-order B-spline paths. A fifth-order spline is used because it keeps position, velocity, and acceleration continuous, which gives a realistic command to a motion-control system.

For every sample, it calculates the eight planned-motion fields needed later by the GRU: X/Y position, X/Y velocity, X/Y acceleration, tangential acceleration, and normal acceleration. Normal acceleration captures the turning demand of the path; tangential acceleration captures speeding up and slowing down.

The randomized B-spline generator uses varied interpolation-time intervals, keeps its path inside the working area, and lengthens the total motion time until its X/Y velocity and acceleration respect the configured limits.

Verify it with:

```powershell
python -m pip install -r requirements.txt
python phase3_trajectory_verification.py
```

Expected completion message:

```text
PHASE 3 TRAJECTORY VERIFICATION PASSED
```

The test saves its plot under `results/graphs/` and its reference CSV under `data/testing/`.

## Phase 4: trajectory execution and raw dataset collection

Phase 4 follows the paper's collection scale: **800 randomized unit-weight S-NURBS trajectories** sampled at **500 Hz**. Each reference sample is passed through the Phase 2 mechanical error model, the resulting actual axis positions are sent to the joints, and the true TCP dummy is read back after the simulator advances by one 2 ms step.

The saved raw CSV separates two signals:

- `x_actual_true`, `y_actual_true`: the ground-truth TCP world coordinates from CoppeliaSim.
- `x_sensor`, `y_sensor`: separately modelled encoder values with 0.1 mm quantization, small seeded noise, and a two-sample delay.

The raw CSV also records all eight future GRU inputs, actual joint positions, timestamps, and same-time **tracking** errors. It intentionally does not contain contouring-error labels: those are geometric closest-point labels and will be calculated correctly from the raw data in Phase 5.

Run the full resumable collection with CoppeliaSim open and its ZeroMQ server enabled:

```powershell
python -m pip install -r requirements.txt
.\.venv\Scripts\python.exe phase4_collect_dataset.py
```

Expected completion message:

```text
PHASE 4 PAPER-DATASET COLLECTION PASSED
```

Each trajectory is saved immediately under `data/raw/paper_800_s_nurbs_500hz/`, so rerunning the command skips completed trajectories. For a short connection check before the full experiment, use `--end-index 3`; then rerun without options to continue.

## Phase 5: true geometric contouring error

Phase 5 reads Phase 4's raw data and calculates a closest reference point for every true TCP measurement. It minimizes:

```text
J(tau) = 1/2 × ||R(tau) - X||²
```

where `R(tau)` is the fifth-degree reference spline and `X` is the true measured TCP position. Newton's method uses the first and second derivatives of this cost. A bounded scalar minimizer is used only when Newton cannot safely converge. The primary labels use true TCP positions; separate sensor-based contouring labels quantify the effect of measurement imperfections.

Run it after Phase 4:

```powershell
python phase5_calculate_contouring_error.py
```

It creates `data/processed/phase5_contouring_error_dataset.csv` and a verification graph in `results/graphs/`. A successful run ends with:

```text
PHASE 5 CONTOURING-ERROR VERIFICATION PASSED
```

## Phase 6: preprocessing and GRU sequences

Phase 6 prepares Phase 5's labelled data for the GRU. It first checks for missing or non-finite data, then splits complete trajectories into training, validation, and test groups. Samples are never split individually, which prevents highly correlated neighbours from leaking into the test set.

The input and output standardizers are fitted only to training trajectories, then saved for use during training and prediction. Each GRU example is a 50-sample sliding window with shape `(50, 8)` and a corresponding two-error output window with shape `(50, 2)`. Adjacent windows overlap, but never cross a trajectory boundary.

Run it after Phase 5:

```powershell
python -m pip install -r requirements.txt
python phase6_preprocess_data.py
```

It saves training/validation/test `.npz` sequence files, trajectory assignments, preprocessing summary, and the two normalization files under `results/models/`. A successful run ends with:

```text
PHASE 6 PREPROCESSING VERIFICATION PASSED
```

## Phase 7: GRU prediction model

Phase 7 follows the paper's five GRU-layer layout: 32, 64, 64, 64, and 1 unit. Its final linear layer maps the one-unit representation to this project's simultaneous X/Y contouring-error components. It receives each normalized `(50, 8)` motion-feature window and predicts a matching `(50, 2)` sequence of X/Y contouring-error components. Training uses MSE loss, Adam, mini-batches, validation monitoring, and early stopping. The best validation checkpoint is retained.

Evaluation uses only the held-out test trajectory and converts predictions back to metres before calculating MAE, RMSE, maximum absolute error, R², and contouring-error-magnitude metrics. Actual results are saved without invented success criteria.

Run it after Phase 6:

```powershell
python -m pip install -r requirements.txt
python phase7_train_gru.py
```

It saves `results/models/gru_contouring_error_model.pt`, evaluation metrics, and training/prediction plots. A completed run ends with:

```text
PHASE 7 GRU TRAINING VERIFICATION PASSED
```

## Phase 8: GRU feedforward compensation

Phase 8 generates a new randomized B-spline trajectory that Phase 7 did not train on. The saved GRU predicts its X/Y contouring-error components before execution. The correction follows the project sign convention:

```text
R_corrected(t) = R_original(t) + K_compensation × e_predicted(t)
```

Predictions are smoothed, and the gain is automatically reduced when needed to keep the corrected path within workspace, velocity, and acceleration limits. The Phase 8 path uses 80% of the machine dynamic limits, reserving realistic command headroom for correction. The experiment compares three cases using the same seeded mechanical disturbances: original reference without GRU correction, GRU feedforward compensation, and a conservative PID-only feedback baseline with anti-wind-up and a bounded correction. All three outcomes are labelled geometrically against the original desired path.

Run it with CoppeliaSim open and its ZeroMQ server enabled:

```powershell
.\.venv\Scripts\python.exe phase8_feedforward_compensation.py
```

The script writes trajectory/error/prediction graphs and `results/metrics/phase8_compensation_metrics.csv`. It reports measured errors honestly even when compensation is worse. A completed run ends with:

```text
PHASE 8 FEEDFORWARD-COMPENSATION VERIFICATION PASSED
```
