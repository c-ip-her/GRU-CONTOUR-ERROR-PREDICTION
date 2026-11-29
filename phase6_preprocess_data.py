"""Phase 6 verification: build leakage-free normalized GRU sequence datasets."""

from pathlib import Path

import numpy as np

from config.training_config import SEQUENCE_LENGTH, SEQUENCE_STRIDE
from preprocessing.preprocess_data import preprocess_dataset


def run_phase6_preprocessing():
    """Preprocess Phase 5 data and verify every resulting sequence artifact."""
    project_root = Path(__file__).resolve().parent
    input_path = project_root / "data" / "processed" / "phase5_contouring_error_dataset.csv"
    if not input_path.exists():
        raise FileNotFoundError("Phase 5 dataset is missing. Run phase5_calculate_contouring_error.py first.")

    summary = preprocess_dataset(
        input_path,
        project_root,
        sequence_length=SEQUENCE_LENGTH,
        sequence_stride=SEQUENCE_STRIDE,
        random_seed=42,
    )
    train_ids = set(summary["splits"]["train"]["trajectory_ids"])
    validation_ids = set(summary["splits"]["validation"]["trajectory_ids"])
    test_ids = set(summary["splits"]["test"]["trajectory_ids"])
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise AssertionError("Trajectory leakage was detected between dataset splits.")

    for split_name, split_summary in summary["splits"].items():
        if split_summary["sequence_count"] <= 0:
            raise AssertionError(f"No sequences were generated for {split_name}.")
        print(
            f"{split_name}: trajectories={split_summary['trajectory_ids']}, "
            f"sequences={split_summary['sequence_count']}, "
            f"input shape={tuple(split_summary['input_shape'])}"
        )

    test_file = project_root / "data" / "testing" / "test_sequences.npz"
    with np.load(test_file) as test_data:
        if test_data["inputs"].shape[1:] != (SEQUENCE_LENGTH, 8) or test_data["targets"].shape[1:] != (SEQUENCE_LENGTH, 2):
            raise AssertionError("Saved GRU sequence shapes are incorrect.")
    print("PHASE 6 PREPROCESSING VERIFICATION PASSED")


if __name__ == "__main__":
    run_phase6_preprocessing()
