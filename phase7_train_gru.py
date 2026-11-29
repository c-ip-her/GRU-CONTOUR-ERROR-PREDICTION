"""Phase 7 verification: train and evaluate the GRU on held-out trajectories."""

from pathlib import Path
import os

import torch

from config.training_config import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    GRU_HIDDEN_SIZES,
    INPUT_FEATURE_COUNT,
    LEARNING_RATE,
    LEARNING_RATE_REDUCTION_FACTOR,
    LEARNING_RATE_REDUCTION_PATIENCE,
    MAX_EPOCHS,
    MINIMUM_LEARNING_RATE,
    OUTPUT_FEATURE_COUNT,
    RANDOM_SEED,
)
from model.evaluate import (
    calculate_metrics,
    inverse_transform_sequence_errors,
    load_output_scaler,
    plot_prediction_comparison,
    plot_training_losses,
    predict_sequences,
    save_metrics,
)
from model.gru_model import create_gru_model
from model.train import (
    create_data_loader,
    load_model,
    load_sequence_dataset,
    set_random_seed,
    train_gru_model,
)


def run_phase7_training():
    """Train the GRU and evaluate it only on the never-trained test trajectory."""
    project_root = Path(__file__).resolve().parent
    train_path = project_root / "data" / "training" / "train_sequences.npz"
    validation_path = project_root / "data" / "training" / "validation_sequences.npz"
    test_path = project_root / "data" / "testing" / "test_sequences.npz"
    scaler_path = project_root / "results" / "models" / "output_scaler.joblib"
    for required_path in (train_path, validation_path, test_path, scaler_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Missing required Phase 6 artifact: {required_path}")

    set_random_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    train_inputs, train_targets, _ = load_sequence_dataset(train_path)
    validation_inputs, validation_targets, _ = load_sequence_dataset(validation_path)
    test_inputs, test_targets, _ = load_sequence_dataset(test_path)
    training_loader = create_data_loader(train_inputs, train_targets, BATCH_SIZE, shuffle=True)
    validation_loader = create_data_loader(validation_inputs, validation_targets, BATCH_SIZE, shuffle=False)
    model_settings = {
        "input_size": INPUT_FEATURE_COUNT,
        "hidden_sizes": GRU_HIDDEN_SIZES,
        "output_size": OUTPUT_FEATURE_COUNT,
        "dropout": DROPOUT,
    }
    model = create_gru_model(**model_settings).to(device)
    checkpoint_path = project_root / "results" / "models" / "gru_contouring_error_model.pt"
    training_result = train_gru_model(
        model,
        training_loader,
        validation_loader,
        device,
        LEARNING_RATE,
        MAX_EPOCHS,
        EARLY_STOPPING_PATIENCE,
        checkpoint_path,
        model_settings,
        LEARNING_RATE_REDUCTION_PATIENCE,
        LEARNING_RATE_REDUCTION_FACTOR,
        MINIMUM_LEARNING_RATE,
    )

    best_model, _ = load_model(checkpoint_path, create_gru_model, device)
    normalized_predictions = predict_sequences(best_model, test_inputs, device)
    output_scaler = load_output_scaler(scaler_path)
    physical_predictions = inverse_transform_sequence_errors(normalized_predictions, output_scaler)
    physical_targets = inverse_transform_sequence_errors(test_targets.numpy(), output_scaler)
    metrics = calculate_metrics(physical_targets, physical_predictions)
    metrics["device"] = str(device)
    metrics["epochs_completed"] = training_result["epochs_completed"]
    metrics["best_validation_mse"] = training_result["best_validation_loss"]

    graph_directory = project_root / "results" / "graphs"
    plot_training_losses(
        training_result["training_losses"],
        training_result["validation_losses"],
        graph_directory / "phase7_training_loss.png",
    )
    plot_prediction_comparison(
        physical_targets,
        physical_predictions,
        graph_directory / "phase7_test_prediction.png",
    )
    save_metrics(metrics, project_root / "results" / "metrics" / "phase7_test_metrics.json")
    print(f"Training device: {device}")
    if device.type == "cpu":
        print(f"PyTorch CPU threads: {torch.get_num_threads()}")
    print(f"Completed epochs: {training_result['epochs_completed']}")
    print(f"Test X RMSE: {metrics['x_rmse_m'] * 1000:.3f} mm")
    print(f"Test Y RMSE: {metrics['y_rmse_m'] * 1000:.3f} mm")
    print(f"Test contouring-magnitude RMSE: {metrics['contouring_magnitude_rmse_m'] * 1000:.3f} mm")
    print("PHASE 7 GRU TRAINING VERIFICATION PASSED")


if __name__ == "__main__":
    run_phase7_training()
