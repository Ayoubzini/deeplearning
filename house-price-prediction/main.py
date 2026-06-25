"""
Pipeline complet — Prédiction du prix des maisons (California Housing).

Usage : python main.py
"""

import torch

from src.data_loader import load_california_housing, split_features_target
from src.evaluate import (
    compare_with_linear_regression,
    compute_metrics,
    get_predictions,
    plot_error_histogram,
    plot_feature_importance_correlation,
    plot_loss_curves,
    plot_predictions_scatter,
    save_metrics_report,
)
from src.preprocessing import (
    create_dataloaders,
    fit_and_save_scaler,
    train_test_split_data,
    transform_features,
)
from src.train import train_model
from src.utils import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    setup_directories,
)


def main() -> None:
    setup_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device PyTorch : {device}\n")

    # 1. Chargement et préparation
    print("=== Chargement California Housing ===")
    df = load_california_housing()
    print(f"Dataset : {df.shape[0]} observations, {len(df.columns) - 1} features\n")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    scaler = fit_and_save_scaler(X_train)
    X_train_scaled, X_test_scaled = transform_features(scaler, X_train, X_test)
    X_test_raw = X_test.values

    train_loader, test_loader = create_dataloaders(
        X_train_scaled, y_train, X_test_scaled, y_test, batch_size=DEFAULT_BATCH_SIZE
    )

    # 2. Entraînement PyTorch (MSELoss + Adam)
    print("=== Entrainement du reseau dense (8 -> 64 -> 32 -> 1) ===")
    model, history = train_model(
        train_loader,
        test_loader,
        epochs=DEFAULT_EPOCHS,
        learning_rate=DEFAULT_LEARNING_RATE,
    )

    # 3. Évaluation
    print("\n=== Évaluation sur le jeu de test ===")
    y_true, y_pred = get_predictions(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred)
    print(f"MAE  : {metrics['MAE']:.4f}  (~{metrics['MAE'] * 100_000:,.0f} $)")
    print(f"RMSE : {metrics['RMSE']:.4f}  (~{metrics['RMSE'] * 100_000:,.0f} $)")
    print(f"R²   : {metrics['R²']:.4f}")

    save_metrics_report(metrics)
    plot_loss_curves(history)
    plot_predictions_scatter(y_true, y_pred)
    plot_error_histogram(y_true, y_pred)
    plot_feature_importance_correlation(X_test_raw, y_test.values)

    # 4. Comparaison avec régression linéaire (piste d'amélioration)
    compare_with_linear_regression(
        X_train_scaled, y_train.values, X_test_scaled, y_test.values
    )

    print("\nRésultats sauvegardés dans outputs/")


if __name__ == "__main__":
    main()
