from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from src.data_loader import FEATURE_NAMES, TARGET_NAME
from src.utils import PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Retourne les valeurs réelles et prédites sur un jeu de données."""
    model.eval()
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            outputs = model(features).cpu().numpy().flatten()
            y_true_list.append(targets.numpy().flatten())
            y_pred_list.append(outputs)

    return np.concatenate(y_true_list), np.concatenate(y_pred_list)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcule MAE, RMSE et R²."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R²": r2_score(y_true, y_pred),
    }


def display_metrics_table(metrics: dict[str, float]) -> pd.DataFrame:
    """Affiche et retourne un DataFrame des métriques."""
    df = pd.DataFrame([metrics]).T
    df.columns = ["Valeur"]
    df.index.name = "Métrique"
    return df


def save_metrics_report(metrics: dict[str, float], path: Path | None = None) -> None:
    path = path or REPORTS_DIR / "metrics_report.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("=== Métriques d'évaluation - California Housing ===\n\n")
        f.write(f"MAE       : {metrics['MAE']:.6f}\n")
        f.write(f"RMSE      : {metrics['RMSE']:.6f}\n")
        f.write(f"R² Score  : {metrics['R²']:.6f}\n")
        f.write(
            "\nInterprétation métier : les erreurs sont en dizaines de milliers de dollars "
            "(MedHouseVal × 100 000 $).\n"
        )
        f.write(
            f"  → Erreur moyenne absolue ≈ {metrics['MAE'] * 100_000:,.0f} $\n"
        )


def plot_loss_curves(
    history: dict[str, list[float]],
    save: bool = True,
) -> None:
    epochs_range = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(epochs_range, history["val_loss"], label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Courbe d'apprentissage : Train vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURES_DIR / "loss_curves.png", dpi=150)
    plt.close()


def plot_predictions_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save: bool = True,
) -> None:
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors="k", linewidths=0.3)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Prédiction parfaite",
    )
    plt.xlabel("Prix réel (MedHouseVal)")
    plt.ylabel("Prix prédit (MedHouseVal)")
    plt.title("Prix réel vs Prix prédit")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURES_DIR / "predictions_scatter.png", dpi=150)
    plt.close()


def plot_error_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save: bool = True,
) -> None:
    errors = y_true - y_pred
    plt.figure(figsize=(10, 6))
    sns.histplot(errors, bins=50, kde=True, color="steelblue", edgecolor="white")
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Erreur nulle")
    plt.xlabel("Erreur (Réel - Prédit)")
    plt.ylabel("Fréquence")
    plt.title("Distribution des erreurs de prédiction")
    plt.legend()
    plt.tight_layout()
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURES_DIR / "error_histogram.png", dpi=150)
    plt.close()


def plot_feature_importance_correlation(
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    save: bool = True,
) -> None:
    df_corr = pd.DataFrame(X_test_raw, columns=FEATURE_NAMES)
    df_corr[TARGET_NAME] = y_test
    correlations = df_corr.corr(numeric_only=True)[TARGET_NAME].drop(TARGET_NAME)
    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    colors = ["#2ecc71" if c > 0 else "#e74c3c" for c in correlations.values]
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        x=correlations.values,
        y=correlations.index,
        hue=correlations.index,
        palette=colors,
        orient="h",
        legend=False,
    )
    ax.set_xlabel("Corrélation avec MedHouseVal")
    ax.set_ylabel("Variable")
    ax.set_title("Importance des variables (corrélation avec le prix)")
    ax.axvline(x=0, color="black", linewidth=0.8)
    plt.tight_layout()
    if save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close()


def compare_with_linear_regression(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Compare le MLP avec une régression linéaire scikit-learn."""
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    metrics = compute_metrics(y_test, y_pred_lr)
    print("\n--- Comparaison : Régression linéaire (scikit-learn) ---")
    print(f"MAE  : {metrics['MAE']:.4f}")
    print(f"RMSE : {metrics['RMSE']:.4f}")
    print(f"R²   : {metrics['R²']:.4f}")
    return metrics
