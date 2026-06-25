from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.utils import PROJECT_ROOT

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred = [], []
    for features, targets in loader:
        outputs = model(features.to(device))
        preds = outputs.argmax(1).cpu().numpy()
        y_true.append(targets.numpy())
        y_pred.append(preds)
    return np.concatenate(y_true), np.concatenate(y_pred)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted"),
        "recall": recall_score(y_true, y_pred, average="weighted"),
        "f1": f1_score(y_true, y_pred, average="weighted"),
    }


def save_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict[str, float],
    title: str,
    path: Path | None = None,
) -> None:
    path = path or REPORTS_DIR / "metrics_report.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== {title} ===\n\n")
        for k, v in metrics.items():
            f.write(f"{k:12s}: {v:.4f}\n")
        f.write("\n" + classification_report(y_true, y_pred))
        f.write("\nMatrice de confusion:\n")
        f.write(str(confusion_matrix(y_true, y_pred)))


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predit")
    plt.ylabel("Reel")
    plt.title("Matrice de confusion")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / save_name, dpi=150)
    plt.close()


def plot_loss_curves(history: dict[str, list[float]], save_name: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / save_name, dpi=150)
    plt.close()


def inspect_parameters(model: nn.Module) -> None:
    """Affiche named_parameters() et resume state_dict (EMSI)."""
    print("\n--- named_parameters() ---")
    for name, param in model.named_parameters():
        print(f"{name:30s} shape={tuple(param.shape)} requires_grad={param.requires_grad}")
    print(f"\n--- state_dict keys ({len(model.state_dict())} tenseurs) ---")
    for key in model.state_dict():
        print(f"  {key}")
