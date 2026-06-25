from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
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
    for sequences, labels in loader:
        outputs = model(sequences.to(device))
        preds = outputs.argmax(1).cpu().numpy()
        y_true.append(labels.numpy())
        y_pred.append(preds)
    return np.concatenate(y_true), np.concatenate(y_pred)


def save_report(y_true: np.ndarray, y_pred: np.ndarray, cell_type: str) -> dict[str, float]:
    acc = (y_true == y_pred).mean()
    f1 = f1_score(y_true, y_pred, average="weighted")
    path = REPORTS_DIR / f"metrics_{cell_type}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== Sentiment IMDb - {cell_type.upper()} ===\n\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"F1-score: {f1:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=["neg", "pos"]))
        f.write("\nMatrice de confusion:\n")
        f.write(str(confusion_matrix(y_true, y_pred)))
    return {"accuracy": acc, "f1": f1}


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, cell_type: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["neg", "pos"], yticklabels=["neg", "pos"])
    plt.title(f"Confusion matrix - {cell_type.upper()}")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"confusion_{cell_type}.png", dpi=150)
    plt.close()


def plot_comparison(results: dict[str, dict[str, float]]) -> None:
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    f1s = [results[n]["f1"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="F1-score")
    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in names])
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Comparaison RNN vs LSTM vs GRU")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "comparison_rnn_lstm_gru.png", dpi=150)
    plt.close()
