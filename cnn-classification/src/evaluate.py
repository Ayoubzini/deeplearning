from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.utils import FASHION_LABELS, PROJECT_ROOT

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
    for images, labels in loader:
        outputs = model(images.to(device))
        preds = outputs.argmax(1).cpu().numpy()
        y_true.append(labels.numpy())
        y_pred.append(preds)
    return np.concatenate(y_true), np.concatenate(y_pred)


def save_report(y_true: np.ndarray, y_pred: np.ndarray, title: str) -> float:
    acc = (y_true == y_pred).mean()
    path = REPORTS_DIR / f"metrics_{title.lower().replace(' ', '_')}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"=== {title} ===\n\n")
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=FASHION_LABELS))
    return acc


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=FASHION_LABELS, yticklabels=FASHION_LABELS)
    plt.xlabel("Predit")
    plt.ylabel("Reel")
    plt.title(f"Matrice de confusion - {name}")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"confusion_{name}.png", dpi=150)
    plt.close()


def plot_loss_curves(history: dict[str, list[float]], name: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["test_loss"], label="Test")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["test_acc"], label="Test")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    plt.suptitle(name)
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"loss_{name}.png", dpi=150)
    plt.close()


def plot_sample_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    name: str,
    n: int = 12,
) -> None:
    model.eval()
    images, labels = next(iter(loader))
    images, labels = images[:n].to(device), labels[:n]
    with torch.no_grad():
        preds = model(images).argmax(1).cpu()
    images = images.cpu()

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, img, true_l, pred_l in zip(axes.flatten(), images, labels, preds):
        ax.imshow(img.squeeze(), cmap="gray")
        color = "green" if true_l == pred_l else "red"
        ax.set_title(f"T:{FASHION_LABELS[true_l]}\nP:{FASHION_LABELS[pred_l]}", color=color, fontsize=8)
        ax.axis("off")
    plt.suptitle(f"Predictions - {name}")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / f"samples_{name}.png", dpi=150)
    plt.close()
