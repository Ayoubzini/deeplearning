"""
Module CNN - Classification d'images (EMSI Partie II).

Dataset : Fashion-MNIST
Usage  : python main.py
"""

import torch

from src.data_loader import get_dataloaders
from src.evaluate import (
    get_predictions,
    plot_confusion_matrix,
    plot_loss_curves,
    plot_sample_predictions,
    save_report,
)
from src.model import LeNetCNN, SimpleMLP
from src.train import train_model
from src.utils import DEFAULT_EPOCHS, setup_directories


def main() -> None:
    setup_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Module CNN - Classification d'images ===")
    print(f"Device : {device}\n")

    train_loader, test_loader = get_dataloaders()
    results: dict[str, float] = {}

    for name, model_cls in (("MLP", SimpleMLP), ("LeNet_CNN", LeNetCNN)):
        print(f"\n--- Entrainement {name} ---")
        model, history = train_model(
            model_cls(), train_loader, test_loader, name, epochs=DEFAULT_EPOCHS,
        )
        y_true, y_pred = get_predictions(model, test_loader, device)
        acc = save_report(y_true, y_pred, name)
        results[name] = acc
        plot_confusion_matrix(y_true, y_pred, name)
        plot_loss_curves(history, name)
        plot_sample_predictions(model, test_loader, device, name)

    print("\n=== Comparaison MLP vs CNN ===")
    for name, acc in results.items():
        print(f"  {name:12s} -> test accuracy: {acc:.4f}")
    print("\nResultats dans outputs/")


if __name__ == "__main__":
    main()
