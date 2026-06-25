"""
Module RNN - Analyse de sentiment (EMSI Partie III).

Dataset : IMDb (aclImdb)
Usage  : python main.py
"""

import torch

from src.data_loader import create_dataloaders
from src.evaluate import get_predictions, plot_comparison, plot_confusion_matrix, save_report
from src.train import train_model
from src.utils import DEFAULT_EPOCHS, setup_directories


def main() -> None:
    setup_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Module RNN - Analyse de sentiment IMDb ===")
    print(f"Device : {device}\n")

    train_loader, test_loader, vocab = create_dataloaders()
    vocab_size = len(vocab.word2idx)
    results: dict[str, dict[str, float]] = {}

    for cell_type in ("rnn", "lstm", "gru"):
        print(f"\n--- Entrainement {cell_type.upper()} (gradient clipping) ---")
        model, _ = train_model(
            train_loader, test_loader, vocab_size,
            cell_type=cell_type, epochs=DEFAULT_EPOCHS,
        )
        y_true, y_pred = get_predictions(model, test_loader, device)
        results[cell_type] = save_report(y_true, y_pred, cell_type)
        plot_confusion_matrix(y_true, y_pred, cell_type)

    plot_comparison(results)
    print("\n=== Comparaison RNN / LSTM / GRU ===")
    for cell, metrics in results.items():
        print(f"  {cell.upper():5s} -> acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}")
    print("\nResultats dans outputs/")


if __name__ == "__main__":
    main()
