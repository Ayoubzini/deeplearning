"""
Module MLP - Classification tabulaire (EMSI Partie I).

Dataset : Breast Cancer Wisconsin
Usage  : python main.py
"""

import torch

from src.data_loader import load_breast_cancer_data
from src.evaluate import (
    compute_metrics,
    get_predictions,
    inspect_parameters,
    plot_confusion_matrix,
    plot_loss_curves,
    save_report,
)
from src.model import build_model
from src.preprocessing import create_dataloaders, split_data
from src.train import train_model
from src.utils import DEFAULT_EPOCHS, PROJECT_ROOT, setup_directories


def main() -> None:
    setup_directories()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Module MLP - Classification tabulaire ===")
    print(f"Device : {device}\n")

    X, y = load_breast_cancer_data()
    input_dim = X.shape[1]
    print(f"Dataset Breast Cancer : {X.shape[0]} samples, {input_dim} features\n")

    splits = split_data(X, y)
    train_loader, val_loader, test_loader, _ = create_dataloaders(*splits)

    # 1. Comparer 3 strategies d'initialisation (epochs reduits)
    print("--- Strategies d'initialisation (20 epochs) ---")
    init_results: dict[str, float] = {}
    for init in ("xavier", "gaussian", "constant"):
        model, _ = train_model(
            train_loader, val_loader, input_dim,
            variant="custom", init_strategy=init, epochs=20,
        )
        _, y_pred = get_predictions(model, test_loader, device)
        y_true, _ = get_predictions(model, test_loader, device)
        acc = compute_metrics(y_true, y_pred)["accuracy"]
        init_results[init] = acc
        print(f"  {init:10s} -> test accuracy: {acc:.4f}")

    # 2. Sequential vs Custom (init xavier, epochs complets)
    print("\n--- Sequential vs Custom (init xavier) ---")
    best_variant = "custom"
    for variant in ("sequential", "custom"):
        model, history = train_model(
            train_loader, val_loader, input_dim,
            variant=variant, init_strategy="xavier", epochs=DEFAULT_EPOCHS,
        )
        y_true, y_pred = get_predictions(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        save_report(y_true, y_pred, metrics, f"MLP {variant}")
        plot_confusion_matrix(y_true, y_pred, f"confusion_{variant}.png")
        plot_loss_curves(history, f"loss_{variant}.png")
        print(f"  {variant:12s} -> acc={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}")
        if variant == "custom":
            best_model = model

    # 3. Inspection parametres + sauvegarde / rechargement
    print("\n--- Inspection parametres (modele custom) ---")
    inspect_parameters(best_model)

    ckpt_path = PROJECT_ROOT / "outputs" / "models" / "best_mlp_custom.pth"
    reloaded = build_model("custom", input_dim).to(device)
    reloaded.load_state_dict(torch.load(ckpt_path, weights_only=True))
    y_true, y_pred = get_predictions(reloaded, test_loader, device)
    print(f"\nModele recharge depuis {ckpt_path.name}")
    print(f"  accuracy: {compute_metrics(y_true, y_pred)['accuracy']:.4f}")
    print("\nResultats dans outputs/")


if __name__ == "__main__":
    main()
