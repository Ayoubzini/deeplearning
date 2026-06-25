import torch
import torch.nn as nn

from src.utils import HIDDEN_DIMS


def apply_initialization(model: nn.Module, strategy: str = "xavier") -> None:
    """Applique une strategie d'initialisation aux couches Linear."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if strategy == "xavier":
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif strategy == "gaussian":
                nn.init.normal_(module.weight, mean=0.0, std=0.1)
                nn.init.zeros_(module.bias)
            elif strategy == "constant":
                nn.init.constant_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.0)
            else:
                raise ValueError(f"Strategie inconnue : {strategy}")


class MLPSequential(nn.Module):
    """Version nn.Sequential (EMSI Partie I)."""

    def __init__(self, input_dim: int, num_classes: int = 2):
        super().__init__()
        h1, h2 = HIDDEN_DIMS
        self.network = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MLPCustom(nn.Module):
    """Version classe personnalisee (EMSI Partie I)."""

    def __init__(self, input_dim: int, num_classes: int = 2):
        super().__init__()
        h1, h2 = HIDDEN_DIMS
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def build_model(
    variant: str,
    input_dim: int,
    num_classes: int = 2,
    init_strategy: str = "xavier",
) -> nn.Module:
    if variant == "sequential":
        model = MLPSequential(input_dim, num_classes)
    elif variant == "custom":
        model = MLPCustom(input_dim, num_classes)
    else:
        raise ValueError(f"Variant inconnu : {variant}")
    apply_initialization(model, init_strategy)
    return model
