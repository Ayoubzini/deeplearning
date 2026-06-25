import torch
import torch.nn as nn

from src.data_loader import FEATURE_NAMES


class HousePriceModel(nn.Module):
    """
    Réseau fully connected pour la régression du prix des maisons.

    Architecture : input(8) → 64 → 32 → 1
    """

    def __init__(self, input_dim: int = len(FEATURE_NAMES), dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, 64),
            nn.ReLU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.extend(
            [
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            ]
        )
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
