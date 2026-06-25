import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import IMAGE_SIZE, NUM_CLASSES


class LeNetCNN(nn.Module):
    """CNN inspire de LeNet pour Fashion-MNIST 28x28 (EMSI Partie II)."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        # 28 -> 14 -> 5 apres conv/pool
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class SimpleMLP(nn.Module):
    """MLP sur images aplaties pour comparaison MLP vs CNN."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        input_dim = IMAGE_SIZE * IMAGE_SIZE
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
