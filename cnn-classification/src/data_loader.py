from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.utils import DEFAULT_BATCH_SIZE, IMAGE_SIZE


def get_dataloaders(batch_size: int = DEFAULT_BATCH_SIZE) -> tuple[DataLoader, DataLoader]:
    """Charge Fashion-MNIST et retourne train/test DataLoaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_set = datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform,
    )
    test_set = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform,
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
