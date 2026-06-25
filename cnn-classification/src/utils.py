from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 1e-3
NUM_CLASSES = 10
IMAGE_SIZE = 28
RANDOM_STATE = 42

FASHION_LABELS = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def setup_directories() -> None:
    for subdir in ("models", "figures", "reports"):
        (PROJECT_ROOT / "outputs" / subdir).mkdir(parents=True, exist_ok=True)
