from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_TEST_SIZE = 0.2
DEFAULT_VAL_SIZE = 0.15
RANDOM_STATE = 42
HIDDEN_DIMS = (128, 64)


def setup_directories() -> None:
    for subdir in ("models", "figures", "reports"):
        (PROJECT_ROOT / "outputs" / subdir).mkdir(parents=True, exist_ok=True)
