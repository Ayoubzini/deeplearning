from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 100
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_TEST_SIZE = 0.2
RANDOM_STATE = 42


def setup_directories() -> None:
    """Crée les dossiers de sortie (modèles, figures, rapports)."""
    for subdir in ("models", "figures", "reports"):
        (PROJECT_ROOT / "outputs" / subdir).mkdir(parents=True, exist_ok=True)
