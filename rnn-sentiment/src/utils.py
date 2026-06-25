from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 5
DEFAULT_LEARNING_RATE = 1e-3
MAX_SEQ_LEN = 200
MAX_VOCAB = 10000
EMBED_DIM = 128
HIDDEN_DIM = 128
GRAD_CLIP = 1.0
RANDOM_STATE = 42
MAX_SAMPLES_PER_CLASS = 2500  # sous-ensemble pour entrainement rapide

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def setup_directories() -> None:
    for subdir in ("models", "figures", "reports", "data"):
        (PROJECT_ROOT / "outputs" / subdir).mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "data").mkdir(parents=True, exist_ok=True)
