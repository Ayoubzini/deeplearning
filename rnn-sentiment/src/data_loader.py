import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.utils import (
    DEFAULT_BATCH_SIZE,
    IMDB_URL,
    MAX_SAMPLES_PER_CLASS,
    MAX_SEQ_LEN,
    MAX_VOCAB,
    PROJECT_ROOT,
    RANDOM_STATE,
)

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def _read_reviews(data_dir: Path, split: str, label: str, limit: int) -> list[tuple[str, int]]:
    folder = data_dir / split / label
    label_id = 1 if label == "pos" else 0
    reviews = []
    for i, path in enumerate(sorted(folder.glob("*.txt"))):
        if i >= limit:
            break
        reviews.append((path.read_text(encoding="utf-8"), label_id))
    return reviews


def download_imdb(data_dir: Path) -> Path:
    """Telecharge et extrait aclImdb si necessaire."""
    extracted = data_dir / "aclImdb"
    if extracted.exists():
        return extracted

    archive = data_dir / "aclImdb_v1.tar.gz"
    if not archive.exists():
        print("Telechargement IMDb (aclImdb)...")
        urllib.request.urlretrieve(IMDB_URL, archive)

    print("Extraction IMDb...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=data_dir)
    return extracted


def load_imdb_reviews(
    max_per_class: int = MAX_SAMPLES_PER_CLASS,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    data_dir = PROJECT_ROOT / "data"
    imdb_dir = download_imdb(data_dir)

    train = (
        _read_reviews(imdb_dir, "train", "pos", max_per_class)
        + _read_reviews(imdb_dir, "train", "neg", max_per_class)
    )
    test = (
        _read_reviews(imdb_dir, "test", "pos", max_per_class)
        + _read_reviews(imdb_dir, "test", "neg", max_per_class)
    )
    return train, test


class Vocabulary:
    def __init__(self, max_vocab: int = MAX_VOCAB):
        self.max_vocab = max_vocab
        self.word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.idx2word = {0: PAD_TOKEN, 1: UNK_TOKEN}

    def build(self, texts: list[str]) -> None:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(_tokenize(text))
        for word, _ in counter.most_common(self.max_vocab - 2):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text: str, max_len: int = MAX_SEQ_LEN) -> list[int]:
        tokens = _tokenize(text)[:max_len]
        ids = [self.word2idx.get(t, self.word2idx[UNK_TOKEN]) for t in tokens]
        if len(ids) < max_len:
            ids += [self.word2idx[PAD_TOKEN]] * (max_len - len(ids))
        return ids


class SentimentDataset(Dataset):
    def __init__(self, data: list[tuple[str, int]], vocab: Vocabulary):
        self.data = data
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        text, label = self.data[idx]
        x = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def create_dataloaders(
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, Vocabulary]:
    train_data, test_data = load_imdb_reviews()
    vocab = Vocabulary()
    vocab.build([text for text, _ in train_data])

    train_loader = DataLoader(
        SentimentDataset(train_data, vocab),
        batch_size=batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        SentimentDataset(test_data, vocab),
        batch_size=batch_size, shuffle=False,
    )
    print(f"Vocabulaire : {len(vocab.word2idx)} mots | Train: {len(train_data)} | Test: {len(test_data)}")
    return train_loader, test_loader, vocab
