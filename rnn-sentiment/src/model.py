import torch
import torch.nn as nn

from src.utils import EMBED_DIM, HIDDEN_DIM, MAX_VOCAB


class RecurrentClassifier(nn.Module):
    """Classifieur recurrent generique (RNN / LSTM / GRU)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = HIDDEN_DIM,
        cell_type: str = "lstm",
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if cell_type == "rnn":
            self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        elif cell_type == "lstm":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        elif cell_type == "gru":
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        else:
            raise ValueError(f"cell_type inconnu : {cell_type}")
        self.cell_type = cell_type
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded)
        if self.cell_type == "lstm":
            h = hidden[0][-1]
        else:
            h = hidden[-1]
        return self.fc(h)


def build_model(cell_type: str, vocab_size: int = MAX_VOCAB) -> RecurrentClassifier:
    return RecurrentClassifier(vocab_size=vocab_size, cell_type=cell_type)
