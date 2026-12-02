"""PyTorch LSTM model for symbolic music sequence generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class MusicLSTM(nn.Module):
    """Multi-layer LSTM language model over note/chord tokens."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run forward pass and return next-token logits for the final step."""
        embedded = self.embedding(x)
        lstm_out, hidden = self.lstm(embedded, hidden)
        last_step = self.dropout(lstm_out[:, -1, :])
        logits = self.fc(last_step)
        return logits, hidden


def save_checkpoint(
    model: MusicLSTM,
    path: Path,
    sequence_length: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist model weights and architecture config to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "config": {
            "vocab_size": model.vocab_size,
            "embed_dim": model.embed_dim,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "dropout": model.dropout_rate,
            "sequence_length": sequence_length,
        },
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[MusicLSTM, dict[str, Any]]:
    """Load a saved ``MusicLSTM`` checkpoint onto ``device``."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = checkpoint["config"]
    model = MusicLSTM(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, cfg
