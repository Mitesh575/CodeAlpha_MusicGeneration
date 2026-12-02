"""Train the MusicLSTM model on preprocessed note/chord sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.model import MusicLSTM, save_checkpoint

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_MODEL_PATH = Path("models/music_lstm.pt")
DEFAULT_PLOT_PATH = Path("outputs/training_loss.png")


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    plot_path: Path = DEFAULT_PLOT_PATH,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    embed_dim: int = 128,
    hidden_dim: int = 256,
    num_layers: int = 2,
    dropout: float = 0.3,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Train ``MusicLSTM`` and save the best checkpoint and loss plot."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    vocab_info = json.loads((processed_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_size = int(vocab_info["vocab_size"])
    sequence_length = int(vocab_info["sequence_length"])

    data = np.load(processed_dir / "sequences.npz")
    X = torch.from_numpy(data["X"]).long()
    y = torch.from_numpy(data["y"]).long()

    dataset = TensorDataset(X, y)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = get_device()
    print(f"Training on device: {device} | train={train_size}, val={val_size}, vocab={vocab_size}")

    model = MusicLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item() * batch_x.size(0)

        train_loss = train_loss_sum / train_size

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits, _ = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss_sum += loss.item() * batch_x.size(0)

        val_loss = val_loss_sum / val_size
        scheduler.step(val_loss)

        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model,
                model_path,
                sequence_length=sequence_length,
                extra={"best_val_loss": best_val_loss, "epoch": epoch},
            )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = plot_path.parent / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"Best checkpoint saved to {model_path.resolve()} (val_loss={best_val_loss:.4f})")
    print(f"Training history saved to {history_path.resolve()}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs_axis = [h["epoch"] for h in history]
        plt.figure(figsize=(8, 4.5))
        plt.plot(epochs_axis, [h["train_loss"] for h in history], label="Train Loss", linewidth=2)
        plt.plot(epochs_axis, [h["val_loss"] for h in history], label="Validation Loss", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.title("MusicLSTM Training & Validation Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Loss curve saved to {plot_path.resolve()}")
    except Exception as exc:
        print(f"Skipping loss plot (matplotlib unavailable: {exc})")

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MusicLSTM on preprocessed MIDI data.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    args = parser.parse_args()

    train_model(
        processed_dir=args.processed_dir,
        model_path=args.model_path,
        plot_path=args.plot_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )


if __name__ == "__main__":
    main()
