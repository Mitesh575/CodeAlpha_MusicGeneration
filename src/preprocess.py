"""Preprocess MIDI files into note/chord token sequences using music21."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from music21 import chord, converter, note
from tqdm import tqdm

DEFAULT_MIDI_DIR = Path("data/midi")
DEFAULT_PROCESSED_DIR = Path("data/processed")
VALID_DURATIONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def _quantize_duration(quarter_length: float) -> float:
    """Snap a music21 quarterLength to the nearest standard musical duration."""
    return min(VALID_DURATIONS, key=lambda d: abs(d - float(quarter_length)))


def extract_tokens_from_midi(midi_path: Path) -> list[str]:
    """Parse a MIDI file and extract ``pitch_or_chord|duration`` tokens."""
    midi_stream = converter.parse(str(midi_path))
    elements = midi_stream.flatten().notes

    tokens: list[str] = []
    for element in elements:
        dur = _quantize_duration(element.quarterLength)
        if isinstance(element, note.Note):
            tokens.append(f"{element.pitch}|{dur}")
        elif isinstance(element, chord.Chord):
            chord_str = ".".join(str(n) for n in element.normalOrder)
            tokens.append(f"{chord_str}|{dur}")

    return tokens


def build_sequences(
    midi_dir: Path = DEFAULT_MIDI_DIR,
    output_dir: Path = DEFAULT_PROCESSED_DIR,
    sequence_length: int = 50,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Preprocess all MIDI files in ``midi_dir`` and save training sequences.

    Args:
        midi_dir: Directory containing ``.mid`` / ``.midi`` files.
        output_dir: Directory where ``sequences.npz`` and ``vocab.json`` are saved.
        sequence_length: Number of tokens per input sequence.

    Returns:
        Tuple of ``(X, y, token_to_int)``.
    """
    midi_files = sorted(
        p for p in midi_dir.iterdir() if p.suffix.lower() in {".mid", ".midi"}
    )
    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found in {midi_dir.resolve()}")

    all_tokens: list[str] = []
    for midi_path in tqdm(midi_files, desc="Parsing MIDI files"):
        try:
            all_tokens.extend(extract_tokens_from_midi(midi_path))
        except Exception as exc:
            print(f"Skipping {midi_path.name}: {exc}")

    if len(all_tokens) <= sequence_length:
        raise ValueError(
            f"Extracted only {len(all_tokens)} tokens, need > {sequence_length}."
        )

    vocab = sorted(set(all_tokens))
    token_to_int = {tok: idx for idx, tok in enumerate(vocab)}
    int_to_token = {str(idx): tok for idx, tok in enumerate(vocab)}

    inputs: list[list[int]] = []
    targets: list[int] = []
    for i in range(len(all_tokens) - sequence_length):
        seq_in = all_tokens[i : i + sequence_length]
        seq_out = all_tokens[i + sequence_length]
        inputs.append([token_to_int[t] for t in seq_in])
        targets.append(token_to_int[seq_out])

    X = np.asarray(inputs, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "sequences.npz", X=X, y=y)

    vocab_payload = {
        "vocab_size": len(vocab),
        "sequence_length": sequence_length,
        "num_tokens": len(all_tokens),
        "num_sequences": len(X),
        "token_to_int": token_to_int,
        "int_to_token": int_to_token,
    }
    (output_dir / "vocab.json").write_text(
        json.dumps(vocab_payload, indent=2), encoding="utf-8"
    )

    return X, y, token_to_int


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess MIDI files into sequences.")
    parser.add_argument("--midi-dir", type=Path, default=DEFAULT_MIDI_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--sequence-length", type=int, default=50)
    args = parser.parse_args()

    X, y, token_to_int = build_sequences(
        midi_dir=args.midi_dir,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
    )
    print(
        f"Saved {len(X)} sequences (seq_len={X.shape[1]}, vocab={len(token_to_int)}) "
        f"to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
