"""End-to-end CLI for the AI Music Generation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.collect_data import collect_bach_midis
from src.generate import generate_music
from src.preprocess import build_sequences
from src.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full AI Music Generation pipeline (collect -> preprocess -> train -> generate)."
    )
    parser.add_argument("--midi-limit", type=int, default=30, help="Number of Bach MIDI files to collect.")
    parser.add_argument("--seq-len", type=int, default=50, help="Input sequence length.")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--num-notes", type=int, default=150, help="Number of tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature.")
    parser.add_argument("--bpm", type=int, default=100, help="Output tempo in BPM.")
    parser.add_argument("--play", action="store_true", help="Play the generated WAV file at the end.")
    args = parser.parse_args()

    midi_dir = Path("data/midi")
    processed_dir = Path("data/processed")
    model_path = Path("models/music_lstm.pt")
    plot_path = Path("outputs/training_loss.png")
    midi_out = Path("outputs/generated_music.mid")
    wav_out = Path("outputs/generated_music.wav")

    print("=== Step 1/4: Collecting MIDI Data ===")
    collect_bach_midis(output_dir=midi_dir, limit=args.midi_limit)

    print("\n=== Step 2/4: Preprocessing MIDI into Note Sequences ===")
    build_sequences(midi_dir=midi_dir, output_dir=processed_dir, sequence_length=args.seq_len)

    print("\n=== Step 3/4: Training MusicLSTM ===")
    train_model(
        processed_dir=processed_dir,
        model_path=model_path,
        plot_path=plot_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    print("\n=== Step 4/4: Generating Music (MIDI + WAV) ===")
    generate_music(
        model_path=model_path,
        processed_dir=processed_dir,
        midi_out=midi_out,
        wav_out=wav_out,
        num_notes=args.num_notes,
        temperature=args.temperature,
        bpm=args.bpm,
        play=args.play,
    )


if __name__ == "__main__":
    main()
