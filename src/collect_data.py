"""Collect MIDI music data for training.

Exports classical MIDI files (Bach chorales) from music21's built-in corpus
into ``data/midi/`` so they can be processed alongside any custom ``.mid`` or
``.midi`` files placed in that directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from music21 import corpus


DEFAULT_MIDI_DIR = Path("data/midi")


def collect_bach_midis(output_dir: Path = DEFAULT_MIDI_DIR, limit: int = 30) -> list[Path]:
    """Export Bach chorale MIDI files from the music21 corpus.

    Args:
        output_dir: Directory where ``.mid`` files will be written.
        limit: Maximum number of corpus pieces to export.

    Returns:
        List of paths to the exported MIDI files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_paths = corpus.getComposer("bach")[:limit]
    saved_files: list[Path] = []

    for idx, corpus_path in enumerate(corpus_paths, start=1):
        stem = Path(str(corpus_path)).stem
        out_path = output_dir / f"bach_{idx:03d}_{stem}.mid"
        if out_path.exists():
            saved_files.append(out_path)
            continue

        score = corpus.parse(corpus_path)
        score.write("midi", fp=str(out_path))
        saved_files.append(out_path)

    return saved_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MIDI files for training.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_MIDI_DIR,
        help="Directory to save collected MIDI files (default: data/midi).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Number of Bach chorales to export from music21 corpus (default: 30).",
    )
    args = parser.parse_args()

    files = collect_bach_midis(output_dir=args.output_dir, limit=args.limit)
    print(f"Collected {len(files)} MIDI files in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
