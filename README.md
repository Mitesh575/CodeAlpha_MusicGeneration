# Music Generation with AI (LSTM + `music21`)

An end-to-end symbolic music generation pipeline built with **PyTorch** and **`music21`**:

1. **Collect MIDI Data** (`src/collect_data.py`): Exports classical Bach chorale MIDI files from `music21`'s corpus into `data/midi/` (you can also drop your own `.mid` / `.midi` files into `data/midi/`).
2. **Preprocess Sequences** (`src/preprocess.py`): Parses MIDI files with `music21`, extracts `pitch_or_chord|duration` tokens, builds sliding-window sequences, and saves `data/processed/sequences.npz` and `data/processed/vocab.json`.
3. **Deep Learning Model** (`src/model.py` & `src/train.py`): Trains a 2-layer PyTorch `MusicLSTM` (Embedding + LSTM + Dropout + Linear) with `AdamW` and `ReduceLROnPlateau`, saving `models/music_lstm.pt` and `outputs/training_loss.png`.
4. **Generate MIDI & Audio** (`src/generate.py`): Generates new music sequences via temperature + top-k sampling, exports `outputs/generated_music.mid`, and synthesizes `outputs/generated_music.wav` using a polyphonic harmonic synthesizer.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start (Full Pipeline)

```powershell
python run_pipeline.py --epochs 30 --num-notes 150
```

Add `--play` to automatically play `outputs/generated_music.wav` on Windows after generation.

## Run Individual Stages

```powershell
python -m src.collect_data --limit 30
python -m src.preprocess --sequence-length 50
python -m src.train --epochs 30 --batch-size 128
python -m src.generate --num-notes 150 --temperature 0.9 --play
```
