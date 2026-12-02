"""Generate new music sequences, export to MIDI, and synthesize WAV audio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from music21 import chord, instrument, note, stream, tempo
from scipy.io import wavfile

from src.model import load_checkpoint
from src.train import get_device

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_MODEL_PATH = Path("models/music_lstm.pt")
DEFAULT_MIDI_OUT = Path("outputs/generated_music.mid")
DEFAULT_WAV_OUT = Path("outputs/generated_music.wav")


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.9,
    top_k: int = 12,
) -> int:
    """Sample a token index from logits with temperature scaling and top-k filtering."""
    scaled = logits.squeeze(0) / max(temperature, 1e-4)
    if 0 < top_k < scaled.numel():
        top_vals, top_idx = torch.topk(scaled, k=top_k)
        probs = torch.softmax(top_vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1).item()
        return int(top_idx[choice].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_token_sequence(
    model_path: Path = DEFAULT_MODEL_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    num_notes: int = 150,
    temperature: float = 0.9,
    top_k: int = 12,
    seed_index: int | None = None,
) -> list[str]:
    """Autoregressively generate note/chord tokens using a trained MusicLSTM."""
    device = get_device()
    model, cfg = load_checkpoint(model_path, device)
    seq_len = int(cfg["sequence_length"])

    vocab_info = json.loads((processed_dir / "vocab.json").read_text(encoding="utf-8"))
    int_to_token: dict[str, str] = vocab_info["int_to_token"]

    data = np.load(processed_dir / "sequences.npz")
    X = data["X"]
    rng = np.random.default_rng()
    idx = int(rng.integers(0, len(X))) if seed_index is None else seed_index % len(X)
    pattern = list(X[idx].tolist())

    generated_tokens: list[str] = []
    with torch.no_grad():
        for _ in range(num_notes):
            inp = torch.tensor([pattern[-seq_len:]], dtype=torch.long, device=device)
            logits, _ = model(inp)
            next_id = sample_next_token(logits, temperature=temperature, top_k=top_k)
            pattern.append(next_id)
            generated_tokens.append(int_to_token[str(next_id)])

    return generated_tokens


def tokens_to_midi_stream(tokens: list[str], bpm: int = 100) -> stream.Stream:
    """Convert ``pitch_or_chord|duration`` tokens into a music21 Stream."""
    music_stream = stream.Stream()
    music_stream.append(instrument.Piano())
    music_stream.append(tempo.MetronomeMark(number=bpm))

    offset = 0.0
    for tok in tokens:
        if "|" in tok:
            symbol, dur_str = tok.split("|", maxsplit=1)
            dur = float(dur_str)
        else:
            symbol, dur = tok, 0.5

        if "." in symbol or symbol.isdigit():
            pitches = [int(p) for p in symbol.split(".")]
            obj: note.Note | chord.Chord = chord.Chord(pitches)
            for n in obj.notes:
                n.octave = 4
        else:
            obj = note.Note(symbol)

        obj.quarterLength = dur
        obj.offset = offset
        music_stream.append(obj)
        offset += dur

    return music_stream


def synthesize_stream_to_wav(
    music_stream: stream.Stream,
    wav_path: Path,
    bpm: int = 100,
    sample_rate: int = 44100,
) -> None:
    """Render a music21 Stream to a polyphonic piano-like 16-bit PCM WAV file."""
    seconds_per_beat = 60.0 / bpm
    events: list[tuple[int, float, float]] = []

    for element in music_stream.recurse().notes:
        start_sec = float(element.offset) * seconds_per_beat
        dur_sec = max(0.08, float(element.quarterLength) * seconds_per_beat)
        if isinstance(element, note.Note):
            events.append((element.pitch.midi, start_sec, dur_sec))
        elif isinstance(element, chord.Chord):
            for p in element.pitches:
                events.append((p.midi, start_sec, dur_sec))

    if not events:
        raise ValueError("No note events found to synthesize.")

    total_duration = max(start + dur for _, start, dur in events) + 0.75
    audio = np.zeros(int(total_duration * sample_rate), dtype=np.float64)

    for midi_num, start_sec, dur_sec in events:
        freq = 440.0 * (2.0 ** ((midi_num - 69) / 12.0))
        note_len = int((dur_sec + 0.25) * sample_rate)
        t = np.arange(note_len, dtype=np.float64) / sample_rate

        # Additive harmonics + piano-like percussive attack & exponential decay
        wave = (
            1.00 * np.sin(2.0 * np.pi * freq * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * freq * t)
            + 0.20 * np.sin(2.0 * np.pi * 3.0 * freq * t)
            + 0.08 * np.sin(2.0 * np.pi * 4.0 * freq * t)
        )
        attack = np.minimum(1.0, t / 0.012)
        decay = np.exp(-3.2 * t / max(dur_sec, 0.2))
        envelope = attack * decay

        start_idx = int(start_sec * sample_rate)
        end_idx = min(len(audio), start_idx + note_len)
        audio[start_idx:end_idx] += wave[: end_idx - start_idx] * envelope[: end_idx - start_idx]

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.85

    pcm16 = np.int16(np.clip(audio, -1.0, 1.0) * 32767)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), sample_rate, pcm16)


def generate_music(
    model_path: Path = DEFAULT_MODEL_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    midi_out: Path = DEFAULT_MIDI_OUT,
    wav_out: Path = DEFAULT_WAV_OUT,
    num_notes: int = 150,
    temperature: float = 0.9,
    top_k: int = 12,
    bpm: int = 100,
    seed_index: int | None = None,
    play: bool = False,
) -> tuple[Path, Path]:
    """Generate MIDI and WAV files from a trained MusicLSTM checkpoint."""
    tokens = generate_token_sequence(
        model_path=model_path,
        processed_dir=processed_dir,
        num_notes=num_notes,
        temperature=temperature,
        top_k=top_k,
        seed_index=seed_index,
    )
    music_stream = tokens_to_midi_stream(tokens, bpm=bpm)

    midi_out.parent.mkdir(parents=True, exist_ok=True)
    music_stream.write("midi", fp=str(midi_out))
    synthesize_stream_to_wav(music_stream, wav_out, bpm=bpm)

    print(f"Generated MIDI saved to {midi_out.resolve()}")
    print(f"Synthesized WAV saved to {wav_out.resolve()}")

    if play:
        try:
            import winsound

            print("Playing generated audio...")
            winsound.PlaySound(str(wav_out), winsound.SND_FILENAME)
        except Exception as exc:
            print(f"Could not play audio automatically: {exc}")

    return midi_out, wav_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MIDI & WAV music with trained MusicLSTM.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--midi-out", type=Path, default=DEFAULT_MIDI_OUT)
    parser.add_argument("--wav-out", type=Path, default=DEFAULT_WAV_OUT)
    parser.add_argument("--num-notes", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--bpm", type=int, default=100)
    parser.add_argument("--seed-index", type=int, default=None)
    parser.add_argument("--play", action="store_true", help="Play the WAV audio after generation.")
    args = parser.parse_args()

    generate_music(
        model_path=args.model_path,
        processed_dir=args.processed_dir,
        midi_out=args.midi_out,
        wav_out=args.wav_out,
        num_notes=args.num_notes,
        temperature=args.temperature,
        top_k=args.top_k,
        bpm=args.bpm,
        seed_index=args.seed_index,
        play=args.play,
    )


if __name__ == "__main__":
    main()
