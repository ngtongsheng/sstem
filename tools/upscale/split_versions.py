"""Make every version of the test songs for the split-quality measurement.

Per track of `clips.json`: the 60 s with the most vocal energy, as `lossless`, `aac-128`, `opus-128` and both lossy
ones after FlashSR, all 44.1 kHz float WAV aligned to the lossless mixture, plus the true `vocals` and `instrumental`.
FlashSR's noise seed is fixed in `restore_own.py`.
"""

import argparse
import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from clips import BITEXACT, CODECS, SOXR, align, delay, ffmpeg, read, write
from paths import CLIPS_JSON, TEST_SET, UPSCALE
from spectra import RATE

SPLIT = UPSCALE / "split"
MANIFEST = "split.json"
WINDOW_S = 60
INSTRUMENTS = ("drums", "bass", "other")
LOSSY = ("aac-128", "opus-128")
RATE_48K = 48_000


def vocal_window(vocals: np.ndarray, window_s: int = WINDOW_S) -> int:
    """Start second of the window with the most energy in the true vocals."""
    seconds = vocals.shape[1] // RATE
    if seconds < window_s:
        raise ValueError(f"track of {seconds} s is shorter than the {window_s} s window")
    energy = [float(np.square(vocals[:, s * RATE : (s + 1) * RATE]).sum()) for s in range(seconds)]
    return max(range(seconds - window_s + 1), key=lambda start: sum(energy[start : start + window_s]))


def aligned(reference: np.ndarray, audio: np.ndarray, path: Path) -> dict:
    """Writes `audio` to `path` with its delay against `reference` removed."""
    shift = delay(reference, audio)
    moved = align(audio, shift, reference.shape[1])
    remaining = delay(reference, moved)
    if remaining or not np.isfinite(moved).all():
        raise ValueError(f"{path}: remaining shift {remaining}, or NaN or infinite samples")
    write(path, moved)
    return {"file": path.name, "shift": shift, "remaining_shift": remaining}


def encode(codec: str, lossless: Path, out: Path) -> dict:
    """Encodes and decodes with the codec settings of `clips.py`."""
    suffix, encoder, decoder = CODECS[codec]
    encoded = out.with_suffix(f".{suffix}")
    ffmpeg("-i", lossless, *encoder, *BITEXACT, encoded)
    with tempfile.TemporaryDirectory() as temp:
        decoded = Path(temp) / "decoded.wav"
        ffmpeg("-i", encoded, *decoder, "-c:a", "pcm_f32le", *BITEXACT, decoded)
        return aligned(read(lossless), read(decoded), out)


def resample(source: Path, target: Path, rate: int) -> None:
    ffmpeg("-i", source, "-af", f"aresample={rate}:{SOXR}", "-c:a", "pcm_f32le", *BITEXACT, target)


def load_restorer(device: str) -> Callable[[np.ndarray], np.ndarray]:
    """FlashSR on `device`, as a function of (channels, samples) at 48 kHz."""
    # Imported here: torch is slow to load and only this step needs it.
    import torch

    from restore_own import flashsr_restore, load_flashsr

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: torch finds no CUDA device")
    model = load_flashsr().to(device)

    def on_device(chunk: "torch.Tensor", **options: object) -> "torch.Tensor":
        return model(chunk.to(device), **options).cpu()

    def restore(audio: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return flashsr_restore(on_device, audio)

    return restore


def flashsr_version(restore: Callable, lossless: Path, lossy: Path, out: Path) -> dict:
    """`lossy` through FlashSR at 48 kHz and back to 44.1 kHz."""
    import soundfile as sf

    started = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        up, restored, down = (Path(temp) / f"{name}.wav" for name in ("up", "restored", "down"))
        resample(lossy, up, RATE_48K)
        audio = sf.read(up, dtype="float32", always_2d=True)[0].T
        sf.write(restored, restore(audio).T, RATE_48K, subtype="FLOAT")
        resample(restored, down, RATE)
        result = aligned(read(lossless), read(down), out)
    return result | {"wall_s": round(time.monotonic() - started, 2)}


def make_track(number: str, track: str, out: Path, restore: Callable) -> dict:
    sources = {name: read(TEST_SET / track / f"{name}.wav") for name in ("mixture", "vocals", *INSTRUMENTS)}
    start = vocal_window(sources["vocals"])
    cut = {name: audio[:, start * RATE : (start + WINDOW_S) * RATE] for name, audio in sources.items()}
    folder = out / number
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "vocals.wav", cut["vocals"])
    write(folder / "instrumental.wav", sum(cut[name] for name in INSTRUMENTS))
    lossless = folder / "lossless.wav"
    write(lossless, cut["mixture"])
    versions = {"lossless": {"file": lossless.name, "shift": 0, "remaining_shift": 0}}
    for codec in LOSSY:
        versions[codec] = encode(codec, lossless, folder / f"{codec}.wav")
    for codec in LOSSY:
        name = f"{codec}-flashsr"
        versions[name] = flashsr_version(restore, lossless, folder / f"{codec}.wav", folder / f"{name}.wav")
    return {"id": number, "track": track, "start_s": start, "versions": versions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="where FlashSR runs")
    parser.add_argument("--only", nargs="+", metavar="ID", help="clip ids of clips.json; all by default")
    parser.add_argument("--out", type=Path, default=SPLIT)
    args = parser.parse_args()

    clips = json.loads(CLIPS_JSON.read_text(encoding="utf-8"))["clips"]
    if args.only:
        unknown = set(args.only) - {clip["id"] for clip in clips}
        if unknown:
            parser.error(f"unknown clip ids: {', '.join(sorted(unknown))}")
        clips = [clip for clip in clips if clip["id"] in args.only]
    restore = load_restorer(args.device)
    tracks = []
    for clip in clips:
        tracks.append(make_track(clip["id"], clip["track"], args.out, restore))
        walls = [v["wall_s"] for v in tracks[-1]["versions"].values() if "wall_s" in v]
        print(f"{clip['id']} start {tracks[-1]['start_s']} s, FlashSR {sum(walls):.0f} s  {clip['track']}", flush=True)
    manifest = {"rate": RATE, "window_s": WINDOW_S, "device": args.device, "tracks": tracks}
    (args.out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(tracks)} tracks, wrote {args.out / MANIFEST}")


if __name__ == "__main__":
    main()
