"""Ten-second clips of five of the owner's own songs, for the blind listening test (loop 25 of 6-riff-sing).

Reads `<library>/<song id>/original.*` and writes nothing there. Only song ids are recorded, never titles.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from clips import BITEXACT, MARGIN_S, WINDOW_S, ffmpeg
from paths import UPSCALE
from spectra import band_bins, power_spectrum

RATE_48K = 48000
TREBLE_BAND = (10_000, 16_000)
OWN = UPSCALE / "own"
OWN_CLIPS = OWN / "clips"
OWN_JSON = OWN / "clips.json"
# Chosen by hand to differ in language and sound: four songs stored as AAC, one stored as FLAC.
SONGS = (
    "20260610-214500-nirv",
    "20260612-042004-2b55",
    "20260612-150706-4646",
    "20260613-111500-d4ac",
    "20260614-000118-cb82",
)


def read_48k(path: Path) -> np.ndarray:
    """(channels, samples) float32 at 48 kHz."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE_48K:
        raise ValueError(f"{path}: {rate} Hz, expected {RATE_48K}")
    return audio.T


def loudest_treble(audio: np.ndarray) -> int:
    """Start second of the 10 s window with the most 10 to 16 kHz energy that leaves both margins."""
    bins = band_bins(TREBLE_BAND, RATE_48K)
    seconds = audio.shape[1] // RATE_48K
    energy = [
        power_spectrum(audio[:, s * RATE_48K : (s + 1) * RATE_48K])[:, bins].sum() for s in range(seconds)
    ]
    starts = range(MARGIN_S, seconds - WINDOW_S - MARGIN_S + 1)
    return max(starts, key=lambda start: sum(energy[start : start + WINDOW_S]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path(os.path.expanduser("~")) / "Karaoke")
    library = parser.parse_args().library
    OWN_CLIPS.mkdir(parents=True, exist_ok=True)
    clips = []
    for number, song in enumerate(SONGS, 1):
        source = next((library / song).glob("original.*"))
        decoded = OWN_CLIPS / f"{number:02}.song.wav"
        ffmpeg("-i", source, "-ar", RATE_48K, "-ac", 2, "-c:a", "pcm_f32le", *BITEXACT, decoded)
        audio = read_48k(decoded)
        decoded.unlink()
        start = loudest_treble(audio)
        cut = audio[:, (start - MARGIN_S) * RATE_48K : (start + WINDOW_S + MARGIN_S) * RATE_48K]
        sf.write(OWN_CLIPS / f"{number:02}.wav", cut.T, RATE_48K, subtype="FLOAT")
        clips.append({"id": f"{number:02}", "song": song, "source": source.name, "start_s": start})
        print(f"{number:02} {song} {source.name} from {start} s", flush=True)
    record = {"rate": RATE_48K, "margin_s": MARGIN_S, "window_s": WINDOW_S, "clips": clips}
    OWN_JSON.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
