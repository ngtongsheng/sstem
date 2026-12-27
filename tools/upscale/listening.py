"""The blind page of the listening test: 20 pairs, untouched against upscaled, and a key nobody has to see.

Writes `listening/` (page and `pair-NN-{a,b}.wav`) and `listening-key/key.json`. Prints only the key's sha256:
which file is which must not show in any output.
"""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from own_clips import OWN, RATE_48K, read_48k
from paths import UPSCALE
from spectra import band_level_db, power_spectrum

PAGE_DIR = UPSCALE / "listening"
KEY = UPSCALE / "listening-key" / "key.json"
TEMPLATE = Path(__file__).with_name("listening.html")
MODELS = ("apollo", "flashsr")
SHOWINGS = 2
LOUDNESS_BAND = (0, 10_000)
# One time for every file, so that file times say nothing.
FILE_TIME = 1_700_000_000


def showings(songs: list[str]) -> list[tuple[str, str]]:
    """(song, model) for each pair on the page, in random order, the two showings of one never next to each other."""
    order = [(song, model) for song in songs for model in MODELS] * SHOWINGS
    shuffle = secrets.SystemRandom().shuffle
    shuffle(order)
    while any(first == second for first, second in zip(order, order[1:])):
        shuffle(order)
    return order


def level_db(audio: np.ndarray) -> float:
    return band_level_db(power_spectrum(audio), LOUDNESS_BAND, RATE_48K)


def match_loudness(first: np.ndarray, second: np.ndarray) -> list[np.ndarray]:
    """Turns the louder one down, so that neither can clip."""
    levels = [level_db(first), level_db(second)]
    return [audio * 10 ** ((min(levels) - level) / 20) for audio, level in zip((first, second), levels)]


def build(source: Path, page_dir: Path, key_path: Path, force: bool = False) -> str:
    """Writes page and key from `source/NN.{original,apollo,flashsr}.wav` and returns the key's sha256."""
    if key_path.exists() and not force:
        sys.exit(f"{key_path} exists: a new key voids answers given so far. --force replaces it.")
    songs = sorted(path.name.split(".")[0] for path in source.glob("*.original.wav"))
    if not songs:
        sys.exit(f"{source}: no clips; run own_clips.py and restore_own.py first")
    shutil.rmtree(page_dir, ignore_errors=True)
    page_dir.mkdir(parents=True)
    pairs = []
    for number, (song, model) in enumerate(showings(songs), 1):
        upscaled_side = secrets.choice("ab")
        versions = [model, "original"] if upscaled_side == "a" else ["original", model]
        matched = match_loudness(*(read_48k(source / f"{song}.{version}.wav") for version in versions))
        if matched[0].shape != matched[1].shape:
            sys.exit(f"clip {song}: versions differ in length")
        for side, audio in zip("ab", matched):
            sf.write(page_dir / f"pair-{number:02}-{side}.wav", audio.T, RATE_48K, subtype="PCM_24")
        pairs.append({"pair": number, "song": song, "model": model, "upscaled": upscaled_side})

    # The nonce keeps the hash, which is public, from being guessed back to the pairing.
    key = (json.dumps({"nonce": secrets.token_hex(16), "pairs": pairs}, indent=2) + "\n").encode()
    sha256 = hashlib.sha256(key).hexdigest()
    page = TEMPLATE.read_text(encoding="utf-8").replace("__ID__", sha256[:8]).replace("__PAIRS__", str(len(pairs)))
    (page_dir / "index.html").write_text(page, encoding="utf-8", newline="\n")
    for path in page_dir.iterdir():
        os.utime(path, (FILE_TIME, FILE_TIME))
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key)
    return sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace an existing key")
    sha256 = build(OWN, PAGE_DIR, KEY, parser.parse_args().force)
    print(f"page {PAGE_DIR / 'index.html'}")
    print(f"key sha256 {sha256}")


if __name__ == "__main__":
    main()
