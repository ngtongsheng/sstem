"""Apollo and FlashSR on the clips of own_clips.py: three 10 s versions per song for the listening test.

Writes `own/NN.{original,apollo,flashsr}.wav` (48 kHz, 24-bit, stereo) and `own/measure.json`.
FlashSR's code and weights are fetched into scratch at fixed pins and never copied into this repo.
"""

import argparse
import functools
import gc
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

from apollo_model import load_apollo
from clips import BITEXACT, align, delay, ffmpeg
from fetch import git
from own_clips import OWN, OWN_CLIPS, OWN_JSON, RATE_48K, read_48k
from paths import UPSCALE
from restore import restore
from spectra import RATE, band_level_db, lsd, power_spectrum

FLASHSR = UPSCALE / "flashsr"
CODE = FLASHSR / "code"
CODE_URL = "https://github.com/jakeoneijk/FlashSR_Inference"
CODE_COMMIT = "2292814a7ef74f61a5479c8d96e653d2f90f369d"
WEIGHTS_DIR = FLASHSR / "weights"
WEIGHTS_REPO = "jakeoneijk/FlashSR_weights"
WEIGHTS_REVISION = "5701dea5f6a45ed964f5cb5b9280b3a1f9b39882"
WEIGHTS = {
    "student_ldm.pth": "f5c373b8748327d69b923c3f2de802a2f5b07f3ede01a1c528a4e5f92ce34ff3",
    "sr_vocoder.pth": "3c3f030afc1cbf5d6c555cb5b895fdf61806e1237da19318f3d6a846943c0af3",
    "vae.pth": "7dbbea1f52832625a899344bfa91d48e7fd9499db95cf0b8e6d1ee065c3f4e09",
}
# FlashSR takes exactly 5.12 s of mono.
CHUNK = 245_760
OVERLAP = RATE_48K
SEED = 25
PEAK = 0.99
BANDS = {"0-10k": (0, 10_000), "10-24k": (10_000, 24_001)}
VERSIONS = ("original", "apollo", "flashsr")


def fetch_flashsr() -> None:
    if not CODE.exists():
        git("clone", "--quiet", CODE_URL, CODE)
        git("-C", CODE, "checkout", "--quiet", "--detach", CODE_COMMIT)
    head = git("-C", CODE, "rev-parse", "HEAD")
    changed = git("-C", CODE, "status", "--porcelain", "--untracked-files=no")
    if head != CODE_COMMIT or changed:
        sys.exit(f"{CODE}: at {head}, changed files {changed!r}; expected a clean {CODE_COMMIT}")
    for name, expected in WEIGHTS.items():
        path = WEIGHTS_DIR / name
        if not path.exists():
            hf_hub_download(
                WEIGHTS_REPO, name, repo_type="dataset", revision=WEIGHTS_REVISION, local_dir=WEIGHTS_DIR
            )
        with path.open("rb") as file:
            sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        if sha256 != expected:
            sys.exit(f"{path}: sha256 {sha256}, expected {expected}")


@contextmanager
def tensors_only() -> Iterator[None]:
    """Upstream calls torch.load without arguments: force tensors only, on the CPU."""
    load = torch.load
    torch.load = functools.partial(load, map_location="cpu", weights_only=True, mmap=True)
    try:
        yield
    finally:
        torch.load = load


def load_flashsr() -> torch.nn.Module:
    fetch_flashsr()
    sys.path.append(str(CODE))
    from FlashSR.FlashSR import FlashSR

    with tensors_only():
        model = FlashSR(*(str(WEIGHTS_DIR / name) for name in WEIGHTS))
    return model.eval()


def flashsr_restore(model: torch.nn.Module, audio: np.ndarray) -> np.ndarray:
    """(channels, samples) at 48 kHz in and out, in overlapping 5.12 s mono chunks with a linear crossfade."""
    length = audio.shape[1]
    out = np.zeros_like(audio)
    ramp = np.linspace(0, 1, OVERLAP, dtype=np.float32)
    for index, start in enumerate(range(0, length - OVERLAP, CHUNK - OVERLAP)):
        kept = min(CHUNK, length - start)
        weight = np.ones(CHUNK, dtype=np.float32)
        if start:
            weight[:OVERLAP] = ramp
        if start + CHUNK < length:
            weight[-OVERLAP:] = 1 - ramp
        for channel in range(audio.shape[0]):
            chunk = np.zeros(CHUNK, dtype=np.float32)
            chunk[:kept] = audio[channel, start : start + kept]
            # Both channels get the same noise, or the new treble widens the stereo image.
            torch.manual_seed(SEED + index)
            restored = model(torch.from_numpy(chunk)[None], lowpass_input=False)[0].numpy()
            out[channel, start : start + kept] += (restored * weight)[:kept]
    return out


def resample(audio: np.ndarray, source: int, target: int, name: str) -> np.ndarray:
    before, after = OWN_CLIPS / f"{name}.in.wav", OWN_CLIPS / f"{name}.out.wav"
    sf.write(before, audio.T, source, subtype="FLOAT")
    filters = f"aresample={target}:resampler=soxr:precision=28"
    ffmpeg("-i", before, "-af", filters, "-c:a", "pcm_f32le", *BITEXACT, after)
    resampled = sf.read(after, dtype="float32", always_2d=True)[0].T
    before.unlink()
    after.unlink()
    return resampled


def run_apollo(clips: list[dict]) -> None:
    model = load_apollo()
    # Upstream's module is importable only once apollo_model has put the clone on sys.path.
    from inference import run_model

    for clip in clips:
        audio = read_48k(OWN_CLIPS / f"{clip['id']}.wav")
        down = resample(audio, RATE_48K, RATE, clip["id"])
        restored = restore(model, run_model, down, torch.device("cpu"))
        up = resample(restored, RATE, RATE_48K, clip["id"])
        np.save(OWN_CLIPS / f"{clip['id']}.apollo.npy", up)
        print(f"apollo {clip['id']}", flush=True)


def run_flashsr(clips: list[dict]) -> None:
    model = load_flashsr()
    for clip in clips:
        audio = read_48k(OWN_CLIPS / f"{clip['id']}.wav")
        np.save(OWN_CLIPS / f"{clip['id']}.flashsr.npy", flashsr_restore(model, audio))
        print(f"flashsr {clip['id']}", flush=True)


def finish(clip: dict, margin_s: int, window_s: int) -> dict:
    """Aligns, cuts the margins, applies one gain to all three versions and writes them."""
    original = read_48k(OWN_CLIPS / f"{clip['id']}.wav")
    inner = slice(margin_s * RATE_48K, (margin_s + window_s) * RATE_48K)
    versions, shifts = {"original": original[:, inner]}, {}
    for name in VERSIONS[1:]:
        audio = np.load(OWN_CLIPS / f"{clip['id']}.{name}.npy")
        shift = delay(original, audio)
        aligned = align(audio, shift, original.shape[1])
        shifts[name] = {"shift": shift, "remaining_shift": delay(original, aligned)}
        versions[name] = aligned[:, inner]
    for name, audio in versions.items():
        if not np.isfinite(audio).all():
            raise ValueError(f"{clip['id']} {name}: NaN or infinite samples")
    # One gain per song keeps the three equally loud and none of them over full scale.
    gain = min(1.0, PEAK / max(float(np.abs(audio).max()) for audio in versions.values()))
    for name, audio in versions.items():
        sf.write(OWN / f"{clip['id']}.{name}.wav", (audio * gain).T, RATE_48K, subtype="PCM_24")

    reference = versions["original"]
    changes = {}
    for name in VERSIONS[1:]:
        audio = versions[name]
        changes[name] = shifts[name] | {
            band: {
                "lsd_db": round(lsd(reference, audio, limits, rate=RATE_48K), 2),
                "level_db": round(
                    band_level_db(power_spectrum(audio), limits, RATE_48K)
                    - band_level_db(power_spectrum(reference), limits, RATE_48K),
                    2,
                ),
            }
            for band, limits in BANDS.items()
        }
    return {"id": clip["id"], "song": clip["song"], "gain": round(gain, 4), "versions": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=VERSIONS[1:], default=list(VERSIONS[1:]))
    parser.add_argument("--threads", type=int, default=6, help="CPU threads, so other work on the machine goes on")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    manifest = json.loads(OWN_JSON.read_text(encoding="utf-8"))
    with torch.inference_mode():
        for name in arguments.models:
            {"apollo": run_apollo, "flashsr": run_flashsr}[name](manifest["clips"])
            gc.collect()
    results = [finish(clip, manifest["margin_s"], manifest["window_s"]) for clip in manifest["clips"]]
    (OWN / "measure.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    for result in results:
        for name, change in result["versions"].items():
            bands = "  ".join(f"{b} lsd {change[b]['lsd_db']} level {change[b]['level_db']:+}" for b in BANDS)
            print(f"{result['id']} {name:8} shift {change['shift']}/{change['remaining_shift']}  {bands}")


if __name__ == "__main__":
    main()
