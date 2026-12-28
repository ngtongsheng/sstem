"""Score a `sstem` binary on the versions of `split_versions.py` and judge the candidates (P2, P3).

Splits each version with `--preset best --no-normalize`, scores vocals and instrumental with `snr_db` on the full band
and below 10 kHz, and writes `scores.json` and `scores.md` to `--out`. A split already scored with the same binary,
device, precision and input is not run again. `--baseline` takes the `scores.json` of an overlap 1 run and judges this
run as the overlap candidate.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

# The reference scripts' paths.py defines the same names as this folder's, so theirs can be imported from here.
sys.path.append(str(Path(__file__).resolve().parents[1] / "reference"))

from metrics import snr_db  # noqa: E402
from paths import UPSCALE  # noqa: E402
from split_versions import LOSSY, MANIFEST, SPLIT  # noqa: E402

PRESET = "best"
MODEL = "mel-roformer-vocals"
STEMS = ("vocals", "instrumental")
BANDS = ("full", "low")
LOW_HZ = 10_000
# P3: a win gains this much on one stem and loses no more than this on the other.
MIN_GAIN_DB = 0.1
MAX_LOSS_DB = 0.1
FLASHSR = tuple(f"{codec}-flashsr" for codec in LOSSY)
VERSIONS = ("lossless", *LOSSY, *FLASHSR)


def lowpass(audio: np.ndarray, rate: int, cutoff: float = LOW_HZ) -> np.ndarray:
    """(samples, channels) with every frequency above `cutoff` removed."""
    spectrum = np.fft.rfft(audio.astype(np.float64), axis=0)
    spectrum[np.fft.rfftfreq(len(audio), 1 / rate) > cutoff] = 0
    return np.fft.irfft(spectrum, n=len(audio), axis=0)


def score_stem(truth: np.ndarray, estimate: np.ndarray, rate: int) -> dict[str, float]:
    if truth.shape != estimate.shape:
        raise ValueError(f"shape {estimate.shape}, reference {truth.shape}")
    scores = {"full": snr_db(truth, estimate), "low": snr_db(lowpass(truth, rate), lowpass(estimate, rate))}
    if not all(np.isfinite(v) for v in scores.values()):
        raise ValueError(f"score is not finite: {scores}")
    return scores


def medians(tracks: dict, version: str) -> dict:
    return {
        stem: {band: float(np.median([t[version][stem][band] for t in tracks.values()])) for band in BANDS}
        for stem in STEMS
    }


def paired_gains(tracks: dict, version: str, base: dict, base_version: str, band: str) -> dict[str, float]:
    """Median over the tracks of `version` minus `base_version` on the same track, per stem."""
    if tracks.keys() != base.keys():
        raise ValueError(f"track ids differ: {sorted(tracks)} and {sorted(base)}")
    return {
        stem: float(np.median([tracks[i][version][stem][band] - base[i][base_version][stem][band] for i in tracks]))
        for stem in STEMS
    }


def wins(gains: dict[str, float]) -> bool:
    """P3. Rounded so that a gain of exactly the limit is not lost to float error."""
    values = [round(gains[stem], 6) for stem in STEMS]
    return max(values) >= MIN_GAIN_DB and min(values) >= -MAX_LOSS_DB


def judge(candidate: str, comparisons: list[dict]) -> dict:
    """One verdict per candidate: win if any of its comparisons passes P3."""
    passed = [c for c in comparisons if wins(c["gains"])]
    best = max(passed or comparisons, key=lambda c: max(c["gains"].values()))
    return {"candidate": candidate, "verdict": "win" if passed else "drop", **best, "comparisons": comparisons}


def comparison(tracks: dict, version: str, base: dict, base_version: str, band: str) -> dict:
    """The deciding band's gains, with both bands for the report."""
    both = {b: paired_gains(tracks, version, base, base_version, b) for b in BANDS}
    return {"version": version, "against": base_version, "band": band, "gains": both[band], "gains_by_band": both}


def better_codec(tracks: dict) -> str:
    """The lossy version with the higher mean of both stems' median below 10 kHz (P3, FlashSR's base)."""
    return max(LOSSY, key=lambda v: sum(medians(tracks, v)[stem]["low"] for stem in STEMS))


def verdicts(tracks: dict, versions: list[str], baseline: dict | None) -> list[dict]:
    if baseline is not None:
        if "aac-128" not in versions:
            return []
        return [judge("overlap", [comparison(tracks, "aac-128", baseline, "aac-128", "full")])]
    found = []
    if set(LOSSY) <= set(versions):
        found.append(judge("opus", [comparison(tracks, "opus-128", tracks, "aac-128", "full")]))
        restored = [v for v in FLASHSR if v in versions]
        if restored:
            base = better_codec(tracks)
            found.append(judge("flashsr", [comparison(tracks, v, tracks, base, "low") for v in restored]))
    return found


def markdown(report: dict) -> str:
    columns = [f"{stem} {band}" for stem in STEMS for band in ("full", "<10 kHz")]
    head = ["| Track | Version | " + " | ".join(columns) + " |", "|---|---|" + "---:|" * len(columns)]

    def row(name: str, version: str, scores: dict) -> str:
        cells = " | ".join(f"{scores[stem][band]:.2f}" for stem in STEMS for band in BANDS)
        return f"| {name} | {version} | {cells} |"

    lines = ["## Median SNR, dB", "", *head]
    lines += [row("median", v, report["medians"][v]) for v in report["versions"]]
    if report["verdicts"]:
        lines += ["", "## Median paired gain, dB", ""]
        lines += ["| Candidate | Version | Against | Band | Vocals | Instrumental |", "|---|---|---|---|---:|---:|"]
        for verdict in report["verdicts"]:
            for c in verdict["comparisons"]:
                for band in BANDS:
                    gains = c["gains_by_band"][band]
                    mark = " (decides)" if band == c["band"] else ""
                    lines.append(
                        f"| {verdict['candidate']} | {c['version']} | {c['against']} | {band}{mark} "
                        f"| {gains['vocals']:+.2f} | {gains['instrumental']:+.2f} |"
                    )
        lines += ["", *[verdict_line(v) for v in report["verdicts"]]]
    lines += ["", "## Per track, dB", "", *head]
    lines += [row(i, v, t[v]) for i, t in report["tracks"].items() for v in report["versions"]]
    return "\n".join(lines) + "\n"


def verdict_line(verdict: dict) -> str:
    gains = verdict["gains"]
    return (
        f"verdict {verdict['candidate']}: {verdict['verdict']} "
        f"(vocals {gains['vocals']:+.2f} dB, instrumental {gains['instrumental']:+.2f} dB)"
    )


def separate(binary: Path, source: Path, out: Path, cache: Path, device: str, precision: str) -> dict[str, Path]:
    command = [str(binary), "--json", "separate", str(source), "--out", str(out), "--preset", PRESET]
    command += ["--no-normalize", "--device", device, "--precision", precision, "--force"]
    run = subprocess.run(
        command,
        env=os.environ | {"SSTEM_CACHE": str(cache)},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    report = json.loads(run.stdout) if run.stdout.strip() else {}
    result = (report.get("results") or [{}])[0]
    ran = (report.get("status"), result.get("device"), result.get("precision"))
    if run.returncode != 0 or ran != ("ok", device, precision):
        sys.exit(f"{source}: exit {run.returncode}, status/device/precision {ran}\n{run.stdout}\n{run.stderr[-4000:]}")
    return {stem["name"]: Path(stem["path"]) for stem in result["stems"]}


def score_version(source: Path, out: Path, key: dict, split: Callable) -> dict:
    """Splits one version and scores it against the true stems beside it; reuses a result with the same `key`."""
    done = out / "score.json"
    stat = source.stat()
    key = key | {"input": [str(source.resolve()), stat.st_size, stat.st_mtime_ns]}
    if done.is_file():
        previous = json.loads(done.read_text(encoding="utf-8"))
        if previous["key"] == key:
            return previous["scores"]
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stems = split(source, out)
    wall = round(time.monotonic() - started, 2)
    scores = {"wall_s": wall}
    for stem in STEMS:
        truth, rate = sf.read(source.with_name(f"{stem}.wav"), dtype="float32", always_2d=True)
        scores[stem] = score_stem(truth, sf.read(stems[stem], dtype="float32", always_2d=True)[0], rate)
    done.write_text(json.dumps({"key": key, "scores": scores}), encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("binary", type=Path, help="the sstem executable to measure")
    parser.add_argument("--out", type=Path, required=True, help="one folder per binary")
    parser.add_argument("--split", type=Path, default=SPLIT, help="output folder of split_versions.py")
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--baseline", type=Path, help="scores.json of the overlap 1 run")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp16", "fp32"), help="default: fp16 on cuda, fp32 on cpu")
    args = parser.parse_args()
    precision = args.precision or ("fp16" if args.device == "cuda" else "fp32")
    if not args.binary.is_file():
        sys.exit(f"missing {args.binary}")
    # Imported here: it reads the model registry and is only needed for a real run.
    from eval_musdb import CACHE, seed_cache

    seed_cache(MODEL, precision)
    binary = args.binary.resolve()
    with binary.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    key = {"binary_sha256": sha256, "device": args.device, "precision": precision}

    def split(source: Path, out: Path) -> dict[str, Path]:
        return separate(binary, source, out, CACHE, args.device, precision)

    manifest = json.loads((args.split / MANIFEST).read_text(encoding="utf-8"))
    out = args.out.resolve()
    tracks = {}
    for track in manifest["tracks"]:
        tracks[track["id"]] = {}
        for version in args.versions:
            source = args.split / track["id"] / track["versions"][version]["file"]
            scores = score_version(source, out / track["id"] / version, key, split)
            tracks[track["id"]][version] = scores
            values = "  ".join(f"{s} {scores[s]['full']:.2f}/{scores[s]['low']:.2f}" for s in STEMS)
            print(f"{track['id']} {version:17} {values}  {scores['wall_s']:.0f} s", flush=True)

    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["tracks"]
    report = key | {
        "versions": args.versions,
        "medians": {v: medians(tracks, v) for v in args.versions},
        "verdicts": verdicts(tracks, args.versions, baseline),
        "tracks": tracks,
    }
    (out / "scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "scores.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    for verdict in report["verdicts"]:
        print(verdict_line(verdict))
    print(f"wrote {out / 'scores.json'} and {out / 'scores.md'}")


if __name__ == "__main__":
    main()
