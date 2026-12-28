# tools/upscale

Dev-only Python (uv). A spike: should sstem offer "restore lossy audio" with Apollo? The answer is no-go, with the numbers
in `docs/upscale-spike.md`. Never shipped; nothing here is part of the CLI or the app.

## Run
From the repo root, never `cd` first. In git-bash on the Windows desktop (`env -u PYTHONPATH`: the system Python leaks
`PYTHONPATH`). Point `SSTEM_SCRATCH` at the main checkout so output survives a worktree; unset, it is `<repo>/scratch`.
Needs ffmpeg (with `libmp3lame`, `libopus`, `libsoxr`) on `PATH`.

```bash
export SSTEM_SCRATCH=C:/Users/PC/projects/sstem/scratch
run="env -u PYTHONPATH uv run --project tools/upscale python tools/upscale/"
env -u PYTHONPATH uv run --project tools/upscale python -m unittest discover -s tools/upscale
${run}clips.py
${run}compare_codecs.py
${run}fetch.py
bash C:/Users/PC/projects/sstem/scripts/gpu.sh ${run}restore.py --device cuda
${run}score_lsd.py
${run}export.py
bash C:/Users/PC/projects/sstem/scripts/gpu.sh env -u PYTHONPATH uv run --script tools/upscale/run_ort.py parity
```

GPU commands go through `scripts/gpu.sh` of the main checkout (one lock for all sessions), and only while no other
session uses the local model server: it stops that server for the run.

| Script | Writes (under `scratch/upscale/`) |
|---|---|
| `clips.py` | `clips/NN.original.wav`, per codec `NN.<codec>.<m4a,mp3,opus>` and the decoded, aligned `NN.<codec>.wav`; `clips.json` |
| `compare_codecs.py` | `codecs.json`; prints the AAC against Opus table |
| `spectra.py` | nothing: STFT/iSTFT, log-spectral distance, band levels |
| `fetch.py` | `apollo/` (code at the pinned commit) and `weights/`; checks commit, size, sha256. A rerun does nothing |
| `apollo_model.py` | nothing: builds Apollo and loads the weights with `weights_only=True` |
| `restore.py` | `restored/<codec>/NN.{wav,npy}` and `restored/restore.json` (setting, versions) |
| `score_lsd.py` | `lsd.json`, `lsd.md`; prints the table and the gate per codec |
| `export.py` | `onnx/apollo.fp32.onnx`: the network without STFT and iSTFT, after proving the wrapper against the model |
| `run_ort.py parity` | `parity.json`: ONNX Runtime CUDA against `restored/<codec>/NN.npy`; prints the error gate |

`run_ort.py` has its own environment, `run_ort.py.lock` (update: `uv lock --script tools/upscale/run_ort.py`): torch brings
CUDA 12, onnxruntime-gpu 1.32 needs CUDA 13.

- Clips: tracks shuffled with a fixed seed; in each, the 10 s with the most 10 to 20 kHz energy. A track without treble
  above 16 kHz is left out (`clips.json` says why). Files are 12 s; the 1 s margins are never scored.
- `sha256` in `clips.json` covers the samples, not the file: a float WAV header carries its write time.
- Restore: 6 s chunks, 1 s overlap, 1 s pad, batch 1, float32, TF32 off, through upstream's `run_model`.
- LSD gate: 10 to 20 kHz, floor -80 dB, mean over the 20 clips at least 20% better than lossy for `aac-128` and
  `mp3-128`; `opus-128` is information only. The other columns never decide.
- Error gate: largest sample difference at most 1e-3 over every clip of the codecs that passed the LSD gate. The session
  has to run on CUDA; only shape operations and single numbers computed from shapes may run on the CPU.
- Apollo divides each band by its level, so in a silent band (MP3 above its cutoff) it amplifies the rounding noise of the
  STFT. Two correct float32 STFTs therefore give waveforms more than 1e-3 apart, with PyTorch on both sides too.
- Table: `level` is codec minus original in dB (negative: energy lost). `cutoff` is the frequency above which the codec
  stays more than 20 dB below the original (22.05: nowhere), median over the clips.

## Listening test on own songs
Loop 25 of `6-riff-sing`: Apollo and FlashSR against the untouched sound, on five songs of the owner's library. Runs on
the CPU; no GPU and no `gpu.sh`. About 6 GB of free RAM. Result: Apollo fails (2 of 10), FlashSR passes (8 of 10); see
"Listening test on own songs" in `docs/upscale-spike.md`.

```bash
export SSTEM_SCRATCH=C:/Users/PC/projects/sstem/scratch CUDA_VISIBLE_DEVICES=-1
${run}own_clips.py
${run}restore_own.py
${run}listening.py
${run}score_listening.py "<answer line>"
```

| Script | Writes (under `scratch/upscale/`) |
|---|---|
| `own_clips.py` | `own/clips/NN.wav` (48 kHz, 10 s plus 1 s margins) and `own/clips.json` (song ids, no titles). Reads `~/Karaoke` only |
| `restore_own.py` | `flashsr/` (code and weights, fetched once; checks commit and sha256), `own/NN.{original,apollo,flashsr}.wav`, `own/measure.json` |
| `listening.py` | `listening/` (`index.html`, `pair-NN-{a,b}.wav`) and `listening-key/key.json`; prints only the key's sha256. `--force` replaces the key |
| `score_listening.py` | `listening.json`; checks the line against the key, prints the count per model and pass at 8 of 10 |

- Page: 20 pairs, each song and model twice, never next to each other; loudness below 10 kHz matched within a pair by turning the louder one down. It runs from `file://`.
- The key stays closed until the answers are written down.

- Clips: the 10 s with the most 10 to 16 kHz energy of each song's own `original.*`. The untouched clip is the
  comparison; there is no lossless original. Four songs are stored as AAC (about 258 kbps), one as FLAC.
- Apollo works at 44.1 kHz: the clip is resampled with soxr there and back. Setting as in `restore.py`.
- FlashSR takes 5.12 s of mono: chunks overlap by 1 s with a linear crossfade, both channels of a chunk get the same
  noise, `lowpass_input=False`, one diffusion step.
- The three versions of a song are aligned, then share one gain so that none passes 0.99 of full scale.
  `own/clips/` also keeps each model's 12 s output as `.npy`; `--models` with no value redoes only the last step.

## Split quality of lossy sources
Does the codec of the source change how well `sstem` splits it, and does FlashSR help? Needs the whole MUSDB18-HQ
folder of each `clips.json` track (`mixture`, `vocals`, `drums`, `bass`, `other`) in `scratch/musdb18hq/test`, from
https://zenodo.org/records/3338373.

```bash
bash C:/Users/PC/projects/sstem/scripts/gpu.sh ${run}split_versions.py --device cuda
bash C:/Users/PC/projects/sstem/scripts/gpu.sh ${run}score_split.py <sstem.exe> --out <folder>
# a second binary whose registry says num_overlap = 2:
bash C:/Users/PC/projects/sstem/scripts/gpu.sh ${run}score_split.py <sstem-overlap2.exe> --out <folder2> \
  --versions lossless aac-128 opus-128 --baseline <folder>/scores.json
```

| Script | Writes |
|---|---|
| `split_versions.py` | `scratch/upscale/split/`: `split.json` and per track `NN/{lossless,aac-128,opus-128,aac-128-flashsr,opus-128-flashsr}.wav`, `NN/{vocals,instrumental}.wav` (44.1 kHz float) |
| `score_split.py` | `<out>/scores.json`, `<out>/scores.md`, and per split `<out>/NN/<version>/` with the stems and `score.json` |

- Per track the 60 s with the most energy in the true vocals. Versions are aligned to the lossless mixture; FlashSR runs
  on the decoded lossy file at 48 kHz. `--only 01` makes single tracks and writes a `split.json` of those only.
- Score: `snr_db` of vocals and instrumental (drums + bass + other) on the full band and below 10 kHz (spectrum above it
  zeroed on both sides). Gains are the median over tracks of the difference on the same track.
- Verdicts (one per candidate, `win` or `drop`): a win gains at least 0.1 dB on one stem and loses at most 0.1 dB on the
  other. `opus`: Opus against AAC, full band. `overlap`: AAC against the `--baseline` run, full band. `flashsr`: below
  10 kHz, each FlashSR version against the better of AAC and Opus (higher mean of the two stems' medians); either passing
  is a win.
- A rerun reuses a split of the same binary, device, precision and input. `--device cpu` works without a GPU and is slow
  (one track: FlashSR 15 min, scoring 9 min).

## Data and licences
- Audio: MUSDB18-HQ test set in `scratch/musdb18hq/test`. Educational, non-commercial use only: audio is never
  committed, published or uploaded. Track names and numbers may appear in the report.
- Apollo (`github.com/JusperLee/Apollo`, weights `JusperLee/Apollo`) is CC BY-SA 4.0. Its code is cloned into scratch and
  never copied into this MIT/Apache repo; weights and converted ONNX stay in scratch.
- FlashSR code (`github.com/jakeoneijk/FlashSR_Inference`, commit `2292814`) has no licence file and an empty licence
  field in `setup.py`; parts carry their own (BigVGAN, HiFi-GAN: MIT). Its weights (Hugging Face dataset
  `jakeoneijk/FlashSR_weights`, revision `5701dea`) state no licence either. No licence means no right to ship it:
  it stays a private test in scratch. The weights are loaded with `weights_only=True`.
- Own songs: audio is never committed or uploaded.
