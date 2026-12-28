# Split quality of YouTube-like sources

Does the source codec change how well `sstem` splits a song, and do FlashSR or more overlap help? Measured on
2026-12-28 on 20 songs with known true stems.

## Verdicts

| Candidate | Verdict | Vocals | Instrumental (backing) | Band that decides |
|---|---|---|---|---|
| Opus instead of AAC | **win** | +0.17 dB | +0.10 dB | full |
| Overlap 2 instead of 1 | **drop** | +0.05 dB | +0.03 dB | full, on AAC |
| FlashSR before the split | **drop** | -0.06 dB | -0.03 dB | below 10 kHz, against Opus |

A win gains at least 0.1 dB (median over the songs) on one stem and loses no more than 0.1 dB on the other.

- **The source matters, and AAC is well behind lossless:** 0.77 dB on vocals and 2.38 dB on the backing (0.67 and 2.25
  below 10 kHz). Lossless was better on all 20 songs for both stems.
- **Opus recovers only a small part of that.** It is still 0.58 dB and 2.37 dB behind lossless. It was better than AAC on 18
  songs for vocals and on 14 for the backing; the worst song lost 1.61 dB on the backing.
- **FlashSR made the split worse,** also below 10 kHz. After Opus it lost on every song for vocals.
- **Overlap 2 helps a little and consistently** (19 of 20 songs), but less than the 0.1 dB set in advance.

## Median SNR, dB

Higher is better. "Low" means below 10 kHz.

| Version | Overlap | Vocals full | Vocals low | Instrumental full | Instrumental low |
|---|---:|---:|---:|---:|---:|
| Lossless | 1 | 13.22 | 13.25 | 18.14 | 18.19 |
| AAC 128 | 1 | 12.52 | 12.61 | 14.95 | 15.33 |
| Opus 128 | 1 | 12.74 | 12.81 | 15.00 | 15.66 |
| AAC 128 then FlashSR | 1 | 12.13 | 12.55 | 12.86 | 15.27 |
| Opus 128 then FlashSR | 1 | 12.30 | 12.71 | 13.52 | 15.56 |
| Lossless | 2 | 13.33 | 13.36 | 18.25 | 18.32 |
| AAC 128 | 2 | 12.61 | 12.70 | 15.00 | 15.38 |
| Opus 128 | 2 | 12.83 | 12.90 | 15.02 | 15.72 |

## Median paired gain, dB

The difference on the same song, then the median over the songs. It is not the difference of two medians above.

| Comparison | Band | Vocals | Instrumental | Songs better (vocals / instrumental) |
|---|---|---:|---:|---|
| Opus against AAC | full (decides) | +0.17 | +0.10 | 18 / 14 |
| Opus against AAC | below 10 kHz | +0.16 | +0.23 | 18 / 14 |
| Overlap 2 against 1, on AAC | full (decides) | +0.05 | +0.03 | 19 / 19 |
| Overlap 2 against 1, on AAC | below 10 kHz | +0.05 | +0.04 | 19 / 19 |
| AAC then FlashSR against Opus | full | -0.46 | -1.76 | 0 / 1 |
| AAC then FlashSR against Opus | below 10 kHz (decides) | -0.22 | -0.28 | 2 / 6 |
| Opus then FlashSR against Opus | full | -0.29 | -1.30 | 0 / 0 |
| Opus then FlashSR against Opus | below 10 kHz (decides) | -0.06 | -0.03 | 0 / 1 |
| Overlap 2 against 1, on Opus | full | +0.05 | +0.03 | 19 / 19 |
| Overlap 2 against 1, on Opus | below 10 kHz | +0.05 | +0.04 | 19 / 19 |
| Lossless against AAC | full | +0.77 | +2.38 | 20 / 20 |
| Lossless against AAC | below 10 kHz | +0.67 | +2.25 | 20 / 20 |
| Lossless against Opus | full | +0.58 | +2.37 | 20 / 20 |
| Lossless against Opus | below 10 kHz | +0.52 | +2.23 | 20 / 20 |

FlashSR's base is Opus: the lossy version with the higher scores below 10 kHz. Against AAC, AAC then FlashSR also loses
(vocals -0.05 dB, instrumental -0.06 dB below 10 kHz).

## Time

GeForce RTX 5060 Ti 16 GB, Windows 11, fp16. One 60 s clip:

| Step | Median |
|---|---|
| Split, overlap 1 (model load included) | 5.8 s |
| Split, overlap 2 (model load included) | 7.5 s |
| FlashSR, stereo (model load excluded) | 31 s, about 1.9 times realtime |

Model load is part of both split times, so overlap 2 costs more than the 30% here on a whole song. It was not measured on
whole songs. FlashSR took up to 265 s on a clip while another program used the GPU. VRAM was not measured.

## Method

- Songs: 20 tracks of the MUSDB18-HQ test set, the same as in [upscale-spike.md](upscale-spike.md#clips). Of each, the 60 s
  with the most energy in the true vocals. True backing = drums + bass + other.
- Versions: the lossless mixture; AAC (ffmpeg native AAC-LC) and Opus (libopus) at 128 kbps, decoded and aligned; each
  lossy one after FlashSR at 48 kHz. All 44.1 kHz float WAV.
- Split: `sstem separate --preset best --no-normalize` (model `mel-roformer-vocals`), built from commit `47b8005`. Overlap 2
  is the same build with `num_overlap = 2` in the model registry, made for this run only.
- Score: SNR in dB of each stem against the true one, on the full band and with everything above 10 kHz removed from both.
- ffmpeg `N-122609-g364d5dda91-20260131`. FlashSR code `2292814`, weights `5701dea`.
- Scripts and commands: [tools/upscale/README.md](../tools/upscale/README.md#split-quality-of-lossy-sources).

## Limits

- ffmpeg's encoders stand in for YouTube's, which may cut and shape the sound differently. No file from YouTube was
  measured.
- The splitter and FlashSR may have been trained on MUSDB songs, so the absolute numbers may be better than on new songs.
- A dB gain is not a listening test. Nobody listened to these results.
- FlashSR adds treble that cannot match the true stems sample for sample, so its full-band numbers understate how it may
  sound. That is why the band below 10 kHz decides.
- One song (14) has most of the energy of its true backing above 20 kHz. Every lossy version removes it, so that song's
  full-band backing score drops from 23.6 dB (lossless) to about 2 dB. The medians hardly move; the largest
  single-song gap on the full band comes from it.
- 20 clips of 60 s, one model, one GPU. A different model may react differently.
