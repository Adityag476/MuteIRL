# MuteIRL pivot: VoxLock feasibility results

Run date: 2026-12-13. **Laptop:** AMD Ryzen 9 8945HS w/ Radeon 780M Graphics (8 cores / 16 threads), on AC power, Windows "Balanced" plan. Windows 11, Python 3.12.10, onnxruntime 1.32.0, voxlock 1.3.1, sherpa-onnx 2.0.4.
**Every number below came from a command run in this folder. Laptop timings are not phone timings.**

## Verdicts in one place (updated after run 2: 8 pairs, proper Gate C)

| Gate | Bar | Measured | Verdict |
|---|---|---|---|
| **B: separation** | median improvement ≥ 6 dB, clean voice sample, 0 dB | **8 pairs: +12.90 dB** (same-gender +9.40, cross-gender +15.06). Run 1, 4 pairs: +10.40 | **PASS** |
| **C: realistic enrolment** (re-run properly) | median ≥ 3 dB, voice sample = separate target utterance + different interferer utterance | Sample at **+10 dB: +13.33**, 8/8 locked on target. **+5 dB: +13.29**, 8/8. **0 dB: +7.57**, only **6/8** (2 locked onto the interferer) | **PASS at ≥ +5 dB sample SNR; wrong-speaker lock appears at 0 dB** |
| **D: speed headroom** | int8, 40 ms, 2 threads, laptop RTF ≤ 0.35 | RTF **0.507 / 0.504 / 0.509** at p50 over three runs. int8-full: 0.513 | **FAIL** (bar is a heuristic; the phone decides) |
| **E: Android path** | sherpa-onnx matches the package ≥ 30 dB, plus a Kotlin or C API route with a voice sample | **45.7–52.6 dB** (4 pairs); **55.5 dB** vs the golden vector. Kotlin `OnlineSpeechDenoiser` + `voiceSample` (file path); C API takes in-memory PCM | **PASS** |

Task 6 (fallback) was not run: it applies only if GATE B fails, and B passed.

The run-1 Gate C (sample = first 4 s of an equal-level mixture: −7.09 dB, FF −1.46 / MM +7.73 / FM −12.71 / MF −18.89) is superseded by run 2 below. It tested an ambiguous sample, not realistic enrolment.

---

## Run 2: 8 pairs, proper Gate C, target-absent, turn-taking, int8-full, golden vectors

The "addendum" referenced in the request never reached this session. This run implements the 7 numbered items of the request. `data/mine/` was **still empty**, so item 7 couldn't run; `tools/voxlock_eval8.py` picks the recordings up automatically.

### Pairs (`tools/prep_libri8.py` → `data/pairs8/`, manifest in `data/pairs8/manifest.json`)

16 distinct test-clean speakers (8 F, 8 M); no speaker appears in two pairs. Each pair uses four different utterances: `enroll` (target, for the sample), `target` (target, test), `interf` (interferer, test) and `interf_enroll` (interferer, a *different* utterance, mixed into the noisy samples). **No enrolment audio appears in the scored test audio.** The voice sample is always exactly 3 s: the loudest 3 s of `enroll` (`fit_sample`), plus the loudest 3 s of `interf_enroll` scaled to the stated target-to-interferer RMS ratio. Test mixture: `target` + `interf` at 0 dB. int8, streaming API, 40 ms pushes, 2 threads.

| Pair | Target | Interferer |
|---|---|---|
| FF1 | 121 F | 237 F |
| FF2 | 1221 F | 1284 F |
| MM1 | 61 M | 260 M |
| MM2 | 672 M | 908 M |
| FM1 | 1580 F | 1089 M |
| FM2 | 1995 F | 1188 M |
| MF1 | 1320 M | 2094 F |
| MF2 | 2300 M | 2961 F |

### Item 1/2: quality vs voice-sample SNR (`results_voxlock8/quality8.json`)

Each cell gives improvement dB · output SI-SDR **vs target** / **vs interferer** · which speaker it locked onto.

| Pair | Clean sample | Sample +10 dB | Sample +5 dB | Sample 0 dB |
|---|---|---|---|---|
| FF1 | +7.49 · +7.48 / −16.23 · T | +10.07 · +10.06 / −21.81 · T | +9.82 · +9.81 / −20.08 · T | +5.35 · +5.34 / −11.78 · T |
| FF2 | +14.70 · +14.60 / −30.76 · T | +14.56 · +14.46 / −30.30 · T | +14.35 · +14.25 / −29.73 · T | +14.21 · +14.11 / −28.39 · T |
| MM1 | +7.70 · +7.65 / −16.48 · T | +7.68 · +7.64 / −16.42 · T | +7.19 · +7.15 / −15.95 · T | +6.70 · +6.66 / −15.44 · T |
| MM2 | +11.09 · +11.01 / −28.41 · T | +12.09 · +12.01 / −27.30 · T | +12.23 · +12.15 / −26.16 · T | +11.93 · +11.85 / −24.23 · T |
| FM1 | +15.31 · +15.33 / −27.87 · T | +15.25 · +15.28 / −27.71 · T | +15.22 · +15.25 / −27.76 · T | **−9.14 · −9.11 / +4.48 · INTERFERER** |
| FM2 | +15.97 · +16.03 / −27.43 · T | +16.03 · +16.09 / −26.89 · T | +15.88 · +15.94 / −26.09 · T | **−17.03 · −16.97 / +8.49 · INTERFERER** |
| MF1 | +8.69 · +8.70 / −17.89 · T | +8.56 · +8.56 / −17.68 · T | +8.51 · +8.52 / −17.52 · T | +8.44 · +8.45 / −17.25 · T |
| MF2 | +14.81 · +14.82 / −31.24 · T | +14.57 · +14.59 / −30.57 · T | +14.56 · +14.58 / −30.20 · T | +14.77 · +14.78 / −29.66 · T |

Medians (improvement, dB; "1 s excl." re-scores from 1 s onward; detected lag was 0 ms in every run):

| Group | Clean | +10 dB | +5 dB | 0 dB | Locked on target (clean / +10 / +5 / 0) |
|---|---|---|---|---|---|
| All 8 | **+12.90** (1 s excl. +12.37) | **+13.33** | **+13.29** | **+7.57** | 8/8 · 8/8 · 8/8 · **6/8** |
| Same-gender (FF, MM) | +9.40 | +11.08 | +11.02 | +9.32 | 4/4 · 4/4 · 4/4 · 4/4 |
| Cross-gender (FM, MF) | +15.06 | +14.91 | +14.89 | **−0.35** | 4/4 · 4/4 · 4/4 · **2/4** |

**Wrong-speaker lock stops between 0 and +5 dB of target dominance in the sample.** At +5 dB and above, every pair locked correctly with essentially no loss vs a clean sample. Both 0 dB failures were female-target / male-interferer pairs. That's n = 2, so don't read a gender rule into it. Design target for the lock step: the voice sample needs the target **at least ~5 dB louder** than anyone else, i.e. mostly the target talking alone.

### Item 3: target absent (interferer alone, target's sample): output RMS change in dB

The input is `interf` alone at its in-mixture level, streamed from the start, so the model never hears the target.

| Pair | Clean | +10 | +5 | 0 |
|---|---|---|---|---|
| FF1 | −8.41 | **+0.64** | **+0.65** | **+0.65** |
| FF2 | −17.07 | −14.22 | −12.67 | −9.39 |
| MM1 | **+0.66** | **+0.66** | **+0.66** | **+0.66** |
| MM2 | −25.47 | −23.42 | −14.96 | −8.71 |
| FM1 | −27.00 | −27.25 | −26.84 | **+0.65** |
| FM2 | −23.40 | −22.39 | −0.01 | **+0.64** |
| MF1 | −24.80 | −22.83 | −4.60 | **+0.44** |
| MF2 | −43.98 | −40.99 | −38.73 | −34.83 |
| **Median** | **−24.10** | **−22.61** | **−8.64** | **+0.54** |

The **+0.6 dB** cells are **pass-through**: the output is a copy of the interferer (SI-SDR output vs input 34.6 dB for MM1/clean, 34.3 for FF1/+10, 39.4 for FM1/0, best-fit gain 1.08). When the only voice it has heard is *not* the sample's voice, VoxLock often keeps that voice instead of muting it. This fits its design ("picks out the caller by itself"). It happened even with a clean sample in 1/8 pairs (MM1), and the noisier the sample, the more often.

### Follow-up: target stops talking mid-stream (`tools/voxlock_turns.py`, `results_voxlock8/turns.json`)

The target-absent result raised the question that matters for a conversation: what happens when your target stops and the other person carries on? One continuous stream per pair, clean sample. The interferer tail is `interf_enroll`, which the clean sample doesn't use; tails are scored from 1 s after the switch.

| Pair | A: overlap → interferer alone, tail level | B: target alone, target kept (SI-SDR) | B: then interferer alone, tail level |
|---|---|---|---|
| FF1 | −43.35 dB | +12.50 dB | **−2.32 dB** (leaks) |
| FF2 | −52.69 | +27.79 | −50.28 |
| MM1 | −46.73 | +22.89 | **+0.18 dB** (pass-through, copy SI-SDR +18.4) |
| MM2 | −47.31 | +17.11 | −47.02 |
| FM1 | −48.04 | +35.63 | −49.56 |
| FM2 | −48.61 | +40.54 | −50.34 |
| MF1 | −45.64 | +37.13 | −45.66 |
| MF2 | −47.51 | +42.16 | −47.48 |
| **Median** | **−47.41** | **+31.71** | **−47.25** |

After hearing both voices together, the interferer is muted by ~47 dB in **8/8**. In clean turn-taking, the target passes intact (median 31.7 dB SI-SDR, gain +0.5–0.7 dB) and the next speaker is muted in **6/8**. The 2 failures (FF1, MM1) are the two pairs with the lowest separation scores, both same-gender. So it **usually** stays locked, but not always, and a failure is loud: the other voice comes through at full level. Worth a "lock lost" detector in the app (e.g. ECAPA similarity of the *output* vs the voiceprint, which already works; see RESULTS.md).

### Item 4: could test-clean speakers be in VoxLock's training data?

| Source | What it says |
|---|---|
| `vendor/voxlock/demo/voxlock-demo.js:16` (commit `db44689`, 2026-10-27) | "Simulated calls: two LibriSpeech test-clean speakers, **never used in training**, in a simulated room." |
| `train/build_mix.py:1,59` | The author's own test set is built from `test-clean.parquet`: test-clean is used as *test* data |
| README, HF card | "Trained on LibriSpeech" / `datasets: openslr/librispeech_asr`; no split named |
| Paper arXiv 2610.40727 (HTML v1, read in full) | "A near-field LibriSpeech caller…": **no split named**, no speaker list |
| Write-up arbazsiddiqui.me/voxlock | "LibriSpeech callers mixed with one or two background talkers": **no split named** |
| Repo `train/` | The script that builds `data/train` **isn't in the repo**; no speaker list anywhere |
| REAL-TSE base checkpoint (`github.com/REAL-TSE/wesep-real-tse` README) | Training data of `tfmap_context_causal_100` **not stated**. The repo has Libri2Mix and VoxCeleb recipes, but nothing ties the checkpoint to either (recipe files not inspected) |

**Verdict:** the author states test-clean speakers were not used in training and uses test-clean as their own test set. That's consistent with LibriSpeech's design, where train and test speakers are disjoint. There's no file-level proof, and the base checkpoint's data is undocumented. **Low risk, unverifiable.** Your own recordings remove the question entirely.

### Item 5: int8-full timing (laptop, `results_voxlock/speed_int8_int8-full.json`, run side by side with int8)

| Variant | Threads | Chunk | p50 ms | p95 ms | RTF p50 | RTF p95 |
|---|---|---|---|---|---|---|
| int8 | 1 | 40 | 27.34 | 43.46 | 0.684 | 1.087 |
| int8 | 1 | 80 | 43.96 | 68.10 | 0.550 | 0.851 |
| int8 | 2 | 40 | 20.37 | 32.17 | 0.509 | 0.804 |
| int8 | 2 | 80 | 30.32 | 47.45 | 0.379 | 0.593 |
| int8-full | 1 | 40 | 26.20 | 45.52 | 0.655 | 1.138 |
| int8-full | 1 | 80 | 42.23 | 68.61 | 0.528 | 0.858 |
| int8-full | 2 | 40 | 20.51 | 36.71 | 0.513 | 0.918 |
| int8-full | 2 | 80 | 28.43 | 49.46 | **0.355** | 0.618 |

**int8-full gives no meaningful speed-up on this x86 laptop** (≤ 6% at p50, within run-to-run noise). Quality cost: median clean improvement **+12.87** (int8-full) vs **+12.90** (int8) over 8 pairs. ARM int8 kernels differ from x86, so it's still worth one timing run on the phone, but don't expect much.

### Item 6: golden vectors for Android parity (`golden/FM1_int8/`, 89 files, 20 MB, `tools/golden.py`)

Pair FM1, clean sample, int8, 1 thread, 40 ms pushes. Contents (all listed with shape/dtype/sha256 in `manifest.json`):
- `sample.wav` (float32 WAV) / `sample.npy`: the exact 3 s voice sample. `enroll_in.npy` `[1, 48000]`.
- `enroll_n.npy` `[257, 376]`, `k.npy` `[32, 2, 64, 298]`, `v.npy` `[32, 2, 298, 64]`: enroll outputs.
- `graph/chunk_00..09_{wav,h,c,frames,h_out,c_out}.npy`: the first 10 `chunk_int8.onnx` calls. Note the first call's `wav` is `[1, 896]` (4 frames, because of the 256-sample start padding); later calls are `[1, 1024]` (5 frames).
- `push/push_00..09_{in,out}.npy`: the first 10 `push()` calls. The first push returns 256 samples, later ones 640.
- `mixture.npy`, `isolated.npy` (143,040 samples): the whole test input and streamed output. `isolated_fp32.npy` is the fp32 reference.
- `manifest.json` also records model sha256s (HF and sherpa files), ORT version, the host-DSP recipe, and tolerances measured here: int8 rerun max |diff| **0.0** (deterministic on this laptop); int8 vs fp32 **46.3 dB**; **sherpa-onnx (1 thread) vs `isolated.npy`: 55.5 dB**. sherpa's `frame_shift_in_samples` is 128, so compare the concatenated output, not per-call lengths.
- Suggested Android check: SI-SDR(phone output, `isolated.npy`) ≥ 30 dB over the whole clip; enroll outputs within 1e-3 (fp32 graph).

### Follow-up 2: does warming the stream with the voice sample fix pass-through? No (`tools/voxlock_warmup.py`, `results_voxlock8/warmup.json`)

Pushing the 3 s sample through the stream before Listen (output discarded, warm-up delay trimmed), clean sample, 8 pairs:

| Metric (median) | Cold start | Warm start |
|---|---|---|
| Target absent: output level | −24.10 dB | −18.43 dB |
| Clean turns: interferer tail | −47.25 dB | −47.78 dB |
| Overlap 0 dB: improvement | +12.90 dB | +11.86 dB |

MM1 still passes the interferer through (−0.26 dB absent, −0.81 dB turns). FF1 gets *worse* (absent −8.41 → +0.36 dB), and so does MM2 (absent −25.47 → −7.15 dB, overlap +11.09 → +7.55 dB). **Don't use warm-up as a mitigation.** The ECAPA identity guard is the remaining one.

### Follow-up 3: identity-guard margins measured on VoxLock OUTPUT (`tools/guard_margins.py`, `results_voxlock8/guard_margins.json`)

The earlier ECAPA margins (same speaker 0.71–0.86 vs different 0.09–0.18; RESULTS.md §3) came from **clean LibriSpeech clips on run 1's 4 pairs**. A guard runs on extracted output, so I re-measured. Voiceprint = ECAPA of `enroll.wav`. Windows are 1.5 s, hop 0.5 s, speech-gated (window RMS ≥ 0.1 × the file's 95th-percentile window RMS). **OK** = correct target output (`<pair>_clean/isolated.wav`, 8 pairs, 109 windows). **BAD** = every wrong-voice output found in run 2 (two pass-throughs, two wrong locks, two turn-taking leaks; 85 windows).

| Smoothing (median of k windows) | OK min | BAD max | Best threshold | False mutes (OK below threshold) | Wrong voice missed |
|---|---|---|---|---|---|
| k = 1 (1.5 s) | 0.149 | 0.457 | 0.24 | 0.9% | 9.4% |
| **k = 3 (~2.5 s)** | 0.267 | 0.443 | **0.21** | **0.0%** | **8.2%** |
| k = 5 (~3.5 s) | 0.283 | 0.440 | 0.37 | 2.6% | 4.9% |

Unsmoothed: OK median 0.537 (p5 0.338), BAD median 0.123 (p95 0.362). **The margin on extracted output is far narrower than on clean speech, and the distributions overlap.** A guard with ~2.5 s smoothing catches most wrong-voice audio with no false mutes **on this set**, but the threshold was chosen on the same 8 pairs it's scored on (optimistic), and the reaction time is ~2.5 s. It still needs tuning on real recordings. The hardest BAD file was `FM1_snr0/isolated.wav` (a wrong lock; windows up to 0.457).

---

# Run 1 (4 pairs): kept for reference

## 1. Licence, versions, hashes

| Item | Version / commit | Licence (where confirmed) |
|---|---|---|
| VoxLock code, `github.com/arbazsiddiqui/voxlock` | `ece71a250e31c13b9a02700d51f65c0b8a8eae1e` (2026-11-17), package `voxlock==1.3.1` | **Apache-2.0**: `LICENSE` file + GitHub API `spdx_id` |
| VoxLock weights, `huggingface.co/arbazsiddiqui/voxlock` | `main` = `1df3074af3359070ec1c08d9627f3a28d711b9b9`. The package pins `2413b292bc2c337bfc19a9802aaf3e011e68e9c4` (`voxlock/core.py:12`); every `onnx/v2/*` file has the **same LFS sha256 at both revisions** (later commits only edit the card) | **Apache-2.0**: card metadata `license: apache-2.0` + `LICENSE` |
| Weight provenance | Fine-tuned from REAL-TSE `tfmap_context_causal_100`. `NOTICE`: "Ke Zhang has confirmed that the inference code he wrote and the parameters he trained are available under Apache-2.0". Speaker encoder: WeSpeaker ECAPA (card `base_model: Wespeaker/wespeaker-voxceleb-ecapa-tdnn512`) | Apache-2.0. The only CC BY-NC item in `NOTICE` is the Krisp **demo recordings**, which aren't part of the model |
| sherpa-onnx | Python wheel 2.0.4. Source at `bac966d783e45b7661235bae406a0a38232cb3c4` (2026-12-12) | Apache-2.0 (`LICENSE`) |
| sherpa-format models | GitHub release `sherpa-onnx-models-v2` ("VoxLock 1.2 models": the HF `2413b292` `onnx/v2` files plus metadata). sha256 verified: `voxlock_enroll.onnx` `850ed19e…f41e`, `voxlock_chunk_int8.onnx` `2d1716a0…a65a` | Apache-2.0 (same weights) |

ONNX files used (`models/voxlock/onnx/v2/`, sizes in bytes):

| File | Size | sha256 (LFS, first 16) |
|---|---|---|
| `enroll.onnx` | 21,023,799 | `81f305c9b7a32f13` |
| `enroll_fp16.onnx` | 10,893,975 | `96515a725cf04664` |
| `chunk_int8.onnx` | 56,560,589 | `c50ffdc8d723fd4f` |
| `chunk_int8_full.onnx` | 53,918,181 | `74370a17831ef80b` |
| `chunk_fp16.onnx` | 38,947,947 | `c4850d3bff7cacfe` |
| `chunk.onnx` (fp32) | 77,788,950 | `11093eda6001794f` |

The int8 pair is `enroll.onnx` (fp32) + `chunk_int8.onnx` = **77.6 MB on disk**. The README's "74 MB" is the same figure in MiB.

## 2. Contract (file:line in `vendor/voxlock/`; the installed package is identical apart from CRLF line endings)

**Graphs** (printed from the files):

| Graph | Inputs | Outputs |
|---|---|---|
| `enroll` (fp32 and fp16 identical) | `enroll [1, 48000] float`: exactly 3 s of 16 kHz waveform | `enroll_n [257, 376]`, `k [32, 2, 64, 298]`, `v [32, 2, 298, 64]` |
| `chunk` (int8 / fp32 / fp16 identical) | `wav [1, S]`, `enroll_n`, `k`, `v`, `h [6, 32, 256]`, `c [6, 32, 256]` | `frames [1, K, 512]`, `h_out`, `c_out` |

**What happens where:**
- **Sample → `enroll`:** host code does no preprocessing; the raw float waveform in [−1, 1] goes in. The sample must be exactly 3 s. `fit_sample` passes exactly 3 s through as-is, takes the loudest 3 s within the first 30 s of a longer sample, and raises an error below 3 s (`voxlock/core.py:27-34`). Inside the graph (`export_onnx.py:62-113`) there is a Kaldi fbank (×32768, 25/10 ms, Hamming, 80 mel, **no dither**, plus CMN) feeding the WeSpeaker ECAPA speaker encoder, which gives the attention keys/values `k`, `v`. The STFT magnitude of the sample is L2-normalised per frame to give `enroll_n` (`export_onnx.py:103`).
- **Enrolment output → `chunk`:** `enroll_n`, `k`, `v` are computed **once** (`core.py:109`) and passed unchanged with every chunk call (`core.py:126`).
- **Chunk/hop:** SR 16000, n_fft 512, hop 128, Hann window, centre pad 256 (`core.py:11,13`). A push of K frames feeds `S = (K−1)·128 + 512` samples (`core.py:124-126`). So 40 ms = 5 frames (S = 1024) and 80 ms = 10 frames (S = 1664).
- **State:** only `h` and `c`, each `[6, 32, 256]`: the six time-direction LSTMs (`export_onnx.py:8`). They start at zero (`core.py:110`), go in as `h`/`c` and come back as `h_out`/`c_out` (`core.py:126`). Nothing else crosses chunks.
- **Host-side DSP the app must port** (sherpa-onnx already implements it in C++): reflect-pad the first 256 samples (`core.py:147`), overlap-add the 512-sample `frames` at hop 128 and divide by the summed squared Hann window, ε 1e-11 (`core.py:127-133`), drop the first 256 output samples (`core.py:135`), multiply by **`GAIN = −0.5`**. The network outputs the target at about −2× (`core.py:14,136`). At the end, reflect-pad the tail and flush (`core.py:155-169`).
- **Normalisation/dither:** no input normalisation or dither on the host side. Per-band layer norms and the `enroll_n`/`tfmap` L2 norms are inside the graph (`export_onnx.py:157-168`).
- **Session options:** with `threads != 1`, the package turns off ORT thread spinning (`core.py:71-72`). The speed tests used the same sessions.

**Isolation starts at the first chunk with an explicit sample: verified.** `stream(sample)` builds a `Stream` straight away (`core.py:84-87`); only `live()` passes audio through (`core.py:89-94, 171-236`). Measured on FM at 0 dB (`results_voxlock/quality.json` → `passthrough`):

| Mode | First 500 ms | First 3 s |
|---|---|---|
| `live()` (no sample) | n/a | improvement **0.00 dB**; output vs mixture SI-SDR 99.8 dB, i.e. pure pass-through |
| `stream(sample)` | improvement **+13.70 dB** | improvement **+10.99 dB** |

**Delay:** in the concatenated output the detected lag is **0.0 ms** on every run, because the package removes the centre padding so the output lines up sample-for-sample. The real latency is samples held back: after each 40 ms push, the median is **24 ms** (max 24–31 ms per pair). That matches the published 24 ms algorithmic latency.

## 3. Quality matrix: int8, streaming API, 40 ms pushes, 2 threads, 16 kHz, max_lag 400 ms

`tools/voxlock_eval.py`. SI-SDR in dB vs the clean target. "First 1 s excluded" re-scores from 1 s onward; "first 3 s" scores only the first 3 s. Mixtures run 6.75–9.98 s.

| Pair | Condition | In | Out | **Improvement** | Improvement, first 1 s excluded | Improvement, first 3 s | Lag |
|---|---|---|---|---|---|---|---|
| FF | clean, 0 dB | −0.08 | +8.47 | **+8.55** | +9.95 | +5.74 | 0 ms |
| FF | enrol from mix, 0 dB | −0.08 | −1.53 | **−1.46** | −1.78 | +0.59 | 0 ms |
| FF | clean, −5 dB | −5.13 | +3.20 | **+8.33** | +10.22 | +5.85 | 0 ms |
| MM | clean, 0 dB | −0.05 | +7.65 | **+7.70** | +10.41 | +4.18 | 0 ms |
| MM | enrol from mix, 0 dB | −0.05 | +7.68 | **+7.73** | +10.13 | +4.42 | 0 ms |
| MM | clean, −5 dB | −5.08 | −0.38 | **+4.70** | +8.60 | −0.93 | 0 ms |
| FM | clean, 0 dB | −0.10 | +12.14 | **+12.25** | +12.70 | +10.99 | 0 ms |
| FM | enrol from mix, 0 dB | −0.10 | −12.81 | **−12.71** | −17.23 | −3.51 | 0 ms |
| FM | clean, −5 dB | −5.19 | +8.91 | **+14.10** | +14.49 | +13.54 | 0 ms |
| MF | clean, 0 dB | −0.03 | +14.28 | **+14.31** | +15.23 | +13.58 | 0 ms |
| MF | enrol from mix, 0 dB | −0.03 | −18.91 | **−18.89** | −22.29 | −10.29 | 0 ms |
| MF | clean, −5 dB | −5.05 | +11.78 | **+16.82** | +17.40 | +16.56 | 0 ms |

**Medians across the 4 pairs:**

| Condition | Median improvement | Median, first 1 s excluded |
|---|---|---|
| clean, 0 dB | **+10.40** | +11.56 |
| enrol from mix, 0 dB | **−7.09** | −9.51 |
| clean, −5 dB | **+11.22** | +12.36 |

Same-gender pairs, reported separately as requested. At clean 0 dB: FF +8.55 and MM +7.70, vs FM +12.25 and MF +14.31 cross-gender. Same-gender is worst, as expected, but still above 6 dB. The weakest clean result is **MM at −5 dB: +4.70**, which is negative (−0.93) in the first 3 s, so it takes a while to lock on.

Every pair also starts the stream from a zero LSTM state with both talkers already speaking. The package warns this can make the model "take the caller for background and keep them muted" (`core.py:179-180`). That didn't happen in any of the 8 clean-enrolment runs, but this is n = 8 short clips.

**Why GATE C fails** (diagnostic: the mix-enrolled outputs scored against each source):

| Pair | Mix-enrolled output vs target | vs interferer | Locked onto |
|---|---|---|---|
| FF | −1.53 | −1.24 | neither (mush) |
| MM | +7.68 | −16.65 | target |
| FM | −12.81 | **+3.73** | **interferer** |
| MF | −18.91 | **+9.68** | **interferer** |

The first 4 s of a 0 dB mixture contain both voices at equal level (`fit_sample` takes the loudest 3 s), so the sample doesn't say who the target is. The model then picks one, often the wrong one. This isn't a bug: the sample is ambiguous by construction. The same clean recordings with a clean sample work (§3 above). **Implication for MuteIRL:** the lip-gated sample must contain the target talking **while the other person is quiet**. "Lips moving" alone isn't enough if the other person talks over them during the lock.

**`data/mine/` was still empty**, so none of your own recordings were tested.

## 4. Speed matrix (laptop): `chunk` graph only, warm-up 30 excluded, 400 timed calls

`tools/voxlock_speed.py`; the sessions come from `voxlock.VoxLock(...)` itself. RTF = time per chunk ÷ chunk duration. Run 1 is shown; run 2 (`results_voxlock/speed_run2.json`) is within ±4% at p50.

| Precision | Threads | Chunk | p50 ms | p95 ms | max ms | RTF p50 | RTF p95 |
|---|---|---|---|---|---|---|---|
| int8 | 1 | 40 ms | 27.77 | 47.07 | 67.73 | 0.694 | 1.177 |
| int8 | 1 | 80 ms | 44.01 | 68.42 | 87.69 | 0.550 | 0.855 |
| **int8** | **2** | **40 ms** | **20.30** | **35.27** | **48.53** | **0.507** | **0.882** |
| int8 | 2 | 80 ms | 30.21 | 47.25 | 68.22 | **0.378** | 0.591 |
| fp16 | 1 | 40 ms | 42.78 | 65.08 | 86.30 | 1.069 | 1.627 |
| fp16 | 1 | 80 ms | 73.78 | 109.98 | 130.79 | 0.922 | 1.375 |
| fp16 | 2 | 40 ms | 30.74 | 53.70 | 69.30 | 0.768 | 1.343 |
| fp16 | 2 | 80 ms | 48.13 | 75.05 | 85.53 | 0.602 | 0.938 |

`enroll` (once per lock): 33–61 ms.

- No configuration reaches the 0.35 bar. The best is int8 / 80 ms / 2 threads at 0.378 (p50).
- fp16 is **slower** than int8 on this CPU (the weights are fp16, but CPU execution gains nothing), so don't use it on the phone CPU path.
- The wide p50→p95 spread (≈1.7×) is laptop scheduling jitter. On a phone, p95 is what matters for dropouts.
- For comparison, the published Xeon single-thread int8 40 ms RTF is 0.77; we got 0.69 on one thread.
- `int8-full` wasn't timed (not in the requested matrix). It's the next thing to try on the phone.

## 5. Android path (Task 5)

**Parity:** sherpa-onnx `OnlineSpeechDenoiser`, using the v2 release models, an explicit voice sample (the exact 3 s the package used), 40 ms pushes and 2 threads, compared with the package `stream(sample)` output on clean 0 dB (`tools/sherpa_parity.py`):

| Pair | SI-SDR (sherpa vs package) | max abs diff | Lag | Same length |
|---|---|---|---|---|
| FM | **+50.08 dB** | 3.1e-3 | 0 | yes |
| MM | **+45.73 dB** | 6.2e-3 | 0 | yes |
| FF | **+46.55 dB** | 1.05e-2 | 0 | yes |
| MF | **+52.59 dB** | 3.6e-3 | 0 | yes |

That is effectively identical. Part of the residual is that the package output was saved as 16-bit WAV before comparison.

**Where VoxLock is exposed** (`vendor/sherpa-onnx/` @ `bac966d`):
- **Kotlin (Android): yes.** `sherpa-onnx/kotlin-api/OnlineSpeechDenoiser.kt` (`run`, `flush`, `reset`, `frameShiftInSamples`) and `sherpa-onnx/kotlin-api/OfflineSpeechDenoiser.kt:16-28` (`OfflineSpeechDenoiserVoxLockModelConfig(enrollModel, chunkModel, voiceSample: String)`). The JNI is `sherpa-onnx/jni/speech-denoiser.cc:46`. There's a worked example, `kotlin-api-examples/test_online_speech_denoiser_voxlock_with_voice_sample.kt`, plus Java equivalents in `java-api-examples/StreamingSpeechEnhancementVoxLockWithVoiceSample.java`.
- **Limitation:** in Kotlin/Java the voice sample is a **WAV file path**. The lip-gated clip would have to be written to app-private storage (it could be deleted right after enrolment). An **in-memory** setter exists only in the C API: `SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(sd, samples, n, sample_rate)` (`sherpa-onnx/c-api/c-api.h:5189-5200`; the offline version is at `:5033-5045`). It isn't wired to JNI, so using it needs our own small JNI shim.
- **Pitfall** (`OfflineSpeechDenoiser.kt:19-26`): a voice-sample file that is shorter than 3 s or can't be read is **silently ignored**. The online denoiser then passes audio through until it hears 3 s of speech and self-enrols from *whoever is talking*, which is the GATE C failure mode. The app must check the clip is at least 3 s and readable before handing it over.
- The C++ handles both model generations (`csrc/offline-speech-denoiser-voxlock-model.cc:207-208`). The v2 models need a sherpa-onnx build that includes k2-fsa/sherpa-onnx#4120 (per the release notes); the 2.0.4 wheel works.

## 6. Mouth-to-ear delay estimate

24 ms algorithmic + chunk length (40 or 80 ms, buffered before processing) + per-chunk compute + Android input→output round trip (**not measured**: no phone on ADB).
- 40 ms chunks: 24 + 40 + compute (laptop p50 ~20 ms, unknown on the phone) + round trip ≈ **84 ms + Android round trip**.
- 80 ms chunks: 24 + 80 + compute (laptop p50 ~30 ms) + round trip ≈ **134 ms + Android round trip**.

## 7. Caveats

- **Test-set contamination: low risk, unverifiable** (see run 2, item 4). The author's demo says test-clean speakers were "never used in training" (`demo/voxlock-demo.js:16`), and the author tests on test-clean. No split or speaker list is published, and the base REAL-TSE checkpoint's training data is undocumented.
- Run 2's enrolment and test utterances of each target come from the same LibriSpeech chapter (same recording session). Real enrolment happens minutes before listening in the same room, so this is roughly comparable, but cross-session robustness isn't tested.
- LibriSpeech is clean, close-mic read speech. My mixtures are **dry, with no reverb, no far-field and no noise**. VoxLock was tuned for a near caller plus far background talkers; MuteIRL's phone is 1–2 m away. Your own recordings are the real test.
- n = 4 pairs, clips of 6.75–9.98 s. Medians over 4 values are fragile.
- Published VoxLock quality is WER-based; there's no published SI-SDR to compare against.
- Laptop ≠ phone. Speed is the `chunk` graph only (the package's Python overlap-add isn't included; sherpa does that in C++).

## 8. Listen first (`results_voxlock/<pair>_<condition>/`: `mixture.wav`, `sample.wav`, `isolated.wav`)

1. `MF_clean_0dB/`: best 0 dB result (+14.31 dB).
2. `MM_clean_0dB/`: weakest clean 0 dB, same-gender (+7.70 dB).
3. `MM_clean_m5dB/`: weakest overall clean result (+4.70 dB; negative in the first 3 s).
4. `MF_mixenroll_0dB/`: the GATE C failure; it should sound like the **interferer** was kept.
5. `FM_clean_0dB/isolated.wav` vs `FM_clean_0dB/isolated_sherpa.wav`: package vs sherpa-onnx (should sound identical).

## Files

- `tools/voxlock_eval.py`: Task 3 matrix plus the pass-through check, output in `results_voxlock/quality.json`
- `tools/voxlock_speed.py`: Task 4, output in `results_voxlock/speed_run1.json`, `speed_run2.json`
- `tools/sherpa_parity.py`: Task 5 parity
- `models/voxlock/onnx/v2/`: HF files; `models/voxlock_sherpa_v2/`: sherpa release files
- `vendor/voxlock/`, `vendor/sherpa-onnx/`: source used for the file:line references

Run 2 files: `tools/prep_libri8.py` (8 pairs), `tools/voxlock_eval8.py` (items 1–3 plus int8-full quality → `results_voxlock8/quality8.json`), `tools/voxlock_turns.py` (target-stops follow-up → `results_voxlock8/turns.json`), `tools/golden.py` (→ `golden/FM1_int8/`). `tools/voxlock_speed.py` now takes precisions as arguments.

Listen first (run 2, `results_voxlock8/`):
1. `FM2_snr0/isolated.wav`: wrong-speaker lock from a 0 dB sample (keeps the man, drops the target woman).
2. `FM2_snr+5/isolated.wav`: same pair, +5 dB sample, locks correctly.
3. `MM1_turns_B/output.wav`: the target talks alone, then the other man's voice passes through at full level (the loud failure).
4. `FM1_turns_B/output.wav`: the same scenario working (the second voice is muted by ~50 dB).
5. `MM1_clean/target_absent_out.wav`: target never present; the interferer is passed through.

Re-run everything (PowerShell, from `feasibility\`):
```powershell
.venv\Scripts\python.exe -I tools\voxlock_eval.py
.venv\Scripts\python.exe -I tools\voxlock_speed.py int8 int8-full fp16
.venv\Scripts\python.exe -I tools\sherpa_parity.py FM MM FF MF
.venv\Scripts\python.exe -I tools\voxlock_eval8.py
.venv\Scripts\python.exe -I tools\voxlock_turns.py
.venv\Scripts\python.exe -I tools\golden.py
```
Add your recordings as `data\mine\enroll.wav`, `target.wav` and `interf.wav` (plus an optional `interf_enroll.wav`: a different stretch of the other speaker, needed for the noisy-sample rows). `voxlock_eval8.py` picks them up automatically.
