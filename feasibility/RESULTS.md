# MuteIRL feasibility sprint: RESULTS

Run date: 2026-12-13 (laptop: AMD Ryzen 9 8945HS w/ Radeon 780M Graphics, Windows 11, Python 3.12.10, onnxruntime 1.32.0, torch 2.15.0 CPU, speechbrain 1.1.2).

## TL;DR: BLOCKED at Task 1. The TSE model can't be downloaded

`penta2himajin/tse-conv-tasnet-48k` is **not publicly accessible**. Every anonymous request returns HTTP 401 "Repository Not Found": the API, the model page, `README.md`, `tse_prod_48k.onnx` and `tse_prod_48k.onnx.data`. The author's public model list contains 6 repos (including `ecapa-tdnn-onnx` and `deepfilternet3-onnx`), but this one isn't among them. No copy exists in GitHub releases, in mellonella's git history, or on the Wayback Machine. The repo has been made private, gated or deleted.

So **no SI-SDR or chunk-timing number for the TSE could be measured**, and GATES B, C and D are **NOT MEASURED**. As the brief instructs, I did not substitute another model. Everything that doesn't depend on the TSE weights is done: ECAPA download, the full I/O contract pinned and numerically verified, the script saved, the LibriSpeech pairs built and a one-command matrix runner written.

Mellonella's own repo also contains the author's **own benchmark of the v3 checkpoint**, which is worth reading before the pitch (§7).

---

## 1. Models, commits, licences

| Item | Status | Commit / version | Licence | Files |
|---|---|---|---|---|
| `penta2himajin/tse-conv-tasnet-48k` (HF) | **401: not accessible** | n/a | **Cannot verify** (card unreadable; CC BY 4.0 per the brief, not re-confirmed) | Per mellonella code: `tse_prod_48k.onnx` **+ `tse_prod_48k.onnx.data`** (external-weights sidecar) (`rust/mellonella-core/src/hf_fetch.rs:44`) |
| `penta2himajin/ecapa-tdnn-onnx` (HF) | Downloaded to `models/ecapa-tdnn-onnx/` | `57bc773c7cc1a8afa117b38b0b2a38c96ffa99a2` (lastModified 2026-05-19) | Apache-2.0 (card metadata) | `ecapa_tdnn.onnx` (83,481,218 B), `README.md`, `.gitattributes` |
| `penta2himajin/mellonella` (GitHub) | Cloned to `vendor/mellonella/` | `17457454304411056579d417f3fb4bed74f48924` (2026-06-20) | Apache-2.0 | 226 files |
| `speechbrain/spkrec-ecapa-voxceleb` (HF) | Fetched to `models/spkrec-ecapa-voxceleb/` (reference only, for the parity check) | latest at fetch time | Apache-2.0 | hyperparams + ckpts |
| LibriSpeech test-clean (OpenSLR 12) | `data/libri/` | `test-clean.tar.gz` | CC BY 4.0 | 40 speakers |

Note: the brief's "~624 KB ONNX" is the graph file only. The weights live in the `.onnx.data` sidecar, and both files are needed.

## 2. Pinned ECAPA / TSE I/O contract (GATE A)

All paths are relative to `vendor/mellonella/` @ `1745745`.

| # | Item | Finding | Evidence |
|---|---|---|---|
| 1 | ECAPA input rate | **16 kHz** mono | `training/tse/prepare_enrollment_embeddings.py:49` (`SAMPLE_RATE = 16_000`), `poc/mellonella_poc/embedding.py:17` |
| 2 | Fbank params | SpeechBrain `classifier.mods.compute_features` = `Fbank(n_mels=80)`: Hamming(400) window, n_fft 400, hop 160, win 400, `center=True` zero-pad, power 2, 80 mels, f 0–8000 Hz, `10·log10(max(1e-10, x))`, top_db 80, **no deltas** | `prepare_enrollment_embeddings.py:104,124`; `rust/mellonella-core/src/features.rs:4-8,31-45`; `rust/mellonella-core/tests/fixtures/fbank_meta.json` |
| 3 | Mean/var norm | **Sentence mean-norm, std_norm=False, INSIDE the ONNX graph** (`embedding-only` export wraps `mean_var_norm → embedding_model`). No normalisation outside. | `scripts/export_ecapa_onnx.py:16-19,185`; `prepare_enrollment_embeddings.py:124-126` feeds raw Fbank to the graph |
| 4 | Feature layout | **`[B, T, 80]`**: input `features`, output `embedding [B, 192]` | `scripts/export_ecapa_onnx.py:314` (`zeros(1, 100, n_mels)`), plus the ONNX graph itself (`features ['batch','frames',80]`) |
| 5 | L2-normalised? | **No. The raw ECAPA output (norm ≈ 270–300) is fed to the TSE.** Nothing normalises it: not the embedding prep, not the data loader, not the FiLM MLP (`nn.Linear` directly on cond), not the Rust/Python inference wrappers. | `prepare_enrollment_embeddings.py:126-127`; `training/tse/data.py:745-749`; `training/tse/model.py:130-138`; `rust/mellonella-core/src/tse.rs:394`; `bench/.../run_tse_dnsmos.py:131-134` |
| 6 | TSE tensors | Inputs: `audio_chunk [1,480]`, `cond_embedding [1,192]`, `state_in_0..state_in_88`. Outputs: `extracted_chunk`, `state_out_0..state_out_88`. **89 state tensors** (1 encoder overlap + 3 cumulative input-norm stats + 7×12 TCN blocks + 1 decoder overlap), all zero-initialised, `state_in_i ↔ state_out_i`. | `scripts/export_tse_onnx.py:118-119,153-154`; `rust/mellonella-core/src/tse.rs:19-35,463`; `bench/.../run_tse_dnsmos.py:80,141-150` |

**Numerical verification** (`tools/verify_ecapa_contract.py`, run on LibriSpeech `1089-134686-0000.flac`, 10.44 s):
- Brief's `Fbank(n_mels=80)` vs mellonella's committed SpeechBrain parity fixture: max |diff| = 8.3e-4 (values up to 46.1, so float noise).
- `Fbank(n_mels=80)` vs `spkrec-ecapa-voxceleb` `compute_features`: max |diff| = 0.0 (identical).
- SpeechBrain `mean_var_norm`: `norm_type=sentence`, `std_norm=False`.
- ECAPA ONNX embedding vs SpeechBrain `encode_batch`: **cos = 1.000000**, max |diff| = 1.5e-4 (same result with or without the extra external mean-norm, which is idempotent).

**Change made to `fbank_80()`:** I removed the external sentence mean-norm, because mellonella's graph already does it (item 3). `mean_norm` is kept in the signature but ignored, so `--no-mean-norm` is now a no-op. Measured impact: none (cos 1.000000 either way). It now matches mellonella exactly.

**Auto-wiring check (Task 3):** the inspection run couldn't happen without the TSE file. On paper, the script's wiring resolves correctly for these names: `state_in_i` pairs to `state_out_i` via the `("_in","_out")` swap, and `extracted_chunk` is the only unpaired output. One risk: the `emb_in` and `audio_in` auto-pick go by shape (192 / 480), and if any of the 89 state tensors also has a 192- or 480-sized dimension, the pick falls back to name hints. If that happens, pass `--emb-in cond_embedding --audio-in audio_chunk --audio-out extracted_chunk`.

**GATE A: PASS.** All 6 items are pinned from code, and items 1–5 are verified numerically against the real ECAPA ONNX. Item 6 is pinned from the export and inference code only; it isn't verified against the actual graph because the file can't be downloaded.

## 3. Results table: pair × condition × voiceprint

**NOT MEASURED: TSE model unavailable.** The inputs are ready:

| Pair | Target (enrol / target clip) | Interferer |
|---|---|---|
| FF | spk 121 (F): `121-121726-0000` 8.46 s / `121-121726-0003` 6.75 s | spk 237 (F) `237-126133-0000` 13.29 s |
| MM | spk 61 (M): `61-70968-0000` 4.91 s / `61-70968-0010` 8.29 s | spk 260 (M) `260-123286-0002` 9.98 s |
| FM | spk 237 (F): `237-126133-0000` 13.29 s / `237-126133-0002` 8.92 s | spk 61 (M) `61-70970-0004` 10.52 s |
| MF | spk 260 (M): `260-123286-0000` 7.04 s / `260-123286-0002` 9.98 s | spk 121 (F) `121-123852-0000` 17.70 s |
| mine | `data/mine/` is **empty**: recordings not supplied yet | |

ECAPA half of the pipeline, measured (raw voiceprints, cosine similarity):

| Pair | ‖enrol‖ | cos(enrol, target clip, same speaker) | cos(enrol, interferer) |
|---|---|---|---|
| FF | 296.4 | 0.705 | 0.113 |
| MM | 293.2 | 0.852 | 0.176 |
| FM | 270.5 | 0.856 | 0.163 |
| MF | 302.0 | 0.776 | 0.086 |

So the voiceprint side clearly separates speakers, including the same-gender pairs.

## 4. Laptop chunk timing

**NOT MEASURED** (needs the TSE graph). CPU: AMD Ryzen 9 8945HS.

## 5. OboeTester round-trip latency

**NOT MEASURED.** `adb` is installed (`%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe`, not on PATH), but `adb devices` listed no devices.

## 6. Raw vs L2 voiceprint

**Not measured empirically**, but the code settles it: **raw**. Training conditioned the FiLM MLP on raw ECAPA vectors with norm ≈ 270–300 (§2 item 5). An L2-normalised vector is about 290× smaller than anything the model saw in training. The app must feed the **raw** embedding.

## 7. GATE verdicts

- **GATE A (contract pinned): PASS.**
- **GATE B (≥ 6 dB, clean enrolment, 0 dB): NOT MEASURED.** Blocked: TSE weights not downloadable.
- **GATE C (≥ 3 dB, enrol from mixture): NOT MEASURED.** Same blocker.
- **GATE D (laptop p95 ≤ 2.5 ms): NOT MEASURED.** Same blocker.

**Evidence from mellonella's own repo about the v3 checkpoint.** These are the author's numbers, not mine; I could not reproduce them.

`bench/mellonella_bench/runners/tse_dnsmos_in_distribution_v3.json`: VCTK p228 target / p244 interferer, DEMAND noise, i.e. **in-distribution**. The segments are **1 s long** (fresh state per segment), the cond is the mean of 4 enrolment utterances, n = 4 per scenario:

| Scenario | Input SI-SDR (per utt) | Output SI-SDR (per utt) | Median improvement |
|---|---|---|---|
| A: clean target alone | ≈ +140 (identity) | 13.3, 16.1, 17.9, 10.2 | n/a (the model degrades clean speech to ~14 dB) |
| B: target + noise 10 dB | 10.0 ×4 | 11.0, 15.9, 17.3, 11.8 | **+3.88 dB** |
| **C: target + interferer 0 dB** | 0.2, −0.1, −0.0, 0.1 | **−4.4, −0.0, +14.6, −0.2** | **−0.14 dB** |
| D: target + interferer + noise 5 dB | 2.2, 2.1, 1.8, 2.2 | −1.4, 4.6, 13.3, 3.7 | **+2.04 dB** |

Scenario C is exactly MuteIRL's case, and the author's own in-distribution median is about 0 dB, with only 1 of 4 utterances showing real extraction. Caveat: 1-s segments from a zero state are harsh on a model with cumulative input-norm, so longer streams may do better. Still, this is well short of the Gate B bar, and it points the opposite way from the "+8.55 dB" figure in the brief.

The often-quoted −45 dB cross-corpus result (`docs/decisions.md:1151-1199`) does **not** apply to v3. Per the JSON's own note, it was measured on the v1 export, which was effectively randomly initialised (EMA bug, PR #151).

## 8. Things in mellonella that contradict or extend Section 3 of the brief

1. **The TSE repo is not public** (401) as of 2026-12-13, so its CC BY 4.0 licence can't be re-confirmed from the card.
2. **Two files, not one:** `tse_prod_48k.onnx` plus the `.onnx.data` weights sidecar (`hf_fetch.rs:44`).
3. **Possible train/deploy mismatch in conditioning:** the training loader looks up the cond embedding **by the target utterance's own id** (`training/tse/data.py:745-749`). The model may have learned from the voiceprint of the exact clip it extracts, never from a separate enrolment clip. The author lists "training-time cond/utterance leakage" as a candidate failure cause (`docs/decisions.md:1187`). MuteIRL's deployment (enrol on one stretch, extract later speech) is exactly the untrained case.
4. **Author's own in-distribution v3 benchmark** shows ≈ 0 dB median improvement for 1 target + 1 interferer at 0 dB (§7), and the author keeps TSE default-OFF in their own pipeline "until a checkpoint passes cross-corpus scenario evaluation" (`docs/decisions.md:1192-1196`; that decision was written after the v1 eval, and no later entry lifts it).
5. **Digital silence produces NaN:** the cumulative-LN epsilon (1e-8) NaNs on all-zero chunks (`docs/decisions.md:1182`). Mellonella adds 1e-6 RMS dither (`run_tse_dnsmos.py:84`). `muteirl_feasibility.py` does not; the Android app must add dither (or guard zeros) before inference.
6. **L2 vs raw is not ambiguous:** the code feeds raw (§6).
7. Mean-norm is inside the ECAPA graph, so the app's Kotlin/C++ fbank must **not** mean-normalise. This is consistent with the brief, which only said it was undocumented.

## 9. Caveats

- LibriSpeech is 16 kHz, so after 48 kHz upsampling there's no content above 8 kHz (band-limited vs VCTK 48 kHz training).
- No reverb in any public test (neither mine nor the author's).
- Laptop ≠ phone; no timing was measured anyway.
- The author's benchmark uses n = 4 utterances, 1 speaker pair and 1-s segments, so it's a small sample.

## 10. What to listen to first

Nothing to listen to yet: no TSE output exists. Once the model is available:
`results\FF_clean_0dB\` and `results\MM_clean_0dB\` (expected worst), `results\FM_clean_0dB\` (expected best), then `results\mine_overlap_real\overlap_real_isolated.wav`.

## 11. How to resume (if you obtain `tse_prod_48k.onnx` + `.onnx.data`)

Put both files in `feasibility\models\tse-conv-tasnet-48k\`, then from `feasibility\`:

```powershell
.venv\Scripts\python.exe -I muteirl_feasibility.py --inspect-only --ecapa models\ecapa-tdnn-onnx\ecapa_tdnn.onnx --tse models\tse-conv-tasnet-48k\tse_prod_48k.onnx
.venv\Scripts\python.exe -I tools\run_matrix.py --tse models\tse-conv-tasnet-48k\tse_prod_48k.onnx
```

`run_matrix.py` runs all 4 LibriSpeech pairs (plus `data\mine` if `enroll/target/interf.wav` exist) × {clean 0 dB, enrol-from-mix 4 s, clean −5 dB} into `results\<pair>_<cond>\log.txt`, and isolates `overlap_real.wav` if present. It is syntax-checked but has **not** been executed end-to-end, because it needs the model.

## Files

- `muteirl_feasibility.py`: brief's script, verbatim except `fbank_80()` (§2)
- `tools/verify_ecapa_contract.py`: ECAPA parity check (§2)
- `tools/prep_libri.py`: builds `data/pairs/{FF,MM,FM,MF}/` + `manifest.json`
- `tools/run_matrix.py`: Task 5 runner
- `vendor/mellonella/`: cloned source (read-only reference)
