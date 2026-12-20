# MuteIRL — iQOO Open Innovation (Round 2 Prototype)

**A "Solo" button for real-life conversations, running 100% on-device.**

Point your phone at one person in a noisy room, tap their face, and after a 3-second lock you hear only their voice in your wired earphones. No cloud servers, no external custom hardware.

---

## Round 2 Status (Working Android Prototype)
- **Android APK (`com.muteirl.app`):** Complete Kotlin + C++ Oboe + `sherpa-onnx` + ECAPA-TDNN + CameraX/ML Kit app implementing `Look → Lock → Listen`, `Quick 3s Audio Lock`, live `Focus / Bypass` toggle, 6 s A/B recorder, and built-in **Phone Lab** benchmark.
- **Phone APK Build:** `arm64-v8a` debug APK built and staged locally (`submission/MuteIRL-round2-arm64.apk`, ~218 MiB with offline models bundled; upload link shared separately on the portal).
- **Unit Tests:** `4/4` JVM unit tests passing (`WavAndSiSdrTest`: PCM16 round-trip, SI-SDR scale invariance/orthogonality, ECAPA RMS/dot math, malformed WAV guard).
- **Real Phone Verification (Samsung Galaxy S23 FE, `SM-S711B`, Exynos 2200 `s5e9925`, Android 16 / API 36, `arm64-v8a`):**
  - **Oboe AAudio Full-Duplex:** `48 kHz` mono float, in `96 fr` / out `96 fr` (**~4.0 ms burst I/O**), `ovf=0`, `und=0`.
  - **VoxLock int8 Real-Time Speed (`40 ms` chunks, CPU):**
    - `2T` (default): enroll `284.2 ms`, **`p50 = 32.84 ms` (RTF `0.821`) | `p95 = 33.64 ms` (RTF `0.841`)**, est. mouth-to-ear **`102.8 ms`**.
    - `4T`: enroll `299.5 ms`, **`p50 = 29.93 ms` (RTF `0.748`) | `p95 = 32.55 ms` (RTF `0.814`)**, est. mouth-to-ear **`99.9 ms`**.
    - `1T`: enroll `580.7 ms`, `p50 = 36.59 ms` (RTF `0.915`) | `p95 = 40.17 ms` (RTF `1.004`), est. mouth-to-ear `106.6 ms`.
  - **VoxLock int8 Golden Parity (`FM1`):** **`52.65 dB` (1T) / `53.46 dB` (2T) / `53.01 dB` (4T)** SI-SDR (**PASS**, bar ≥ 30 dB).
  - **ECAPA-TDNN Identity Guard (C++ Fbank80 + ONNX):** `cos(target) = 0.685` vs `cos(interferer) = 0.032` (`234.6 ms` per 1.5 s window, 500 ms hop).
  - *Notes:* Current runtime uses `provider = "cpu"` (Snapdragon QNN/NNAPI NPU benchmarking and real-room 1–2 m recordings remain next milestones). Debug APK triggers Android 16's 16 KB page-size compatibility dialog (dismiss with "Don't show again"); aligning native `.so` libraries is noted for release packaging.
  - Earlier Android 16 `x86_64` emulator log kept in [`submission/emulator_benchmark.txt`](submission/emulator_benchmark.txt); S23 FE raw log in [`submission/s23fe_benchmark.txt`](submission/s23fe_benchmark.txt).
- **Round 2 Fixes Shipped:**
  - Android 15/16 edge-to-edge `WindowInsets` padding so headers/buttons never overlap system bars.
  - `onStart()` / `onStop()` Oboe audio lifecycle safety when backgrounded.
  - **Phone Lab** saves/restores the active ECAPA voiceprint and restarts `LISTEN` cleanly on close.
  - ECAPA Guard waits for a full 1.5 s buffer before evaluating; A/B recorder buffers raw/isolated streams independently so push-0 holdback cannot drop raw samples; `try/catch` error surfacing for model init/enrollment/benchmarking.

---

## 1. Project Name
**MuteIRL** (Track: **Open Innovation**)

---

## 2. The Problem
Active noise-cancelling (ANC) headphones remove steady ambient noise like traffic or AC hum, but they cannot separate competing human voices. In cafés, classrooms, coworking spaces, and crowded halls, nearby chatter bleeds straight through—forcing people to strain, lean in, or repeatedly ask others to repeat themselves.

Cloud-based speech enhancement cannot fix live face-to-face conversations: network round-trips add audible lag that breaks natural conversation, and streaming bystanders' voices to a remote server creates a serious privacy violation.

---

## 3. Who Has This Problem
- **Students & remote workers** trying to focus on a lecturer, study partner, or teammate in noisy cafés, libraries, and open offices.
- **Everyday listeners in loud social spaces** experiencing the "cocktail party problem" and listening fatigue when multiple people talk at similar volume nearby.
- *(Positioned strictly as a real-time conversation-focus utility, not a medical or hearing-aid device.)*

---

## 4. What the App Does (`Look → Lock → Listen`)
1. **Look:** Point the phone camera at the person you want to hear (~1–2 m away) and tap their face on screen.
2. **Lock (~3 seconds):** The app watches that face's lip movement and captures a 3-second voice sample *only* while the tapped person is speaking and other visible faces are quiet, then plays a short confirmation ("Is this them? Yes / Retake").
3. **Listen (Live):** The camera shuts off immediately. An on-device target-speaker extraction model isolates the locked voice in real time and suppresses other speakers into wired earphones. Because the lock follows the voice rather than the camera, the phone can rest flat on the table.

---

## 5. What the Phone Uses (Camera, Voice, Sensors, On-Device AI)

| Subsystem | Role in MuteIRL |
|---|---|
| **Camera** | Active **only** during the 3-second Lock step to detect faces and track lip movement so enrollment records only the chosen speaker talking alone. Turns off as soon as the voice lock is confirmed. |
| **Voice / Audio Hardware** | Built-in phone microphone captures room audio at 48 kHz via Android **Oboe** low-latency native audio (resampled to 16 kHz off the audio thread) and plays isolated speech into **wired earphones**. |
| **Sensors** | No specialized external sensors or custom headphones required—once locked, tracking is purely acoustic, so the phone can sit stationary on a table regardless of orientation. |
| **On-Device AI (100% Local)** | 1. **Lip/Face Gating:** Vision check ensures the 3-second sample captures the target speaker cleanly (≥ +5 dB dominance).<br>2. **Streaming Target Speaker Extraction (`VoxLock` int8, ~74 MiB / 27M params via `sherpa-onnx`):** Processes 40 ms audio chunks locally on CPU (`provider = "cpu"`; Snapdragon QNN/NNAPI NPU benchmarking planned next).<br>3. **Identity Guard (`ECAPA-TDNN` ONNX):** Continuously verifies that extracted output still matches the enrolled voiceprint (1.5 s window, 0.5 s hop, 3-window median hysteresis `0.21` / `0.26`) and fades out if the target stops and another speaker leaks through. |

---

## 6. Feasibility Benchmarks (Measured on Laptop with LibriSpeech `test-clean`)
All measurements trace to [`feasibility/VOXLOCK_RESULTS.md`](feasibility/VOXLOCK_RESULTS.md) and [`feasibility/RESULTS.md`](feasibility/RESULTS.md) using 8 distinct speaker pairs (16 speakers: 2× F+F, 2× M+M, 2× F+M, 2× M+F) mixed at 0 dB equal volume, 40 ms streaming pushes, int8 quantization:

- **Voice Isolation Quality:** **+12.90 dB** median SI-SDR improvement (range +7.49 to +15.97 dB; +15.06 dB cross-gender, +9.40 dB same-gender).
- **Enrollment Robustness:** **8/8** pairs locked onto the target voice cleanly even with background speech in the 3 s sample at +5 dB and +10 dB SNR (+13.29 dB and +13.33 dB median improvement). Dropped to 6/8 at 0 dB equal-volume overlap—directly motivating our lip-gated enrollment check.
- **Turn-Taking & Identity Guard:** After overlap, interferer muted by **−47.41 dB** median (8/8). In clean turn-taking, target kept at **+31.71 dB** SI-SDR and next speaker muted **−47.25 dB** in 6/8 pairs; the ECAPA identity guard targets the 2/8 same-gender leaks (0% false mutes, 8.2% missed wrong-voice windows in offline validation at 0.21 threshold).
- **Android Runtime Parity:** `sherpa-onnx` C++/JNI runtime matches Python reference at **+45.73 to +52.59 dB** SI-SDR across 4 pairs and **+55.5 dB** against our golden test vector (`feasibility/golden/FM1_int8`).
- **Compute & Latency Baseline:** Laptop CPU (Ryzen 9 8945HS, 2 threads, int8) runs 40 ms chunks at **20.37 ms** p50 / **32.17 ms** p95 (RTF 0.509 / 0.804); 80 ms chunks at **30.32 ms** p50 (RTF 0.379). Estimated mouth-to-ear delay is **~84 ms + Android Oboe audio round-trip**.

---

## 7. Open-Source Stack & Licenses
- **VoxLock** (`arbazsiddiqui/voxlock` v1.3.1): Apache-2.0
- **ECAPA-TDNN ONNX** (`penta2himajin/ecapa-tdnn-onnx`): Apache-2.0
- **sherpa-onnx** (`k2-fsa/sherpa-onnx` 2.0.4): Apache-2.0
- **Android Audio:** Google Oboe (Apache-2.0)

---

## Building the Android App
The large binary dependencies (`*.onnx`, `*.aar`, `fbank_filterbank.bin`, `selftest/*.wav`) are excluded from git via `.gitignore`. Place the following Apache-2.0 files under `android/app/`:
- `libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar`
- `src/main/assets/voxlock/{enroll.onnx, chunk_int8.onnx}`
- `src/main/assets/ecapa/{ecapa_tdnn.onnx, fbank_filterbank.bin}`
- `src/main/assets/selftest/{sample.wav, mixture.wav, isolated.wav, target_absent_in.wav}`

Then open `android/` in Android Studio (JDK 21, Gradle 9.1+, Android SDK 35), or run with Gradle 9.x:
```powershell
gradle testDebugUnitTest assembleDebug                  # arm64-v8a phone APK
gradle -PincludeX86_64=true assembleDebug               # arm64-v8a + x86_64 emulator APK
```

---

## Repository Contents
- [`android/`](android/) — Native Kotlin + C++ Oboe + `sherpa-onnx` + ECAPA + CameraX/ML Kit Round 2 Android app
- [`pitch/MuteIRL_iQOO_Submission.pptx`](pitch/MuteIRL_iQOO_Submission.pptx) — Updated 8-slide Round 2 pitch deck with screenshots & benchmarks
- [`submission/TEAM_VIDEO_SCRIPT.md`](submission/TEAM_VIDEO_SCRIPT.md) — 90-second Round 2 team video script
- [`submission/emulator_benchmark.txt`](submission/emulator_benchmark.txt) — Raw Android 16 emulator `Phone Lab` benchmark log
- [`submission/generate_demo_video.py`](submission/generate_demo_video.py) — Script that renders the real-audio Round 2 demo video
- [`pitch/IQOO_SUBMISSION.md`](pitch/IQOO_SUBMISSION.md) — Portal submission text
- [`pitch/ROUND1_DRAFT.md`](pitch/ROUND1_DRAFT.md) — Earlier Round 1 draft and technical appendix
- [`feasibility/`](feasibility/) — Feasibility evaluation scripts, JSON benchmark outputs, and golden vector manifests
