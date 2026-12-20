# MuteIRL — iQOO Builders Cup Round 2 Submission Checklist

**Deadline:** Sunday, December 20, 2026 — **23:59 IST**  
**Portal:** https://iqoobuilderscup.reskilll.com/  
**Sharing rule:** Set EVERY link to **"Anyone with the link can view"**.

---

## The 5 Required Links

| # | Required Field | Local Asset Ready | Action for Team Lead |
|---|---|---|---|
| 1 | **Prototype (APK link)** | `submission/MuteIRL-round2-arm64.apk` (228.6 MB / 218 MiB, SHA-256: `73132DD2661CB3911C115A30365E5FC3E4562608F357AE6F93646A442A7218B5`) | Upload to Google Drive (or GitHub Release asset) → set **"Anyone with the link can view"** → paste link. |
| 2 | **Demo video of it working** | `submission/MuteIRL_Round2_Demo.mp4` (~85–90 s, 1080p, H.264/AAC) | Upload to YouTube (Unlisted) or Google Drive → set **"Anyone with the link can view"** → paste link. *(Optional bonus: if you have a phone + wired earphones handy, also record a quick 30 s phone screen-clip!)* |
| 3 | **60–120 s team video** | Script ready: `submission/TEAM_VIDEO_SCRIPT.md` (~90 s) | **Record on phone (60–120 s)** following the script → upload to YouTube (Unlisted) or Google Drive → set **"Anyone with the link can view"** → paste link. |
| 4 | **Code repository** | `https://github.com/Adityag476/MuteIRL` | Pushed with Round 2 fixes, updated README, unit tests, pitch deck, and benchmark logs. Verify repo visibility is **Public** in GitHub settings. |
| 5 | **Pitch deck** | `pitch/MuteIRL_iQOO_Submission.pptx` (8 slides, editable PPTX) | Upload to Google Drive / Google Slides (or link directly from Drive) → set **"Anyone with the link can view"** → paste link. |

---

## Verified Build & Test Facts (Safe to Quote in Portal / Q&A)
- **Unit tests:** `4/4` JVM unit tests passing (`WavAndSiSdrTest`).
- **Real Phone Verification — Samsung Galaxy S23 FE (`SM-S711B`, Exynos 2200, Android 16 / API 36, CPU):**
  - Oboe AAudio full-duplex `48 kHz` (`96 fr` in / `96 fr` out, **~4.0 ms burst I/O**, `ovf=0`, `und=0`).
  - VoxLock `int8` real-time speed (`40 ms` chunks): **`2T` p50 `32.84 ms` / p95 `33.64 ms` (RTF `0.821/0.841`, est. `102.8 ms` total)** | **`4T` p50 `29.93 ms` / p95 `32.55 ms` (RTF `0.748/0.814`, est. `99.9 ms` total)**.
  - VoxLock `int8` golden parity (`FM1`): **`52.65 dB` (1T) / `53.46 dB` (2T) / `53.01 dB` (4T)** SI-SDR (**PASS ≥ 30 dB**).
  - ECAPA Guard C++ Fbank80 + ONNX: `cos(target) = 0.685` vs `cos(interferer) = 0.032` (`234.6 ms` / 1.5 s window).
- **Laptop LibriSpeech baseline (`feasibility/VOXLOCK_RESULTS.md`, 8 speaker pairs / 16 speakers):**
  - `+12.90 dB` median SI-SDR improvement at `0 dB` mix (`+15.06` cross-gender, `+9.40` same-gender).
  - `8/8` correct locks at `≥ +5 dB` enrollment SNR; `6/8` at `0 dB`.
  - Turn-taking: `−47.41 dB` after overlap (`8/8`), `−47.25 dB` clean turns (`6/8`).
  - Offline ECAPA guard: `0.0%` false mutes, `8.2%` wrong-voice windows missed at `0.21` 3-window median (~2.5 s).
  - Laptop Ryzen 9 8945HS CPU: `20.37 ms` p50 / `32.17 ms` p95 on `40 ms` chunks (`RTF 0.509 / 0.804`).
- **Honest limitations to mention if asked:** Current APK runs `provider = "cpu"` (Snapdragon QNN/NNAPI NPU EP not wired yet); physical-phone ARM64 latency and real-room 1–2 m recordings are the next milestone.
