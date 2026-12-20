# MuteIRL — iQOO Open Innovation Submission

Ready-to-paste submission fields with verified numbers from `feasibility/VOXLOCK_RESULTS.md` and `feasibility/RESULTS.md`.

---

## Project Name
**MuteIRL**

## Track
**Open Innovation**

## One-Line Pitch
A "Solo" button for real-life conversations: tap someone's face on your phone, lock onto their voice in 3 seconds, and hear only them in your wired earphones—100% on-device.

---

## The Problem
Active noise-cancelling (ANC) headphones block steady noise like traffic or fans, but let nearby human voices straight through. In cafés, classrooms, coworking spaces, and crowded halls, competing conversations force people to strain or repeatedly ask others to repeat themselves. Cloud AI cannot fix live conversation: network latency ruins natural flow, and streaming strangers' speech to remote servers violates privacy.

## Who Has This Problem
- **Students & remote workers** trying to follow one speaker in noisy cafés, lecture halls, and open offices.
- **Everyday listeners in crowded social spaces** dealing with the "cocktail party problem" and listening fatigue when multiple people talk at once.
- *(Conversation-focus utility, not a medical or hearing-aid device.)*

## What the App Does (`Look → Lock → Listen`)
1. **Look:** Point the phone camera at the person you want to hear (~1–2 m away) and tap their face.
2. **Lock (~3 s):** The app watches their lips and records a 3-second voice sample *only* while they speak and other visible faces are quiet, then plays a quick preview ("Is this them? Yes / Retake").
3. **Listen:** The camera switches off. An on-device model isolates the locked voice and suppresses surrounding speakers live into wired earphones. The lock tracks the voice rather than the camera, so the phone can lie flat on the table.

## What the Phone Does (Camera, Voice, Sensors, On-Device AI)
- **Camera:** Used *only* during the 3-second Lock step to detect faces and track lip activity so the enrollment clip captures the target speaker cleanly without cross-talk; turns off immediately once locked.
- **Voice / Audio Hardware:** Built-in phone microphone records room audio at 48 kHz via Android **Oboe** low-latency native audio (resampled to 16 kHz with inference off the audio thread) and outputs isolated speech to **wired earphones**.
- **Sensors:** Requires no extra wearable sensors or custom earbuds—once enrolled, isolation is purely acoustic, so phone orientation on a table does not break the lock.
- **On-Device AI (100% Local, Zero Cloud):**
  - **Vision Lip Gating:** Filters enrollment audio to moments when only the tapped face's lips are moving, preventing wrong-speaker locks.
  - **Target Speaker Extraction (`VoxLock` int8, ~74 MiB / 27M params via `sherpa-onnx`):** Streaming neural extractor processing 40 ms audio chunks locally on CPU (`provider = "cpu"`; Snapdragon QNN/NNAPI NPU benchmarking planned next).
  - **Identity Guard (`ECAPA-TDNN` ONNX):** Continuously verifies that extracted audio still matches the locked voiceprint (1.5 s window, 0.5 s hop, 3-window median hysteresis `0.21` / `0.26`) and fades out if the target stops talking and another voice leaks through.

---

## Verified Feasibility Evidence (Laptop Baseline, 8 Speaker Pairs)
- **+12.90 dB median SI-SDR improvement** across 8 distinct speaker pairs (16 speakers) talking simultaneously at equal 0 dB volume (+15.06 dB cross-gender, +9.40 dB same-gender).
- **8/8 correct speaker locks** even with background talk in the enrollment sample (+5 dB and +10 dB SNR); identified the failure boundary at 0 dB (6/8) and designed lip-gated enrollment to stay above it.
- **Turn-taking & leak control:** Interferer muted by **−47.41 dB** median after overlap (8/8) and **−47.25 dB** in clean turn-taking (6/8); offline ECAPA guard achieved **0.0% false mutes** and caught 91.8% of wrong-voice windows (~2.5 s window).
- **Android runtime parity & speed:** `sherpa-onnx` matches the reference Python package at **+45.73 to +52.59 dB** SI-SDR (+55.5 dB vs golden reference). Laptop CPU baseline runs 40 ms chunks at **20.37 ms** p50 (**0.51× real-time**); estimated pipeline latency is **~84 ms + device audio round-trip**.

## Verified Android Prototype Status (Round 2)
- **Built APK (`MuteIRL-round2-arm64.apk`):** Complete Kotlin + C++ Oboe + `sherpa-onnx` + ECAPA-TDNN + CameraX/ML Kit app with offline bundled models and `4/4` passing JVM unit tests.
- **Android 16 Verification (`Medium_Phone_API_36.1` emulator):** Oboe AAudio 48 kHz (`ovf=0`, `und=0`, ~36 ms burst I/O); VoxLock golden parity **53.18 / 53.64 / 53.08 dB** (1T/2T/4T, PASS ≥ 30 dB); ECAPA Guard C++ Fbank80 + ONNX **`cos(target) = 0.685` vs `cos(interferer) = 0.032`**. *(Emulator CPU RTF 1.28–1.65× is virtualized x86_64; physical Snapdragon phone timing & real-room tuning come next.)*

## Open-Source Components
All Apache-2.0 licensed: **VoxLock** (`arbazsiddiqui/voxlock`), **ECAPA-TDNN ONNX** (`penta2himajin/ecapa-tdnn-onnx`), **sherpa-onnx** (`k2-fsa/sherpa-onnx`), and **Oboe**.
