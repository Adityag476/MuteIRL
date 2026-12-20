# MuteIRL — 60 to 120 Second Team Video Script (Target: ~90 seconds)

> **Recording tip:** Shoot horizontal (16:9), quiet room, phone at eye level, one take per section (or one continuous take). Upload to Google Drive or YouTube (Unlisted) and set sharing to **"Anyone with the link can view"**.

---

## 0:00 – 0:15 | Hook & Problem (15 s)
*(Camera on speaker(s) — natural energy, hold up phone + wired earphones)*

> "Hi, we're **[Team Name]**, and we built **MuteIRL** — a 'Solo' button for real-life conversations.
> Active noise-cancelling headphones block traffic and AC hum, not the person talking right next to you. In cafés, classrooms, and coworking spaces, nearby voices bleed straight through — and cloud AI can't fix live conversation without adding lag and sending bystanders' speech to a server."

## 0:15 – 0:35 | Solution: `Look → Lock → Listen` (20 s)
*(Hold phone toward camera or show app screen)*

> "MuteIRL solves this **100% on-device** with ordinary wired earphones — no cloud, no custom hardware.
> It works in three steps: **Look, Lock, Listen.**
> 1. **Look:** Point the camera at the person you want to hear and tap their face.
> 2. **Lock:** For 3 seconds, lip-activity gating captures audio only when *they* speak and other visible faces are quiet, plays a quick preview so you confirm, and deletes the clip from disk.
> 3. **Listen:** The camera turns off immediately. On-device **VoxLock int8** isolates that voice in real time into wired earphones via low-latency Android **Oboe** audio, while an **ECAPA-TDNN** identity guard auto-mutes if the wrong voice ever leaks through."

## 0:35 – 0:55 | What We Built & Verified (20 s)
*(Briefly show laptop charts / app screen / repo)*

> "We didn't just pitch slides — we benchmarked **and** built the Android app.
> - Across 8 distinct speaker pairs (16 speakers) mixed at equal 0 dB volume, VoxLock improved target speech clarity by **+12.90 dB median SI-SDR**.
> - We proved lip gating matters: noisy enrollment locked **8/8** at +5 dB SNR, while 0 dB overlap caused wrong-speaker locks in 2/8 pairs.
> - Our native Kotlin + C++ Oboe + `sherpa-onnx` Android APK runs **real-time on a Samsung Galaxy S23 FE CPU** — **32.8 ms median / 33.6 ms p95** on 40 ms chunks (~103 ms mouth-to-ear), **4 ms Oboe bursts**, **0 underruns**, **53.5 dB golden parity**, and 4/4 passing unit tests.

## 0:55 – 1:15 | Team Intro (20 s)
*(Each teammate says 1 crisp sentence; if solo, list what you owned)*

> - "**[Name 1]:** I worked on **[e.g., Android Oboe audio engine, JNI integration, and CameraX lip gating]**."
> - "**[Name 2]:** I handled **[e.g., ML benchmarking, golden-vector parity checks, and ECAPA identity guard evaluation]**."
> *(Solo version: "I'm [Name], and I built the full stack end-to-end — from the VoxLock/ECAPA feasibility benchmarks and golden-vector checks to the native C++ Oboe and Kotlin Android app.")*

## 1:15 – 1:30 | What's Next & Close (15 s)
*(Confident close, smile)*

> "Next, we're tuning our lip-gating and guard thresholds on live café and lecture-hall recordings and benchmarking Snapdragon NPU acceleration alongside CPU.
> MuteIRL turns your phone into a private, zero-cloud focus tool for everyday conversations. Check out the APK, live demo video, pitch deck, and repo — thanks for watching!"

---

## Pre-Upload Checklist
- [ ] Duration is strictly between **60 s and 120 s** (~90 s ideal).
- [ ] Clear audio (no background music drowning voices).
- [ ] Privacy/sharing set to **"Anyone with the link can view"**.
- [ ] Names and roles filled in accurately (zero fabricated claims).
