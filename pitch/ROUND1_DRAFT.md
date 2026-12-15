# MuteIRL: Round 1 draft (v2)

Status: draft, to be fitted to the portal's fields and limits. `[brackets]` = fill in.
Every number traces to `feasibility/VOXLOCK_RESULTS.md` or `feasibility/RESULTS.md` (see the appendix). Nothing was measured on a phone or in a real room yet.

---

## A. Main submission (~600 words)

**MuteIRL: a "Solo" button for real-life conversations**

Point your phone at one person in a noisy room, tap their face, and after a 3-second lock you hear only their voice in your wired earphones. Everything runs on the phone.

**Track:** [Open Innovation / Productivity]

**The problem**
Noise-cancelling headphones remove steady noise like traffic, but not other people talking. In cafés, classrooms and open offices, people keep asking others to repeat themselves. The cloud can't fix this live: networks add delay, and streaming strangers' conversations to a server is a privacy problem.

**How it works: Look → Lock → Listen**
1. **Look.** Point the camera at the person (about 1–2 m away) and tap their face.
2. **Lock (about 3 s).** The app watches that face's lips and keeps only audio recorded while they talk and no other visible face does, building a 3-second voice sample. A short preview asks: "Is this them? Yes / Retake."
3. **Listen.** The camera switches off. An on-device model keeps the locked voice and removes the others, live, into wired earphones. The lock follows the voice, not the camera, so the phone can lie on the table.

**What's new**
*Look Once to Hear* (UW, CHI 2024) showed look-to-enroll hearing on custom headphones. MuteIRL brings it to an ordinary phone with open Apache-2.0 components (VoxLock, a SpeechBrain ECAPA speaker model, sherpa-onnx). Our contribution is the system around them:
- **Lip-gated lock with a quality check.** Our tests show the target must dominate those 3 seconds, so the app records only while the tapped face talks, rejects short samples, and asks you to confirm.
- **Identity guard.** The app keeps checking that the output voice still matches the locked person, and fades out if not. Designed; a first offline check looks promising; thresholds get tuned on real recordings.
- **Low-latency Android audio.** Native Oboe audio at 48 kHz with our own resampling to the model's 16 kHz, built-in-mic routing, inference off the audio thread.

**Evidence so far** (laptop, public speech recordings)
- With 16 different speakers talking over each other at equal volume, the chosen voice came out **about 13 dB cleaner** (median of 8 voice pairs), a clearly audible difference.
- The lock worked in **8 of 8** pairs even with background talk in the sample, as long as the target was the dominant voice. We measured where it breaks (equal-volume samples: 2 of 8 locked onto the wrong person) and designed the lock step around that.
- The Android runtime we use reproduces the model's output almost exactly, and on a laptop CPU the model runs about twice as fast as real time. Phone benchmarks, including the Snapdragon NPU, are Day 1 of the build.

**Known limits**
- Same-gender voices separate less cleanly; when the target stops talking, the other voice leaked in 2 of 8 test pairs (the identity guard's job).
- Expected delay ≈ 85 ms plus the phone's own audio delay (measured Day 1).
- Tested on clean recorded speech only so far; real-room tests come next.
- A conversation-focus tool, not a medical or hearing device.

**Build plan (Dec 16–20)**
- **Day 1:** on-phone benchmarks: audio round-trip delay, model speed on CPU (int8 / int8-full, 40/80 ms chunks) and on the **Snapdragon NPU path**; check the Android output against our saved reference outputs.
- **Day 2:** live audio path: Oboe at 48 kHz ↔ 16 kHz resampling ↔ sherpa-onnx, built-in-mic routing, Bypass/Focus toggle.
- **Day 3:** camera tap-to-lock, lip gating, sample checks, Confirm/Retake, sample deletion.
- **Day 4–5:** identity guard, A/B "Record & Compare" screen, real-room testing, demo video and APK.

**Privacy**
No cloud. The camera runs only during the lock. The voice sample is saved privately, used once, then deleted (planned upgrade: keep it in memory only).

**Team:** [names, roles, one line each]

---

## B. Technical appendix (for Q&A or a deck slide)

**Test conditions:** Windows 11 laptop, AMD Ryzen 9 8945HS, onnxruntime 1.32.0, voxlock 1.3.1 (int8, ~74 MB, 27M parameters, 16 kHz, 40 ms pushes, 2 threads), sherpa-onnx 2.0.4. LibriSpeech test-clean: 8 pairs from 16 distinct speakers (2 each F+F, M+M, F+M, M+F), dry close-mic read speech, mixed at 0 dB. Voice-sample utterances differ from test utterances (same recording session). The author states test-clean speakers were not used in VoxLock's training (`demo/voxlock-demo.js:16`); there's no file-level proof.

| Claim in main text | Measured value |
|---|---|
| ~13 dB cleaner | Median SI-SDR improvement **+12.90 dB** (range +7.49 to +15.97); cross-gender +15.06, same-gender +9.40 |
| Lock 8/8 with background talk | Voice sample with an interferer at +10 dB: median +13.33 dB, 8/8 correct; +5 dB: +13.29 dB, 8/8; 0 dB: +7.57 dB, **6/8** correct |
| Target stops → other voice usually muted | After overlap: interferer muted by a median **−47.4 dB**, 8/8. Clean turn-taking: target kept (median 31.7 dB SI-SDR), interferer muted in **6/8** (−45 to −50 dB); FF1 −2.3 dB, MM1 +0.2 dB (leak) |
| Target never heard | Interferer alone from the start: median −24.1 dB, but full pass-through in 1/8 pairs with a clean sample. Warming the stream with the sample did **not** fix it |
| Identity guard "promising" | ECAPA on VoxLock *output*, 1.5 s windows, median of 3 (~2.5 s): threshold 0.21 → 0% false mutes, 8.2% of wrong-voice windows missed (threshold tuned on the same data: optimistic). Unsmoothed, target output median 0.54 vs wrong voice 0.12, with overlap. (Clean-speech margins on 4 pairs were 0.71–0.86 vs 0.09–0.18, a much wider gap than on real output) |
| Android runtime reproduces output | sherpa-onnx vs the Python package: 45.7–52.6 dB SI-SDR (4 pairs); 55.5 dB vs our golden reference (`golden/FM1_int8`, 89 files) |
| ~2× faster than real time (laptop) | `chunk` graph, int8, 2 threads: 40 ms chunks p50 20.4 ms / p95 32.2 ms (RTF 0.51 / 0.80); 80 ms chunks p50 30.3 / p95 47.5 ms (RTF 0.38 / 0.59). int8-full gives no gain on x86 |
| ~85 ms + phone audio delay | 24 ms model delay (measured hold-back) + 40 ms chunk + ~20 ms compute (laptop p50) + Android round trip (**not measured**). With 80 ms chunks: ~134 ms + round trip |

**Identity guard design** (to be built and tuned on Day 4–5):
- Compute ECAPA on the model's output **before** the fade, so a muted output can still be recognised and unmuted when the target speaks again.
- Run it only on speech windows (an energy/VAD gate); pauses would otherwise look like "wrong speaker".
- Smooth over ~2.5 s with hysteresis (separate mute and unmute thresholds). Starting threshold from the offline check: 0.21 on the 3-window median; retune on real recordings, including the saved failure cases `MM1_turns_B` and `FF1_turns_B`.

**Licences:** VoxLock code and weights Apache-2.0 (fine-tuned from REAL-TSE, Apache-2.0, per its `NOTICE`); ECAPA ONNX (`penta2himajin/ecapa-tdnn-onnx`) Apache-2.0; sherpa-onnx Apache-2.0. No non-commercial components.
