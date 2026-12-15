#!/usr/bin/env python3
"""Build 8 LibriSpeech test-clean pairs (2 each FF/MM/FM/MF) from 16 DISTINCT speakers (8 F, 8 M), 16 kHz WAV.

Per pair (target speaker T, interferer speaker I), four different utterances:
  enroll.wav         T, >= 3.5 s  -> the voice sample (alone, or mixed with interf_enroll.wav)
  target.wav         T, 6-10 s    -> test reference
  interf.wav         I, >= len(target.wav) -> test interferer
  interf_enroll.wav  I, >= 3.5 s, a different utterance from interf.wav -> interference inside the voice sample
So nothing used for enrolment ever appears in the scored test audio.

Usage: python -I tools/prep_libri8.py <LibriSpeech_dir> <out_dir>
Deterministic: speakers sorted by numeric id, utterances sorted by name.
"""
import json
import sys
from pathlib import Path

import soundfile as sf

root, out = Path(sys.argv[1]), Path(sys.argv[2])
tc = root / "test-clean"
present = {p.name for p in tc.iterdir() if p.is_dir()}
gender = {}
for line in (root / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
    if line.startswith(";"):
        continue
    f = [x.strip() for x in line.split("|")]
    if len(f) >= 3 and f[0] in present and f[2] == "test-clean":
        gender[f[0]] = f[1]


def utts(spk):
    return [(p, sf.info(p).duration) for p in sorted((tc / spk).rglob("*.flac"))]


def usable(g):
    """Speakers with an enroll (>=3.5 s), a target (6-10 s), and two more >= 3.5 s utterances (for interferer roles)."""
    res = []
    for spk in sorted((s for s in gender if gender[s] == g), key=int):
        u = utts(spk)
        if sum(d >= 3.5 for _, d in u) >= 4 and any(6 <= d <= 10 for _, d in u):
            res.append(spk)
    return res


F, M = usable("F")[:8], usable("M")[:8]
assert len(F) == 8 and len(M) == 8, (len(F), len(M))
plan = {"FF1": (F[0], F[1]), "FF2": (F[2], F[3]), "MM1": (M[0], M[1]), "MM2": (M[2], M[3]),
        "FM1": (F[4], M[4]), "FM2": (F[5], M[5]), "MF1": (M[6], F[6]), "MF2": (M[7], F[7])}

manifest = {}
for name, (t, i) in plan.items():
    tu, iu = utts(t), utts(i)
    target = next(p for p, d in tu if 6 <= d <= 10)
    enroll = next(p for p, d in tu if d >= 3.5 and p != target)
    tdur = sf.info(target).duration
    interf = next((p for p, d in iu if d >= tdur), max(iu, key=lambda x: x[1])[0])
    interf_enroll = next(p for p, d in iu if d >= 3.5 and p != interf)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {"target_speaker": f"{t} ({gender[t]})", "interf_speaker": f"{i} ({gender[i]})"}
    for role, src in (("enroll", enroll), ("target", target), ("interf", interf), ("interf_enroll", interf_enroll)):
        x, sr = sf.read(src, dtype="float32")
        sf.write(d / f"{role}.wav", x, sr)
        rec[role] = f"{src.stem} ({len(x) / sr:.2f}s)"
    manifest[name] = rec
    print(name, json.dumps(rec))
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
