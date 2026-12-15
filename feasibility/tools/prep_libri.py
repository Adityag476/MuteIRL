#!/usr/bin/env python3
"""Build the 4 LibriSpeech test-clean pairs (F+F, M+M, F+M, M+F) as 16 kHz WAV.

Usage: python -I tools/prep_libri.py <LibriSpeech_dir> <out_dir>
Deterministic: speakers sorted by id, utterances sorted by name.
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
    res = []
    for flac in sorted((tc / spk).rglob("*.flac")):
        info = sf.info(flac)
        res.append((flac, info.frames / info.samplerate))
    return res


def pick_speaker_set(g):
    chosen = []
    for spk in sorted(gender, key=int):
        if gender[spk] != g:
            continue
        u = utts(spk)
        enroll = next((p for p, d in u if d >= 4.0), None)
        target = next((p for p, d in u if 6.0 <= d <= 10.0 and p != enroll), None)
        if enroll and target:
            chosen.append({"spk": spk, "gender": g, "utts": u, "enroll": enroll, "target": target})
        if len(chosen) == 2:
            return chosen
    raise SystemExit(f"not enough {g} speakers")


F1, F2 = pick_speaker_set("F")
M1, M2 = pick_speaker_set("M")
pairs = {"FF": (F1, F2), "MM": (M1, M2), "FM": (F2, M1), "MF": (M2, F1)}

manifest = {}
for name, (t, i) in pairs.items():
    tdur = sf.info(t["target"]).duration
    interf = next(p for p, d in i["utts"] if d >= tdur)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {"target_speaker": f"{t['spk']} ({t['gender']})", "interf_speaker": f"{i['spk']} ({i['gender']})"}
    for role, src in (("enroll", t["enroll"]), ("target", t["target"]), ("interf", interf)):
        x, sr = sf.read(src, dtype="float32")
        sf.write(d / f"{role}.wav", x, sr)
        rec[role] = f"{src.name} ({len(x) / sr:.2f}s @ {sr} Hz)"
    manifest[name] = rec
    print(name, json.dumps(rec))
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
