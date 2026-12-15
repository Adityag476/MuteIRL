#!/usr/bin/env python3
"""ECAPA identity-guard margins measured on VoxLock OUTPUT (not clean speech).

Voiceprint: verified ECAPA ONNX (muteirl_feasibility.embed) on each pair's enroll.wav.
Windows: 1.5 s, hop 0.5 s, speech-gated (window RMS >= 0.1 x the file's 95th-percentile window RMS, so pauses and
muted stretches are skipped, as the guard must do).
  OK   = VoxLock output that really is the target: results_voxlock8/<pair>_clean/isolated.wav (all 8 pairs)
  BAD  = VoxLock output that is the WRONG voice (the failures found in run 2):
         MM1_clean/target_absent_out.wav, FF1_snr+10/target_absent_out.wav (pass-through, target never present)
         FM1_snr0/isolated.wav, FM2_snr0/isolated.wav (locked onto the interferer)
         FF1_turns_B, MM1_turns_B output after the switch (+1 s): the interferer leaking after the target stopped
Reports window-level cosine distributions per group and the gap between them.

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\guard_margins.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from muteirl_feasibility import embed, load_mono, open_session  # noqa: E402

SR = 16000
W, H = int(1.5 * SR), int(0.5 * SR)
R = HERE / "results_voxlock8"
ecapa = open_session(str(HERE / "models/ecapa-tdnn-onnx/ecapa_tdnn.onnx"), 1)


def vp(x):
    e = embed(ecapa, x.astype(np.float32), mean_norm=False).ravel()
    return e / np.linalg.norm(e)


def window_cos(x, ref):
    starts = list(range(0, max(1, len(x) - W + 1), H))
    r = np.array([np.sqrt(np.mean(x[s:s + W] ** 2)) for s in starts])
    gate = 0.1 * np.percentile(r, 95)
    return [float(vp(x[s:s + W]) @ ref) for s, ri in zip(starts, r) if ri >= gate]


ok, bad, per = [], [], {}
for d in sorted(p for p in (HERE / "data/pairs8").iterdir() if p.is_dir()):
    ref = vp(load_mono(str(d / "enroll.wav"), SR))
    c = window_cos(load_mono(str(R / f"{d.name}_clean/isolated.wav"), SR), ref)
    ok += c; per[f"OK  {d.name}_clean/isolated"] = c
    bad_files = {"MM1": ["MM1_clean/target_absent_out.wav"], "FF1": ["FF1_snr+10/target_absent_out.wav"],
                 "FM1": ["FM1_snr0/isolated.wav"], "FM2": ["FM2_snr0/isolated.wav"]}.get(d.name, [])
    for f in bad_files:
        c = window_cos(load_mono(str(R / f), SR), ref)
        bad += c; per[f"BAD {f}"] = c
    if d.name in ("FF1", "MM1"):
        n = len(load_mono(str(d / "target.wav"), SR))
        y = load_mono(str(R / f"{d.name}_turns_B/output.wav"), SR)[n + SR:]
        c = window_cos(y, ref)
        bad += c; per[f"BAD {d.name}_turns_B tail"] = c

for k, v in per.items():
    print(f"{k:38s} n={len(v):3d}  min {min(v):+.3f}  median {np.median(v):+.3f}  max {max(v):+.3f}")
print(f"\nOK  (target output), all windows: n={len(ok)}  min {min(ok):+.3f}  p5 {np.percentile(ok, 5):+.3f}  "
      f"median {np.median(ok):+.3f}")
print(f"BAD (wrong voice),   all windows: n={len(bad)}  max {max(bad):+.3f}  p95 {np.percentile(bad, 95):+.3f}  "
      f"median {np.median(bad):+.3f}")
print(f"gap (min OK - max BAD) = {min(ok) - max(bad):+.3f}")
(R / "guard_margins.json").write_text(json.dumps(per, indent=2))
