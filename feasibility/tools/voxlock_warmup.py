#!/usr/bin/env python3
"""Does warming the stream with the voice sample fix the target-absent pass-through?

In the app, Listen starts right after the 3 s lock, possibly while the target is silent. Run-2 item 3 showed a
stream that has never heard the target can pass a non-target voice straight through. Candidate mitigation (the
same idea as voxlock's own LiveStream warm-up, core.py:178-180): push the 3 s sample through the stream first and
discard that output. Clean sample, int8, 40 ms pushes, 8 pairs; with vs without warm-up:
  absent : interf.wav alone (target never present)  -> output/input RMS in dB (lower = better muted)
  turnsB : target.wav alone then interf_enroll.wav alone -> tail RMS drop from 1 s after the switch
  mix    : target+interf at 0 dB -> SI-SDR improvement (check that warm-up does not hurt)

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\voxlock_warmup.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tools"))
from muteirl_feasibility import load_mono, si_sdr  # noqa: E402
from voxlock_eval import make_mix, run_stream  # noqa: E402
import voxlock  # noqa: E402
from voxlock.core import fit_sample  # noqa: E402

SR = 16000
rms = lambda x: float(np.sqrt(np.mean(np.square(x))) + 1e-12)
db = lambda r: float(20 * np.log10(r))
vl = voxlock.VoxLock(model_dir=HERE / "models/voxlock/onnx/v2", precision="int8", threads=2)


def new_stream(sample, warm):
    st = vl.stream(sample)
    if warm:
        for i in range(0, len(sample), 640):
            st.push(sample[i:i + 640])  # output discarded; only the LSTM state is kept
    return st, st.n_in - st.n_out  # samples of the warm-up still held back; they come out first


def run(sample, warm, x):
    st, held = new_stream(sample, warm)
    y, _ = run_stream(st, x)
    return y[held:held + len(x)]


rows = []
for d in sorted(p for p in (HERE / "data/pairs8").iterdir() if p.is_dir()):
    tgt0, inf0 = load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR)
    tail0 = load_mono(str(d / "interf_enroll.wav"), SR)
    sample = fit_sample(load_mono(str(d / "enroll.wav"), SR))
    mix, tgt = make_mix(tgt0, inf0, 0.0)
    inf = mix - tgt
    t = tgt0 * 0.1 / rms(tgt0)
    turns = np.concatenate([t, tail0 * rms(t) / rms(tail0)]).astype(np.float32)
    r = {"pair": d.name}
    for warm in (False, True):
        k = "warm" if warm else "cold"
        y = run(sample, warm, inf)
        r[f"absent_{k}"] = db(rms(y) / rms(inf))
        y = run(sample, warm, turns)
        n = len(t)
        r[f"turnsB_tail_{k}"] = db(rms(y[n + SR:]) / rms(turns[n + SR:]))
        y = run(sample, warm, mix)
        r[f"mix_impr_{k}"] = si_sdr(y, tgt) - si_sdr(mix, tgt)
    rows.append(r)
    print(f"{d.name}: absent cold {r['absent_cold']:+7.2f} warm {r['absent_warm']:+7.2f} | "
          f"turnsB tail cold {r['turnsB_tail_cold']:+7.2f} warm {r['turnsB_tail_warm']:+7.2f} | "
          f"mix impr cold {r['mix_impr_cold']:+6.2f} warm {r['mix_impr_warm']:+6.2f}", flush=True)
for k in ("absent_cold", "absent_warm", "turnsB_tail_cold", "turnsB_tail_warm", "mix_impr_cold", "mix_impr_warm"):
    print(f"median {k:18s} {np.median([r[k] for r in rows]):+7.2f}")
(HERE / "results_voxlock8/warmup.json").write_text(json.dumps(rows, indent=2))
