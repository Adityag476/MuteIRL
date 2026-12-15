#!/usr/bin/env python3
"""Follow-up to the target-absent test: what happens when the target STOPS talking mid-stream?

Clean voice sample (loudest 3 s of enroll.wav), int8, 40 ms pushes, one continuous stream per scenario:
  A overlap->alone : [target.wav + interf.wav at 0 dB] then [interf_enroll.wav alone, at the interferer's in-mix level]
  B turns          : [target.wav alone] then [interf_enroll.wav alone, same level as the target]
interf_enroll.wav is not used by the clean sample, so all of it is unseen audio.
Reported: output/input RMS (dB) over the interferer-only tail, skipping its first 1 s; and for B the SI-SDR of the
target-alone part (does the target survive). Outputs: results_voxlock8/<pair>_turns_{A,B}/.

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\voxlock_turns.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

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
rows = []
for d in sorted(p for p in (HERE / "data/pairs8").iterdir() if p.is_dir()):
    tgt0, inf0 = load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR)
    tail0 = load_mono(str(d / "interf_enroll.wav"), SR)
    sample = fit_sample(load_mono(str(d / "enroll.wav"), SR))
    mix, tgt = make_mix(tgt0, inf0, 0.0)
    inf = mix - tgt
    r = {"pair": d.name}
    # A: overlap then interferer alone
    tail = tail0 * rms(inf) / rms(tail0)
    x = np.concatenate([mix, tail]).astype(np.float32)
    y, _ = run_stream(vl.stream(sample), x)
    n = len(mix)
    r["A_overlap_impr_db"] = si_sdr(y[:n], tgt) - si_sdr(mix, tgt)
    r["A_tail_drop_db"] = db(rms(y[n + SR:]) / rms(x[n + SR:]))
    r["A_tail_copy_sisdr_db"] = si_sdr(y[n + SR:], x[n + SR:])
    o = HERE / "results_voxlock8" / f"{d.name}_turns_A"; o.mkdir(parents=True, exist_ok=True)
    sf.write(o / "input.wav", x, SR); sf.write(o / "output.wav", y, SR)
    # B: clean turns
    t = tgt0 * 0.1 / rms(tgt0)
    tail = tail0 * rms(t) / rms(tail0)
    x = np.concatenate([t, tail]).astype(np.float32)
    y, _ = run_stream(vl.stream(sample), x)
    n = len(t)
    r["B_target_part_sisdr_db"] = si_sdr(y[:n], t)
    r["B_target_part_gain_db"] = db(rms(y[:n]) / rms(t))
    r["B_tail_drop_db"] = db(rms(y[n + SR:]) / rms(x[n + SR:]))
    r["B_tail_copy_sisdr_db"] = si_sdr(y[n + SR:], x[n + SR:])
    o = HERE / "results_voxlock8" / f"{d.name}_turns_B"; o.mkdir(parents=True, exist_ok=True)
    sf.write(o / "input.wav", x, SR); sf.write(o / "output.wav", y, SR)
    rows.append(r)
    print(f"{d.name}: A overlap impr {r['A_overlap_impr_db']:+6.2f} | A tail drop {r['A_tail_drop_db']:+7.2f} dB "
          f"(copy {r['A_tail_copy_sisdr_db']:+6.2f}) | B target {r['B_target_part_sisdr_db']:+6.2f} dB "
          f"gain {r['B_target_part_gain_db']:+5.2f} | B tail drop {r['B_tail_drop_db']:+7.2f} dB "
          f"(copy {r['B_tail_copy_sisdr_db']:+6.2f})", flush=True)

for k in ("A_tail_drop_db", "B_tail_drop_db", "B_target_part_sisdr_db"):
    print(f"median {k}: {np.median([r[k] for r in rows]):+.2f}")
(HERE / "results_voxlock8/turns.json").write_text(json.dumps(rows, indent=2))
