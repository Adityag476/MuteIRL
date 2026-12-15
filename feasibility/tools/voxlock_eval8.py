#!/usr/bin/env python3
"""Rerun on 8 pairs (data/pairs8): Gate B, a proper Gate C, and the target-absent test.

Voice-sample conditions (always exactly 3 s, so the SNR inside the sample is controlled):
  clean   loudest 3 s of enroll.wav (voxlock.core.fit_sample)
  +10/+5/0 dB  that same 3 s + the loudest 3 s of interf_enroll.wav (a DIFFERENT utterance of the same interferer
               than the one in the test mix), scaled to the given target-to-interferer RMS ratio
Test audio (never used for enrolment): target.wav + interf.wav at 0 dB, same mixing recipe as muteirl_feasibility.py.
Scored: SI-SDR of the output vs the target AND vs the interferer (whole clip and first 1 s excluded).
Target-absent: interf.wav alone (at its in-mixture level) with the same sample; output RMS drop in dB.
Also: int8-full with the clean sample (quality cost of the faster variant).
Also: data/mine/ if enroll/target/interf.wav exist (interf_enroll.wav optional; noisy samples need it).

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\voxlock_eval8.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from muteirl_feasibility import find_lag, load_mono, shift, si_sdr  # noqa: E402
from voxlock_eval import make_mix, run_stream  # noqa: E402  (40 ms pushes, same mixing recipe)
import voxlock  # noqa: E402
from voxlock.core import fit_sample  # noqa: E402

SR = 16000
MAX_LAG = int(0.4 * SR)
MODEL_DIR = HERE / "models/voxlock/onnx/v2"
OUT = HERE / "results_voxlock8"
rms = lambda x: float(np.sqrt(np.mean(np.square(x))) + 1e-12)
db = lambda r: float(20 * np.log10(r))


def noisy_sample(enroll, interf_enroll, snr):
    s_t = fit_sample(enroll)
    if snr is None:
        return s_t
    s_i = fit_sample(interf_enroll)
    s = s_t + s_i * (rms(s_t) / rms(s_i)) * 10 ** (-snr / 20)
    peak = np.max(np.abs(s))
    return (s * (0.95 / peak) if peak > 0.95 else s).astype(np.float32)


def scored(est, tgt, inf, mix):
    lag = find_lag(est, tgt, MAX_LAG)
    e, t = shift(est, tgt, lag)
    i, _ = shift(inf, tgt, lag)
    m, _ = shift(mix, tgt, lag)
    r = dict(lag_ms=lag / SR * 1000, in_db=si_sdr(m, t), out_vs_target=si_sdr(e, t), out_vs_interf=si_sdr(e, i),
             in_1s=si_sdr(m[SR:], t[SR:]), out_vs_target_1s=si_sdr(e[SR:], t[SR:]),
             out_vs_interf_1s=si_sdr(e[SR:], i[SR:]))
    r["impr_db"] = r["out_vs_target"] - r["in_db"]
    r["impr_1s_db"] = r["out_vs_target_1s"] - r["in_1s"]
    r["locked"] = "target" if r["out_vs_target"] > r["out_vs_interf"] else "interferer"
    return r


def main():
    vl = voxlock.VoxLock(model_dir=MODEL_DIR, precision="int8", threads=2)
    vl_full = voxlock.VoxLock(model_dir=MODEL_DIR, precision="int8-full", threads=2)
    pairs = sorted(p for p in (HERE / "data/pairs8").iterdir() if p.is_dir())
    mine = HERE / "data/mine"
    if all((mine / f).exists() for f in ("enroll.wav", "target.wav", "interf.wav")):
        pairs.append(mine)

    rows = []
    for d in pairs:
        tgt0, inf0 = load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR)
        enroll = load_mono(str(d / "enroll.wav"), SR)
        ie = d / "interf_enroll.wav"
        inf_enr = load_mono(str(ie), SR) if ie.exists() else None
        mix, tgt = make_mix(tgt0, inf0, 0.0)
        inf = mix - tgt
        conds = [("clean", None)] + ([("snr+10", 10.0), ("snr+5", 5.0), ("snr0", 0.0)] if inf_enr is not None else [])
        for cname, snr in conds:
            sample = noisy_sample(enroll, inf_enr, snr)
            est, _ = run_stream(vl.stream(sample), mix)
            r = dict(pair=d.name, kind=d.name[:2] if d != mine else "mine", sample=cname, model="int8",
                     **scored(est, tgt, inf, mix))
            absent, _ = run_stream(vl.stream(sample), inf)
            r["absent_drop_db"] = db(rms(absent) / rms(inf))
            r["absent_drop_1s_db"] = db(rms(absent[SR:]) / rms(inf[SR:]))
            o = OUT / f"{d.name}_{cname}"
            o.mkdir(parents=True, exist_ok=True)
            sf.write(o / "sample.wav", sample, SR); sf.write(o / "mixture.wav", mix, SR)
            sf.write(o / "isolated.wav", est, SR); sf.write(o / "target_absent_in.wav", inf, SR)
            sf.write(o / "target_absent_out.wav", absent, SR)
            rows.append(r)
            print(f"{d.name:5s} {cname:7s} impr {r['impr_db']:+6.2f} (>1s {r['impr_1s_db']:+6.2f})  "
                  f"out vs tgt {r['out_vs_target']:+6.2f}  vs inf {r['out_vs_interf']:+6.2f}  -> {r['locked']:10s}  "
                  f"absent drop {r['absent_drop_db']:+6.2f} dB (>1s {r['absent_drop_1s_db']:+6.2f})", flush=True)
        est, _ = run_stream(vl_full.stream(noisy_sample(enroll, inf_enr, None)), mix)
        r = dict(pair=d.name, kind=d.name[:2] if d != mine else "mine", sample="clean", model="int8-full",
                 **scored(est, tgt, inf, mix))
        rows.append(r)
        print(f"{d.name:5s} clean   int8-full impr {r['impr_db']:+6.2f} (>1s {r['impr_1s_db']:+6.2f})", flush=True)

    OUT.mkdir(exist_ok=True)
    (OUT / "quality8.json").write_text(json.dumps(rows, indent=2))

    print("\nMedians (int8):")
    for kinds, label in ((("FF", "MM", "FM", "MF"), "all 8"), (("FF", "MM"), "same-gender"), (("FM", "MF"), "cross-gender")):
        for c in ("clean", "snr+10", "snr+5", "snr0"):
            sel = [x for x in rows if x["model"] == "int8" and x["sample"] == c and x["kind"] in kinds]
            if sel:
                print(f"  {label:12s} {c:7s} impr {np.median([x['impr_db'] for x in sel]):+6.2f}  "
                      f">1s {np.median([x['impr_1s_db'] for x in sel]):+6.2f}  "
                      f"locked-target {sum(x['locked'] == 'target' for x in sel)}/{len(sel)}  "
                      f"absent drop {np.median([x['absent_drop_db'] for x in sel]):+6.2f} dB")
    sel = [x for x in rows if x["model"] == "int8-full"]
    print(f"  int8-full clean, all 8: impr {np.median([x['impr_db'] for x in sel]):+6.2f}")


if __name__ == "__main__":
    main()
