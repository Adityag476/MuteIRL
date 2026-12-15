#!/usr/bin/env python3
"""Task 3 (pivot): VoxLock quality matrix through the STREAMING API (vl.stream(sample) + push/flush).

For every pair in data/pairs/ (and data/mine/ if enroll/target/interf.wav exist):
  clean_0dB      sample = enroll.wav (a different utterance of the target), target:interferer 0 dB
  mixenroll_0dB  sample = first 4 s of the mixture (fit_sample takes its loudest 3 s), 0 dB
  clean_m5dB     sample = enroll.wav, -5 dB
Outputs go to results_voxlock/<pair>_<condition>/ (mixture.wav, sample.wav, isolated.wav) + results_voxlock/quality.json.
Plus a pass-through check: live() (no sample) vs stream(sample) on the first 3 s.

Usage (from feasibility/):
  .venv\\Scripts\\python.exe -I tools\\voxlock_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent  # feasibility/
sys.path.insert(0, str(HERE))
from muteirl_feasibility import find_lag, load_mono, shift, si_sdr  # noqa: E402  (reused, not copied)

import voxlock  # noqa: E402

SR = 16000
MAX_LAG = int(0.400 * SR)        # 400 ms
CHUNK = 640                      # 40 ms
MODEL_DIR = HERE / "models/voxlock/onnx/v2"


def make_mix(tgt, inf, snr):
    """Same recipe as muteirl_feasibility.main(): RMS-match, set SNR, scale to peak 0.95 if needed."""
    n = min(len(tgt), len(inf))
    tgt, inf = tgt[:n], inf[:n]
    rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-8
    inf = inf * (rms(tgt) / rms(inf)) * 10 ** (-snr / 20)
    mix = tgt + inf
    peak = np.max(np.abs(mix))
    if peak > 0.95:
        g = 0.95 / peak
        mix, tgt = mix * g, tgt * g
    return mix.astype(np.float32), tgt.astype(np.float32)


def run_stream(stream, mix):
    """Push 40 ms chunks; return the concatenated output and the held-back samples after each push."""
    out, held, n_in, n_out = [], [], 0, 0
    for i in range(0, len(mix), CHUNK):
        y = stream.push(mix[i:i + CHUNK])
        n_in += len(mix[i:i + CHUNK]); n_out += len(y)
        out.append(y); held.append(n_in - n_out)
    out.append(stream.flush())
    return np.concatenate(out).astype(np.float32), np.array(held)


def score(est, tgt, mix, skip=0, upto=None):
    sl = slice(skip, upto)
    return si_sdr(mix[sl], tgt[sl]), si_sdr(est[sl], tgt[sl])


def main():
    vl = voxlock.VoxLock(model_dir=MODEL_DIR, precision="int8", threads=2)
    pairs = sorted(p for p in (HERE / "data/pairs").iterdir() if p.is_dir())
    mine = HERE / "data/mine"
    if all((mine / f).exists() for f in ("enroll.wav", "target.wav", "interf.wav")):
        pairs.append(mine)

    rows = []
    for d in pairs:
        tgt0, inf0 = load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR)
        enroll = load_mono(str(d / "enroll.wav"), SR)
        for cond, snr in (("clean_0dB", 0.0), ("mixenroll_0dB", 0.0), ("clean_m5dB", -5.0)):
            mix, tgt = make_mix(tgt0, inf0, snr)
            sample = mix[: 4 * SR] if cond == "mixenroll_0dB" else enroll
            est, held = run_stream(vl.stream(sample), mix)
            assert len(est) == len(mix), (len(est), len(mix))
            lag = find_lag(est, tgt, MAX_LAG)
            e, r = shift(est, tgt, lag)
            m, _ = shift(mix, tgt, lag)
            in_all, out_all = score(e, r, m)
            in_1s, out_1s = score(e, r, m, skip=SR)
            in_3, out_3 = score(e, r, m, upto=3 * SR)
            out = HERE / "results_voxlock" / f"{d.name}_{cond}"
            out.mkdir(parents=True, exist_ok=True)
            sf.write(out / "mixture.wav", mix, SR)
            sf.write(out / "sample.wav", sample, SR)
            sf.write(out / "isolated.wav", est, SR)
            row = dict(pair=d.name, cond=cond, dur_s=round(len(mix) / SR, 2),
                       in_db=in_all, out_db=out_all, impr_db=out_all - in_all,
                       impr_after1s_db=out_1s - in_1s, impr_first3s_db=out_3 - in_3,
                       lag_ms=lag / SR * 1000, held_ms_median=float(np.median(held) / SR * 1000),
                       held_ms_max=float(held.max() / SR * 1000))
            rows.append(row)
            print(f"{d.name:5s} {cond:14s} in {in_all:+6.2f}  out {out_all:+6.2f}  impr {row['impr_db']:+6.2f}  "
                  f"impr>1s {row['impr_after1s_db']:+6.2f}  impr<3s {row['impr_first3s_db']:+6.2f}  "
                  f"lag {row['lag_ms']:.1f} ms  held med/max {row['held_ms_median']:.0f}/{row['held_ms_max']:.0f} ms",
                  flush=True)

    # Pass-through check: live() with no sample vs stream(sample), first 3 s, FM pair at 0 dB.
    d = HERE / "data/pairs/FM"
    mix, tgt = make_mix(load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR), 0.0)
    live = vl.live()
    est_live = np.concatenate([live.push(mix[i:i + CHUNK]) for i in range(0, len(mix), CHUNK)] + [live.flush()])
    est_smp, _ = run_stream(vl.stream(load_mono(str(d / "enroll.wav"), SR)), mix)
    n3 = 3 * SR
    pt = {
        "live_first3s_out_vs_mix_sisdr_db": si_sdr(est_live[:n3], mix[:n3]),
        "live_first3s_impr_db": si_sdr(est_live[:n3], tgt[:n3]) - si_sdr(mix[:n3], tgt[:n3]),
        "stream_sample_first3s_impr_db": si_sdr(est_smp[:n3], tgt[:n3]) - si_sdr(mix[:n3], tgt[:n3]),
        "stream_sample_first500ms_impr_db": si_sdr(est_smp[:SR // 2], tgt[:SR // 2]) - si_sdr(mix[:SR // 2], tgt[:SR // 2]),
    }
    print("pass-through check (FM, 0 dB):", json.dumps({k: round(v, 2) for k, v in pt.items()}))

    (HERE / "results_voxlock").mkdir(exist_ok=True)
    (HERE / "results_voxlock/quality.json").write_text(json.dumps({"rows": rows, "passthrough": pt}, indent=2))


if __name__ == "__main__":
    main()
