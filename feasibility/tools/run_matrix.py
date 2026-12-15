#!/usr/bin/env python3
"""Task 5: run every pair x condition through muteirl_feasibility.py, one
subfolder per run under results/<pair>_<condition>/ (stdout saved to log.txt).
Also isolates data/mine/overlap_real.wav with the data/mine/enroll.wav voiceprint
(raw variant, as mellonella feeds it) if those files exist.

Usage (from feasibility/):
  .venv\\Scripts\\python.exe -I tools\\run_matrix.py --tse models\\tse-conv-tasnet-48k\\tse_prod_48k.onnx
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # feasibility/
CONDS = {
    "clean_0dB": lambda d: ["--enroll", d / "enroll.wav"],
    "mixenroll4_0dB": lambda d: ["--enroll-from-mix", "4"],
    "clean_m5dB": lambda d: ["--enroll", d / "enroll.wav", "--snr", "-5"],
}

ap = argparse.ArgumentParser()
ap.add_argument("--tse", required=True, type=Path)
ap.add_argument("--ecapa", type=Path, default=HERE / "models/ecapa-tdnn-onnx/ecapa_tdnn.onnx")
a = ap.parse_args()

pair_dirs = sorted(p for p in (HERE / "data/pairs").iterdir() if p.is_dir())
mine = HERE / "data/mine"
if all((mine / f).exists() for f in ("enroll.wav", "target.wav", "interf.wav")):
    pair_dirs.append(mine)

for d in pair_dirs:
    for cond, extra in CONDS.items():
        out = HERE / "results" / f"{d.name}_{cond}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-I", str(HERE / "muteirl_feasibility.py"),
               "--ecapa", str(a.ecapa.resolve()), "--tse", str(a.tse.resolve()),
               "--target", str(d / "target.wav"), "--interf", str(d / "interf.wav"),
               *map(str, extra(d))]
        r = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
        (out / "log.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
        print(f"== {out.name} (exit {r.returncode})")
        print("\n".join(l for l in r.stdout.splitlines() if "SI-SDR" in l or "delay" in l or "chunk time" in l))

if (mine / "overlap_real.wav").exists() and (mine / "enroll.wav").exists():
    sys.path.insert(0, str(HERE))
    import numpy as np
    import soundfile as sf
    import muteirl_feasibility as m

    class Args:  # auto-wiring, no overrides
        emb_in = audio_in = audio_out = state_map = None

    ecapa, tse = m.open_session(str(a.ecapa), 1), m.open_session(str(a.tse), 1)
    wiring = m.wire(tse, 480, 192, Args)
    emb = m.embed(ecapa, m.load_mono(str(mine / "enroll.wav"), m.SR_SPK), mean_norm=False)
    mix = m.load_mono(str(mine / "overlap_real.wav"), m.SR_TSE)
    est, _ = m.stream(tse, mix, emb, wiring, 480, 20)
    out = HERE / "results/mine_overlap_real"
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / "overlap_real_isolated.wav", est, m.SR_TSE)
    print(f"== wrote {out / 'overlap_real_isolated.wav'}")
