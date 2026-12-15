#!/usr/bin/env python3
"""Task 4 (pivot): laptop timing of the VoxLock `chunk` graph per streaming chunk, warm-up excluded.
{int8, fp16} x {40 ms, 80 ms} x {1, 2 threads}. Sessions are built by voxlock.VoxLock itself, so the
onnxruntime options (thread count, no spinning when threads != 1) match the package.
A 40 ms chunk = 5 frames at hop 128 -> wav input of (5-1)*128+512 = 1024 samples; 80 ms = 10 frames -> 1664.

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\voxlock_speed.py [precision ...]
(default: int8 fp16; output results_voxlock/speed_<precisions>.json)
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from muteirl_feasibility import load_mono  # noqa: E402
import voxlock  # noqa: E402

SR, HOP, NFFT = 16000, 128, 512
WARMUP, N = 30, 400
mix = load_mono(str(HERE / "results_voxlock/FM_clean_0dB/mixture.wav"), SR)
sample = load_mono(str(HERE / "data/pairs/FM/enroll.wav"), SR)[: 3 * SR]

rows = []
PRECS = sys.argv[1:] or ["int8", "fp16"]
for prec in PRECS:
    for threads in (1, 2):
        vl = voxlock.VoxLock(model_dir=HERE / "models/voxlock/onnx/v2", precision=prec, threads=threads)
        t0 = time.perf_counter()
        voice = dict(zip(("enroll_n", "k", "v"), vl.enroll.run(None, {"enroll": sample[None]})))
        enroll_ms = (time.perf_counter() - t0) * 1000
        for chunk_ms in (40, 80):
            k = chunk_ms * SR // 1000 // HOP
            s = (k - 1) * HOP + NFFT
            h = np.zeros(vl.state, np.float32); c = np.zeros_like(h)
            times = []
            for i in range(WARMUP + N):
                st = (i * k * HOP) % (len(mix) - s)
                t0 = time.perf_counter()
                _, h, c = vl.chunk.run(None, {"wav": mix[None, st:st + s], **voice, "h": h, "c": c})
                dt = (time.perf_counter() - t0) * 1000
                if i >= WARMUP:
                    times.append(dt)
            t = np.array(times)
            r = dict(precision=prec, threads=threads, chunk_ms=chunk_ms, p50=float(np.percentile(t, 50)),
                     p95=float(np.percentile(t, 95)), max=float(t.max()), rtf_p50=float(np.percentile(t, 50) / chunk_ms),
                     rtf_p95=float(np.percentile(t, 95) / chunk_ms), enroll_ms=enroll_ms)
            rows.append(r)
            print(f"{prec:5s} thr={threads} chunk={chunk_ms} ms  p50 {r['p50']:6.2f}  p95 {r['p95']:6.2f}  max {r['max']:6.2f} ms"
                  f"  RTF p50 {r['rtf_p50']:.3f} p95 {r['rtf_p95']:.3f}   (enroll once: {enroll_ms:.0f} ms)", flush=True)

(HERE / f"results_voxlock/speed_{'_'.join(PRECS)}.json").write_text(json.dumps({"cpu": platform.processor(), "rows": rows}, indent=2))
