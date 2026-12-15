#!/usr/bin/env python3
"""Task 5 (pivot): sherpa-onnx OnlineSpeechDenoiser (VoxLock v2, explicit voice sample, 40 ms chunks)
vs the voxlock package's stream(sample) output on the same mixture.

The voice sample given to sherpa is exactly the 3 s the package used (voxlock.core.fit_sample of enroll.wav),
written as float32 WAV, so both sides enroll on identical samples.

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\sherpa_parity.py FM MM
"""
import sys
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from muteirl_feasibility import find_lag, load_mono, shift, si_sdr  # noqa: E402
from voxlock.core import fit_sample  # noqa: E402

SR, CHUNK = 16000, 640
M = HERE / "models/voxlock_sherpa_v2"

for pair in sys.argv[1:] or ["FM"]:
    out = HERE / "results_voxlock" / f"{pair}_clean_0dB"
    mix = load_mono(str(out / "mixture.wav"), SR)
    pkg = load_mono(str(out / "isolated.wav"), SR)
    sample = fit_sample(load_mono(str(HERE / "data/pairs" / pair / "enroll.wav"), SR))
    sample_path = out / "sherpa_voice_sample_3s.wav"
    sf.write(sample_path, sample, SR, subtype="FLOAT")

    cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(
        model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            voxlock=sherpa_onnx.OfflineSpeechDenoiserVoxLockModelConfig(
                enroll_model=str(M / "voxlock_enroll.onnx"),
                chunk_model=str(M / "voxlock_chunk_int8.onnx"),
                voice_sample=str(sample_path)),
            num_threads=2))
    den = sherpa_onnx.OnlineSpeechDenoiser(cfg)
    ys = [np.asarray(den.run(mix[i:i + CHUNK], SR).samples, np.float32) for i in range(0, len(mix), CHUNK)]
    ys.append(np.asarray(den.flush().samples, np.float32))
    sh = np.concatenate(ys)
    sf.write(out / "isolated_sherpa.wav", sh, SR)

    tgt = None
    lag = find_lag(sh, pkg[: len(sh)], int(0.4 * SR))
    a, b = shift(sh, pkg, lag)
    print(f"{pair}: package {len(pkg)} samples, sherpa {len(sh)} samples, lag {lag} samples ({lag / SR * 1000:.1f} ms)")
    print(f"  SI-SDR(sherpa vs package) = {si_sdr(a, b):+.2f} dB   max|diff| = {np.abs(a - b).max():.2e}   "
          f"corr = {np.corrcoef(a, b)[0, 1]:+.6f}")
