#!/usr/bin/env python3
"""Numerically verify the ECAPA I/O contract pinned from mellonella's code.

Checks:
  1. The brief's fbank_80() (speechbrain.lobes.features.Fbank(n_mels=80)) vs
     mellonella's committed SpeechBrain Fbank parity fixture.
  2. The ECAPA ONNX graph I/O names/shapes.
  3. ONNX embedding (Fbank -> ONNX, no external mean-norm, mellonella's path)
     vs ONNX embedding with the brief's external sentence mean-norm
     vs SpeechBrain's own EncoderClassifier.encode_batch reference.

Usage:
  python -I tools/verify_ecapa_contract.py <mellonella_dir> <ecapa.onnx> <speech.flac> <sb_savedir>
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from speechbrain.lobes.features import Fbank

mel_dir, onnx_path, speech_path, sb_dir = (Path(p) for p in sys.argv[1:5])
fx = mel_dir / "rust/mellonella-core/tests/fixtures"

# 1. Fbank vs fixture
x = np.fromfile(fx / "fbank_input.bin", dtype=np.float32)
exp = np.fromfile(fx / "fbank_expected.bin", dtype=np.float32).reshape(-1, 80)
fb = Fbank(n_mels=80)
got = fb(torch.from_numpy(x).unsqueeze(0))[0].numpy()
print(f"[1] fixture input {x.shape}, expected {exp.shape}, got {got.shape}")
print(f"    max|diff| = {np.abs(got - exp).max():.3e}  (max|expected| = {np.abs(exp).max():.2f})")

# 2. ECAPA graph I/O
sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
for t in sess.get_inputs():
    print(f"[2] in  {t.name} shape={t.shape} type={t.type}")
for t in sess.get_outputs():
    print(f"[2] out {t.name} shape={t.shape} type={t.type}")

# 3. Embedding parity on real speech
wav, sr = sf.read(speech_path, dtype="float32")
assert sr == 16000, sr
w = torch.from_numpy(wav).unsqueeze(0)
with torch.no_grad():
    f = fb(w).numpy().astype(np.float32)  # [1, T, 80]
e_plain = sess.run(["embedding"], {"features": f})[0].reshape(-1)
f_mn = f - f.mean(axis=1, keepdims=True)
e_mn = sess.run(["embedding"], {"features": f_mn})[0].reshape(-1)

from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

clf = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(sb_dir),
    run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
with torch.no_grad():
    e_ref = clf.encode_batch(w).reshape(-1).numpy()
    f_sb = clf.mods.compute_features(w).numpy()
print(f"    SB compute_features vs Fbank(n_mels=80): max|diff| = {np.abs(f_sb - f).max():.3e}")
print(f"    SB mean_var_norm: norm_type={clf.mods.mean_var_norm.norm_type} "
      f"std_norm={clf.mods.mean_var_norm.std_norm}")

cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
print(f"[3] speech {speech_path.name}: {len(wav) / sr:.2f}s, T_frames={f.shape[1]}")
print(f"    |e| onnx(plain)={np.linalg.norm(e_plain):.3f} onnx(+mean-norm)={np.linalg.norm(e_mn):.3f} "
      f"speechbrain={np.linalg.norm(e_ref):.3f}")
print(f"    onnx(plain) vs speechbrain : cos={cos(e_plain, e_ref):.6f} max|diff|={np.abs(e_plain - e_ref).max():.3e}")
print(f"    onnx(+mean) vs speechbrain : cos={cos(e_mn, e_ref):.6f} max|diff|={np.abs(e_mn - e_ref).max():.3e}")
print(f"    onnx(plain) vs onnx(+mean) : max|diff|={np.abs(e_plain - e_mn).max():.3e}")
