#!/usr/bin/env python3
"""Golden vectors for Android parity (pair FM1, clean voice sample, int8, 40 ms pushes, 1 thread).

Writes golden/FM1_int8/:
  sample.wav / sample.npy            exact 3 s voice sample, float32 16 kHz (WAV is 32-bit float)
  enroll_in.npy                      [1, 48000] input of enroll.onnx
  enroll_n.npy, k.npy, v.npy         enroll.onnx outputs
  graph/chunk_XX_{wav,h,c}.npy       inputs of the first 10 chunk_int8.onnx calls (enroll_n/k/v are the files above)
  graph/chunk_XX_{frames,h_out,c_out}.npy   their outputs
  push/push_XX_in.npy, push_XX_out.npy      first 10 Stream.push() calls (640 samples in; isolated samples out)
  mixture.npy, isolated.npy          whole test input and whole streamed output (push + flush)
  isolated_fp32.npy                  same run with fp32 chunk.onnx, as a reference for tolerance
  manifest.json                      shapes, dtypes, sha256 of every file and model, versions, tolerances seen here
Graph-level files are for a custom JNI/ORT port; push-level files are what sherpa-onnx's OnlineSpeechDenoiser should
reproduce (its frame shift may differ from 640, so compare the concatenated output, not per-call lengths).

Usage (from feasibility/): .venv\\Scripts\\python.exe -I tools\\golden.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tools"))
from muteirl_feasibility import load_mono, si_sdr  # noqa: E402
from voxlock_eval import make_mix  # noqa: E402
import voxlock  # noqa: E402
from voxlock.core import fit_sample  # noqa: E402

SR, CHUNK, NCALLS = 16000, 640, 10
MD = HERE / "models/voxlock/onnx/v2"
OUT = HERE / "golden/FM1_int8"
(OUT / "graph").mkdir(parents=True, exist_ok=True)
(OUT / "push").mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Recorder:
    """Wraps an InferenceSession; saves the inputs/outputs of the first NCALLS chunk calls."""
    def __init__(self, sess):
        self.sess, self.n = sess, 0

    def get_inputs(self):
        return self.sess.get_inputs()

    def run(self, names, feeds):
        res = self.sess.run(names, feeds)
        if self.n < NCALLS:
            for k in ("wav", "h", "c"):
                np.save(OUT / "graph" / f"chunk_{self.n:02d}_{k}.npy", feeds[k])
            for k, v in zip(("frames", "h_out", "c_out"), res):
                np.save(OUT / "graph" / f"chunk_{self.n:02d}_{k}.npy", v)
        self.n += 1
        return res


d = HERE / "data/pairs8/FM1"
mix, _ = make_mix(load_mono(str(d / "target.wav"), SR), load_mono(str(d / "interf.wav"), SR), 0.0)
sample = fit_sample(load_mono(str(d / "enroll.wav"), SR))
sf.write(OUT / "sample.wav", sample, SR, subtype="FLOAT")
np.save(OUT / "sample.npy", sample)
np.save(OUT / "enroll_in.npy", sample[None])
np.save(OUT / "mixture.npy", mix)

outs = {}
for prec in ("int8", "fp32"):
    vl = voxlock.VoxLock(model_dir=MD, precision=prec, threads=1)
    if prec == "int8":
        vl.chunk = Recorder(vl.chunk)
    st = vl.stream(sample)
    if prec == "int8":
        for k, v in st.voice.items():
            np.save(OUT / f"{k}.npy", v)
    ys = []
    for j, i in enumerate(range(0, len(mix), CHUNK)):
        y = st.push(mix[i:i + CHUNK])
        if prec == "int8" and j < NCALLS:
            np.save(OUT / "push" / f"push_{j:02d}_in.npy", mix[i:i + CHUNK])
            np.save(OUT / "push" / f"push_{j:02d}_out.npy", y)
        ys.append(y)
    ys.append(st.flush())
    outs[prec] = np.concatenate(ys).astype(np.float32)
np.save(OUT / "isolated.npy", outs["int8"])
np.save(OUT / "isolated_fp32.npy", outs["fp32"])

# Repeatability of int8 on this machine (same input twice) and int8 vs fp32: guidance for Android tolerances.
vl = voxlock.VoxLock(model_dir=MD, precision="int8", threads=1)
st = vl.stream(sample)
again = np.concatenate([st.push(mix[i:i + CHUNK]) for i in range(0, len(mix), CHUNK)] + [st.flush()])
files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json")
manifest = {
    "pair": "FM1 (target LibriSpeech 1580 F, interferer 1089 M), 0 dB", "sample_rate": SR, "push_samples": CHUNK,
    "models": {f: sha(MD / f) for f in ("enroll.onnx", "chunk_int8.onnx", "chunk.onnx")},
    "sherpa_models": {f: sha(HERE / "models/voxlock_sherpa_v2" / f) for f in ("voxlock_enroll.onnx", "voxlock_chunk_int8.onnx")},
    "onnxruntime": ort.__version__, "voxlock": "1.3.1", "threads": 1, "gain": -0.5,
    "host_dsp": "reflect-pad 256 at start; overlap-add 512-sample frames at hop 128; divide by summed squared Hann; "
                "drop first 256 output samples; multiply by -0.5 (voxlock/core.py:107-169)",
    "tolerances_seen_on_this_laptop": {
        "int8_rerun_max_abs_diff": float(np.abs(again - outs["int8"]).max()),
        "int8_vs_fp32_sisdr_db": si_sdr(outs["int8"], outs["fp32"]),
        "suggested_android_check": "SI-SDR(android_output, isolated.npy) >= 30 dB on the whole clip; "
                                   "enroll_n/k/v max abs diff <= 1e-3 (enroll is fp32)",
    },
    "files": {str(p.relative_to(OUT)).replace("\\", "/"): {"sha256": sha(p), **({"shape": list(np.load(p).shape),
              "dtype": str(np.load(p).dtype)} if p.suffix == ".npy" else {})} for p in files},
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest["tolerances_seen_on_this_laptop"], indent=2))
print(f"{len(files)} files in {OUT}")
for k in ("enroll_n.npy", "k.npy", "v.npy", "graph/chunk_00_wav.npy", "graph/chunk_01_wav.npy", "graph/chunk_00_frames.npy",
          "push/push_00_out.npy", "push/push_01_out.npy", "isolated.npy"):
    print(f"  {k:28s} {manifest['files'][k]['shape']}")
