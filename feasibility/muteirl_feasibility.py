#!/usr/bin/env python3
"""
MuteIRL feasibility check: ECAPA voiceprint -> streaming TSE (tse-conv-tasnet-48k).

Fixes over the earlier draft:
  * State tensors are paired input->output BY NAME, never by output position
    (a positional mismatch gives garbage audio with no error).
  * Runs BOTH a raw and an L2-normalised voiceprint and reports each, instead
    of guessing which one the extractor was trained on.
  * Finds and removes any output delay before scoring SI-SDR (even 1 ms of
    misalignment at 48 kHz drags SI-SDR down hard).
  * Excludes warm-up chunks from timing; single-threaded by default to mimic
    one audio worker thread on a phone.
  * --enroll-from-mix: enrol from the noisy mixture itself (what the app will
    really do) as a stress test, not only from a clean solo clip.

Usage:
  python muteirl_feasibility.py --inspect-only --ecapa ecapa.onnx --tse tse_prod_48k.onnx
  python muteirl_feasibility.py --ecapa ecapa.onnx --tse tse_prod_48k.onnx \
      --enroll target_enroll.wav --target target_clean.wav --interf interferer.wav

Needs: pip install onnxruntime soundfile scipy numpy speechbrain torch
Record WAV (not m4a). Convert if needed: ffmpeg -i in.m4a -ac 1 -ar 48000 out.wav
NOTE: laptop timings are NOT phone timings. Quote phone numbers in the pitch.
"""
import argparse
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import correlate, resample_poly

SR_TSE = 48000
SR_SPK = 16000


# ---------------------------------------------------------------- utilities
def open_session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def describe(sess, label):
    print(f"\n=== {label} ===")
    for kind, items in (("in ", sess.get_inputs()), ("out", sess.get_outputs())):
        for t in items:
            print(f"  {kind} {t.name:32s} shape={t.shape} type={t.type}")


def load_mono(path, sr):
    x, file_sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        g = np.gcd(sr, file_sr)
        x = resample_poly(x, sr // g, file_sr // g).astype(np.float32)
    return x


def si_sdr(est, ref, eps=1e-8):
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = (np.dot(est, ref) / (np.dot(ref, ref) + eps)) * ref
    noise = est - proj
    return float(10 * np.log10((np.dot(proj, proj) + eps) / (np.dot(noise, noise) + eps)))


def find_lag(est, ref, max_lag):
    """Samples by which est lags ref (positive = est is late)."""
    c = correlate(est, ref, mode="full", method="fft")
    mid = len(ref) - 1
    lo, hi = mid - max_lag, mid + max_lag + 1
    return int(np.argmax(c[lo:hi]) + lo - mid)


def shift(est, ref, lag):
    if lag > 0:
        est = est[lag:]
    elif lag < 0:
        est = np.concatenate([np.zeros(-lag, est.dtype), est])
    n = min(len(est), len(ref))
    return est[:n], ref[:n]


def concrete(shape, fill_last=None):
    dims = [d if isinstance(d, int) and d > 0 else 1 for d in shape]
    if fill_last is not None and not (isinstance(shape[-1], int) and shape[-1] > 0):
        dims[-1] = fill_last
    return dims


ORT_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
              "tensor(int64)": np.int64, "tensor(int32)": np.int32}


# ---------------------------------------------------------------- voiceprint
def fbank_80(wav16k, mean_norm=True):
    """SpeechBrain Fbank(n_mels=80), exactly as mellonella feeds its ECAPA ONNX.

    CHANGED (Task 2): no external mean-norm. mellonella's ECAPA ONNX is the
    `embedding-only` export, which already contains SpeechBrain's
    mean_var_norm (sentence, std_norm=False) inside the graph
    (scripts/export_ecapa_onnx.py:177-186), and mellonella feeds raw
    compute_features output to it (training/tse/prepare_enrollment_embeddings.py:126-131).
    `mean_norm` is kept for signature compatibility and ignored, so
    --no-mean-norm is now a no-op. (Measured: the extra subtraction is
    idempotent anyway, cos=1.000000 vs SpeechBrain encode_batch either way.)"""
    import torch
    from speechbrain.lobes.features import Fbank
    feats = Fbank(n_mels=80)(torch.from_numpy(wav16k).unsqueeze(0))  # [1, T, 80]
    return feats.numpy().astype(np.float32)


def embed(ecapa, wav16k, mean_norm):
    feats = fbank_80(wav16k, mean_norm)  # [1, T, 80]
    inp = ecapa.get_inputs()[0]
    if len(inp.shape) == 3 and inp.shape[1] == 80 and inp.shape[2] != 80:
        feats = np.transpose(feats, (0, 2, 1))  # graph wants [1, 80, T]
    out = ecapa.run(None, {inp.name: feats})[0]
    return out.reshape(1, -1).astype(np.float32)


# ---------------------------------------------------------------- TSE wiring
SWAPS = [("_in", "_out"), ("in_", "out_"), ("input", "output"), ("_i", "_o"),
         ("In", "Out"), ("in", "out"), ("prev", "next"), ("past", "present")]


def wire(tse, chunk, emb_dim, a):
    ins = {t.name: t for t in tse.get_inputs()}
    outs = {t.name: t for t in tse.get_outputs()}

    def pick(override, pool, dim, hints, what):
        if override:
            return override
        by_dim = [n for n, t in pool.items() if dim in t.shape]
        if len(by_dim) == 1:
            return by_dim[0]
        by_name = [n for n in pool if any(h in n.lower() for h in hints)]
        if len(by_name) == 1:
            return by_name[0]
        raise SystemExit(f"Can't tell which tensor is the {what}. Pass it explicitly "
                         f"(candidates: {by_dim or by_name or list(pool)}).")

    emb_in = pick(a.emb_in, ins, emb_dim, ("emb", "spk", "speaker", "enrol"), "embedding input")
    rest_in = {n: t for n, t in ins.items() if n != emb_in}
    audio_in = pick(a.audio_in, rest_in, chunk, ("audio", "mix", "wav", "chunk", "noisy"), "audio input")
    state_ins = [n for n in rest_in if n != audio_in]

    manual = dict(p.split("=") for p in a.state_map.split(",")) if a.state_map else {}
    pairs = {}
    for s in state_ins:
        if s in manual:
            pairs[s] = manual[s]
            continue
        cand = [s.replace(x, y) for x, y in SWAPS if x in s]
        hit = [c for c in cand if c in outs]
        if not hit:
            raise SystemExit(f"No output matches state input '{s}' by name. "
                             f"Outputs: {list(outs)}. Use --state-map in=out,...")
        pairs[s] = hit[0]
    for s, o in pairs.items():
        if concrete(ins[s].shape) != concrete(outs[o].shape):
            raise SystemExit(f"Shape mismatch pairing {s}{ins[s].shape} -> {o}{outs[o].shape}")

    left = [n for n in outs if n not in pairs.values()]
    audio_out = a.audio_out or (left[0] if len(left) == 1 else None)
    if audio_out is None:
        raise SystemExit(f"Can't tell which output is audio among {left}. Pass --audio-out.")

    print("\nWiring:")
    print(f"  audio  {audio_in} -> {audio_out}")
    print(f"  voice  {emb_in}")
    for s, o in pairs.items():
        print(f"  state  {s} -> {o}")
    return audio_in, emb_in, audio_out, pairs, ins


def stream(tse, mix, emb, wiring, chunk, warmup):
    audio_in, emb_in, audio_out, pairs, ins = wiring
    names = [audio_out] + list(pairs.values())
    states = {s: np.zeros(concrete(ins[s].shape), ORT_DTYPES.get(ins[s].type, np.float32))
              for s in pairs}
    a_shape = concrete(ins[audio_in].shape, fill_last=chunk)
    if int(np.prod(a_shape)) != chunk:
        raise SystemExit(f"Audio input shape {ins[audio_in].shape} doesn't hold {chunk} samples.")
    e = emb.reshape(concrete(ins[emb_in].shape, fill_last=emb.size))

    out, times = [], []
    for i, start in enumerate(range(0, len(mix) - chunk + 1, chunk)):
        feed = {audio_in: mix[start:start + chunk].reshape(a_shape), emb_in: e, **states}
        t0 = time.perf_counter()
        res = tse.run(names, feed)
        dt = (time.perf_counter() - t0) * 1000
        if i >= warmup:
            times.append(dt)
        out.append(res[0].reshape(-1))
        for s, v in zip(pairs, res[1:]):  # same order as `names`, so safe
            states[s] = v
    return np.concatenate(out).astype(np.float32), np.array(times)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ecapa", required=True)
    p.add_argument("--tse", required=True)
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--enroll", help="clean solo clip of the target (any rate)")
    p.add_argument("--enroll-from-mix", type=float, metavar="SEC",
                   help="stress test: enrol from the first SEC seconds of the noisy mixture")
    p.add_argument("--target", help="target speaker alone (reference)")
    p.add_argument("--interf", help="interfering speaker alone")
    p.add_argument("--snr", type=float, default=0.0, help="target-to-interferer dB (default 0)")
    p.add_argument("--chunk", type=int, default=480)
    p.add_argument("--emb-dim", type=int, default=192)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--max-lag-ms", type=float, default=50.0)
    p.add_argument("--no-mean-norm", action="store_true")
    p.add_argument("--audio-in"); p.add_argument("--emb-in"); p.add_argument("--audio-out")
    p.add_argument("--state-map", help="explicit pairs: state_in_a=state_out_a,...")
    a = p.parse_args()

    ecapa = open_session(a.ecapa, a.threads)
    tse = open_session(a.tse, a.threads)
    describe(ecapa, a.ecapa)
    describe(tse, a.tse)
    wiring = wire(tse, a.chunk, a.emb_dim, a)
    if a.inspect_only:
        return
    if not (a.target and a.interf and (a.enroll or a.enroll_from_mix)):
        raise SystemExit("Need --target, --interf and --enroll (or --enroll-from-mix).")

    tgt, inf = load_mono(a.target, SR_TSE), load_mono(a.interf, SR_TSE)
    n = min(len(tgt), len(inf))
    tgt, inf = tgt[:n], inf[:n]
    rms = lambda x: np.sqrt(np.mean(x ** 2)) + 1e-8
    inf = inf * (rms(tgt) / rms(inf)) * 10 ** (-a.snr / 20)
    mix = tgt + inf
    peak = np.max(np.abs(mix))
    if peak > 0.95:
        g = 0.95 / peak
        mix, tgt = mix * g, tgt * g
    sf.write("mixture.wav", mix, SR_TSE)

    if a.enroll_from_mix:
        enroll16 = load_mono("mixture.wav", SR_SPK)[: int(a.enroll_from_mix * SR_SPK)]
        print(f"\nEnrolling from the NOISY mixture (first {a.enroll_from_mix:.1f}s)")
    else:
        enroll16 = load_mono(a.enroll, SR_SPK)
    raw = embed(ecapa, enroll16, mean_norm=not a.no_mean_norm)
    print(f"Voiceprint dim={raw.size} raw-norm={np.linalg.norm(raw):.3f}")
    if raw.size != a.emb_dim:
        raise SystemExit(f"ECAPA gave {raw.size}-d, extractor wants {a.emb_dim}-d: wrong model pair.")

    max_lag = int(a.max_lag_ms * SR_TSE / 1000)
    base = si_sdr(mix, tgt)
    print(f"\nInput SI-SDR (mixture vs target): {base:+.2f} dB")
    for label, emb in (("raw", raw), ("l2", raw / (np.linalg.norm(raw) + 1e-8))):
        est, times = stream(tse, mix, emb, wiring, a.chunk, a.warmup)
        lag = find_lag(est, tgt[: len(est)], max_lag)
        e_al, r_al = shift(est, tgt, lag)
        out = si_sdr(e_al, r_al)
        sf.write(f"isolated_{label}.wav", est, SR_TSE)
        p50, p95, mx = np.percentile(times, 50), np.percentile(times, 95), times.max()
        chunk_ms = a.chunk / SR_TSE * 1000
        print(f"\n[{label} voiceprint]  -> isolated_{label}.wav")
        print(f"  output delay     : {lag} samples ({lag / SR_TSE * 1000:.2f} ms)")
        print(f"  SI-SDR out       : {out:+.2f} dB  (improvement {out - base:+.2f} dB)")
        print(f"  chunk time       : p50 {p50:.2f} | p95 {p95:.2f} | max {mx:.2f} ms "
              f"(budget {chunk_ms:.1f} ms, RTF {p50 / chunk_ms:.3f})")
    print("\nThe voiceprint variant with the higher improvement is the one the model was trained on.")
    print("Listen to mixture.wav vs isolated_*.wav on headphones; numbers can lie.")


if __name__ == "__main__":
    main()
