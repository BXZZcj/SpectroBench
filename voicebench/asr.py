"""Dual speech recognizer scorer (resumable). Runs on CUDA, Apple MPS or CPU.

Runs identical model architectures to asr_parallel_cpu.py:
  1. openai/whisper-large-v3 (Seq2Seq Transformer, English greedy decode)
  2. facebook/wav2vec2-large-960h-lv60-self (Pure Acoustic CTC, zero LM decoder)
Caches completed item IDs in --out so subsequent batches seamlessly append only new items.
"""
import argparse
import json
import os
import re
import time
import warnings
from math import gcd

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

warnings.filterwarnings("ignore")


def load_audio_16k(path):
    sr, d = wavfile.read(path)
    if d.ndim > 1:
        d = d[:, 0]
    if d.dtype == np.int16:
        y = d.astype(np.float32) / 32768.0
    elif d.dtype == np.int32:
        y = d.astype(np.float32) / 2147483648.0
    else:
        y = d.astype(np.float32)
    if sr != 16000:
        g = gcd(sr, 16000)
        y = resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    return y


def norm_en(s):
    s = re.sub(r"[^a-zA-Z0-9 '\-]", " ", (s or "").lower()).replace("-", " ")
    nmap = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        "10": "ten", "11": "eleven", "12": "twelve",
    }
    return " ".join(nmap.get(w, w) for w in s.split() if w.strip())


def word_error_rate(ref, hyp):
    r = norm_en(ref).split()
    h = norm_en(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(r)][len(h)] / float(len(r)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    items = json.load(open(args.manifest, encoding="utf-8"))
    cached = {}
    if os.path.exists(args.out):
        try:
            for r in json.load(open(args.out, encoding="utf-8")):
                cached[r["id"]] = r
        except Exception:
            pass

    todo = [it for it in items if it["id"] not in cached]
    print(f"[DualASR] total={len(items)} cached={len(cached)} todo={len(todo)}", flush=True)
    if not todo:
        return

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[DualASR] Using device={dev}", flush=True)

    # Preload all audio arrays
    auds = []
    for it in todo:
        p = os.path.join(args.wav_root, it["wav"]) if args.wav_root else it["wav"]
        auds.append(load_audio_16k(p))

    # 1. Pure Acoustic Wav2Vec2-large-960h-lv60-self (Zero LM)
    t0 = time.time()
    print("[DualASR] Loading facebook/wav2vec2-large-960h-lv60-self ...", flush=True)
    w2v_proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
    w2v_mod = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h-lv60-self").to(dev)
    w2v_mod.eval()
    w2v_hyps = []
    bs = args.batch_size
    for i in range(0, len(auds), bs):
        sub = auds[i:i + bs]
        inp = w2v_proc(sub, sampling_rate=16000, return_tensors="pt", padding=True).input_values.to(dev)
        with torch.no_grad():
            logits = w2v_mod(inp).logits
        pred_ids = torch.argmax(logits, dim=-1).cpu()
        w2v_hyps.extend(w2v_proc.batch_decode(pred_ids))
        if (i + bs) % 80 < bs or i + bs >= len(auds):
            print(f"  [Wav2Vec2] {min(i + bs, len(auds))}/{len(auds)} ({time.time() - t0:.1f}s)", flush=True)
    del w2v_mod
    if dev == "mps":
        torch.mps.empty_cache()

    # 2. Whisper-large-v3 (Seq2Seq English greedy)
    t1 = time.time()
    print("[DualASR] Loading openai/whisper-large-v3 ...", flush=True)
    wh_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
    wh_dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32
    wh_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3", torch_dtype=wh_dtype).to(dev)
    wh_mod.eval()
    wh_hyps = []
    wbs = max(1, min(4, args.batch_size))
    for i in range(0, len(auds), wbs):
        sub = auds[i:i + wbs]
        feats = wh_proc(sub, sampling_rate=16000, return_tensors="pt").input_features.to(dev, dtype=wh_dtype)
        with torch.no_grad():
            gen_ids = wh_mod.generate(
                feats,
                language="en",
                task="transcribe",
                do_sample=False,
                num_beams=1,
                max_new_tokens=64,
            )
        wh_hyps.extend(wh_proc.batch_decode(gen_ids, skip_special_tokens=True))
        if (i + wbs) % 40 < wbs or i + wbs >= len(auds):
            print(f"  [Whisper-v3] {min(i + wbs, len(auds))}/{len(auds)} ({time.time() - t1:.1f}s)", flush=True)
    del wh_mod
    if dev == "mps":
        torch.mps.empty_cache()

    for it, wh_raw, w2_raw in zip(todo, wh_hyps, w2v_hyps):
        ref = norm_en(it["ref"])
        wh_n = norm_en(wh_raw)
        w2_n = norm_en(w2_raw)
        cached[it["id"]] = {
            **it,
            "ref_norm": ref,
            "whisper_raw": wh_raw.strip(),
            "whisper_norm": wh_n,
            "whisper_wer": word_error_rate(ref, wh_n),
            "whisper_exact": (wh_n == ref),
            "wav2vec2_raw": w2_raw.strip(),
            "wav2vec2_norm": w2_n,
            "wav2vec2_wer": word_error_rate(ref, w2_n),
            "wav2vec2_exact": (w2_n == ref),
            "dual_exact": (wh_n == ref) and (w2_n == ref),
        }

    out_list = [cached[it["id"]] for it in items if it["id"] in cached]
    # Also preserve any cached IDs from earlier manifests not in current subset
    seen = {r["id"] for r in out_list}
    for k, v in cached.items():
        if k not in seen:
            out_list.append(v)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out_list, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    wh_ok = sum(1 for r in out_list if r["whisper_exact"] and not r["kind"].endswith("_shuf"))
    w2_ok = sum(1 for r in out_list if r["wav2vec2_exact"] and not r["kind"].endswith("_shuf"))
    du_ok = sum(1 for r in out_list if r["dual_exact"] and not r["kind"].endswith("_shuf"))
    non_shuf = sum(1 for r in out_list if not r["kind"].endswith("_shuf"))
    print(f"[DualASR] DONE -> {args.out} | non_shuf={non_shuf}: Whisper={wh_ok}, Wav2Vec2={w2_ok}, Dual={du_ok}", flush=True)


if __name__ == "__main__":
    main()
