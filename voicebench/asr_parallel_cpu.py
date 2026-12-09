"""Fast Multi-Process Dual-Architecture ASR Scorer (Whisper-large-v3 Seq2Seq + Wav2Vec2-large-960h Pure CTC).

Runs cleanly on multi-core CPU with N parallel worker processes x T threads/proc (zero GPU VRAM contention!).
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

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


def _worker_w2v_shard(args):
    shard_items, wav_root, threads = args
    sys.modules["torchvision"] = None
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    w2v_id = "facebook/wav2vec2-large-960h-lv60-self"
    proc = Wav2Vec2Processor.from_pretrained(w2v_id, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(w2v_id, local_files_only=True)
    model.eval()
    out = {}
    bs = 8
    for i in range(0, len(shard_items), bs):
        sub = shard_items[i : i + bs]
        auds = [load_audio_16k(os.path.join(wav_root, x["wav"]) if wav_root else x["wav"]) for x in sub]
        inp = proc(auds, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(inp.input_values).logits
        txts = proc.batch_decode(torch.argmax(logits, dim=-1))
        for x, t in zip(sub, txts):
            out[x["id"]] = t
    return out


def _worker_whisper_shard(args):
    shard_id, shard_items, wav_root, threads = args
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch, whisper
    torch.set_num_threads(threads)
    model = whisper.load_model("large-v3", device="cpu")
    out = {}
    t0 = time.time()
    for idx, x in enumerate(shard_items, 1):
        y = load_audio_16k(os.path.join(wav_root, x["wav"]) if wav_root else x["wav"])
        res = model.transcribe(y, language="en", fp16=False, temperature=0.0, condition_on_previous_text=False)
        out[x["id"]] = (res.get("text") or "").strip()
        if idx % 10 == 0 or idx == len(shard_items):
            print(f"  [Whisper shard {shard_id}] {idx}/{len(shard_items)} ({time.time()-t0:.1f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wav-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--threads-per-proc", type=int, default=4)
    args = ap.parse_args()

    items = json.load(open(args.manifest, encoding="utf-8"))
    n_procs = min(args.procs, max(1, len(items)))
    print(f"[DualASR-MP] {len(items)} items across {n_procs} procs x {args.threads_per_proc} threads", flush=True)

    # Check sidecar cache so wav2vec2 never recomputes if whisper restarts
    w2v_cache_p = args.out + ".w2v_cache.json"
    w2v_map = json.load(open(w2v_cache_p, encoding="utf-8")) if os.path.exists(w2v_cache_p) else {}
    todo_w2v = [it for it in items if it["id"] not in w2v_map]
    if todo_w2v:
        w2v_n = min(4, n_procs)
        w2v_shards = [todo_w2v[i::w2v_n] for i in range(w2v_n)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=w2v_n) as ex:
            for res in ex.map(_worker_w2v_shard, [(sh, args.wav_root, args.threads_per_proc) for sh in w2v_shards]):
                w2v_map.update(res)
        json.dump(w2v_map, open(w2v_cache_p, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[DualASR-MP] Wav2Vec2-CTC finished {len(todo_w2v)} items in {time.time()-t0:.1f}s", flush=True)
    else:
        print(f"[DualASR-MP] Wav2Vec2-CTC loaded {len(w2v_map)} cached items", flush=True)

    wh_shards = [items[i::n_procs] for i in range(n_procs)]
    t1 = time.time()
    wh_map = {}
    with ProcessPoolExecutor(max_workers=n_procs) as ex:
        for res in ex.map(_worker_whisper_shard, [(i, sh, args.wav_root, args.threads_per_proc) for i, sh in enumerate(wh_shards)]):
            wh_map.update(res)
    print(f"[DualASR-MP] Whisper-large-v3 finished {len(wh_map)} items in {time.time()-t1:.1f}s", flush=True)

    out_rows = []
    for it in items:
        iid = it["id"]
        ref = it.get("ref", "")
        wh = wh_map.get(iid, "")
        w2v = w2v_map.get(iid, "")
        row = {
            "id": iid, "ref": ref,
            "whisper_raw": wh, "whisper_norm": norm_en(wh),
            "wav2vec2_raw": w2v, "wav2vec2_norm": norm_en(w2v),
        }
        if ref:
            row["whisper_exact"] = (norm_en(wh) == norm_en(ref))
            row["wav2vec2_exact"] = (norm_en(w2v) == norm_en(ref))
            row["dual_exact"] = row["whisper_exact"] and row["wav2vec2_exact"]
            row["whisper_wer"] = word_error_rate(ref, wh)
            row["wav2vec2_wer"] = word_error_rate(ref, w2v)
        out_rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out_rows, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    n_dual = sum(1 for r in out_rows if r.get("dual_exact"))
    n_wh = sum(1 for r in out_rows if r.get("whisper_exact"))
    n_w2v = sum(1 for r in out_rows if r.get("wav2vec2_exact"))
    print(f"[DualASR-MP] DONE -> {args.out} | Whisper={n_wh}/{len(out_rows)}, Wav2Vec2={n_w2v}/{len(out_rows)}, Dual={n_dual}/{len(out_rows)}", flush=True)


if __name__ == "__main__":
    main()
