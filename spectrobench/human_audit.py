"""Generate a self-contained blind human listening audit HTML sheet for D1/D2 painted speech.

Selects a stratified sample of 30 painted D1/D2 audio files across models (mix of Dual-ASR exact hits,
Whisper-only hits, and failures), embeds base64 WAV audio players + painted spectrogram previews,
and hides ground-truth / ASR labels behind a reveal toggle so human listeners can verify
intelligibility blind.
"""
import argparse
import base64
import html
import io
import json
import os
import random
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wav_to_spec_b64(wav_path):
    sr, y = wavfile.read(wav_path)
    y = y.astype(np.float32) / 32768.0
    f, t, Z = stft(y, fs=sr, nperseg=256, noverlap=224, nfft=1024)
    mag = np.abs(Z)
    S_db = 20.0 * np.log10(np.maximum(mag, 1e-6))
    S_db = np.clip(S_db - np.max(S_db), -55.0, 0.0)
    fig, ax = plt.subplots(figsize=(4.2, 1.5), dpi=110)
    ax.imshow(S_db, origin="lower", aspect="auto", cmap="gray_r",
              extent=[0, t[-1] if len(t) else 1.0, 0, sr / 2000.0], vmin=-55, vmax=0)
    ax.set_ylabel("kHz", fontsize=7)
    ax.set_xlabel("s", fontsize=7)
    ax.tick_params(labelsize=6)
    plt.tight_layout(pad=0.25)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec-json", required=True)
    ap.add_argument("--asr-json", required=True)
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--n-samples", type=int, default=30)
    args = ap.parse_args()

    exec_rows = json.load(open(args.exec_json, encoding="utf-8"))
    asr_map = {r["id"]: r for r in json.load(open(args.asr_json, encoding="utf-8"))}

    cands = []
    for r in exec_rows:
        if not r.get("exec_ok") or r["task"] not in ("D1", "D2"):
            continue
        ar = asr_map.get(f"{r['model_tag']}__{r['id']}")
        if not ar or not os.path.exists(r["wav"]):
            continue
        cat = "dual_hit" if ar.get("dual_exact") else ("wh_only" if ar.get("whisper_exact") else ("w2v_only" if ar.get("wav2vec2_exact") else "miss"))
        cands.append({**r, "asr": ar, "cat": cat})

    rng = random.Random(202612)
    rng.shuffle(cands)
    # Stratified pick: prioritize dual_hit (14), wh_only/w2v_only (8), miss (8), spread across models & D1/D2
    selected = []
    used = set()
    for target_cat, quota in [("dual_hit", 14), ("wh_only", 6), ("w2v_only", 2), ("miss", 8)]:
        pool = [c for c in cands if c["cat"] == target_cat]
        # round-robin by model
        by_m = {}
        for c in pool:
            by_m.setdefault(c["model_tag"], []).append(c)
        ms = sorted(by_m.keys())
        taken = 0
        while taken < quota and any(by_m.values()):
            for m in ms:
                if taken >= quota:
                    break
                if by_m[m]:
                    c = by_m[m].pop(0)
                    key = (c["model_tag"], c["id"])
                    if key not in used:
                        used.add(key)
                        selected.append(c)
                        taken += 1
    # Top up if fewer than n_samples
    for c in cands:
        if len(selected) >= args.n_samples:
            break
        key = (c["model_tag"], c["id"])
        if key not in used:
            used.add(key)
            selected.append(c)

    rng.shuffle(selected)  # Blind order!

    rows_html = []
    for idx, c in enumerate(selected, 1):
        with open(c["wav"], "rb") as f:
            wav_b64 = base64.b64encode(f.read()).decode("ascii")
        spec_b64 = wav_to_spec_b64(c["wav"])
        ar = c["asr"]
        rows_html.append(f"""
        <tr>
          <td><b>#{idx:02d}</b></td>
          <td><audio controls preload="none" src="data:audio/wav;base64,{wav_b64}"></audio></td>
          <td><img src="data:image/png;base64,{spec_b64}" style="max-width:300px;border:1px solid #ddd;"/></td>
          <td><input type="text" placeholder="Type what you hear..." style="width:180px;padding:4px;"/></td>
          <td class="secret" style="display:none;">
            <div><b>Model:</b> {html.escape(c['model_tag'])} ({html.escape(c['id'])})</div>
            <div><b>Target:</b> <code>{html.escape(c['ground_truth'])}</code></div>
            <div><b>Whisper-v3:</b> <code>{html.escape(ar.get('whisper_norm', ''))}</code></div>
            <div><b>Wav2Vec2-CTC:</b> <code>{html.escape(ar.get('wav2vec2_norm', ''))}</code></div>
            <div><b>Category:</b> {html.escape(c['cat'])}</div>
          </td>
        </tr>""")

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<title>SpectroBench D1/D2 Painted Speech Blind Human Listening Audit (n={len(selected)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1f2937; }}
  h1 {{ font-size: 20px; }}
  p {{ max-width: 900px; line-height: 1.5; }}
  button {{ padding: 8px 14px; font-size: 14px; cursor: pointer; background: #2563eb; color: #fff; border: none; border-radius: 6px; margin-bottom: 14px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; vertical-align: middle; }}
  th {{ background: #f3f4f6; }}
  code {{ background: #f3f4f6; padding: 2px 4px; border-radius: 3px; }}
</style></head><body>
<h1>SpectroBench Painted Speech (D1/D2) — Blind Human Listening Audit (n={len(selected)})</h1>
<p>Listen to each Griffin-Lim reconstructed audio clip painted from scratch by a VLM (pure 2D STFT NumPy matrix, AST zero-DSP verified). Write down what word or phrase you hear in the text box, then click <b>Toggle Ground Truth &amp; Dual-ASR</b> to check human-ASR agreement.</p>
<button onclick="document.querySelectorAll('.secret').forEach(e=>e.style.display=e.style.display==='none'?'table-cell':'none')">Toggle Ground Truth &amp; Dual-ASR</button>
<table>
  <thead><tr><th>#</th><th>Audio (96-iter GL)</th><th>Painted Spectrogram</th><th>Blind Human Transcript</th><th class="secret" style="display:none;">Ground Truth &amp; Dual-ASR</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
</body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(args.out_html)), exist_ok=True)
    with open(args.out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Wrote blind human audit HTML ({len(selected)} samples) -> {args.out_html}")


if __name__ == "__main__":
    main()
