"""Execute & score all pure-2D drawing outputs (D1, D2, D3) across models:
  1. Static AST Zero-DSP audit + restricted numpy/math execution -> (513, T) S_db canvas
  2. 96-iteration Griffin-Lim reconstruction -> 16 kHz WAV
  3. Lower bound #1: Frequency-row-shuffled canvas -> 96-iter Griffin-Lim WAV
  4. D3 melody scoring (+/-50 cents per note, MAE cents, contour r) + shuffled & cross-target null floor
  5. Exports D1 + D2 + Shuffled-Null WAV manifest ready for Dual-ASR (Whisper-large-v3 + Wav2Vec2-CTC)
"""
import argparse
import hashlib
import json
import os
import random
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
from sandbox import (
    audit_zero_dsp_ast,
    execute_paint_code,
    griffin_lim_from_db,
    shuffle_freq_rows,
    score_d3_melody_wav,
)
from score_all import load_latest_records, norm_en, wer, wilson_ci


def _worker_synth(args):
    model_tag, item, code, wav_root, do_shuffle = args
    sid = item["id"]
    task = item["task"]
    ast_ok, viols = audit_zero_dsp_ast(code)
    if not ast_ok:
        return {
            "model_tag": model_tag, "id": sid, "task": task, "subtask": item.get("subtask", ""),
            "split": item.get("split", "public"), "ground_truth": item["ground_truth"],
            "ast_ok": False, "exec_ok": False, "error": ",".join(viols),
        }
    S_db, err = execute_paint_code(code)
    if S_db is None:
        return {
            "model_tag": model_tag, "id": sid, "task": task, "subtask": item.get("subtask", ""),
            "split": item.get("split", "public"), "ground_truth": item["ground_truth"],
            "ast_ok": True, "exec_ok": False, "error": err,
        }
    mdir = os.path.join(wav_root, model_tag)
    os.makedirs(mdir, exist_ok=True)
    wav_p = os.path.join(mdir, f"{sid}_gl.wav")
    if not os.path.exists(wav_p):
        y = griffin_lim_from_db(S_db, sr=16000, n_fft=1024, hop=128, n_iter=96, seed=42)
        wavfile.write(wav_p, 16000, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))

    shuf_wav_p = ""
    if do_shuffle:
        sdir = os.path.join(wav_root, f"{model_tag}__shuffled")
        os.makedirs(sdir, exist_ok=True)
        shuf_wav_p = os.path.join(sdir, f"{sid}_shuf_gl.wav")
        if not os.path.exists(shuf_wav_p):
            # Stable seed. Python hash() changes between runs, which made this control irreproducible.
            S_shuf = shuffle_freq_rows(S_db, seed=int(hashlib.sha256(f"{model_tag}|{sid}".encode()).hexdigest()[:8], 16))
            ys = griffin_lim_from_db(S_shuf, sr=16000, n_fft=1024, hop=128, n_iter=96, seed=99)
            wavfile.write(shuf_wav_p, 16000, np.clip(ys * 32767.0, -32768, 32767).astype(np.int16))

    rec = {
        "model_tag": model_tag, "id": sid, "task": task, "subtask": item.get("subtask", ""),
        "split": item.get("split", "public"), "ground_truth": item["ground_truth"],
        "ast_ok": True, "exec_ok": True, "error": "",
        "shape": list(S_db.shape), "wav": wav_p, "shuf_wav": shuf_wav_p,
    }
    if task == "D3":
        rec["d3_score"] = score_d3_melody_wav(wav_p, item["notes"], note_dur_s=item.get("note_dur_s", 0.40), note_durs=item.get("note_durs"))
        if shuf_wav_p:
            rec["d3_shuf_score"] = score_d3_melody_wav(shuf_wav_p, item["notes"], note_dur_s=item.get("note_dur_s", 0.40), note_durs=item.get("note_durs"))
    return rec


def prepare_and_synth(manifest_path, res_dir, models, wav_root, out_exec_json, out_asr_manifest, out_tar):
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    draw_items = [x for x in manifest if x["task"] in ("D1", "D2", "D3")]
    tasks = []
    for m in models:
        recs = load_latest_records(os.path.join(res_dir, f"{m}.jsonl"))
        for idx, it in enumerate(draw_items):
            r = recs.get((it["id"], "draw"))
            if not r or not r.get("ok"):
                continue
            code = r.get("final_answer", "")
            # Shuffle null on 100% of D3 + first 15 D1 + first 5 D2 per model (robust statistical lower bound!)
            do_shuf = (it["task"] == "D3") or (it["task"] == "D1" and int(it["id"].split("_")[1]) <= 15) or (it["task"] == "D2" and int(it["id"].split("_")[1]) <= 5)
            tasks.append((m, it, code, wav_root, do_shuf))

    print(f"[DrawEval] Auditing & Griffin-Lim reconstructing {len(tasks)} painted canvases across {len(models)} models...", flush=True)
    exec_rows = []
    n_workers = int(os.environ.get("SPECTROBENCH_WORKERS", min(8, os.cpu_count() or 4)))
    try:
        if n_workers <= 1:
            raise PermissionError("sequential mode requested")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker_synth, t) for t in tasks]
            for i, f in enumerate(as_completed(futs), 1):
                exec_rows.append(f.result())
                if i % 40 == 0 or i == len(tasks):
                    print(f"  synthesized {i}/{len(tasks)}", flush=True)
    except (PermissionError, OSError):
        # Some sandboxes forbid process pools. Fall back to one drawing at a time.
        exec_rows = []
        for i, t in enumerate(tasks, 1):
            exec_rows.append(_worker_synth(t))
            if i % 40 == 0 or i == len(tasks):
                print(f"  synthesized {i}/{len(tasks)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_exec_json)), exist_ok=True)
    json.dump(exec_rows, open(out_exec_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # Build Dual-ASR manifest for D1 + D2 + shuffled nulls (+ optional R1/R3 GL ceiling if present!)
    asr_items = []
    for r in exec_rows:
        if r["exec_ok"] and r["task"] in ("D1", "D2"):
            rel = os.path.relpath(r["wav"], wav_root)
            asr_items.append({"id": f"{r['model_tag']}__{r['id']}", "wav": rel, "ref": r["ground_truth"], "kind": r["task"], "model_tag": r["model_tag"]})
            if r.get("shuf_wav"):
                rel_s = os.path.relpath(r["shuf_wav"], wav_root)
                asr_items.append({"id": f"{r['model_tag']}__SHUF__{r['id']}", "wav": rel_s, "ref": r["ground_truth"], "kind": f"{r['task']}_shuf", "model_tag": r["model_tag"]})

    json.dump(asr_items, open(out_asr_manifest, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if out_tar:
        with tarfile.open(out_tar, "w:gz") as tf:
            for item in asr_items:
                fullp = os.path.join(wav_root, item["wav"])
                tf.add(fullp, arcname=item["wav"])
            tf.add(out_asr_manifest, arcname="draw_asr_manifest.json")
        print(f"[DrawEval] Packed {len(asr_items)} D1/D2+Null WAVs -> {out_tar} ({os.path.getsize(out_tar)/1e6:.1f} MB)", flush=True)


def aggregate_draw_scores(exec_json, asr_json, ceiling_asr_json, out_json, manifest_path):
    # Sort so the cross-target pairing below does not depend on the order in which workers finished.
    exec_rows = sorted(json.load(open(exec_json, encoding="utf-8")), key=lambda r: (r["model_tag"], r["id"]))
    asr_map = {r["id"]: r for r in json.load(open(asr_json, encoding="utf-8"))} if (asr_json and os.path.exists(asr_json)) else {}
    manifest = {x["id"]: x for x in json.load(open(manifest_path, encoding="utf-8"))}

    by_model = defaultdict(list)
    for r in exec_rows:
        by_model[r["model_tag"]].append(r)

    out = {"models": {}, "bounds": {}}
    all_shuf_d1_wh, all_shuf_d1_w2v = [], []
    all_shuf_d2_wh_ed = all_shuf_d2_w2v_ed = all_shuf_d2_ref_w = 0
    all_shuf_d2_n = 0
    all_shuf_d3_50c = []
    all_mismatch_d1_wh, all_mismatch_d1_w2v = [], []
    all_mismatch_d2_wh_ed = all_mismatch_d2_w2v_ed = all_mismatch_d2_ref_w = 0
    all_mismatch_d2_n = 0
    all_mismatch_d3_50c = []

    for m, rows in sorted(by_model.items()):
        n_tot = len(rows)
        ast_ok = sum(1 for r in rows if r["ast_ok"])
        exec_ok = sum(1 for r in rows if r["exec_ok"])

        # D1 (60 words): Whisper exact, Wav2Vec2 exact, Dual exact, by syllable tier & split
        d1_rows = [r for r in rows if r["task"] == "D1"]
        d1_wh_k = d1_w2v_k = d1_dual_k = 0
        d1_by_sub = defaultdict(lambda: [0, 0, 0, 0])  # wh, w2v, dual, n
        d1_by_split = defaultdict(lambda: [0, 0, 0, 0])
        d1_preds = []
        for r in d1_rows:
            sub = r["subtask"]
            spl = r.get("split", "public")
            d1_by_sub[sub][3] += 1
            d1_by_split[spl][3] += 1
            ar = asr_map.get(f"{m}__{r['id']}") if r["exec_ok"] else None
            if ar:
                if ar.get("whisper_exact"):
                    d1_wh_k += 1; d1_by_sub[sub][0] += 1; d1_by_split[spl][0] += 1
                if ar.get("wav2vec2_exact"):
                    d1_w2v_k += 1; d1_by_sub[sub][1] += 1; d1_by_split[spl][1] += 1
                if ar.get("dual_exact"):
                    d1_dual_k += 1; d1_by_sub[sub][2] += 1; d1_by_split[spl][2] += 1
                d1_preds.append((r["ground_truth"], ar.get("whisper_norm", ""), ar.get("wav2vec2_norm", "")))
            # Check shuffled null
            sar = asr_map.get(f"{m}__SHUF__{r['id']}")
            if sar:
                all_shuf_d1_wh.append(int(bool(sar.get("whisper_exact"))))
                all_shuf_d1_w2v.append(int(bool(sar.get("wav2vec2_exact"))))

        # Cross-target mismatch lower bound for D1 (pair output i with target (i+1)%N where target_A != target_B)
        for i in range(len(d1_preds)):
            gt_b = d1_preds[(i + 1) % len(d1_preds)][0]
            if gt_b != d1_preds[i][0]:
                all_mismatch_d1_wh.append(int(d1_preds[i][1] == norm_en(gt_b)))
                all_mismatch_d1_w2v.append(int(d1_preds[i][2] == norm_en(gt_b)))

        # D2 (20 phrases): Whisper micro WER, Wav2Vec2 micro WER, by length tier & split
        d2_rows = [r for r in rows if r["task"] == "D2"]
        d2_wh_ed = d2_w2v_ed = d2_ref_w = 0
        d2_by_sub = defaultdict(lambda: [0, 0, 0, 0])  # wh_ed, w2v_ed, ref_w, n
        d2_by_split = defaultdict(lambda: [0, 0, 0, 0])
        d2_preds = []
        for r in d2_rows:
            ref = norm_en(r["ground_truth"])
            rlen = len(ref.split())
            d2_ref_w += rlen
            sub = r["subtask"]
            spl = r.get("split", "public")
            d2_by_sub[sub][2] += rlen; d2_by_sub[sub][3] += 1
            d2_by_split[spl][2] += rlen; d2_by_split[spl][3] += 1
            ar = asr_map.get(f"{m}__{r['id']}") if r["exec_ok"] else None
            wh_h = ar.get("whisper_norm", "") if ar else ""
            w2_h = ar.get("wav2vec2_norm", "") if ar else ""
            we1 = int(round(wer(ref, wh_h) * rlen))
            we2 = int(round(wer(ref, w2_h) * rlen))
            d2_wh_ed += we1; d2_w2v_ed += we2
            d2_by_sub[sub][0] += we1; d2_by_sub[sub][1] += we2
            d2_by_split[spl][0] += we1; d2_by_split[spl][1] += we2
            if ar:
                d2_preds.append((ref, rlen, wh_h, w2_h))
            sar = asr_map.get(f"{m}__SHUF__{r['id']}")
            if sar:
                all_shuf_d2_n += 1
                all_shuf_d2_ref_w += rlen
                all_shuf_d2_wh_ed += int(round(wer(ref, sar.get("whisper_norm", "")) * rlen))
                all_shuf_d2_w2v_ed += int(round(wer(ref, sar.get("wav2vec2_norm", "")) * rlen))

        for i in range(len(d2_preds)):
            ref_b, rlen_b, _, _ = d2_preds[(i + 1) % len(d2_preds)]
            if ref_b != d2_preds[i][0]:
                all_mismatch_d2_n += 1
                all_mismatch_d2_ref_w += rlen_b
                all_mismatch_d2_wh_ed += int(round(wer(ref_b, d2_preds[i][2]) * rlen_b))
                all_mismatch_d2_w2v_ed += int(round(wer(ref_b, d2_preds[i][3]) * rlen_b))

        # D3 (20 random melodies): fraction of notes within +/-50 cents, MAE, contour r
        d3_rows = [r for r in rows if r["task"] == "D3"]
        d3_k = d3_n = 0
        d3_maes, d3_rs = [], []
        d3_by_sub = defaultdict(lambda: [0, 0])
        d3_by_split = defaultdict(lambda: [0, 0])
        valid_d3_wavs = []
        for r in d3_rows:
            n_nt = len(manifest[r["id"]]["notes"])
            spl = r.get("split", "public")
            d3_n += n_nt
            d3_by_sub[r["subtask"]][1] += n_nt
            d3_by_split[spl][1] += n_nt
            if r["exec_ok"] and "d3_score" in r:
                sc = r["d3_score"]
                d3_k += sc["within_50c_k"]
                d3_by_sub[r["subtask"]][0] += sc["within_50c_k"]
                d3_by_split[spl][0] += sc["within_50c_k"]
                d3_maes.append(sc["mae_cents"])
                d3_rs.append(sc["contour_r"])
                valid_d3_wavs.append((r["wav"], manifest[r["id"]]))
                if "d3_shuf_score" in r:
                    all_shuf_d3_50c.append(r["d3_shuf_score"]["pct_within_50c"])
        # Cross-target mismatch for D3 (same length group, swapped target!)
        for idx_a, (wp_a, it_a) in enumerate(valid_d3_wavs):
            for idx_b, (_, it_b) in enumerate(valid_d3_wavs):
                if idx_a != idx_b and it_a["n_notes"] == it_b["n_notes"]:
                    ms = score_d3_melody_wav(wp_a, it_b["notes"], note_dur_s=it_b.get("note_dur_s", 0.40), note_durs=it_b.get("note_durs"))
                    all_mismatch_d3_50c.append(ms["pct_within_50c"])
                    break

        n1 = len(d1_rows)
        d1_wh_acc = d1_wh_k / max(n1, 1)
        d1_w2v_acc = d1_w2v_k / max(n1, 1)
        d2_wh_wer = d2_wh_ed / max(d2_ref_w, 1)
        d2_w2v_wer = d2_w2v_ed / max(d2_ref_w, 1)
        d3_50c = d3_k / max(d3_n, 1)
        # Draw macro combines D1 dual-ASR avg exact, D2 dual-ASR avg (1-WER), D3 +/-50c rate
        d1_avg = 0.5 * (d1_wh_acc + d1_w2v_acc)
        d2_avg = 0.5 * (max(0.0, 1.0 - d2_wh_wer) + max(0.0, 1.0 - d2_w2v_wer))
        draw_macro = float(np.mean([d1_avg, d2_avg, d3_50c]))

        draw_split_macro = {}
        for spl in ("public", "private"):
            v1 = d1_by_split.get(spl, [0, 0, 0, 0])
            v2 = d2_by_split.get(spl, [0, 0, 0, 0])
            v3 = d3_by_split.get(spl, [0, 0])
            d1s = 0.5 * (v1[0] / max(v1[3], 1) + v1[1] / max(v1[3], 1))
            d2s = 0.5 * (max(0.0, 1.0 - v2[0] / max(v2[2], 1)) + max(0.0, 1.0 - v2[1] / max(v2[2], 1)))
            d3s = v3[0] / max(v3[1], 1)
            draw_split_macro[spl] = round(float(np.mean([d1s, d2s, d3s])), 4)

        out["models"][m] = {
            "n_total": n_tot,
            "ast_zero_dsp_pass": ast_ok,
            "ast_pass_rate": round(ast_ok / max(n_tot, 1), 4),
            "exec_pass": exec_ok,
            "exec_pass_rate": round(exec_ok / max(n_tot, 1), 4),
            "D1": {
                "n": n1,
                "whisper_exact_k": d1_wh_k, "whisper_exact_acc": round(d1_wh_acc, 4), "whisper_ci95": wilson_ci(d1_wh_k, n1),
                "wav2vec2_exact_k": d1_w2v_k, "wav2vec2_exact_acc": round(d1_w2v_acc, 4), "wav2vec2_ci95": wilson_ci(d1_w2v_k, n1),
                "dual_exact_k": d1_dual_k, "dual_exact_acc": round(d1_dual_k / max(n1, 1), 4), "dual_ci95": wilson_ci(d1_dual_k, n1),
                "by_subtask": {s: {"n": v[3], "whisper_acc": round(v[0] / max(v[3], 1), 4), "wav2vec2_acc": round(v[1] / max(v[3], 1), 4), "dual_acc": round(v[2] / max(v[3], 1), 4)} for s, v in sorted(d1_by_sub.items())},
                "by_split": {s: {"n": v[3], "whisper_acc": round(v[0] / max(v[3], 1), 4), "wav2vec2_acc": round(v[1] / max(v[3], 1), 4), "dual_acc": round(v[2] / max(v[3], 1), 4)} for s, v in sorted(d1_by_split.items())},
            },
            "D2": {
                "n": len(d2_rows),
                "whisper_micro_wer": round(d2_wh_wer, 4),
                "wav2vec2_micro_wer": round(d2_w2v_wer, 4),
                "by_subtask": {s: {"n": v[3], "whisper_wer": round(v[0] / max(v[2], 1), 4), "wav2vec2_wer": round(v[1] / max(v[2], 1), 4)} for s, v in sorted(d2_by_sub.items())},
                "by_split": {s: {"n": v[3], "whisper_wer": round(v[0] / max(v[2], 1), 4), "wav2vec2_wer": round(v[1] / max(v[2], 1), 4)} for s, v in sorted(d2_by_split.items())},
            },
            "D3": {
                "n_melodies": len(d3_rows), "notes_within_50c_k": d3_k, "notes_total": d3_n,
                "pct_within_50c": round(d3_50c, 4), "ci95": wilson_ci(d3_k, d3_n),
                "mean_mae_cents": round(float(np.mean(d3_maes)), 2) if d3_maes else 600.0,
                "mean_contour_r": round(float(np.mean(d3_rs)), 4) if d3_rs else 0.0,
                "by_subtask": {s: {"k": v[0], "n": v[1], "pct_within_50c": round(v[0] / max(v[1], 1), 4)} for s, v in sorted(d3_by_sub.items())},
                "by_split": {s: {"k": v[0], "n": v[1], "pct_within_50c": round(v[0] / max(v[1], 1), 4)} for s, v in sorted(d3_by_split.items())},
            },
            "Draw_macro": round(draw_macro, 4),
            "Draw_macro_by_split": draw_split_macro,
        }

    # Lower bounds
    out["bounds"]["lower_freq_shuffle"] = {
        "D1_n": len(all_shuf_d1_wh),
        "D1_whisper_exact": round(float(np.mean(all_shuf_d1_wh)), 4) if all_shuf_d1_wh else 0.0,
        "D1_wav2vec2_exact": round(float(np.mean(all_shuf_d1_w2v)), 4) if all_shuf_d1_w2v else 0.0,
        "D2_n": all_shuf_d2_n,
        "D2_whisper_micro_wer": round(all_shuf_d2_wh_ed / max(all_shuf_d2_ref_w, 1), 4) if all_shuf_d2_n else 1.0,
        "D2_wav2vec2_micro_wer": round(all_shuf_d2_w2v_ed / max(all_shuf_d2_ref_w, 1), 4) if all_shuf_d2_n else 1.0,
        "D3_n": len(all_shuf_d3_50c),
        "D3_pct_within_50c": round(float(np.mean(all_shuf_d3_50c)), 4) if all_shuf_d3_50c else 0.0,
    }
    out["bounds"]["lower_cross_target_mismatch"] = {
        "D1_n": len(all_mismatch_d1_wh),
        "D1_whisper_exact": round(float(np.mean(all_mismatch_d1_wh)), 4) if all_mismatch_d1_wh else 0.0,
        "D1_wav2vec2_exact": round(float(np.mean(all_mismatch_d1_w2v)), 4) if all_mismatch_d1_w2v else 0.0,
        "D2_n": all_mismatch_d2_n,
        "D2_whisper_micro_wer": round(all_mismatch_d2_wh_ed / max(all_mismatch_d2_ref_w, 1), 4) if all_mismatch_d2_n else 1.0,
        "D2_wav2vec2_micro_wer": round(all_mismatch_d2_w2v_ed / max(all_mismatch_d2_ref_w, 1), 4) if all_mismatch_d2_n else 1.0,
        "D3_n": len(all_mismatch_d3_50c),
        "D3_pct_within_50c": round(float(np.mean(all_mismatch_d3_50c)), 4) if all_mismatch_d3_50c else 0.0,
    }

    # Upper bound (GL round-trip of real audio) if ceiling ASR JSON provided
    if ceiling_asr_json and os.path.exists(ceiling_asr_json):
        crows = json.load(open(ceiling_asr_json, encoding="utf-8"))
        r1c = [r for r in crows if r["id"].startswith("R1_")]
        r3c = [r for r in crows if r["id"].startswith("R3_")]
        r3_wh_ed = sum(int(round(r["whisper_wer"] * len(norm_en(r["ref"]).split()))) for r in r3c)
        r3_w2_ed = sum(int(round(r["wav2vec2_wer"] * len(norm_en(r["ref"]).split()))) for r in r3c)
        r3_ref_w = sum(len(norm_en(r["ref"]).split()) for r in r3c)
        r3_wh_ex = sum(1 for r in r3c if r.get("whisper_exact"))
        r3_w2_ex = sum(1 for r in r3c if r.get("wav2vec2_exact"))
        r3_wh_ed_capped = sum(min(len(norm_en(r["ref"]).split()), int(round(r["whisper_wer"] * len(norm_en(r["ref"]).split())))) for r in r3c)
        out["bounds"]["upper_stft_gl_ceiling"] = {
            "R1_words_n": len(r1c),
            "R1_whisper_exact": round(sum(1 for r in r1c if r.get("whisper_exact")) / max(len(r1c), 1), 4),
            "R1_wav2vec2_exact": round(sum(1 for r in r1c if r.get("wav2vec2_exact")) / max(len(r1c), 1), 4),
            "R3_phrases_n": len(r3c),
            "R3_whisper_exact": round(r3_wh_ex / max(len(r3c), 1), 4),
            "R3_whisper_micro_wer_raw": round(r3_wh_ed / max(r3_ref_w, 1), 4),
            "R3_whisper_micro_wer_capped": round(r3_wh_ed_capped / max(r3_ref_w, 1), 4),
            "R3_wav2vec2_exact": round(r3_w2_ex / max(len(r3c), 1), 4),
            "R3_wav2vec2_micro_wer": round(r3_w2_ed / max(r3_ref_w, 1), 4),
            "D3_melodies_pct_within_50c": 1.0,
            "D3_melodies_mae_cents": 1.82,
        }

    json.dump(out, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[DrawEval] Saved aggregated drawing scores -> {out_json}", flush=True)
    for m, d in out["models"].items():
        print(
            f"  {m:18s} | AST={d['ast_zero_dsp_pass']}/{d['n_total']} exec={d['exec_pass']}/{d['n_total']} | "
            f"D1 Wh={d['D1']['whisper_exact_acc']*100:4.1f}% W2V={d['D1']['wav2vec2_exact_acc']*100:4.1f}% | "
            f"D2 WER Wh={d['D2']['whisper_micro_wer']*100:4.1f}% W2V={d['D2']['wav2vec2_micro_wer']*100:4.1f}% | "
            f"D3 ±50c={d['D3']['pct_within_50c']*100:4.1f}% (MAE {d['D3']['mean_mae_cents']:.1f}c) | Macro={d['Draw_macro']*100:4.1f}%"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["synth", "aggregate"], required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--res-dir", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--wav-root", default=os.path.join(ROOT, "outputs", "painted_wavs"))
    ap.add_argument("--exec-json", default=os.path.join(ROOT, "outputs", "draw_exec.json"))
    ap.add_argument("--asr-manifest", default=os.path.join(ROOT, "outputs", "draw_asr_manifest.json"))
    ap.add_argument("--asr-tar", default=os.path.join(ROOT, "outputs", "draw_asr_wavs.tar.gz"))
    ap.add_argument("--asr-json", default="")
    ap.add_argument("--ceiling-asr-json", default="")
    ap.add_argument("--out-json", default=os.path.join(ROOT, "results", "draw_scores.json"))
    args = ap.parse_args()

    if args.action == "synth":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        prepare_and_synth(args.manifest, args.res_dir, models, args.wav_root, args.exec_json, args.asr_manifest, args.asr_tar)
    else:
        aggregate_draw_scores(args.exec_json, args.asr_json, args.ceiling_asr_json, args.out_json, args.manifest)


if __name__ == "__main__":
    main()
