"""Comprehensive scorer & statistical aggregator for SpectroBench.

Computes all primary & secondary metrics, Wilson 95% CIs, exact binomial / McNemar tests,
valid-format rates, AST zero-DSP pass rates, upper/lower bounds, public vs private split
consistency, and Reading-vs-Drawing model-level correlation.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest, spearmanr, pearsonr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def norm_en(s):
    s = re.sub(r"[^a-zA-Z0-9 '\-]", " ", (s or "").lower()).replace("-", " ")
    nmap = {
        "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
        "10": "ten", "11": "eleven", "12": "twelve",
    }
    return " ".join(nmap.get(w, w) for w in s.split() if w.strip())


def wer(ref, hyp):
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
    return dp[len(r)][len(h)] / float(len(r))


def load_latest_records(jsonl_path):
    """Deduplicate by (id, eval_mode), keeping the latest ok==True record (or latest overall)."""
    recs = {}
    if not os.path.exists(jsonl_path):
        return recs
    with open(jsonl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            key = (r["id"], r["eval_mode"])
            prev = recs.get(key)
            if prev is None or (r.get("ok") and not prev.get("ok")) or (r.get("ok") == prev.get("ok")):
                recs[key] = r
    return recs


def mcnemar_paired(job_ids, recs, by_id, gt_fn, pred_norm_fn=lambda x: x):
    """Exact paired McNemar test between visual ('read') and 'text_only' modes."""
    n11 = n10 = n01 = n00 = 0
    for jid, base_id in job_ids:
        rv = recs.get((jid, "read"))
        rt = recs.get((jid, "text_only"))
        if not rv or not rt or not rv.get("ok") or not rt.get("ok"):
            continue
        gt = gt_fn(by_id[base_id])
        cv = bool(rv.get("valid_format") and pred_norm_fn(rv.get("final_answer", "")) == gt)
        ct = bool(rt.get("valid_format") and pred_norm_fn(rt.get("final_answer", "")) == gt)
        if cv and ct:
            n11 += 1
        elif cv and not ct:
            n10 += 1
        elif not cv and ct:
            n01 += 1
        else:
            n00 += 1
    tot = n11 + n10 + n01 + n00
    disc = n10 + n01
    p_2sided = float(binomtest(n10, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    p_greater = float(binomtest(n10, disc, 0.5, alternative="greater").pvalue) if disc > 0 else 1.0
    return {
        "n_paired": tot, "both_right": n11, "vis_only_right": n10, "txt_only_right": n01, "both_wrong": n00,
        "delta_pp": round(((n10 - n01) / tot) * 100.0, 2) if tot else 0.0,
        "mcnemar_p_2sided": round(p_2sided, 6),
        "mcnemar_p_greater": round(p_greater, 6),
    }


def score_model_reading(manifest_items, recs):
    by_id = {it["id"]: it for it in manifest_items}
    out = {}

    # Helper for simple exact accuracy tasks
    def eval_exact(job_ids, eval_mode, gt_fn, pred_norm_fn=lambda x: x):
        k = n = valid = 0
        lat, tt = [], []
        by_sub = defaultdict(lambda: [0, 0])
        by_split = defaultdict(lambda: [0, 0])
        for jid, base_id in job_ids:
            r = recs.get((jid, eval_mode))
            if not r or not r.get("ok"):
                continue
            n += 1
            it = by_id[base_id]
            sub = it.get("subtask", "all")
            spl = it.get("split", "all")
            by_sub[sub][1] += 1
            by_split[spl][1] += 1
            lat.append(r.get("elapsed_s", 0.0))
            tt.append(r.get("thinking_tokens", 0) or 0)
            if r.get("valid_format"):
                valid += 1
                if pred_norm_fn(r.get("final_answer", "")) == gt_fn(it):
                    k += 1
                    by_sub[sub][0] += 1
                    by_split[spl][0] += 1
        return {
            "k": k, "n": n, "acc": round(k / n, 4) if n else 0.0, "ci95": wilson_ci(k, n),
            "valid_n": valid, "valid_rate": round(valid / n, 4) if n else 0.0,
            "mean_s": round(float(np.mean(lat)), 1) if lat else 0.0,
            "mean_think_tok": round(float(np.mean(tt)), 1) if tt else 0.0,
            "by_subtask": {s: {"k": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else 0.0} for s, v in sorted(by_sub.items())},
            "by_split": {s: {"k": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else 0.0} for s, v in sorted(by_split.items())},
        }

    r1 = [x for x in manifest_items if x["task"] == "R1"]
    r1_mc_jobs = [(f"{x['id']}_mc10", x["id"]) for x in r1]
    out["R1_open"] = eval_exact([(f"{x['id']}_open", x["id"]) for x in r1], "read", lambda it: norm_en(it["ground_truth_word"]), norm_en)
    out["R1_mc10"] = eval_exact(r1_mc_jobs, "read", lambda it: it["ground_truth_mc10"], lambda s: s.strip().upper())
    out["R1_mc10_text_only"] = eval_exact(r1_mc_jobs, "text_only", lambda it: it["ground_truth_mc10"], lambda s: s.strip().upper())
    out["R1_mc10"]["vs_text_only"] = mcnemar_paired(r1_mc_jobs, recs, by_id, lambda it: it["ground_truth_mc10"], lambda s: s.strip().upper())

    # R2: Exact + Active Decision-Level + Same-Item Paired McNemar (Vowel vs Onset on n=50; Onset vs Coda on n=50)
    r2 = [x for x in manifest_items if x["task"] == "R2"]
    r2_base = eval_exact([(x["id"], x["id"]) for x in r2], "read", lambda it: it["ground_truth"], lambda s: s.strip().upper())
    v_k = v_n = on_k = on_n = cd_k = cd_n = 0
    vo_v_only = vo_on_only = oc_on_only = oc_cd_only = 0
    for it in r2:
        r = recs.get((it["id"], "read"))
        if not r or not r.get("ok"):
            continue
        ans = (r.get("final_answer") or "").strip().upper() if r.get("valid_format") else ""
        gt_p = it["opt_parsed"][it["ground_truth"]]
        pr_p = it["opt_parsed"].get(ans) if ans in it["opt_parsed"] else None
        vc = bool(pr_p and pr_p["vowel"] == gt_p["vowel"])
        onc = bool(pr_p and pr_p["onset"] == gt_p["onset"])
        cdc = bool(pr_p and pr_p["coda"] == gt_p["coda"])
        if it["has_vowel_contrast"]:
            v_n += 1
            if vc: v_k += 1
        if it["has_onset_contrast"]:
            on_n += 1
            if onc: on_k += 1
        if it["has_coda_contrast"]:
            cd_n += 1
            if cdc: cd_k += 1
        if it["subtask"] == "vowel_x_onset":
            if vc and not onc: vo_v_only += 1
            elif onc and not vc: vo_on_only += 1
        elif it["subtask"] == "onset_x_coda":
            if onc and not cdc: oc_on_only += 1
            elif cdc and not onc: oc_cd_only += 1
    c_k, c_n = on_k + cd_k, on_n + cd_n
    d_k, d_n = v_k + c_k, v_n + c_n
    r2_base["decisions"] = {
        "vowel": {"k": v_k, "n": v_n, "acc": round(v_k / v_n, 4) if v_n else 0.0, "ci95": wilson_ci(v_k, v_n),
                  "p_1sided": round(float(binomtest(v_k, v_n, 0.5, alternative="greater").pvalue), 6) if v_n else 1.0},
        "onset": {"k": on_k, "n": on_n, "acc": round(on_k / on_n, 4) if on_n else 0.0},
        "coda": {"k": cd_k, "n": cd_n, "acc": round(cd_k / cd_n, 4) if cd_n else 0.0},
        "consonant": {"k": c_k, "n": c_n, "acc": round(c_k / c_n, 4) if c_n else 0.0, "ci95": wilson_ci(c_k, c_n),
                      "p_1sided": round(float(binomtest(c_k, c_n, 0.5, alternative="greater").pvalue), 6) if c_n else 1.0},
        "all": {"k": d_k, "n": d_n, "acc": round(d_k / d_n, 4) if d_n else 0.0, "ci95": wilson_ci(d_k, d_n),
                "p_1sided": round(float(binomtest(d_k, d_n, 0.5, alternative="greater").pvalue), 6) if d_n else 1.0},
        "paired_vowel_vs_onset_n50": {
            "vowel_only": vo_v_only, "onset_only": vo_on_only,
            "mcnemar_p_2sided": round(float(binomtest(vo_v_only, vo_v_only + vo_on_only, 0.5).pvalue), 4) if (vo_v_only + vo_on_only) else 1.0,
        },
        "paired_onset_vs_coda_n50": {
            "onset_only": oc_on_only, "coda_only": oc_cd_only,
            "mcnemar_p_2sided": round(float(binomtest(oc_on_only, oc_on_only + oc_cd_only, 0.5).pvalue), 4) if (oc_on_only + oc_cd_only) else 1.0,
        },
    }
    out["R2"] = r2_base
    out["R2_text_only"] = eval_exact([(x["id"], x["id"]) for x in r2], "text_only", lambda it: it["ground_truth"], lambda s: s.strip().upper())
    out["R2"]["vs_text_only"] = mcnemar_paired([(x["id"], x["id"]) for x in r2], recs, by_id, lambda it: it["ground_truth"], lambda s: s.strip().upper())

    # R3: WER (primary!) + exact match, by length 2/3/4/5w
    r3 = [x for x in manifest_items if x["task"] == "R3"]
    wers, exacts, valid_n = [], 0, 0
    tot_edits, tot_ref_words = 0, 0
    by_sub_w = defaultdict(lambda: [0, 0, 0, 0])  # edits, ref_words, exact, n
    by_spl_w = defaultdict(lambda: [0, 0, 0, 0])
    for it in r3:
        r = recs.get((it["id"], "read"))
        if not r or not r.get("ok"):
            continue
        ref = norm_en(it["ground_truth"])
        ref_len = len(ref.split())
        if r.get("valid_format"):
            valid_n += 1
            hyp = norm_en(r.get("final_answer", ""))
        else:
            hyp = ""
        w = wer(ref, hyp)
        ed = int(round(w * ref_len))
        wers.append(w)
        tot_edits += ed
        tot_ref_words += ref_len
        ex = int(hyp == ref)
        exacts += ex
        s = it["subtask"]; sp = it.get("split", "all")
        by_sub_w[s][0] += ed; by_sub_w[s][1] += ref_len; by_sub_w[s][2] += ex; by_sub_w[s][3] += 1
        by_spl_w[sp][0] += ed; by_spl_w[sp][1] += ref_len; by_spl_w[sp][2] += ex; by_spl_w[sp][3] += 1
    n3 = len(wers)
    out["R3"] = {
        "n": n3,
        "micro_wer": round(tot_edits / max(tot_ref_words, 1), 4),
        "macro_wer": round(float(np.mean(wers)), 4) if wers else 1.0,
        "word_acc_1_minus_wer": round(max(0.0, 1.0 - tot_edits / max(tot_ref_words, 1)), 4),
        "exact_k": exacts, "exact_acc": round(exacts / n3, 4) if n3 else 0.0,
        "valid_rate": round(valid_n / n3, 4) if n3 else 0.0,
        "by_subtask": {
            s: {"n": v[3], "micro_wer": round(v[0] / max(v[1], 1), 4), "exact_acc": round(v[2] / max(v[3], 1), 4)}
            for s, v in sorted(by_sub_w.items())
        },
        "by_split": {
            s: {"n": v[3], "micro_wer": round(v[0] / max(v[1], 1), 4), "exact_acc": round(v[2] / max(v[3], 1), 4)}
            for s, v in sorted(by_spl_w.items())
        },
    }

    # R4: 50 Mandarin tones (per-tone acc), 25 Chords (MC4 + text-only), 25 Random Melodies (per-note acc)
    r4_t = [x for x in manifest_items if x["task"] == "R4" and x["subtask"] == "mandarin_tone"]
    tk = tn = tex = tvalid = tn_items = 0
    t_by_split = defaultdict(lambda: [0, 0])
    for it in r4_t:
        r = recs.get((it["id"], "read"))
        if not r or not r.get("ok"):
            continue
        tn_items += 1
        gt = it["ground_truth"].split(",")
        tn += len(gt)
        t_by_split[it.get("split", "all")][1] += len(gt)
        if r.get("valid_format"):
            tvalid += 1
            pr = re.findall(r"[1234]", r.get("final_answer", ""))
            hit = sum(1 for a, b in zip(gt, pr) if a == b)
            tk += hit
            t_by_split[it.get("split", "all")][0] += hit
            if hit == len(gt) and len(pr) == len(gt):
                tex += 1
    out["R4_tone"] = {
        "n_items": tn_items, "tone_k": tk, "tone_n": tn,
        "per_tone_acc": round(tk / tn, 4) if tn else 0.0, "ci95": wilson_ci(tk, tn),
        "exact_seq_k": tex, "exact_seq_acc": round(tex / tn_items, 4) if tn_items else 0.0,
        "valid_rate": round(tvalid / tn_items, 4) if tn_items else 0.0,
        "by_split": {s: {"k": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else 0.0} for s, v in sorted(t_by_split.items())},
    }

    r4_c = [x for x in manifest_items if x["task"] == "R4" and x["subtask"] == "chord_mc4"]
    r4_c_jobs = [(x["id"], x["id"]) for x in r4_c]
    out["R4_chord"] = eval_exact(r4_c_jobs, "read", lambda it: it["ground_truth"], lambda s: s.strip().upper())
    out["R4_chord_text_only"] = eval_exact(r4_c_jobs, "text_only", lambda it: it["ground_truth"], lambda s: s.strip().upper())
    out["R4_chord"]["vs_text_only"] = mcnemar_paired(r4_c_jobs, recs, by_id, lambda it: it["ground_truth"], lambda s: s.strip().upper())

    r4_m = [x for x in manifest_items if x["task"] == "R4" and x["subtask"] == "random_melody"]
    enharm = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#"}
    def _norm_note(n):
        m = re.fullmatch(r"([A-G][#B]?)(\d)", n.upper())
        if not m:
            return n.upper()
        return enharm.get(m.group(1), m.group(1)) + m.group(2)

    mk = mn = mex = mvalid = mn_items = 0
    m_by_len = defaultdict(lambda: [0, 0])
    m_by_split = defaultdict(lambda: [0, 0])
    for it in r4_m:
        r = recs.get((it["id"], "read"))
        if not r or not r.get("ok"):
            continue
        mn_items += 1
        gt = [_norm_note(x) for x in it["notes"]]
        mn += len(gt)
        lkey = f"{len(gt)}notes"
        m_by_len[lkey][1] += len(gt)
        m_by_split[it.get("split", "all")][1] += len(gt)
        if r.get("valid_format"):
            mvalid += 1
            # Re-parse FINAL_ANSWER from raw text preserving lowercase 'b' flats (e.g., Bb4 -> A#4)
            raw_txt = r.get("text") or ""
            m_fa = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", raw_txt, flags=re.I)
            fa_str = m_fa[-1].strip() if m_fa else (r.get("final_answer") or "")
            raw_notes = re.findall(r"(?<![A-Za-z])([A-Ga-g][#b]?[0-9])(?![A-Za-z0-9])", fa_str)
            pr = [_norm_note(x) for x in raw_notes]
            hit = sum(1 for a, b in zip(gt, pr) if a == b)
            mk += hit
            m_by_len[lkey][0] += hit
            m_by_split[it.get("split", "all")][0] += hit
            if hit == len(gt) and len(pr) == len(gt):
                mex += 1
    out["R4_melody"] = {
        "n_items": mn_items, "note_k": mk, "note_n": mn,
        "per_note_acc": round(mk / mn, 4) if mn else 0.0, "ci95": wilson_ci(mk, mn),
        "exact_seq_k": mex, "exact_seq_acc": round(mex / mn_items, 4) if mn_items else 0.0,
        "valid_rate": round(mvalid / mn_items, 4) if mn_items else 0.0,
        "by_length": {s: {"k": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else 0.0} for s, v in sorted(m_by_len.items())},
        "by_split": {s: {"k": v[0], "n": v[1], "acc": round(v[0] / v[1], 4) if v[1] else 0.0} for s, v in sorted(m_by_split.items())},
    }

    # Aggregate Reading Macro Score (equal weight across R1_open, R1_mc10, R2_exact, R3_word_acc, R4_avg)
    r4_avg = np.mean([out["R4_tone"]["per_tone_acc"], out["R4_chord"]["acc"], out["R4_melody"]["per_note_acc"]])
    out["R4_macro"] = round(float(r4_avg), 4)
    out["Read_macro"] = round(float(np.mean([
        out["R1_open"]["acc"], out["R1_mc10"]["acc"], out["R2"]["acc"], out["R3"]["word_acc_1_minus_wer"], r4_avg
    ])), 4)
    # Public vs Private Read_macro check
    split_macro = {}
    for spl in ("public", "private"):
        r1o_s = out["R1_open"]["by_split"].get(spl, {}).get("acc", 0.0)
        r1m_s = out["R1_mc10"]["by_split"].get(spl, {}).get("acc", 0.0)
        r2_s = out["R2"]["by_split"].get(spl, {}).get("acc", 0.0)
        r3_s = max(0.0, 1.0 - out["R3"]["by_split"].get(spl, {}).get("micro_wer", 1.0))
        r4_s = float(np.mean([
            out["R4_tone"]["by_split"].get(spl, {}).get("acc", 0.0),
            out["R4_chord"]["by_split"].get(spl, {}).get("acc", 0.0),
            out["R4_melody"]["by_split"].get(spl, {}).get("acc", 0.0),
        ]))
        split_macro[spl] = round(float(np.mean([r1o_s, r1m_s, r2_s, r3_s, r4_s])), 4)
    out["Read_macro_by_split"] = split_macro
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--res-dir", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--draw-scores", default="", help="Optional JSON from drawing Dual-ASR & D3 pitch evaluation")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    draw_scores = json.load(open(args.draw_scores, encoding="utf-8")) if (args.draw_scores and os.path.exists(args.draw_scores)) else {}

    summary = {"models": {}, "correlations": {}}
    for m in models:
        recs = load_latest_records(os.path.join(args.res_dir, f"{m}.jsonl"))
        read_s = score_model_reading(manifest, recs)
        # Collect logged model versions, channel provenance, & median thinking tokens
        mvs = sorted({r.get("model_version", m) for r in recs.values() if r.get("ok") and r.get("model_version")})
        tts = [r.get("thinking_tokens", 0) or 0 for r in recs.values() if r.get("ok") and r.get("eval_mode") == "read"]
        tt_pos_rd = sum(1 for r in recs.values() if r.get("ok") and r.get("eval_mode") in ("read", "draw") and (r.get("thinking_tokens") or 0) > 0)
        b_srcs = sorted({str(((r.get("usage") or {}).get("billing_usage") or {}).get("source")) for r in recs.values() if r.get("ok")})
        summary["models"][m] = {
            "model_versions": mvs,
            "total_ok_calls": sum(1 for r in recs.values() if r.get("ok")),
            "read_draw_tt_pos_count": tt_pos_rd,
            "billing_sources": b_srcs,
            "median_read_think_tokens": round(float(np.median(tts)), 1) if tts else 0.0,
            "reading": read_s,
            "drawing": draw_scores.get("models", {}).get(m, {}),
        }

    # Compute Reading vs Drawing correlation if drawing scores present
    r_vec, d_vec, m_names = [], [], []
    for m in models:
        ds = summary["models"][m]["drawing"]
        if ds and "Draw_macro" in ds:
            r_vec.append(summary["models"][m]["reading"]["Read_macro"])
            d_vec.append(ds["Draw_macro"])
            m_names.append(m)
    if len(r_vec) >= 3:
        rho, p_rho = spearmanr(r_vec, d_vec)
        pr, p_pr = pearsonr(r_vec, d_vec)
        summary["correlations"] = {
            "n_models": len(r_vec),
            "models": m_names,
            "read_macro": r_vec,
            "draw_macro": d_vec,
            "spearman_rho": round(float(rho), 4),
            "spearman_p": round(float(p_rho), 4),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(p_pr), 4),
        }

    if draw_scores.get("bounds"):
        summary["drawing_bounds"] = draw_scores["bounds"]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(summary, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved summary -> {args.out}")
    # Print compact table
    print("\n=== READING SUMMARY ===")
    print(f"{'Model':20s} | {'R1_op':>6s} {'R1_10':>6s} {'(txt)':>6s} | {'R2_ex':>6s} {'R2_vw':>6s} {'R2_cn':>6s} {'(txt)':>6s} | {'R3_WER':>6s} | {'R4_tn':>6s} {'R4_ch':>6s} {'(txt)':>6s} {'R4_ml':>6s}")
    for m in models:
        rd = summary["models"][m]["reading"]
        print(
            f"{m:20s} | {rd['R1_open']['acc']*100:5.1f}% {rd['R1_mc10']['acc']*100:5.1f}% {rd['R1_mc10_text_only']['acc']*100:5.1f}% | "
            f"{rd['R2']['acc']*100:5.1f}% {rd['R2']['decisions']['vowel']['acc']*100:5.1f}% {rd['R2']['decisions']['consonant']['acc']*100:5.1f}% {rd['R2_text_only']['acc']*100:5.1f}% | "
            f"{rd['R3']['micro_wer']*100:5.1f}% | "
            f"{rd['R4_tone']['per_tone_acc']*100:5.1f}% {rd['R4_chord']['acc']*100:5.1f}% {rd['R4_chord_text_only']['acc']*100:5.1f}% {rd['R4_melody']['per_note_acc']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
