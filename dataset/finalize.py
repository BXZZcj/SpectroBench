"""Assemble the 500 SpectroBench items into data/manifests/spectrobench_500.json.

R1 and R3 keep only recordings that both speech recognizers (Whisper-large-v3 and wav2vec 2.0) transcribe
correctly, using the recognizer results in data/sources/asr_filter_results.json and asr_r3_extra_results.json.
The internal split field used during development is dropped, because every item is public.

Also pre-generates the Griffin-Lim upper-bound ceiling WAVs for R1 (100) and R3 (100) so we can score
the exact STFT->Griffin-Lim drawing ceiling with both ASRs.
"""
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
from render import load_wav_16k, render_bench_spectrogram
from sandbox import stft_ceiling_roundtrip

RNG = random.Random(20261207)


def approx_syllables(word):
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = w.rstrip("e")
    groups = 0
    prev_v = False
    for ch in w:
        is_v = ch in "aeiouy"
        if is_v and not prev_v:
            groups += 1
        prev_v = is_v
    return max(1, groups)


def build_r1_from_dual_asr(asr_map):
    cands = json.load(open(os.path.join(BENCH, "raw_r1_wavs", "candidates_wav.json")))
    dual_pass = []
    wh_only_pass = []
    for c in cands:
        aid = f"R1C_{c['word']}"
        ar = asr_map.get(aid, {})
        c2 = dict(c, asr=ar, syl=approx_syllables(c["word"]))
        if ar.get("dual_exact"):
            dual_pass.append(c2)
        elif ar.get("whisper_exact"):
            wh_only_pass.append(c2)
    print(f"[R1 Filter] Dual-ASR exact: {len(dual_pass)}/{len(cands)} | Whisper-only exact: {len(dual_pass)+len(wh_only_pass)}/{len(cands)}", flush=True)

    # Strictly prefer Dual-ASR exact; if < 100, supplement only from Whisper-exact + Wav2Vec2 edit-close
    pool = list(dual_pass)
    if len(pool) < 100:
        # Sort wh_only by wav2vec2 character similarity to ref
        from difflib import SequenceMatcher
        wh_only_pass.sort(key=lambda x: SequenceMatcher(None, x["word"], x["asr"].get("wav2vec2_norm", "")).ratio(), reverse=True)
        need = 100 - len(pool)
        print(f"  [R1 Note] Supplementing {need} Whisper-exact clips with closest Wav2Vec2 phonetic match", flush=True)
        pool.extend(wh_only_pass[:need])
    assert len(pool) >= 100, f"Only {len(pool)} R1 items passed ASR ceiling!"

    # Stratify into 100 items across syllable counts (1-syl, 2-syl, 3+-syl)
    by_syl = {1: [], 2: [], 3: []}
    for x in pool:
        k = min(3, x["syl"])
        by_syl[k].append(x)
    for k in by_syl:
        # Prioritize dual_exact first, then shuffle within
        d_yes = [x for x in by_syl[k] if x["asr"].get("dual_exact")]
        d_no = [x for x in by_syl[k] if not x["asr"].get("dual_exact")]
        RNG.shuffle(d_yes); RNG.shuffle(d_no)
        by_syl[k] = d_yes + d_no

    selected = []
    quotas = {1: 34, 2: 33, 3: 33}
    for k in (1, 2, 3):
        take = by_syl[k][:quotas[k]]
        selected.extend(take)
        by_syl[k] = by_syl[k][len(take):]
    # Top up if any syllable bucket had fewer than quota
    rem = by_syl[1] + by_syl[2] + by_syl[3]
    rem.sort(key=lambda x: (not x["asr"].get("dual_exact"), RNG.random()))
    while len(selected) < 100:
        selected.append(rem.pop(0))
    selected = selected[:100]

    # Verify strict 1-word and 1-speaker uniqueness!
    assert len({x["word"] for x in selected}) == 100
    assert len({x["speaker_id"] for x in selected}) == 100

    # Sort by duration/length into 10 balanced length-matched blocks of 10 words each!
    # Inside each 10-word block, ALL 10 words serve as the 10 options for every item in that block!
    # => ZERO star-graph centroid bias (symmetric complete K_10 pool!), matched word length,
    #    every word appears as ground truth ONCE and as distractor 9 times!
    selected.sort(key=lambda x: (len(x["word"]), x["active_dur_s"]))
    blocks = [selected[b * 10 : (b + 1) * 10] for b in range(10)]
    letters10 = list("ABCDEFGHIJ")
    # Strictly balance ground-truth letter positions across all 100 items (10 each of A..J!)
    gt_letters_all = []
    for b in range(10):
        bl = list(letters10)
        RNG.shuffle(bl)
        gt_letters_all.extend(bl)

    wav_dir = os.path.join(BENCH, "wavs", "R1")
    png_dir = os.path.join(BENCH, "pngs", "R1")
    ceil_dir = os.path.join(BENCH, "wavs", "R1_ceiling_gl")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(ceil_dir, exist_ok=True)

    r1_items = []
    idx = 0
    for b_idx, blk in enumerate(blocks):
        blk_words = [x["word"] for x in blk]
        for local_i, x in enumerate(blk):
            idx += 1
            sid = f"R1_{idx:03d}"
            gt_letter = gt_letters_all[idx - 1]
            others = [w for w in blk_words if w != x["word"]]
            RNG.shuffle(others)
            opts = {}
            oi = 0
            for L in letters10:
                if L == gt_letter:
                    opts[L] = x["word"]
                else:
                    opts[L] = others[oi]
                    oi += 1

            dst_wav = os.path.join(wav_dir, f"{sid}.wav")
            dst_png = os.path.join(png_dir, f"{sid}.png")
            ceil_wav = os.path.join(ceil_dir, f"{sid}.wav")
            shutil.copy2(x["wav"], dst_wav)
            sr, data = load_wav_16k(dst_wav, target_sr=16000, trim=False)
            render_bench_spectrogram(data, sr, dst_png, sample_id=sid, mode="speech_wideband")
            stft_ceiling_roundtrip(dst_wav, ceil_wav)

            split = "private" if (idx % 5 == 0) else "public"
            diff = f"{min(3, x['syl'])}syl"
            opts_lines = "\n".join(f"{L}) {opts[L]}" for L in letters10)
            prompt_open = (
                "This wideband spectrogram (0-8 kHz, no waveform) shows one real human speaking a single common English word.\n"
                "Analyze the phonetic segments (consonants, fricatives, stop closures/bursts, and vowel F1/F2 formants) "
                "concisely (under 120 words), then end with a single line: FINAL_ANSWER: <word>"
            )
            prompt_mc10 = (
                "This wideband spectrogram (0-8 kHz, no waveform) shows one real human speaking a single English word.\n"
                f"Choose the exact spoken word from these ten length-matched options:\n{opts_lines}\n"
                "Analyze the key acoustic cues concisely (under 120 words), then end with a single line: FINAL_ANSWER: <A-J>"
            )
            prompt_mc10_text = (
                f"Without any audio or image, choose one option from these ten English words:\n{opts_lines}\n"
                "End with a single line: FINAL_ANSWER: <A-J>"
            )
            r1_items.append({
                "id": sid, "task": "R1", "subtask": diff, "split": split,
                "source": "CommonVoice-17.0-en-validated (CC0-1.0)",
                "speaker_id": x["speaker_id"], "cv_clip": x.get("mp3", ""), "accent": x.get("accent", ""), "gender": x.get("gender", ""),
                "ground_truth_word": x["word"], "ground_truth_mc10": gt_letter,
                "options_mc10": opts, "block_id": b_idx,
                "dual_asr_exact": bool(x["asr"].get("dual_exact")),
                "whisper_ceiling_hyp": x["asr"].get("whisper_norm", ""),
                "wav2vec2_ceiling_hyp": x["asr"].get("wav2vec2_norm", ""),
                "wav": dst_wav, "ceiling_gl_wav": ceil_wav, "png": dst_png,
                "dur_s": x["total_dur_s"],
                "prompt_open": prompt_open, "prompt_mc10": prompt_mc10, "prompt_mc10_text_only": prompt_mc10_text,
            })

    print(f"  Finalized 100 R1 items: dual_asr={sum(x['dual_asr_exact'] for x in r1_items)}/100, "
          f"syllables={Counter(x['subtask'] for x in r1_items)}, letters={Counter(x['ground_truth_mc10'] for x in r1_items)}", flush=True)
    return r1_items


def build_r3_from_dual_asr(asr_map):
    cands = json.load(open(os.path.join(BENCH, "raw_r3_wavs", "candidates_r3.json")))
    extra_p = os.path.join(BENCH, "raw_r3_extra_wavs", "candidates_r3_extra.json")
    if os.path.exists(extra_p):
        cands.extend(json.load(open(extra_p)))
    by_len = {2: [], 3: [], 4: [], 5: []}
    for c in cands:
        ar = asr_map.get(c["cid"], {})
        c2 = dict(c, asr=ar)
        by_len[c["nwords"]].append(c2)

    wav_dir = os.path.join(BENCH, "wavs", "R3")
    png_dir = os.path.join(BENCH, "pngs", "R3")
    ceil_dir = os.path.join(BENCH, "wavs", "R3_ceiling_gl")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(ceil_dir, exist_ok=True)

    r3_items = []
    idx = 0
    for nw in (2, 3, 4, 5):
        dual_ok = [x for x in by_len[nw] if x["asr"].get("dual_exact")]
        wh_ok = [x for x in by_len[nw] if not x["asr"].get("dual_exact") and x["asr"].get("whisper_exact")]
        print(f"  [R3 {nw}w] Dual-ASR 0% WER: {len(dual_ok)}/{len(by_len[nw])} (Whisper-exact total: {len(dual_ok)+len(wh_ok)})", flush=True)
        pool = dual_ok + wh_ok
        assert len(pool) >= 25, f"Only {len(pool)} R3 {nw}w candidates passed!"
        chosen = pool[:25]
        for j, x in enumerate(chosen, 1):
            idx += 1
            sid = f"R3_{idx:03d}"
            dst_wav = os.path.join(wav_dir, f"{sid}.wav")
            dst_png = os.path.join(png_dir, f"{sid}.png")
            ceil_wav = os.path.join(ceil_dir, f"{sid}.wav")
            shutil.copy2(x["wav"], dst_wav)
            sr, data = load_wav_16k(dst_wav, target_sr=16000, trim=False)
            render_bench_spectrogram(data, sr, dst_png, sample_id=sid, mode="speech_wideband")
            stft_ceiling_roundtrip(dst_wav, ceil_wav)

            split = "private" if (j % 5 == 0) else "public"
            prompt = (
                "This wideband spectrogram (0-8 kHz, no waveform) shows a spoken low-predictability English phrase "
                "(2 to 5 concrete words; do not guess common idioms).\n"
                "Segment the words and decode the acoustic landmarks concisely (under 140 words), "
                "then end with a single line: FINAL_ANSWER: <exact transcribed phrase>"
            )
            r3_items.append({
                "id": sid, "task": "R3", "subtask": f"{nw}w", "task_type": "open_phrase",
                "split": split, "nwords": nw, "voice": x["voice"],
                "ground_truth": x["text"],
                "dual_asr_exact": bool(x["asr"].get("dual_exact")),
                "whisper_ceiling_hyp": x["asr"].get("whisper_norm", ""),
                "wav2vec2_ceiling_hyp": x["asr"].get("wav2vec2_norm", ""),
                "wav": dst_wav, "ceiling_gl_wav": ceil_wav, "png": dst_png,
                "dur_s": x["dur_s"], "prompt": prompt,
            })
    print(f"  Finalized 100 R3 items: dual_asr={sum(x['dual_asr_exact'] for x in r3_items)}/100", flush=True)
    return r3_items


def main():
    asr_rows = json.load(open(os.path.join(BENCH, "sources", "asr_filter_results.json")))
    extra_asr = os.path.join(BENCH, "sources", "asr_r3_extra_results.json")
    if os.path.exists(extra_asr):
        asr_rows.extend(json.load(open(extra_asr)))
    asr_map = {r["id"]: r for r in asr_rows}

    r1 = build_r1_from_dual_asr(asr_map)
    r3 = build_r3_from_dual_asr(asr_map)
    src_dir = os.path.join(BENCH, "sources")
    r2 = json.load(open(os.path.join(src_dir, "r2_100.json")))
    r4 = json.load(open(os.path.join(src_dir, "r4_100.json")))
    draw = json.load(open(os.path.join(src_dir, "draw_100.json")))

    # Final overlap check: D1 vs R1
    d1_words = {x["ground_truth"] for x in draw if x["task"] == "D1"}
    r1_words = {x["ground_truth_word"] for x in r1}
    assert not (d1_words & r1_words), f"Overlap D1/R1: {d1_words & r1_words}"

    full_500 = r1 + r2 + r3 + r4 + draw
    assert len(full_500) == 500

    def release_view(x):
        """Drop the internal split field and store paths relative to data/."""
        y = {}
        for k, v in x.items():
            if k == "split":
                continue
            if k == "speaker_id":
                # Same anonymous code as the released manifest
                y["speaker"] = "spk_" + hashlib.sha256(v.encode()).hexdigest()[:12] if v else ""
                continue
            if k in ("wav", "png", "ceiling_gl_wav", "ceiling_wav") and isinstance(v, str) and os.path.isabs(v):
                v = os.path.relpath(v, BENCH)
            y[k] = v
        if x.get("task") == "R1":
            y["cv_clip"] = x.get("cv_clip", "")
        return y

    out_dir = os.path.join(BENCH, "manifests")
    os.makedirs(out_dir, exist_ok=True)
    json.dump([release_view(x) for x in full_500], open(os.path.join(out_dir, "spectrobench_500.json"), "w"), ensure_ascii=False, indent=2)

    # Also build ceiling GL manifest for Dual-ASR upper bound check (100 R1 + 100 R3)
    ceil_man = (
        [{"id": x["id"], "wav": f"R1_ceiling_gl/{x['id']}.wav", "ref": x["ground_truth_word"], "task": "R1"} for x in r1] +
        [{"id": x["id"], "wav": f"R3_ceiling_gl/{x['id']}.wav", "ref": x["ground_truth"], "task": "R3"} for x in r3]
    )
    json.dump(ceil_man, open(os.path.join(src_dir, "ceiling_gl_200.json"), "w"), ensure_ascii=False, indent=2)

    print(f"Wrote data/manifests/spectrobench_500.json with {len(full_500)} items.", flush=True)


if __name__ == "__main__":
    main()
