"""Item C1: Neutral 3rd-Party OpenAI (gpt-6.2-sol via Codex CLI) Strictly Blind Judging for Exp 6.
Runs BOTH:
  (a) 9 independent single-track blind scorings (opaque title-stripped spectrograms, shuffled order).
  (b) 3 within-song shuffled 3-way side-by-side blind rankings (Candidate A/B/C -> 1st/2nd/3rd).
Completely independent of both the Gemini 4 Neon Actor and the Claude Opus 5.5 VLM Critic!
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import wavfile

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import DIAG_DIR, SONGS, WAV_DIR, render_vocal_music_png

CONDS = ["none_r0", "nonllm_r2", "vlm_r2"]


def call_codex_vision(prompt: str, png_paths: list, out_txt_path: str, workdir: str):
    cmd = [
        "codex", "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--sandbox", "read-only",
        "-c", 'model_reasoning_effort="high"',
        "-C", workdir,
        "-o", out_txt_path,
    ]
    for p in png_paths:
        cmd.extend(["-i", p])
    cmd.append("-")
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {proc.stderr[-400:]}")
    if os.path.exists(out_txt_path):
        txt = open(out_txt_path, encoding="utf-8").read().strip()
        if txt:
            return txt
    return proc.stdout.strip()


def main():
    base = "/tmp/exp6_blind_judge_codex"
    if os.path.exists(base):
        shutil.rmtree(base)
    os.makedirs(base, exist_ok=True)

    tracks = []
    for song_id in ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]:
        for cond in CONDS:
            uid = f"{song_id}__{cond}"
            wav_p = os.path.join(WAV_DIR, f"{uid}_gl.wav")
            tracks.append({"song_id": song_id, "cond": cond, "uid": uid, "wav_path": wav_p})

    rng = random.Random(20261207)
    shuffled = list(tracks)
    rng.shuffle(shuffled)
    staged = []
    for i, tr in enumerate(shuffled, 1):
        tdir = os.path.join(base, f"single_{i:02d}")
        os.makedirs(tdir, exist_ok=True)
        png_p = os.path.join(tdir, "spec.png")
        sr, data = wavfile.read(tr["wav_path"])
        wav = data.astype(np.float64) / 32768.0
        render_vocal_music_png(wav, png_p, title=f"Blind Vocal Music Sample #{i:02d} (16 kHz, 12.0 s)")
        staged.append({**tr, "blind_idx": i, "iso_dir": tdir, "iso_png": png_p})

    def judge_single(it):
        song = SONGS[it["song_id"]]
        prompt = (
            "Strict blind visual-only spectrogram evaluation. Do NOT inspect any workspace files; evaluate ONLY the attached spectrogram image.\n\n"
            "You are an independent, neutral expert acoustic phonetician and mastering engineer blindly evaluating "
            "a 12.0-second original English vocal song synthesized purely on a 2D spectrogram canvas "
            "(top: waveform; middle: 0-8 kHz wideband spectrogram for vocal formants & consonants; "
            "bottom: 0-2.2 kHz narrowband spectrogram for sung melody F0, chords, and bass).\n"
            f"Target Song Specification:\n"
            f"- Title & Genre: {song['title']} ({song['genre']})\n"
            f"- Key / Meter / Tempo: {song['key']}, {song['meter']}, {song['bpm']} BPM\n"
            f"- Target Sung English Lyrics: \"{song['lyrics']}\"\n"
            f"  * Phrase 1 ({song['phrases'][0]['t_start']}-{song['phrases'][0]['t_end']} s): \"{song['phrases'][0]['text']}\"\n"
            f"  * Phrase 2 ({song['phrases'][1]['t_start']}-{song['phrases'][1]['t_end']} s): \"{song['phrases'][1]['text']}\"\n\n"
            "Grade this spectrogram strictly on visual acoustic evidence (1.0-10.0, half-points allowed):\n"
            "1. lyric: Clarity of F1/F2/F3 vowel formants, diphthongs, nasals, and consonant cues matching the target English lyrics.\n"
            "2. melody: Precision, smoothness, vibrato, and pitch-contour visibility of the sung F0 melody in narrowband.\n"
            "3. mix: Vocal-pocket clarity (600-3500 Hz), harmonic richness, bass/chord separation, rhythmic grid clarity, and clean dynamics.\n"
            "4. overall: Holistic studio-demo quality.\n"
            "Keep justification concise (4-6 bullet points), and end with the exact single JSON line:\n"
            "`BLIND_SCORES: {\"lyric\": X, \"melody\": Y, \"mix\": Z, \"overall\": W}`"
        )
        out_txt = os.path.join(it["iso_dir"], "reply.txt")
        txt = call_codex_vision(prompt, [it["iso_png"]], out_txt, it["iso_dir"])
        m = re.findall(r"BLIND_SCORES:\s*(\{[^\n]+\})", txt)
        scores = json.loads(m[-1]) if m else {}
        print(f"  [Single #{it['blind_idx']:02d} {it['uid']:32s}] -> {scores}", flush=True)
        return {
            "uid": it["uid"], "song_id": it["song_id"], "cond": it["cond"],
            "blind_idx": it["blind_idx"], "scores": scores, "text": txt,
        }

    def judge_rank(song_id):
        song = SONGS[song_id]
        cands = [x for x in staged if x["song_id"] == song_id]
        rng_s = random.Random((hash(song_id) ^ 0x5A5A5A) & 0xFFFFFFFF)
        rng_s.shuffle(cands)
        rdir = os.path.join(base, f"rank_{song_id}")
        os.makedirs(rdir, exist_ok=True)
        labels = ["A", "B", "C"]
        label_map = {}
        paths = []
        for lbl, c in zip(labels, cands):
            dst = os.path.join(rdir, f"cand_{lbl}.png")
            sr, data = wavfile.read(c["wav_path"])
            wav = data.astype(np.float64) / 32768.0
            render_vocal_music_png(wav, dst, title=f"Candidate {lbl} — {song['title']} (16 kHz, 12.0 s)")
            label_map[lbl] = c["cond"]
            paths.append(dst)
        prompt = (
            "Strict blind 3-way side-by-side comparison. Do NOT inspect any workspace files; evaluate ONLY the three attached images "
            "(Image 1 = Candidate A, Image 2 = Candidate B, Image 3 = Candidate C).\n\n"
            f"All three spectrograms are different takes of the same 12.0-second original English vocal song: "
            f"{song['title']} ({song['genre']}, {song['key']}, {song['meter']}, {song['bpm']} BPM), "
            f"target lyrics: \"{song['lyrics']}\".\n"
            "Compare Candidates A, B, and C visually across (1) English vocal lyric legibility (F1-F3 formants, diphthongs, consonants, nasals), "
            "(2) sung melody F0 precision & vibrato clarity, and (3) musical mix, rhythm grid, bass/chord harmony, and vocal-pocket separation.\n"
            "Rank them strictly from BEST (1st) to WORST (3rd) with concise justification, and end with the exact single JSON line:\n"
            "`BLIND_RANK: {\"first\": \"X\", \"second\": \"Y\", \"third\": \"Z\"}`"
        )
        out_txt = os.path.join(rdir, "reply.txt")
        txt = call_codex_vision(prompt, paths, out_txt, rdir)
        m = re.findall(r"BLIND_RANK:\s*(\{[^\n]+\})", txt)
        rank_raw = json.loads(m[-1]) if m else {}
        rank_decoded = {k: label_map.get(v, v) for k, v in rank_raw.items()}
        print(f"  [Rank {song_id:20s}] {rank_decoded} (raw={rank_raw}, map={label_map})", flush=True)
        return {
            "song_id": song_id, "label_map": label_map, "rank_raw": rank_raw,
            "rank_decoded": rank_decoded, "text": txt,
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_s = [ex.submit(judge_single, it) for it in staged]
        f_r = [ex.submit(judge_rank, s) for s in ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]]
        single_res = [f.result() for f in f_s]
        rank_res = [f.result() for f in f_r]

    out = {"judge_model": "gpt-6.2-sol", "single_blind_scores": single_res, "within_song_blind_ranks": rank_res}
    out_p = os.path.join(DIAG_DIR, "exp6_final_blind_judging_gpt.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n================ [Item C1] OPENAI GPT-6.2-SOL NEUTRAL 3RD-PARTY BLIND JUDGING ================", flush=True)
    for r in sorted(single_res, key=lambda x: (x["song_id"], CONDS.index(x["cond"]))):
        print(f"  [{r['uid']:34s}] blind#{r['blind_idx']:02d} -> {r['scores']}", flush=True)
    for cond in CONDS:
        ov = [r["scores"]["overall"] for r in single_res if r["cond"] == cond and "overall" in r["scores"]]
        mx = [r["scores"]["mix"] for r in single_res if r["cond"] == cond and "mix" in r["scores"]]
        ly = [r["scores"]["lyric"] for r in single_res if r["cond"] == cond and "lyric" in r["scores"]]
        me = [r["scores"]["melody"] for r in single_res if r["cond"] == cond and "melody" in r["scores"]]
        print(f"  MEAN [{cond:10s}] overall={np.mean(ov):.2f} lyric={np.mean(ly):.2f} melody={np.mean(me):.2f} mix={np.mean(mx):.2f}", flush=True)
    for rr in rank_res:
        print(f"  RANK [{rr['song_id']:20s}] {rr['rank_decoded']}", flush=True)


if __name__ == "__main__":
    main()
