"""Exp 6 Final Blind Cross-Family VLM Judging & Demo Packaging:
1. Re-renders title-stripped (condition-blinded!) 3-panel PNGs for all 9 final tracks
   (3 songs x {None R0, Non-LLM R2, VLM R2}) into opaque directories `/tmp/exp6_blind_judge/`.
2. Runs strictly blinded Claude Opus 5.5 (--effort high, Read ONLY, stdin=DEVNULL):
   (a) Independent single-track blind scoring (9 opaque calls, shuffled order, 1-10 rubric).
   (b) Within-song shuffled 3-way blind ranking (3 calls, cand_A/B/C per song -> 1st/2nd/3rd).
3. Copies all 9 final WAVs + PNGs cleanly to artifacts `/vocal_song_demos/` for user listening.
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
from engine import DIAG_DIR, PNG_DIR, SONGS, WAV_DIR, render_vocal_music_png

ARTIFACTS_DIR = os.environ.get("SPECTROBENCH_DEMO_DIR", os.path.join(ROOT, "outputs"))
DEMO_DIR = os.path.join(ARTIFACTS_DIR, "vocal_song_demos")
os.makedirs(DEMO_DIR, exist_ok=True)

CONDS = ["none_r0", "nonllm_r2", "vlm_r2"]


def stage_blind_pngs():
    base = "/tmp/exp6_blind_judge"
    if os.path.exists(base):
        shutil.rmtree(base)
    os.makedirs(base, exist_ok=True)

    tracks = []
    for song_id in ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]:
        for cond in CONDS:
            uid = f"{song_id}__{cond}"
            wav_p = os.path.join(WAV_DIR, f"{uid}_gl.wav")
            tracks.append({"song_id": song_id, "cond": cond, "uid": uid, "wav_path": wav_p})

    rng = random.Random(20261206)
    shuffled = list(tracks)
    rng.shuffle(shuffled)

    staged = []
    for i, tr in enumerate(shuffled, 1):
        d = os.path.join(base, f"track_{i:02d}")
        os.makedirs(d, exist_ok=True)
        png_p = os.path.join(d, "spec.png")
        sr, data = wavfile.read(tr["wav_path"])
        wav = data.astype(np.float64) / 32768.0
        # STRICTLY OPAQUE TITLE (ZERO condition/round info!)
        render_vocal_music_png(wav, png_p, title=f"Blind Vocal Music Sample #{i:02d} (16 kHz, 12.0 s)")
        staged.append({**tr, "blind_idx": i, "iso_dir": d, "iso_png": png_p})
    return staged


def judge_single(item):
    song = SONGS[item["song_id"]]
    iso_png = item["iso_png"]
    iso_dir = item["iso_dir"]
    prompt = (
        f"Strict blind visual-only spectrogram judging: use the Read tool ONLY on `{iso_png}` and NO other files.\n\n"
        "You are an expert acoustic phonetician and mastering engineer blindly evaluating a 12.0-second original English vocal song "
        "synthesized purely on a 2D spectrogram canvas (top: waveform; middle: 0-8 kHz wideband for vocal formants & consonants; "
        "bottom: 0-2.2 kHz narrowband for sung melody F0, chords, and bass).\n"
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
    cmd = [
        os.environ.get("SPECTROBENCH_CLAUDE_CLI", "claude"), "-p", prompt,
        "--model", "claude-opus-5-5",
        "--effort", "high",
        "--no-session-persistence",
        "--allowedTools", "Read",
        "--add-dir", iso_dir,
        "--output-format", "json",
    ]
    proc = subprocess.run(cmd, cwd=iso_dir, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"Blind judge error on {item['uid']}: {proc.stderr}")
    txt = json.loads(proc.stdout).get("result", "")
    m = re.findall(r"BLIND_SCORES:\s*(\{[^\n]+\})", txt)
    scores = json.loads(m[-1]) if m else {}
    return {
        "uid": item["uid"],
        "song_id": item["song_id"],
        "cond": item["cond"],
        "blind_idx": item["blind_idx"],
        "scores": scores,
        "text": txt,
    }


def judge_within_song_rank(song_id, staged):
    song = SONGS[song_id]
    cands = [x for x in staged if x["song_id"] == song_id]
    rng = random.Random(hash(song_id) & 0xFFFFFFFF)
    rng.shuffle(cands)
    rdir = os.path.join("/tmp/exp6_blind_judge", f"rank_{song_id}")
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
        f"Strict blind 3-way side-by-side comparison: use the Read tool ONLY on `{paths[0]}`, `{paths[1]}`, and `{paths[2]}` (NO other files).\n\n"
        f"All three spectrograms are different takes of the same 12.0-second original English vocal song: "
        f"{song['title']} ({song['genre']}, {song['key']}, {song['meter']}, {song['bpm']} BPM), "
        f"target lyrics: \"{song['lyrics']}\".\n"
        "Compare Candidates A, B, and C visually across (1) English vocal lyric legibility (formants, consonants, nasals), "
        "(2) sung melody & vibrato clarity, and (3) musical mix / rhythm / harmony polish.\n"
        "Rank them strictly from BEST (1st) to WORST (3rd) with concise justification, and end with the exact single JSON line:\n"
        "`BLIND_RANK: {\"first\": \"X\", \"second\": \"Y\", \"third\": \"Z\"}`"
    )
    cmd = [
        os.environ.get("SPECTROBENCH_CLAUDE_CLI", "claude"), "-p", prompt,
        "--model", "claude-opus-5-5",
        "--effort", "high",
        "--no-session-persistence",
        "--allowedTools", "Read",
        "--add-dir", rdir,
        "--output-format", "json",
    ]
    proc = subprocess.run(cmd, cwd=rdir, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"Blind rank error on {song_id}: {proc.stderr}")
    txt = json.loads(proc.stdout).get("result", "")
    m = re.findall(r"BLIND_RANK:\s*(\{[^\n]+\})", txt)
    rank_raw = json.loads(m[-1]) if m else {}
    rank_decoded = {k: label_map.get(v, v) for k, v in rank_raw.items()}
    return {
        "song_id": song_id,
        "label_map": label_map,
        "rank_raw": rank_raw,
        "rank_decoded": rank_decoded,
        "text": txt,
    }


def package_demos():
    for song_id in ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]:
        for cond in CONDS:
            uid = f"{song_id}__{cond}"
            shutil.copy2(os.path.join(WAV_DIR, f"{uid}_gl.wav"), os.path.join(DEMO_DIR, f"{uid}.wav"))
            shutil.copy2(os.path.join(PNG_DIR, f"{uid}.png"), os.path.join(DEMO_DIR, f"{uid}.png"))
    print(f"[Demos] Packaged 9 WAVs + 9 PNGs -> {DEMO_DIR}", flush=True)


def main():
    staged = stage_blind_pngs()
    print(f"[Blind Judge] Staged {len(staged)} opaque title-stripped spectrograms.", flush=True)

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_singles = [ex.submit(judge_single, it) for it in staged]
        f_ranks = [ex.submit(judge_within_song_rank, s, staged) for s in ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]]
        single_res = [f.result() for f in f_singles]
        rank_res = [f.result() for f in f_ranks]

    out = {"single_blind_scores": single_res, "within_song_blind_ranks": rank_res}
    out_p = os.path.join(DIAG_DIR, "exp6_final_blind_judging.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    package_demos()

    print("\n================ EXP 6 STRICTLY BLIND VLM JUDGING ================", flush=True)
    for r in sorted(single_res, key=lambda x: (x["song_id"], CONDS.index(x["cond"]))):
        print(f"  [{r['uid']:34s}] blind#{r['blind_idx']:02d} -> {r['scores']}", flush=True)
    print("\n================ WITHIN-SONG 3-WAY BLIND RANKING ================", flush=True)
    for rr in rank_res:
        print(f"  [{rr['song_id']:20s}] {rr['rank_decoded']} (raw={rr['rank_raw']}, map={rr['label_map']})", flush=True)


if __name__ == "__main__":
    main()
