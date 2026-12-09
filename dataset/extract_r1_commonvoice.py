"""Reproducible Common Voice 17.0 R1 single-word candidate extractor & 16 kHz WAV converter.

This is the script that produced the 167 R1 candidates listed in data/sources/r1_commonvoice_candidates.json,
before the two-recognizer filter in dataset/finalize.py. Outputs go to data/raw_r1_mp3/ and data/raw_r1_wavs/.

Usage:
    python dataset/extract_r1_commonvoice.py --cv17-root /path/to/cv-corpus-17.0
    python dataset/extract_r1_commonvoice.py --check    # compare the result with the released candidate list

Two stages (can be run together or separately):
  1. `--stage extract`: scans Mozilla Common Voice 17.0 `en/validated.tsv` for single-word
     entries (4–12 lowercase alpha chars in `/usr/share/dict/words`, excluding Speech Commands
     35 and `EXCLUDE_WEIRD`, `up_votes >= 2`, `down_votes == 0`), selects 1 unique speaker per
     word sorted by ascending clip count, and extracts matching MP3s from `en_validated_*.tar`
     (or a flat `clips/` directory).
  2. `--stage decode`: converts extracted MP3s to mono 16 kHz PCM16 WAV (`afconvert` on macOS
     or `ffmpeg` on Linux), filters to active duration in `[0.20s, 2.20s]` and peak > 0.02,
     trims with 0.08s boundary padding, peak-normalizes to 0.95, and writes `candidates_wav.json`.
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import tarfile
from collections import defaultdict
import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")

SC35 = {
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "bed", "bird", "cat", "dog", "happy", "house", "marvin", "sheila", "tree", "wow",
    "backward", "forward", "follow", "learn", "visual",
}

EXCLUDE_WEIRD = {
    "allemande", "argent", "austral", "berg", "berger", "bop", "bot", "brig", "cal",
    "carl", "collegium", "collins", "cotter", "div", "faun", "fletcher", "flotilla",
    "fuji", "geo", "gerb", "henry", "hist", "holden", "holotype", "howe", "kemp",
    "lewis", "linn", "maduro", "martin", "nativity", "pang", "pank", "perimysium",
    "philomel", "pollock", "posthumus", "procreate", "queer", "russia", "scot", "singh",
    "smith", "spec", "tertiary", "wang", "waterman", "wheeler", "wright", "yeah",
    "shush", "ouch", "adieu", "amen",
}


def load_dict_words(dict_path):
    with open(dict_path, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip().islower() and ln.strip().isalpha()}


def stage_extract(cv17_root, out_mp3_dir, dict_path="/usr/share/dict/words"):
    dict_w = load_dict_words(dict_path)
    exclude = SC35 | EXCLUDE_WEIRD
    os.makedirs(out_mp3_dir, exist_ok=True)

    # Support both HuggingFace-mirror layout (transcript/en/validated.tsv) and official CV layout (en/validated.tsv)
    tsv_candidates = [
        os.path.join(cv17_root, "transcript", "en", "validated.tsv"),
        os.path.join(cv17_root, "en", "validated.tsv"),
        os.path.join(cv17_root, "validated.tsv"),
    ]
    tsv_path = next((p for p in tsv_candidates if os.path.exists(p)), None)
    if not tsv_path:
        raise FileNotFoundError(f"Could not find validated.tsv under {cv17_root}")

    words = defaultdict(list)
    with open(tsv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            s = row["sentence"].strip()
            if not re.fullmatch(r"[A-Za-z]+[.,!?]?", s):
                continue
            w = re.sub(r"[^A-Za-z]+", "", s).lower()
            if 4 <= len(w) <= 12 and w in dict_w and w not in exclude:
                if int(row.get("up_votes", 0) or 0) >= 2 and int(row.get("down_votes", 0) or 0) == 0:
                    words[w].append((row["client_id"], row["path"], row.get("accents", ""), row.get("gender", "")))

    used_spk = set()
    targets = {}
    for w, items in sorted(words.items(), key=lambda kv: len(kv[1])):
        for spk, mp3_name, acc, gen in items:
            if spk not in used_spk:
                used_spk.add(spk)
                bn = os.path.basename(mp3_name)
                targets[bn] = {
                    "word": w,
                    "speaker_id": spk,
                    "mp3": bn,
                    "accent": acc,
                    "gender": gen,
                }
                break

    saved = []
    tars = sorted(glob.glob(os.path.join(cv17_root, "audio", "en", "validated", "en_validated_*.tar")))
    if tars:
        print(f"Scanning {len(tars)} tar shards for {len(targets)} unique-speaker MP3s...", flush=True)
        for tp in tars:
            if len(saved) >= len(targets):
                break
            with tarfile.open(tp, "r") as tf:
                for m in tf:
                    bn = os.path.basename(m.name)
                    if bn in targets:
                        meta = dict(targets[bn])
                        out_name = f"{meta['word']}__{bn}"
                        with open(os.path.join(out_mp3_dir, out_name), "wb") as outf:
                            outf.write(tf.extractfile(m).read())
                        meta["file"] = out_name
                        saved.append(meta)
    else:
        clips_dir = next(
            (p for p in [os.path.join(cv17_root, "en", "clips"), os.path.join(cv17_root, "clips")] if os.path.isdir(p)),
            None,
        )
        if not clips_dir:
            raise FileNotFoundError(f"Could not find en_validated_*.tar or clips/ under {cv17_root}")
        for bn, meta in targets.items():
            src_p = os.path.join(clips_dir, bn)
            if os.path.exists(src_p):
                out_name = f"{meta['word']}__{bn}"
                shutil.copy2(src_p, os.path.join(out_mp3_dir, out_name))
                saved.append(dict(meta, file=out_name))

    meta_path = os.path.join(out_mp3_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)
    print(f"Extracted {len(saved)}/{len(targets)} MP3s -> {meta_path}", flush=True)
    return meta_path


def mp3_to_wav_16k(mp3_p, wav_p):
    if shutil.which("afconvert"):
        r = subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", mp3_p, wav_p])
        if r.returncode == 0:
            return
        if not shutil.which("ffmpeg"):
            raise RuntimeError(f"afconvert could not decode {mp3_p} and ffmpeg is not installed")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_p, "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", wav_p],
        check=True,
    )


def stage_decode(mp3_dir, wav_dir):
    os.makedirs(wav_dir, exist_ok=True)
    meta = json.load(open(os.path.join(mp3_dir, "meta.json"), encoding="utf-8"))
    out_meta = []
    for m in meta:
        mp3_p = os.path.join(mp3_dir, m["file"])
        wav_name = os.path.splitext(m["file"])[0] + ".wav"
        wav_p = os.path.join(wav_dir, wav_name)
        mp3_to_wav_16k(mp3_p, wav_p)
        sr, d = wavfile.read(wav_p)
        y = d.astype(np.float64) / 32768.0
        mx = float(np.max(np.abs(y))) + 1e-9
        idx = np.where(np.abs(y) > 0.02 * mx)[0]
        active_dur = (idx[-1] - idx[0]) / sr if len(idx) > 10 else 0.0
        if 0.20 <= active_dur <= 2.20 and mx > 0.02:
            pad = int(0.08 * sr)
            seg = y[max(0, idx[0] - pad) : min(len(y), idx[-1] + pad)]
            seg = seg / (np.max(np.abs(seg)) + 1e-9) * 0.95
            wavfile.write(wav_p, sr, np.clip(seg * 32767.0, -32768, 32767).astype(np.int16))
            out_meta.append(
                dict(
                    m,
                    wav=wav_p,
                    wav_name=wav_name,
                    active_dur_s=round(active_dur, 3),
                    total_dur_s=round(len(seg) / sr, 3),
                )
            )
    out_json = os.path.join(wav_dir, "candidates_wav.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_meta, f, indent=2)
    print(f"Converted & trimmed {len(out_meta)}/{len(meta)} clean 16kHz R1 candidate WAVs -> {out_json}", flush=True)
    return out_json


def check_against_release(wav_dir):
    """Compare the extracted candidates with data/sources/r1_commonvoice_candidates.json."""
    got = {(x["word"], x["mp3"]) for x in json.load(open(os.path.join(wav_dir, "candidates_wav.json")))}
    ref = {(x["word"], x["cv_clip"]) for x in json.load(open(os.path.join(BENCH, "sources", "r1_commonvoice_candidates.json")))}
    print(f"{len(got & ref)}/{len(ref)} released candidates reproduced, {len(got - ref)} extra, {len(ref - got)} missing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "decode", "all"], default="all")
    ap.add_argument("--cv17-root", default="", help="Root directory of Mozilla Common Voice 17.0")
    ap.add_argument("--mp3-dir", default=os.path.join(BENCH, "raw_r1_mp3"), help="Directory for extracted MP3s + meta.json")
    ap.add_argument("--wav-dir", default=os.path.join(BENCH, "raw_r1_wavs"), help="Output directory for 16kHz WAVs + candidates_wav.json")
    ap.add_argument("--dict-path", default="/usr/share/dict/words", help="macOS /usr/share/dict/words word list")
    ap.add_argument("--check", action="store_true", help="only compare an existing candidates_wav.json with the release")
    args = ap.parse_args()

    if args.check:
        check_against_release(args.wav_dir)
        return

    if args.stage in ("extract", "all"):
        if not args.cv17_root:
            raise ValueError("--cv17-root is required for extract stage")
        stage_extract(args.cv17_root, args.mp3_dir, dict_path=args.dict_path)
    if args.stage in ("decode", "all"):
        if not args.wav_dir:
            raise ValueError("--wav-dir is required for decode stage")
        stage_decode(args.mp3_dir, args.wav_dir)
        check_against_release(args.wav_dir)


if __name__ == "__main__":
    main()
