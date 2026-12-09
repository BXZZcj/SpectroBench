"""Download real human multi-speaker Speech Commands v2 on a GPU server, verify clarity with Whisper, and render spectrograms + Exp 4B ablations."""
import io
import json
import os
import random
import sys
import datasets
import numpy as np
import soundfile as sf
import torch
import whisper
from scipy.io import wavfile

REMOTE_ROOT = os.environ.get("SPECTROBENCH_REMOTE_ROOT", os.path.join(os.path.expanduser("~"), "spectrobench_remote"))
sys.path.insert(0, os.path.join(REMOTE_ROOT, "src"))
from render import load_wav_normalized, render_spectrogram

DATA_DIR = os.path.join(REMOTE_ROOT, "data_real_speech")
SC_DIR = os.path.join(DATA_DIR, "speech_commands_raw")
WAV_DIR = os.path.join(DATA_DIR, "wavs")
PNG_DIR = os.path.join(DATA_DIR, "blind_pngs")
ABL_DIR = os.path.join(DATA_DIR, "ablation_pngs")
for d in (DATA_DIR, SC_DIR, WAV_DIR, PNG_DIR, ABL_DIR):
    os.makedirs(d, exist_ok=True)

# Google Speech Commands v0.02 official mirror URL
SC_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TAR_PATH = os.path.join(DATA_DIR, "speech_commands_v0.02.tar.gz")

# Words we need for Exp 1A (MC-4: 10 contrast + 10 minimal-pair) and Exp 1B (20 Open-Ended real human)
EXP1A_CONTRAST = [
    ("real_mc_c01", "six",   ["mama", "six", "blue", "go"], "B"),
    ("real_mc_c02", "yes",   ["yes", "no", "down", "bird"], "A"),
    ("real_mc_c03", "no",    ["six", "stop", "no", "fish"], "C"),
    ("real_mc_c04", "stop",  ["moon", "hello", "zero", "stop"], "D"),
    ("real_mc_c05", "zero",  ["cat", "zero", "up", "bed"], "B"),
    ("real_mc_c06", "bird",  ["bird", "six", "sheila", "off"], "A"),
    ("real_mc_c07", "cat",   ["no", "down", "cat", "wow"], "C"),
    ("real_mc_c08", "house", ["tree", "dog", "two", "house"], "D"),
    ("real_mc_c09", "tree",  ["no", "tree", "five", "on"], "B"),
    ("real_mc_c10", "happy", ["happy", "zero", "four", "left"], "A"),
]

EXP1A_MINPAIR = [
    ("real_mc_m01", "three", ["three", "tree", "free", "sheila"], "A"),
    ("real_mc_m02", "four",  ["floor", "four", "five", "forward"], "B"),
    ("real_mc_m03", "bed",   ["bad", "bird", "bed", "red"], "C"),
    ("real_mc_m04", "cat",   ["hat", "cap", "bat", "cat"], "D"),
    ("real_mc_m05", "right", ["light", "right", "nine", "five"], "B"),
    ("real_mc_m06", "left",  ["left", "let", "less", "yes"], "A"),
    ("real_mc_m07", "seven", ["six", "zero", "seven", "sheila"], "C"),
    ("real_mc_m08", "two",   ["do", "too", "three", "two"], "D"),  # Wait: "too" is homophone! Replace below!
    ("real_mc_m09", "five",  ["five", "fine", "four", "nine"], "A"),
    ("real_mc_m10", "down",  ["town", "down", "dog", "done"], "B"),
]
# Fix homophone in m08: use ["do", "true", "three", "two"]!
EXP1A_MINPAIR[7] = ("real_mc_m08", "two", ["do", "true", "three", "two"], "D")

EXP1B_OPEN_WORDS = [
    "six", "seven", "yes", "no", "stop", "house", "zero", "bird", "tree", "cat",
    "dog", "five", "three", "eight", "nine", "two", "up", "down", "left", "right",
]

NEEDED_WORDS = sorted(set(
    [x[1] for x in EXP1A_CONTRAST] + [x[1] for x in EXP1A_MINPAIR] + EXP1B_OPEN_WORDS
))


def download_and_extract_subset():
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    counts = {w: 0 for w in NEEDED_WORDS}
    for w in NEEDED_WORDS:
        wdir = os.path.join(SC_DIR, w)
        if os.path.isdir(wdir):
            counts[w] = len([x for x in os.listdir(wdir) if x.endswith(".wav")])
    if all(c >= 15 for c in counts.values()):
        print("Already extracted:", counts, flush=True)
        return
    print("Streaming real human Speech Commands v2 from hf-mirror.com ...", flush=True)
    for split in ("validation", "test", "train"):
        ds = datasets.load_dataset("danjacobellis/speech_commands_v2", split=split, streaming=True)
        for ex in ds:
            path = ex["path"]  # e.g. speech_commands_v2/right/a69b9b3e_nohash_0.wav
            parts = path.split("/")
            if len(parts) < 2:
                continue
            word, fname = parts[-2], parts[-1]
            if word in counts and counts[word] < 15:
                out_dir = os.path.join(SC_DIR, word)
                os.makedirs(out_dir, exist_ok=True)
                out_p = os.path.join(out_dir, fname)
                if not os.path.exists(out_p):
                    data, sr = sf.read(io.BytesIO(ex["opus"]["bytes"]))
                    sf.write(out_p, data, sr, subtype="PCM_16")
                counts[word] += 1
            if all(c >= 15 for c in counts.values()):
                break
        if all(c >= 15 for c in counts.values()):
            break
    print("Extracted real human speech counts:", counts, flush=True)


def clean_text(s):
    import re
    return re.sub(r"[^a-z]", "", s.lower().strip())


def main():
    download_and_extract_subset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper large-v3-turbo/medium on {device} for audio quality verification...", flush=True)
    # Use base/medium or large-v3; large-v3 is gold-standard academic ASR baseline!
    model = whisper.load_model("large-v3", device=device)

    rng = random.Random(42)
    used_speakers = set()
    used_files = set()

    def pick_clean_sample(word):
        wdir = os.path.join(SC_DIR, word)
        files = sorted(os.listdir(wdir))
        rng.shuffle(files)
        for fn in files:
            spk = fn.split("_nohash_")[0]
            fpath = os.path.join(wdir, fn)
            if fpath in used_files:
                continue
            # Prefer unique speakers across the entire dataset!
            if spk in used_speakers and len(files) > 5:
                continue
            sr, sig = load_wav_normalized(fpath, target_sr=16000, trim=True, pad_sec=0.06)
            dur = len(sig) / sr
            if dur < 0.30 or dur > 0.95:
                continue
            # Verify clear articulation via Whisper-large-v3
            res = model.transcribe(fpath, language="en", fp16=(device == "cuda"))
            pred = clean_text(res["text"])
            # Accept exact match (or number digit match e.g. '6' for 'six')
            num_map = {"0": "zero", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
            pred_norm = num_map.get(res["text"].strip().rstrip("."), pred)
            if pred == word or pred_norm == word:
                used_speakers.add(spk)
                used_files.add(fpath)
                return fpath, spk, sr, sig, res["text"].strip()
        # Fallback allowing speaker reuse if needed
        for fn in files:
            fpath = os.path.join(wdir, fn)
            if fpath in used_files:
                continue
            sr, sig = load_wav_normalized(fpath, target_sr=16000, trim=True, pad_sec=0.06)
            res = model.transcribe(fpath, language="en", fp16=(device == "cuda"))
            used_files.add(fpath)
            return fpath, fn.split("_nohash_")[0], sr, sig, res["text"].strip()
        raise RuntimeError(f"No sample found for {word}")

    from scipy.io import wavfile
    manifest = []

    # 1A: Real Human MC-4 (10 Contrast + 10 Minimal-Pair)
    for subset_name, specs in [("exp1a_real_mc_contrast", EXP1A_CONTRAST), ("exp1a_real_mc_minpair", EXP1A_MINPAIR)]:
        for item_id, word, opts, ans_letter in specs:
            fpath, spk, sr, sig, whisp = pick_clean_sample(word)
            wout = os.path.join(WAV_DIR, f"{item_id}.wav")
            pout = os.path.join(PNG_DIR, f"{item_id}.png")
            wavfile.write(wout, sr, (np.clip(sig, -1, 1) * 32767).astype(np.int16))
            render_spectrogram(sig, sr, pout, title=f"Real Human Speech ({item_id}, 16 kHz)", style="praat_wideband")
            opt_str = "\n".join(f"{chr(65+i)}) {o}" for i, o in enumerate(opts))
            manifest.append({
                "id": item_id,
                "exp": subset_name,
                "task_type": "mc4",
                "speaker_id": spk,
                "source_file": os.path.basename(fpath),
                "whisper_transcript": whisp,
                "ground_truth": ans_letter,
                "ground_truth_text": word,
                "wav": wout,
                "png": pout,
                "prompt": (
                    "You are an expert acoustic phonetician performing blind speech spectrogram reading on real human microphone audio.\n"
                    "This image shows the waveform and Praat-style wideband spectrogram (5 ms window, 0-8 kHz, darker = higher energy) "
                    "of a real human speaker saying ONE of the following four English words:\n"
                    f"{opt_str}\n"
                    "Analyze the visible acoustic landmarks (fricatives and their frequency cutoffs, stop closures/bursts, vowel formants F1/F2/F3, nasals, liquids) "
                    "and choose the single best matching option.\n"
                    "End your response with a line in the exact format: `FINAL_ANSWER: <A, B, C, or D>`"
                ),
            })
            print(f"Selected {item_id} ({word}, spk={spk}, whisper='{whisp}')", flush=True)

    # 1B: Real Human Open-Ended Isolated Words (20 unique speakers!)
    for idx, word in enumerate(EXP1B_OPEN_WORDS, start=1):
        item_id = f"real_open_{idx:02d}"
        fpath, spk, sr, sig, whisp = pick_clean_sample(word)
        wout = os.path.join(WAV_DIR, f"{item_id}.wav")
        pout = os.path.join(PNG_DIR, f"{item_id}.png")
        wavfile.write(wout, sr, (np.clip(sig, -1, 1) * 32767).astype(np.int16))
        render_spectrogram(sig, sr, pout, title=f"Real Human Speech ({item_id}, 16 kHz)", style="praat_wideband")
        manifest.append({
            "id": item_id,
            "exp": "exp1b_real_open_word",
            "task_type": "open_en",
            "speaker_id": spk,
            "source_file": os.path.basename(fpath),
            "whisper_transcript": whisp,
            "ground_truth": word,
            "wav": wout,
            "png": pout,
            "prompt": (
                "You are an expert acoustic phonetician performing blind speech spectrogram reading on real human microphone audio.\n"
                "This image shows the synchronized waveform and Praat-style wideband spectrogram (5 ms window, 0-8 kHz, pre-emphasized, darker = higher energy) "
                "of a real human speaker saying a single common English word (e.g., an everyday word, direction, digit, or object).\n"
                "1. Briefly analyze the visible phonetic segments left-to-right (fricatives and their frequency ranges, stop closures/bursts, vowel formants F1/F2/F3, nasals/liquids).\n"
                "2. Give your single best prediction of the exact spoken English word.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <your predicted word>`"
            ),
        })
        print(f"Selected {item_id} ({word}, spk={spk}, whisper='{whisp}')", flush=True)

    # Exp 4B: Representation Ablation images for 12 real-human items (6 MC minimal-pair + 6 Open words)
    abl_ids = [
        "real_mc_m01", "real_mc_m03", "real_mc_m04", "real_mc_m05", "real_mc_m07", "real_mc_m09",
        "real_open_01", "real_open_03", "real_open_05", "real_open_06", "real_open_07", "real_open_12",
    ]
    id_to_item = {m["id"]: m for m in manifest}
    abl_manifest = []
    for style in ["no_waveform", "no_axes", "viridis", "log_mel"]:
        for base_id in abl_ids:
            base = id_to_item[base_id]
            sr, sig = load_wav_normalized(base["wav"], target_sr=16000, trim=False)
            aid = f"abl_{style}_{base_id}"
            pout = os.path.join(ABL_DIR, f"{aid}.png")
            render_spectrogram(sig, sr, pout, title=f"Real Human Speech ({aid}, 16 kHz)", style=style)
            abl_manifest.append({
                "id": aid,
                "base_id": base_id,
                "exp": "exp4b_repr_ablation",
                "style": style,
                "task_type": base["task_type"],
                "ground_truth": base["ground_truth"],
                "ground_truth_text": base.get("ground_truth_text", base["ground_truth"]),
                "png": pout,
                "prompt": base["prompt"].replace(
                    "the synchronized waveform and Praat-style wideband spectrogram (5 ms window, 0-8 kHz, pre-emphasized, darker = higher energy)",
                    f"a speech spectrogram rendered in `{style}` format",
                ).replace(
                    "the waveform and Praat-style wideband spectrogram (5 ms window, 0-8 kHz, darker = higher energy)",
                    f"a speech spectrogram rendered in `{style}` format",
                ),
            })

    with open(os.path.join(DATA_DIR, "manifest_real_speech.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(DATA_DIR, "manifest_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(abl_manifest, f, ensure_ascii=False, indent=2)
    print(f"DONE! {len(manifest)} real human items + {len(abl_manifest)} ablation items saved.", flush=True)


if __name__ == "__main__":
    main()
