"""Generate locally the audio and images that SpectroBench cannot redistribute.

R2 (made-up words), R3 (phrases) and the Mandarin tone items R4_001 to R4_050 were synthesized with Apple
system voices, whose license does not allow redistribution. Because a spectrogram can be turned back into
audio, their images are not distributed either. This script recreates both from the item list on a Mac:

    python dataset/synthesize_local.py            # writes data/wavs/{R2,R3,R4,R3_ceiling_gl,examples} and data/pngs/{R2,R3,R4}

It uses exactly the settings of the original construction: the `say` voice stored in each item, speaking
rate 155 for R2 and 162 for R3, and for the tones single syllables at rate 135 joined with 0.22 s gaps.
It also makes data/wavs/examples/len3_01.wav, the phrase "see you soon" shown in Figure 2b of the paper, with the
same command as the original pilot script dataset/pilot/build_local_datasets.py.
Run `python dataset/synthesize_local.py --check` afterwards to compare against the SHA-256 list in
data/sources/local_synthesis_sha256.json. Voices can differ slightly between macOS versions.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
from render import load_wav_16k, render_bench_spectrogram  # noqa: E402
from sandbox import stft_ceiling_roundtrip  # noqa: E402

ZH_CHARS = {
    "ma": {1: "妈", 2: "麻", 3: "马", 4: "骂"}, "ba": {1: "八", 2: "拔", 3: "把", 4: "爸"},
    "da": {1: "搭", 2: "达", 3: "打", 4: "大"}, "yi": {1: "衣", 2: "姨", 3: "椅", 4: "意"},
    "wu": {1: "屋", 2: "吴", 3: "五", 4: "雾"}, "shi": {1: "诗", 2: "十", 3: "史", 4: "事"},
    "tu": {1: "突", 2: "图", 3: "土", 4: "兔"}, "fu": {1: "夫", 2: "扶", 3: "府", 4: "富"},
}


def is_local(x):
    """Items whose audio and image must be generated locally."""
    return x["task"] in ("R2", "R3") or (x["task"] == "R4" and x.get("subtask") == "mandarin_tone")


def say(text, voice, rate, out_wav, trim_pad):
    with tempfile.TemporaryDirectory() as td:
        aiff = os.path.join(td, "s.aiff")
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", aiff, text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, out_wav], check=True)
    return load_wav_16k(out_wav, target_sr=16000, trim=True, pad_sec=trim_pad)


def write_wav(path, y):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wavfile.write(path, 16000, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))


def tone_item(x, cache):
    gap = np.zeros(int(0.22 * 16000))
    segs = [gap[: int(0.10 * 16000)]]
    for t in (int(v) for v in x["ground_truth"].split(",")):
        key = (x["voice"], x["syllable"], t)
        if key not in cache:
            tmp = os.path.join(tempfile.gettempdir(), "vb_syllable.wav")
            # As in the original build: synthesize, trim with 0.06 s padding and save, then reload the saved
            # syllable with 0.03 s padding.
            write_wav(tmp, say(ZH_CHARS[x["syllable"]][t], x["voice"], 135, tmp, 0.06)[1])
            cache[key] = load_wav_16k(tmp, target_sr=16000, trim=True, pad_sec=0.03)[1]
        segs += [cache[key], gap]
    y = np.concatenate(segs)
    return y / (np.max(np.abs(y)) + 1e-9) * 0.95


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only compare existing files with the reference hashes")
    args = ap.parse_args()
    items = [x for x in json.load(open(os.path.join(BENCH, "manifests", "spectrobench_500.json"))) if is_local(x)]
    ref_p = os.path.join(BENCH, "sources", "local_synthesis_sha256.json")

    if not args.check:
        cache = {}
        for i, x in enumerate(items, 1):
            wav, png = os.path.join(BENCH, x["wav"]), os.path.join(BENCH, x["png"])
            if x["task"] == "R4":
                y = tone_item(x, cache)
                write_wav(wav, y)
                render_bench_spectrogram(y, 16000, png, sample_id=x["id"], mode="tone_narrowband", fmax_override=1800)
            else:
                text = x["ground_truth_word"] if x["task"] == "R2" else x["ground_truth"]
                os.makedirs(os.path.dirname(wav), exist_ok=True)
                sr, y = say(text, x["voice"], 155 if x["task"] == "R2" else 162, wav, 0.06)
                write_wav(wav, y)
                if x["task"] == "R3":
                    # R3 images were rendered from the saved file, as in dataset/finalize.py
                    sr, y = load_wav_16k(wav, target_sr=16000, trim=False)
                os.makedirs(os.path.dirname(png), exist_ok=True)
                render_bench_spectrogram(y, sr, png, sample_id=x["id"], mode="speech_wideband")
                if x["task"] == "R3":
                    ceil = os.path.join(BENCH, x["ceiling_gl_wav"])
                    os.makedirs(os.path.dirname(ceil), exist_ok=True)
                    stft_ceiling_roundtrip(wav, ceil)
            if i % 50 == 0 or i == len(items):
                print(f"  generated {i}/{len(items)}", flush=True)

        ex = os.path.join(BENCH, "wavs", "examples", "len3_01.wav")
        os.makedirs(os.path.dirname(ex), exist_ok=True)
        subprocess.run(["say", "-v", "Samantha", "-r", "145", "--file-format=WAVE", "--data-format=LEI16@16000",
                        "-o", ex, "see you soon"], check=True)
        print("  generated the Figure 2 example", flush=True)

    if os.path.exists(ref_p):
        ref = json.load(open(ref_p))
        same = sum(1 for k, h in ref.items() if os.path.exists(os.path.join(BENCH, k)) and sha(os.path.join(BENCH, k)) == h)
        print(f"{same}/{len(ref)} files identical to the originals")


if __name__ == "__main__":
    main()
