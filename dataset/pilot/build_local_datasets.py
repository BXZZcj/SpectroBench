"""Build Dataset B (Length Scaling), Dataset C (Mandarin Tones & Words), and Dataset D (Music Chords & Melodies)."""
import json
import os
import subprocess
import sys
import numpy as np
from scipy.io import wavfile

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import load_wav_normalized, render_spectrogram

DATA_DIR = os.path.join(ROOT, "data")
WAV_DIR = os.path.join(DATA_DIR, "wavs")
PNG_DIR = os.path.join(DATA_DIR, "blind_pngs")
os.makedirs(WAV_DIR, exist_ok=True)
os.makedirs(PNG_DIR, exist_ok=True)

SR = 16000


def say_to_wav(text, voice, rate, out_wav):
    if not os.path.exists(out_wav) or os.path.getsize(out_wav) < 5000:
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "--file-format=WAVE", "--data-format=LEI16@16000", "-o", out_wav, text],
            check=True,
        )
    return load_wav_normalized(out_wav, target_sr=SR, trim=True, pad_sec=0.06)


def synth_note(freq_hz, dur_s, sr=SR, amp=0.7):
    """Synthesize a realistic harmonic-rich acoustic piano/flute tone (F0 + 6 decaying overtones + ADSR)."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Piano-like harmonic weights (F0 strongest, smooth roll-off)
    weights = [1.0, 0.55, 0.30, 0.18, 0.10, 0.06, 0.03]
    sig = np.zeros(n, dtype=np.float64)
    for k, w in enumerate(weights, start=1):
        if k * freq_hz < sr * 0.45:
            # Higher harmonics decay slightly faster (realistic acoustic physics)
            decay = np.exp(-t * (1.2 + 0.55 * (k - 1)))
            sig += w * decay * np.sin(2.0 * np.pi * (k * freq_hz) * t)
    # Crisp attack (12 ms) and smooth release (35 ms)
    att = min(int(0.012 * sr), n // 4)
    rel = min(int(0.035 * sr), n // 3)
    env = np.ones(n, dtype=np.float64)
    if att > 0:
        env[:att] = np.linspace(0.0, 1.0, att)
    if rel > 0:
        env[-rel:] = np.linspace(1.0, 0.0, rel)
    sig = sig * env
    mx = np.max(np.abs(sig))
    if mx > 1e-8:
        sig = sig / mx * amp
    return sig


def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


NOTE_MAP = {
    "A3": 57, "Bb3": 58, "B3": 59,
    "C4": 60, "C#4": 61, "Db4": 61, "D4": 62, "Eb4": 63, "E4": 64,
    "F4": 65, "F#4": 66, "G4": 67, "Ab4": 68, "A4": 69, "Bb4": 70, "B4": 71,
    "C5": 72, "D5": 74, "E5": 76,
}


def synth_chord(root_name, quality, dur_s=1.2, sr=SR):
    root = NOTE_MAP[root_name]
    intervals = {
        "Major": [0, 4, 7],
        "Minor": [0, 3, 7],
        "Diminished": [0, 3, 6],
        "Augmented": [0, 4, 8],
    }[quality]
    # Also play arpeggiated briefly (0.15s stagger) then sustained chord, OR simultaneous pure chord:
    # Simultaneous pure chord tests pure harmonic frequency-ratio reading!
    sig = np.zeros(int(round(dur_s * sr)), dtype=np.float64)
    for iv in intervals:
        sig += synth_note(midi_to_hz(root + iv), dur_s, sr=sr, amp=0.45)
    pad = np.zeros(int(0.08 * sr))
    sig = np.concatenate([pad, sig, pad])
    sig = sig / np.max(np.abs(sig)) * 0.92
    return sig


def synth_melody(notes_and_beats, bpm=120.0, sr=SR):
    beat_s = 60.0 / bpm
    parts = [np.zeros(int(0.08 * sr))]
    gap = np.zeros(int(0.03 * sr))
    for note, beats in notes_and_beats:
        dur = beats * beat_s
        if note == "REST":
            parts.append(np.zeros(int(round(dur * sr))))
        else:
            parts.append(synth_note(midi_to_hz(NOTE_MAP[note]), max(0.08, dur - 0.03), sr=sr, amp=0.85))
            parts.append(gap)
    parts.append(np.zeros(int(0.08 * sr)))
    sig = np.concatenate(parts)
    sig = sig / np.max(np.abs(sig)) * 0.92
    return sig


def save_wav(path, sig, sr=SR):
    wavfile.write(path, sr, (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16))


def main():
    manifest = []

    # ============================================================
    # DATASET B: Utterance Length Scaling Curve (1, 2, 3, 5 words)
    # ============================================================
    length_items = [
        # Length 1
        ("len1_01", 1, "six", "Samantha", 140),
        ("len1_02", 1, "fish", "Samantha", 140),
        ("len1_03", 1, "stop", "Daniel", 145),
        ("len1_04", 1, "apple", "Karen", 145),
        # Length 2 (non-cliche everyday 2-word phrases)
        ("len2_01", 2, "cold soup", "Samantha", 140),
        ("len2_02", 2, "red shoe", "Daniel", 145),
        ("len2_03", 2, "big clock", "Samantha", 140),
        ("len2_04", 2, "fast train", "Karen", 145),
        # Length 3 (non-cliche 3-word phrases)
        ("len3_01", 3, "see you soon", "Samantha", 145),
        ("len3_02", 3, "five blue fish", "Samantha", 140),
        ("len3_03", 3, "hot black tea", "Daniel", 145),
        ("len3_04", 3, "two small cats", "Karen", 145),
        # Length 5 (novel 5-word continuous sentences)
        ("len5_01", 5, "Cold rain hits the roof.", "Samantha", 145),
        ("len5_02", 5, "Two red birds flew south.", "Daniel", 145),
        ("len5_03", 5, "Fresh green peas taste sweet.", "Samantha", 145),
        ("len5_04", 5, "My small dog chased cars.", "Karen", 145),
    ]
    for item_id, n_words, text, voice, rate in length_items:
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        sr, sig = say_to_wav(text, voice, rate, wpath)
        save_wav(wpath, sig, sr)
        render_spectrogram(sig, sr, ppath, title=f"Speech Sample ({item_id}, English, 16 kHz)", style="praat_wideband")
        clean_gt = text.rstrip(".")
        manifest.append({
            "id": item_id,
            "exp": "exp1c_length_scaling",
            "n_words": n_words,
            "task_type": "open_en",
            "voice": voice,
            "ground_truth": clean_gt,
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert acoustic phonetician performing blind speech spectrogram reading.\n"
                f"This image shows the synchronized waveform and Praat-style wideband spectrogram "
                f"(5 ms window, 0-8 kHz, pre-emphasized, darker = higher energy) of a native English speaker "
                f"saying {'a single common English word' if n_words == 1 else f'a {n_words}-word English phrase/sentence (not necessarily an idiom or cliche)'}.\n"
                "1. Briefly analyze the visible phonetic segments left-to-right (fricatives, stops, vowels, formants F1/F2/F3, transitions).\n"
                f"2. Give your single best prediction of the exact spoken {'word' if n_words == 1 else f'{n_words}-word utterance'}.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <your predicted text>`"
            ),
        })

    # ============================================================
    # DATASET C1: Mandarin 4-Tone Identification (10 x 4 = 40 tones)
    # ============================================================
    tone_specs = [
        ("tone_01", "Tingting", "yi", [("意", 4), ("姨", 2), ("椅", 3), ("衣", 1)]),
        ("tone_02", "Tingting", "ba", [("把", 3), ("八", 1), ("爸", 4), ("拔", 2)]),
        ("tone_03", "Tingting", "ma", [("麻", 2), ("妈", 1), ("骂", 4), ("马", 3)]),
        ("tone_04", "Tingting", "da", [("搭", 1), ("大", 4), ("打", 3), ("达", 2)]),
        ("tone_05", "Tingting", "wu", [("雾", 4), ("五", 3), ("屋", 1), ("吴", 2)]),
        ("tone_06", "Meijia",   "yi", [("姨", 2), ("意", 4), ("衣", 1), ("椅", 3)]),
        ("tone_07", "Meijia",   "ba", [("八", 1), ("拔", 2), ("爸", 4), ("把", 3)]),
        ("tone_08", "Meijia",   "ma", [("马", 3), ("骂", 4), ("麻", 2), ("妈", 1)]),
        ("tone_09", "Meijia",   "da", [("达", 2), ("打", 3), ("搭", 1), ("大", 4)]),
        ("tone_10", "Meijia",   "wu", [("屋", 1), ("雾", 4), ("吴", 2), ("五", 3)]),
    ]
    for item_id, voice, syl, quads in tone_specs:
        parts = []
        for j, (ch, tone_num) in enumerate(quads):
            tmp_w = os.path.join(WAV_DIR, f"{item_id}_p{j}.wav")
            sr, seg = say_to_wav(ch, voice, 120, tmp_w)
            parts.append(seg)
            if j < 3:
                parts.append(np.zeros(int(0.22 * sr)))
        full = np.concatenate(parts)
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        save_wav(wpath, full, sr)
        render_spectrogram(full, sr, ppath, title=f"Mandarin 4-Syllable Sample ({item_id}, 16 kHz)", style="praat_narrowband", fmax_nb=1500)
        gt = ", ".join(str(q[1]) for q in quads)
        manifest.append({
            "id": item_id,
            "exp": "exp2a_mandarin_tones",
            "task_type": "tone_seq",
            "voice": voice,
            "syllable": syl,
            "chars": [q[0] for q in quads],
            "ground_truth": gt,
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert acoustic phonetician performing blind speech spectrogram reading.\n"
                "This image shows the waveform and narrowband spectrogram (35 ms window, 0-1500 Hz, showing F0 and harmonic pitch tracks) "
                "of a native Mandarin Chinese speaker pronouncing the same syllable four separate times, using each of the 4 standard Mandarin tones "
                "(Tone 1 = high level, Tone 2 = rising, Tone 3 = low/dipping, Tone 4 = falling) exactly once, in a scrambled order.\n"
                "Analyze the harmonic pitch contour (F0 and its multiples) of each of the four syllables from left to right "
                "(Syllable 1, Syllable 2, Syllable 3, Syllable 4), and determine which tone (1, 2, 3, or 4) each syllable is.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <T1, T2, T3, T4>` (for example, `FINAL_ANSWER: 1, 2, 3, 4`)."
            ),
        })

    # ============================================================
    # DATASET C2: Mandarin 2-Syllable Words (5 MC-4 + 5 Open-Ended)
    # ============================================================
    zh_mc = [
        ("zh_mc_01", "西瓜", "xī guā", "Tingting", ["妈妈 (mā ma)", "西瓜 (xī guā)", "太阳 (tài yáng)", "再见 (zài jiàn)"], "B"),
        ("zh_mc_02", "太阳", "tài yáng", "Tingting", ["太阳 (tài yáng)", "西瓜 (xī guā)", "妈妈 (mā ma)", "电脑 (diàn nǎo)"], "A"),
        ("zh_mc_03", "飞机", "fēi jī", "Meijia", ["熊猫 (xióng māo)", "草莓 (cǎo méi)", "飞机 (fēi jī)", "大地 (dà dì)"], "C"),
        ("zh_mc_04", "手机", "shǒu jī", "Tingting", ["蓝天 (lán tiān)", "白菜 (bái cài)", "地图 (dì tú)", "手机 (shǒu jī)"], "D"),
        ("zh_mc_05", "蛋糕", "dàn gāo", "Meijia", ["狮子 (shī zi)", "蛋糕 (dàn gāo)", "雨伞 (yǔ sǎn)", "香蕉 (xiāng jiāo)"], "B"),
    ]
    for item_id, word, pinyin, voice, opts, ans_letter in zh_mc:
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        sr, sig = say_to_wav(word, voice, 140, wpath)
        save_wav(wpath, sig, sr)
        render_spectrogram(sig, sr, ppath, title=f"Mandarin Speech Sample ({item_id}, 16 kHz)", style="praat_dual", fmax_nb=1500)
        opt_str = "\n".join(f"{chr(65+i)}) {o}" for i, o in enumerate(opts))
        manifest.append({
            "id": item_id,
            "exp": "exp2b_mandarin_mc",
            "task_type": "mc4",
            "voice": voice,
            "ground_truth": ans_letter,
            "ground_truth_text": f"{word} ({pinyin})",
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert acoustic phonetician performing blind speech spectrogram reading.\n"
                "This image shows the waveform, wideband spectrogram (0-8 kHz, consonants & formants), and narrowband spectrogram "
                "(0-1500 Hz, F0 pitch & tones) of a native Mandarin Chinese speaker saying ONE of the following four 2-syllable words:\n"
                f"{opt_str}\n"
                "Analyze both the consonant/formant structure (wideband) and pitch/tone contours (narrowband), then choose the best option.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <A, B, C, or D>`"
            ),
        })

    zh_open = [
        ("zh_open_01", "汽车", "qì chē", "Tingting"),
        ("zh_open_02", "咖啡", "kā fēi", "Tingting"),
        ("zh_open_03", "苹果", "píng guǒ", "Tingting"),
        ("zh_open_04", "熊猫", "xióng māo", "Meijia"),
        ("zh_open_05", "书包", "shū bāo", "Tingting"),
    ]
    for item_id, word, pinyin, voice in zh_open:
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        sr, sig = say_to_wav(word, voice, 135, wpath)
        save_wav(wpath, sig, sr)
        render_spectrogram(sig, sr, ppath, title=f"Mandarin Speech Sample ({item_id}, 16 kHz)", style="praat_dual", fmax_nb=1500)
        manifest.append({
            "id": item_id,
            "exp": "exp2b_mandarin_open",
            "task_type": "open_zh",
            "voice": voice,
            "ground_truth": word,
            "ground_truth_pinyin": pinyin,
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert acoustic phonetician performing blind speech spectrogram reading.\n"
                "This image shows the waveform, wideband spectrogram (0-8 kHz, consonants & formants), and narrowband spectrogram "
                "(0-1500 Hz, F0 pitch & tones) of a native Mandarin Chinese speaker saying a single common 2-syllable Mandarin Chinese noun (no options given; NOT a greeting).\n"
                "1. Analyze both the consonant/formant structure (wideband) and the pitch/tone contours (narrowband) for each syllable.\n"
                "2. Give your single best prediction of the exact 2-character Chinese word and pinyin with tones.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <2-character Chinese word> (<pinyin>)`"
            ),
        })

    # ============================================================
    # DATASET D1: Music Chords (8 items, 4-way MC: Major/Minor/Dim/Aug)
    # ============================================================
    chord_specs = [
        ("mus_ch_01", "C4",  "Major",      "A"),
        ("mus_ch_02", "D4",  "Minor",      "B"),
        ("mus_ch_03", "E4",  "Diminished", "C"),
        ("mus_ch_04", "F4",  "Augmented",  "D"),
        ("mus_ch_05", "G4",  "Major",      "A"),
        ("mus_ch_06", "A3",  "Minor",      "B"),
        ("mus_ch_07", "Bb3", "Major",      "A"),
        ("mus_ch_08", "Eb4", "Minor",      "B"),
    ]
    for item_id, root, qual, ans_letter in chord_specs:
        sig = synth_chord(root, qual, dur_s=1.2)
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        save_wav(wpath, sig, SR)
        render_spectrogram(sig, SR, ppath, title=f"Music Chord Sample ({item_id}, 16 kHz)", style="music_narrowband", fmax_music=2200)
        manifest.append({
            "id": item_id,
            "exp": "exp3a_music_chords",
            "task_type": "mc4",
            "root": root,
            "root_hz": round(midi_to_hz(NOTE_MAP[root]), 2),
            "ground_truth": ans_letter,
            "ground_truth_text": f"{root} {qual}",
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert music acoustician performing blind music spectrogram reading.\n"
                "This image shows the waveform and high-resolution narrowband spectrogram (60 ms window, 0-2200 Hz, pure Hz axis, darker = higher energy) "
                "of a single sustained root-position 3-note triad chord played on a harmonic instrument (each note has a fundamental F0 and integer harmonics 2*F0, 3*F0, ...).\n"
                "Read the three lowest fundamental frequencies (F0_1 < F0_2 < F0_3) in Hz from the frequency axis, compute their frequency/semitone ratios "
                "(12 * log2(f2/f1) and 12 * log2(f3/f1)), and identify the triad quality:\n"
                "A) Major triad (0, +4, +7 semitones)\n"
                "B) Minor triad (0, +3, +7 semitones)\n"
                "C) Diminished triad (0, +3, +6 semitones)\n"
                "D) Augmented triad (0, +4, +8 semitones)\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <A, B, C, or D>`"
            ),
        })

    # ============================================================
    # DATASET D2: Open-Ended Famous Melodies (8 items, ZERO options!)
    # ============================================================
    melody_specs = [
        ("mus_mel_01", "Twinkle Twinkle Little Star", 125,
         [("C4", 1), ("C4", 1), ("G4", 1), ("G4", 1), ("A4", 1), ("A4", 1), ("G4", 2)]),
        ("mus_mel_02", "Ode to Joy", 130,
         [("E4", 1), ("E4", 1), ("F4", 1), ("G4", 1), ("G4", 1), ("F4", 1), ("E4", 1), ("D4", 1)]),
        ("mus_mel_03", "Happy Birthday", 125,
         [("C4", 0.75), ("C4", 0.25), ("D4", 1), ("C4", 1), ("F4", 1), ("E4", 2)]),
        ("mus_mel_04", "Mary Had a Little Lamb", 135,
         [("E4", 1), ("D4", 1), ("C4", 1), ("D4", 1), ("E4", 1), ("E4", 1), ("E4", 2)]),
        ("mus_mel_05", "Frere Jacques", 130,
         [("C4", 1), ("D4", 1), ("E4", 1), ("C4", 1), ("C4", 1), ("D4", 1), ("E4", 1), ("C4", 1)]),
        ("mus_mel_06", "Jingle Bells", 145,
         [("E4", 1), ("E4", 1), ("E4", 2), ("E4", 1), ("E4", 1), ("E4", 2), ("E4", 1), ("G4", 1), ("C4", 1.5), ("D4", 0.5), ("E4", 2)]),
        ("mus_mel_07", "Beethoven 5th Symphony", 130,
         [("G4", 0.5), ("G4", 0.5), ("G4", 0.5), ("Eb4", 2.0), ("REST", 0.5), ("F4", 0.5), ("F4", 0.5), ("F4", 0.5), ("D4", 2.0)]),
        ("mus_mel_08", "C Major Scale", 140,
         [("C4", 0.75), ("D4", 0.75), ("E4", 0.75), ("F4", 0.75), ("G4", 0.75), ("A4", 0.75), ("B4", 0.75), ("C5", 1.5)]),
    ]
    for item_id, title, bpm, seq in melody_specs:
        sig = synth_melody(seq, bpm=bpm)
        wpath = os.path.join(WAV_DIR, f"{item_id}.wav")
        ppath = os.path.join(PNG_DIR, f"{item_id}.png")
        save_wav(wpath, sig, SR)
        render_spectrogram(sig, SR, ppath, title=f"Music Melody Sample ({item_id}, 16 kHz)", style="music_narrowband", fmax_music=2200)
        manifest.append({
            "id": item_id,
            "exp": "exp3b_music_melodies",
            "task_type": "open_melody",
            "ground_truth": title,
            "notes": [n for n, _ in seq if n != "REST"],
            "wav": wpath,
            "png": ppath,
            "prompt": (
                "You are an expert musicologist and acoustician performing blind music spectrogram reading.\n"
                "This image shows the waveform and high-resolution narrowband spectrogram (60 ms window, 0-2200 Hz, pure Hz axis, darker = higher energy) "
                "of a short, well-known monophonic melody or musical scale played on a harmonic instrument (each note shows its fundamental F0 plus integer harmonics 2*F0, 3*F0, ...).\n"
                "1. Read the sequence of fundamental frequencies (F0 in Hz) and approximate note durations from left to right, and convert them to musical pitch names (e.g., C4 ≈ 262 Hz, D4 ≈ 294 Hz, E4 ≈ 330 Hz, F4 ≈ 349 Hz, G4 ≈ 392 Hz, A4 ≈ 440 Hz, B4 ≈ 494 Hz, C5 ≈ 523 Hz).\n"
                "2. Identify the exact well-known melody, song, motif, or scale.\n"
                "End your response with a line in the exact format: `FINAL_ANSWER: <exact melody or scale name>`"
            ),
        })

    out_manifest = os.path.join(DATA_DIR, "manifest_local.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Built {len(manifest)} local benchmark items -> {out_manifest}")


if __name__ == "__main__":
    main()
