"""Exp 6: Closed-Loop Critic-Actor Visual-Acoustic Synthesis of Original English Vocal Songs.

Provides:
1. Strict AST + Pure-2D Canvas auditor (numpy/math only; zero 1D waveform or manual DFT).
2. 96-iteration Griffin-Lim inversion (16 kHz, n_fft=1024, hop=128, 12.0 s).
3. Dual-panel diagnostic spectrogram renderer (wideband 0-8 kHz for lyrics/formants + narrowband 0-2.2 kHz for melody/chords).
4. Non-LLM Audio Critic (Whisper-large-v3 + pYIN vocal melody tracking + Krumhansl-Schmuckler key + BPM + vocal-pocket SNR on a remote CPU machine).
5. Cross-Family VLM Spectrogram Critic (Claude Opus 5.5 --effort high, strictly audio-free PNG only, stdin=/dev/null).
"""
import ast
import difflib
import json
import math
import os
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, stft

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXP6_DIR = os.path.join(ROOT, "results", "exp6_critic_actor_songs")
CODE_DIR = os.path.join(EXP6_DIR, "code")
WAV_DIR = os.path.join(EXP6_DIR, "wavs")
PNG_DIR = os.path.join(EXP6_DIR, "pngs")
NPY_DIR = os.path.join(EXP6_DIR, "npys")
DIAG_DIR = os.path.join(EXP6_DIR, "diagnostics")
for d in (EXP6_DIR, CODE_DIR, WAV_DIR, PNG_DIR, NPY_DIR, DIAG_DIR):
    os.makedirs(d, exist_ok=True)

SR = 16000
N_FFT = 1024
HOP = 128
DUR = 12.0
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
N_FRAMES = int(round(DUR * SR / HOP)) + 1
TIMES = np.arange(N_FRAMES) * (HOP / SR)

SONGS = {
    "song1_synth_ballad": {
        "id": "song1_synth_ballad",
        "title": "Starlight, Stay Tonight",
        "genre": "Lo-Fi Synthwave Pop Ballad",
        "key": "D minor",
        "meter": "4/4",
        "bpm": 100,
        "lyrics": "Starlight shines so bright, stay with me tonight",
        "phrases": [
            {"text": "Starlight shines so bright", "t_start": 1.4, "t_end": 5.6,
             "notes_midi": [62, 65, 69, 67, 65, 62]},  # D4, F4, A4, G4, F4, D4
            {"text": "Stay with me tonight", "t_start": 6.2, "t_end": 10.4,
             "notes_midi": [65, 67, 69, 70, 69, 62]},  # F4, G4, A4, Bb4, A4, D4
        ],
        "accompaniment_brief": (
            "12.0 s total, 100 BPM 4/4 in D minor: "
            "(1) Intro 0.0-1.4 s & Outro 10.4-12.0 s showcasing warm synthwave sub-bass (D2-Bb1-F2-C2, 58-131 Hz), "
            "lush Dm-Bb-F-C synth pad chords, and soft beats-2/4 lo-fi snare + subtle hi-hat; "
            "(2) Vocal Phrases 1.4-5.6 s ('Starlight shines so bright') and 6.2-10.4 s ('Stay with me tonight') "
            "sung by a clear, expressive lead voice (D4-Bb4 = 293-466 Hz with gentle 5.2 Hz vibrato, crisp F1/F2/F3 vowel formants, "
            "and sharp /s, sh, t, k/ consonants), with the accompaniment pad ducked ~12 dB in 600-3500 Hz during singing so every word is crystal clear!"
        ),
    },
    "song2_folk_waltz": {
        "id": "song2_folk_waltz",
        "title": "Silver Moon, Lead Me Home",
        "genre": "Acoustic Folk 3/4 Ballad",
        "key": "G major",
        "meter": "3/4",
        "bpm": 90,
        "lyrics": "Silver moon shines so free, lead me home",
        "phrases": [
            {"text": "Silver moon shines so free", "t_start": 1.5, "t_end": 5.7,
             "notes_midi": [62, 64, 67, 71, 69, 67]},  # D4, E4, G4, B4, A4, G4
            {"text": "Lead me home", "t_start": 6.4, "t_end": 10.4,
             "notes_midi": [69, 71, 67]},              # A4, B4, G4 (sustained expressive cadence)
        ],
        "accompaniment_brief": (
            "12.0 s total, 90 BPM 3/4 acoustic folk waltz in G major: "
            "(1) Intro 0.0-1.5 s & Outro 10.4-12.0 s featuring warm plucked acoustic guitar arpeggios (G - Em - C - D) "
            "with subtle pluck transients and resonant low G2/E2/C3/D3 bass notes; "
            "(2) Vocal Phrases 1.5-5.7 s ('Silver moon shines so free') and 6.4-10.4 s ('Lead me home') "
            "sung by a warm, intimate folk singer (D4-B4 = 293-494 Hz with lyrical vibrato, clean nasal /m, n/ murmurs, "
            "distinct /s, sh, f/ fricatives, and clear F1/F2/F3 formants), with guitar arpeggios gently thinned in 700-3200 Hz during singing."
        ),
    },
    "song3_blues_jazz": {
        "id": "song3_blues_jazz",
        "title": "Blue Rain, Sweet Song",
        "genre": "Soul / Blues-Jazz Groove",
        "key": "A minor",
        "meter": "4/4",
        "bpm": 96,
        "lyrics": "Blue rain falls so slow, sing a sweet song",
        "phrases": [
            {"text": "Blue rain falls so slow", "t_start": 1.4, "t_end": 5.6,
             "notes_midi": [57, 60, 62, 63, 62, 60, 57]},  # A3, C4, D4, Eb4 (blues b5!), D4, C4, A3
            {"text": "Sing a sweet song", "t_start": 6.2, "t_end": 10.4,
             "notes_midi": [60, 62, 64, 67, 64, 57]},      # C4, D4, E4, G4, E4, A3
        ],
        "accompaniment_brief": (
            "12.0 s total, 96 BPM 4/4 soulful blues-jazz groove in A minor: "
            "(1) Intro 0.0-1.4 s & Outro 10.4-12.0 s featuring upright walking bass (82-165 Hz), warm Rhodes Am9-Dm9-E7-Am9 chords, "
            "and soft brushed ride-cymbal swing pulse (4.8-7.5 kHz); "
            "(2) Vocal Phrases 1.4-5.6 s ('Blue rain falls so slow') and 6.2-10.4 s ('Sing a sweet song') "
            "sung by a rich soulful voice (A3-G4 = 220-392 Hz with subtle blues scoop on Eb4, warm vibrato, clear /b, r, f, s, ng/ cues, "
            "and strong F1/F2/F3 formants), with Rhodes chords tucked ~12 dB below the vocal in 600-3400 Hz during singing."
        ),
    },
}

FORBIDDEN_CALLS = {"fft", "rfft", "irfft", "ifft", "stft", "istft", "eval", "exec", "__import__", "getattr"}


def ast_audit(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ("numpy", "math"):
                    return False, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ("numpy", "math"):
                return False, f"Forbidden from-import: {node.module}"
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            if fn in FORBIDDEN_CALLS:
                return False, f"Forbidden call: {fn}"
    if re.search(r"exp\s*\(\s*[^)]*1j", code) or re.search(r"1j\s*\*", code):
        return False, "Manual complex DFT detected"
    if re.search(r"np\.arange\s*\(\s*(?:int\s*\()?\s*(?:16000|sr|fs)\s*\*", code):
        return False, "1D time-domain waveform detected"
    return True, "OK"


def execute_and_invert(code_path: str, uid: str):
    code = open(code_path, encoding="utf-8").read()
    ok_ast, msg = ast_audit(code)
    if not ok_ast:
        raise ValueError(f"AST audit failed for {uid}: {msg}")
    ns = {"np": np, "math": math}
    exec(compile(code, code_path, "exec"), ns, ns)
    fn = ns.get("paint_spectrogram")
    if not callable(fn):
        raise ValueError("Missing paint_spectrogram()")
    S = np.asarray(fn(FREQS.copy(), TIMES.copy()), dtype=np.float64)
    if S.shape != (len(FREQS), len(TIMES)):
        raise ValueError(f"Shape mismatch: {S.shape}, expected {(len(FREQS), len(TIMES))}")
    if not np.all(np.isfinite(S)):
        raise ValueError("Non-finite values in S_db")
    S = np.clip(S, -80.0, 0.0)
    if np.max(S) < -1.0 and np.max(S) > -75.0:
        S = np.clip(S - np.max(S), -80.0, 0.0)

    # 96-iteration Griffin-Lim inversion (crisp harmonic + consonant reconstruction)
    mag = np.power(10.0, S / 20.0)
    mag[0, :] *= 0.05
    rng = np.random.default_rng(42)
    spec = mag * np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    noverlap = N_FFT - HOP
    for _ in range(96):
        _, x = istft(spec, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
        _, _, Z = stft(x, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
        T = min(Z.shape[1], mag.shape[1])
        spec = np.zeros_like(mag, dtype=np.complex128)
        spec[:, :T] = mag[:, :T] * np.exp(1j * np.angle(Z[:, :T]))
    _, wav = istft(spec, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
    wav = wav[: int(round(DUR * SR))]
    wav = 0.88 * wav / (np.max(np.abs(wav)) + 1e-9)
    fade = int(0.025 * SR)
    wav[:fade] *= np.linspace(0, 1, fade)
    wav[-fade:] *= np.linspace(1, 0, fade)

    npy_p = os.path.join(NPY_DIR, f"{uid}.npy")
    wav_p = os.path.join(WAV_DIR, f"{uid}_gl.wav")
    png_p = os.path.join(PNG_DIR, f"{uid}.png")
    np.save(npy_p, S.astype(np.float32))
    wavfile.write(wav_p, SR, (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16))
    render_vocal_music_png(wav, png_p, title=f"Vocal Music Sample ({uid}, 16 kHz, 12.0 s)")
    return {"uid": uid, "npy_path": npy_p, "wav_path": wav_p, "png_path": png_p, "code_lines": len(code.splitlines())}


def render_vocal_music_png(wav: np.ndarray, png_path: str, title: str):
    """Render high-res 3-panel visual diagnostic (Waveform + Wideband 0-8 kHz + Narrowband 0-2.2 kHz)."""
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(13.0, 7.2), gridspec_kw={"height_ratios": [0.9, 2.8, 2.8]}, sharex=True)
    t_wav = np.arange(len(wav)) / SR
    ax0.plot(t_wav, wav, color="#1E293B", linewidth=0.45)
    ax0.set_ylim(-1.05, 1.05); ax0.set_ylabel("Amp"); ax0.set_title(title, fontsize=11, fontweight="bold")
    ax0.grid(True, linestyle=":", alpha=0.35)

    # Panel 1: Praat-style Wideband 0-8 kHz (alpha=0.95 pre-emphasis, 65 dB range so both vocal formants & consonants pop!)
    w_pre = np.append(wav[0], wav[1:] - 0.95 * wav[:-1])
    fw, tw, Zw = stft(w_pre, fs=SR, window="hann", nperseg=128, noverlap=128 - 32, nfft=1024)
    Sw = 20.0 * np.log10(np.abs(Zw) + 1e-9)
    Sw -= np.max(Sw)
    ax1.pcolormesh(tw, fw, Sw, shading="gouraud", cmap="gray_r", vmin=-65.0, vmax=0.0)
    ax1.set_ylim(0, 8000); ax1.set_ylabel("Wideband (Hz)\n[Formants & Cons.]")
    ax1.set_yticks([0, 1000, 2000, 3000, 4000, 6000, 8000])
    ax1.grid(True, axis="y", linestyle=":", alpha=0.28, color="#2563EB")

    # Panel 2: Narrowband 0-2.2 kHz (60 ms window, raw un-preemphasized for bass, chords, & sung F0 vibrato!)
    fn, tn, Zn = stft(wav, fs=SR, window="hann", nperseg=960, noverlap=960 - 128, nfft=2048)
    Sn = 20.0 * np.log10(np.abs(Zn) + 1e-9)
    Sn -= np.max(Sn)
    m = fn <= 2200.0
    ax2.pcolormesh(tn, fn[m], Sn[m, :], shading="gouraud", cmap="gray_r", vmin=-65.0, vmax=0.0)
    ax2.set_ylim(0, 2200); ax2.set_ylabel("Narrowband (Hz)\n[Melody, Chords, Bass]")
    ax2.set_xlabel("Time (s)")
    ax2.set_yticks([0, 250, 500, 750, 1000, 1500, 2000])
    ax2.grid(True, axis="y", linestyle=":", alpha=0.28, color="#2563EB")

    plt.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_non_llm_critic_batch(items: list):
    """Run 100% Non-LLM Audio Critic (Whisper-large-v3 + pYIN + Krumhansl-Schmuckler + BPM + Vocal-Pocket SNR)
    on a remote CPU machine reached over ssh (set CRITIC_SSH_HOST, CRITIC_SSH_PORT, CRITIC_SSH_KEY, CRITIC_PYTHON).
    items: list of dicts {uid, song_id, wav_path}. Returns dict {uid: critic_report}.
    """
    rdir = "/tmp/exp6_nonllm_critic"
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-p", os.environ.get("CRITIC_SSH_PORT", "22"), "-i", os.environ["CRITIC_SSH_KEY"], os.environ["CRITIC_SSH_HOST"]]
    scp_cmd = ["scp", "-o", "BatchMode=yes", "-P", os.environ.get("CRITIC_SSH_PORT", "22"), "-i", os.environ["CRITIC_SSH_KEY"]]
    subprocess.run(ssh_cmd + [f"mkdir -p {rdir}/wavs"], check=True)

    manifest = []
    wav_paths = []
    for it in items:
        song = SONGS[it["song_id"]]
        bn = os.path.basename(it["wav_path"])
        wav_paths.append(it["wav_path"])
        manifest.append({
            "uid": it["uid"],
            "song_id": it["song_id"],
            "remote_wav": f"{rdir}/wavs/{bn}",
            "lyrics": song["lyrics"],
            "key": song["key"],
            "bpm": song["bpm"],
            "phrases": song["phrases"],
        })
    man_local = os.path.join(DIAG_DIR, "_batch_manifest.json")
    with open(man_local, "w") as f:
        json.dump(manifest, f, indent=2)

    remote_script = r'''
import difflib, json, os, re, sys
import librosa
import numpy as np
import torch
import whisper
from scipy.signal import stft

torch.set_num_threads(32)

def norm_words(s):
    s = re.sub(r"[^a-z\s]", " ", (s or "").lower()).strip()
    return s.split()

def levenshtein(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if a[i-1]==b[j-1] else 1))
    return dp[n][m]

man = json.load(open(sys.argv[1]))
# Load Whisper large-v3 on 128-core CPU (zero GPU contention!)
model = whisper.load_model("large-v3", device="cpu")
note_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

out = {}
for it in man:
    wav, sr = librosa.load(it["remote_wav"], sr=16000, mono=True)
    # 1. Whisper ASR on full mixed song + vocal-windowed segments
    w_res = model.transcribe(it["remote_wav"], language="en", fp16=False, condition_on_previous_text=False)
    hyp_txt = (w_res.get("text") or "").strip()
    segs = w_res.get("segments") or []
    avg_lp = round(float(np.mean([s.get("avg_logprob", -2.0) for s in segs])), 3) if segs else -2.0
    no_sp = round(float(np.mean([s.get("no_speech_prob", 1.0) for s in segs])), 3) if segs else 1.0

    ref_w = norm_words(it["lyrics"])
    hyp_w = norm_words(hyp_txt)
    wer = levenshtein(ref_w, hyp_w) / max(len(ref_w), 1)
    word_acc = max(0.0, 1.0 - wer)
    char_sim = difflib.SequenceMatcher(None, " ".join(ref_w), " ".join(hyp_w)).ratio()
    # Exact bag-of-words recall & missed target words
    matched_words = [w for w in ref_w if w in hyp_w]
    missed_words = [w for w in ref_w if w not in hyp_w]
    word_recall = len(matched_words) / max(len(ref_w), 1)

    # 2. Spectral / Key / Tempo / Vocal-Pocket DSP analysis
    f, t, Z = stft(wav, fs=sr, window="hann", nperseg=2048, noverlap=2048-256, nfft=2048)
    P = np.abs(Z)**2
    # Key detection
    chroma = np.zeros(12)
    mask = (f >= 65.0) & (f <= 2400.0)
    pcs = np.round(69.0 + 12.0 * np.log2(f[mask] / 440.0)).astype(int) % 12
    for pc, e in zip(pcs, P[mask].mean(axis=1)):
        chroma[pc] += e
    chroma /= (chroma.sum() + 1e-12)
    key_scores = []
    tgt_key_r = 0.0
    for sh in range(12):
        for md, prof in [("major", maj_prof), ("minor", min_prof)]:
            r = float(np.corrcoef(chroma, np.roll(prof, sh))[0, 1])
            kn = f"{note_names[sh]} {md}"
            key_scores.append((r, kn))
            if kn.lower() == it["key"].lower():
                tgt_key_r = r
    key_scores.sort(key=lambda x: x[0], reverse=True)
    best_r, best_key = key_scores[0]
    second_r, second_key = key_scores[1]
    top2_key_margin = round(float(best_r - second_r), 3)

    # Tonality
    m_ton = (f >= 60.0) & (f <= 3500.0)
    Pt = P[m_ton] + 1e-12
    tonality = float(1.0 - np.median(np.exp(np.mean(np.log(Pt), axis=0)) / np.mean(Pt, axis=0)))

    # Tempo (onset autocorr)
    flux = np.maximum(0.0, np.diff(np.log1p(P), axis=1)).sum(axis=0)
    flux -= flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux)-1:]
    ac /= (ac[0] + 1e-12)
    fps = sr / 256.0
    lmin, lmax = int(round(fps * 60.0 / 160.0)), int(round(fps * 60.0 / 65.0))
    blag = lmin + int(np.argmax(ac[lmin:lmax+1]))
    est_bpm = round(60.0 * fps / blag, 1)
    rhythm_ac = round(float(np.max(ac[lmin:lmax+1])), 3)

    # Vocal-Pocket Spectral Balance (during vocal phrases vs intro/outro instrumental!)
    voc_mask_t = np.zeros(len(t), dtype=bool)
    for ph in it["phrases"]:
        voc_mask_t |= (t >= ph["t_start"]) & (t <= ph["t_end"])
    inst_mask_t = ~voc_mask_t
    def band_db(f_lo, f_hi, tmask):
        bm = (f >= f_lo) & (f <= f_hi)
        if not np.any(tmask): return -80.0
        return round(float(10.0 * np.log10(np.mean(P[np.ix_(bm, tmask)]) + 1e-12)), 1)
    voc_formant_db = band_db(600, 3200, voc_mask_t)
    inst_formant_db = band_db(600, 3200, inst_mask_t)
    vocal_pocket_contrast_db = round(voc_formant_db - inst_formant_db, 1)
    sub_bass_db = band_db(60, 220, np.ones(len(t), dtype=bool))
    sibilant_db = band_db(3800, 7500, voc_mask_t)

    # Vocal melody pYIN tracking (high-passed >190 Hz during vocal phrases)
    wav_hp = librosa.effects.preemphasis(wav, coef=0.5)
    f0, voiced_flag, _ = librosa.pyin(wav_hp, fmin=185.0, fmax=620.0, sr=sr, hop_length=256)
    t_f0 = librosa.times_like(f0, sr=sr, hop_length=256)
    phrase_pitch_errs = []
    contour_rs = []
    for ph in it["phrases"]:
        notes = ph["notes_midi"]
        n_seg = len(notes)
        dt = (ph["t_end"] - ph["t_start"]) / n_seg
        obs_midi = []
        for idx_n, tgt_m in enumerate(notes):
            ts, te = ph["t_start"] + idx_n * dt, ph["t_start"] + (idx_n + 1) * dt
            m_t = (t_f0 >= ts + 0.05) & (t_f0 <= te - 0.05) & np.isfinite(f0)
            if np.any(m_t):
                med_m = float(np.median(librosa.hz_to_midi(f0[m_t])))
                obs_midi.append(med_m)
                phrase_pitch_errs.append(abs(med_m - tgt_m) * 100.0)
            else:
                obs_midi.append(np.nan)
        valid_pairs = [(o, e) for o, e in zip(obs_midi, notes) if np.isfinite(o)]
        if len(valid_pairs) >= 3 and np.std([x[0] for x in valid_pairs]) > 1e-4 and np.std([x[1] for x in valid_pairs]) > 1e-4:
            contour_rs.append(float(np.corrcoef([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])[0, 1]))
    pitch_mae_c = round(float(np.median(phrase_pitch_errs)), 1) if phrase_pitch_errs else 999.0
    melody_r = round(float(np.mean(contour_rs)), 3) if contour_rs else 0.0

    # Dynamic range
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(P, axis=0) + 1e-12) + 1e-12)
    dyn_db = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1)

    # Rule-based Non-LLM Diagnostic Feedback Text (ZERO LLM involved!)
    tips = []
    if word_recall < 0.85:
        tips.append(f"LYRIC INTELLIGIBILITY LOW: Whisper transcribed '{hyp_txt}' vs target '{it['lyrics']}' (word recall {100*word_recall:.0f}%, WER {100*wer:.0f}%, missed words: {missed_words}). Increase vocal formant peak prominence (F1/F2/F3 narrower bandwidths ~60-110 Hz, stronger contrast against valley floor), insert crisp 35-55 ms consonant stop closures/bursts and sharper /s, sh, f/ frication (4-7.5 kHz), and ensure clear syllable timing (~0.45-0.65 s per word).")
    else:
        tips.append(f"LYRIC INTELLIGIBILITY STRONG: Whisper transcribed '{hyp_txt}' (word recall {100*word_recall:.0f}%, char sim {100*char_sim:.0f}%). Polish any remaining missed words ({missed_words}) while preserving vocal naturalness.")
    if vocal_pocket_contrast_db < 4.0:
        tips.append(f"VOCAL MASKING DETECTED: Vocal-band (600-3200 Hz) contrast vs instrumental intro/outro is only {vocal_pocket_contrast_db:+.1f} dB. Duck background chord harmonics in 600-3200 Hz by an additional 6-10 dB during sung phrases while keeping bass (60-220 Hz) rich.")
    if pitch_mae_c > 80.0 or melody_r < 0.70:
        tips.append(f"MELODY PITCH TRACKING DRIFT: Vocal-band pYIN median pitch error is {pitch_mae_c:.0f} cents (contour r={melody_r:+.2f}). Strengthen the fundamental F0 and 2nd/3rd vocal harmonics at exact target melody MIDI frequencies so the sung melody stands clearly above chord voices.")
    if tgt_key_r < 0.65:
        tips.append(f"HARMONIC KEY ADHERENCE WEAK: Detected key '{best_key}' (r={best_r:.2f}), target '{it['key']}' correlation is only {tgt_key_r:.2f}. Reinforce tonic/dominant bass roots and diatonic chord tones in {it['key']}.")
    if abs(est_bpm - it["bpm"]) > 8.0 and abs(est_bpm - it["bpm"]*2) > 12.0:
        tips.append(f"RHYTHMIC PULSE DRIFT: Estimated BPM is {est_bpm} vs target {it['bpm']} BPM (autocorr={rhythm_ac:.2f}). Align kick/bass/pluck onsets tightly to the exact {it['bpm']} BPM grid.")
    if sibilant_db < voc_formant_db - 22.0:
        tips.append(f"HIGH-FREQUENCY CONSONANTS WEAK: 3.8-7.5 kHz band is {voc_formant_db - sibilant_db:.1f} dB below vocal formants. Boost unvoiced fricatives (/s, sh, f/) and bright air/cymbal detail cleanly.")

    # Composite Non-LLM Score (0-100): 45% Lyric Intelligibility + 25% Vocal Melody Pitch + 15% Key Adherence + 15% Vocal-Pocket/Tonality
    s_lyr = 0.5 * word_recall + 0.5 * char_sim
    s_mel = max(0.0, min(1.0, 0.5 * max(0.0, melody_r) + 0.5 * max(0.0, 1.0 - pitch_mae_c / 300.0)))
    s_key = max(0.0, min(1.0, (tgt_key_r + 0.2) / 1.0))
    s_mix = max(0.0, min(1.0, 0.5 * tonality + 0.5 * max(0.0, min(1.0, (vocal_pocket_contrast_db + 2.0) / 10.0))))
    composite = round(100.0 * (0.45 * s_lyr + 0.25 * s_mel + 0.15 * s_key + 0.15 * s_mix), 1)

    out[it["uid"]] = {
        "whisper_text": hyp_txt,
        "target_lyrics": it["lyrics"],
        "wer": round(wer, 3),
        "word_acc": round(word_acc, 3),
        "word_recall": round(word_recall, 3),
        "char_sim": round(char_sim, 3),
        "missed_words": missed_words,
        "avg_logprob": avg_lp,
        "no_speech_prob": no_sp,
        "detected_key": best_key,
        "detected_key_r": round(best_r, 3),
        "second_best_key": second_key,
        "second_best_key_r": round(second_r, 3),
        "top2_key_margin": top2_key_margin,
        "target_key": it["key"],
        "target_key_r": round(tgt_key_r, 3),
        "est_bpm": est_bpm,
        "target_bpm": it["bpm"],
        "rhythm_autocorr": rhythm_ac,
        "tonality": round(tonality, 3),
        "vocal_pitch_mae_cents": pitch_mae_c,
        "vocal_melody_corr_r": melody_r,
        "vocal_pocket_contrast_db": vocal_pocket_contrast_db,
        "dynamic_range_db": dyn_db,
        "composite_score_100": composite,
        "non_llm_feedback": "\n".join(f"- {x}" for x in tips),
    }

print("JSON_START")
print(json.dumps(out, ensure_ascii=False))
'''
    sc_local = os.path.join(DIAG_DIR, "_remote_nonllm_critic.py")
    with open(sc_local, "w") as f:
        f.write(remote_script)

    subprocess.run(scp_cmd + [man_local, sc_local, f"{os.environ['CRITIC_SSH_HOST']}:{rdir}/"], check=True)
    subprocess.run(scp_cmd + wav_paths + [f"{os.environ['CRITIC_SSH_HOST']}:{rdir}/wavs/"], check=True)

    py_remote = os.environ.get("CRITIC_PYTHON", "python3")  # Python with whisper, librosa and torch on the critic machine
    proc = subprocess.run(
        ssh_cmd + [f"{py_remote} {rdir}/_remote_nonllm_critic.py {rdir}/_batch_manifest.json"],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote non-LLM critic error:\n{proc.stderr}")
    raw = proc.stdout.split("JSON_START", 1)[1].strip()
    reports = json.loads(raw)
    for uid, rep in reports.items():
        with open(os.path.join(DIAG_DIR, f"{uid}__nonllm.json"), "w") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return reports


def run_vlm_critic_single(uid: str, song_id: str, png_path: str):
    """Cross-family Visual-Only VLM Critic: Claude Opus 5.5 (--effort high, Read ONLY on PNG, stdin=/dev/null)."""
    song = SONGS[song_id]
    iso_dir = os.path.join("/tmp/exp6_vlm_critic", uid)
    os.makedirs(iso_dir, exist_ok=True)
    iso_png = os.path.join(iso_dir, "song_spec.png")
    import shutil
    shutil.copy2(png_path, iso_png)

    prompt = (
        f"Strict visual-only spectrogram critique: use the Read tool ONLY on `{iso_png}` and NO other files.\n\n"
        "You are an expert acoustic phonetician, mastering engineer, and music producer critiquing a 12.0-second ORIGINAL ENGLISH VOCAL SONG "
        "painted directly onto a 2D spectrogram canvas (top: waveform; middle: Praat-style 0-8 kHz wideband spectrogram for vocal formants F1-F3 & consonants; "
        "bottom: 0-2.2 kHz narrowband spectrogram for sung melody F0, chords, and bass).\n"
        f"Target Song Specification:\n"
        f"- Title & Genre: {song['title']} ({song['genre']})\n"
        f"- Key / Meter / Tempo: {song['key']}, {song['meter']}, {song['bpm']} BPM\n"
        f"- Target Sung English Lyrics: \"{song['lyrics']}\"\n"
        f"  * Phrase 1 ({song['phrases'][0]['t_start']}-{song['phrases'][0]['t_end']} s): \"{song['phrases'][0]['text']}\"\n"
        f"  * Phrase 2 ({song['phrases'][1]['t_start']}-{song['phrases'][1]['t_end']} s): \"{song['phrases'][1]['text']}\"\n\n"
        "Carefully inspect the visual spectrogram (NO audio provided) and provide:\n"
        "1. Visual Scores (1-10 each): Lyric_Legibility, Melody_Pitch_Vibrato, Harmony_Rhythm_Mix, Overall_Demo_Quality.\n"
        "2. Specific Visual Diagnosis: Which exact words/phonemes have weak or blurred F1/F2/F3 formants or missing consonants (/s, sh, t, f, m, n/)? "
        "Where is accompaniment masking the vocal formant pocket (600-3500 Hz)? Is the sung F0 melody line & vibrato clear in the narrowband view? Are bass, chords, and rhythm crisp?\n"
        "3. Concrete Actionable Edits (4-6 bullet points with exact timestamps in seconds, exact Hz bands, and dB adjustments) so the composer can revise their 2D spectrogram code to make the sung English lyrics much clearer AND the music richer.\n"
        "End with a single JSON line: `CRITIC_SCORES: {\"lyric\": X, \"melody\": Y, \"mix\": Z, \"overall\": W}`"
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
        raise RuntimeError(f"VLM Critic error: {proc.stderr}")
    txt = json.loads(proc.stdout).get("result", "")
    m = re.findall(r"CRITIC_SCORES:\s*(\{[^\n]+\})", txt)
    scores = json.loads(m[-1]) if m else {}
    rep = {"uid": uid, "song_id": song_id, "vlm_critic_model": "claude-opus-5-5", "scores": scores, "critique_text": txt}
    with open(os.path.join(DIAG_DIR, f"{uid}__vlm.json"), "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    return rep


if __name__ == "__main__":
    print("Exp 6 Critic-Actor engine ready. Songs:", list(SONGS.keys()))
