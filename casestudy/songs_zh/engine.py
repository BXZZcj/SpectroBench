"""Exp 6-ZH: Closed-Loop Critic-Actor Visual-Acoustic Synthesis of Original Mandarin Chinese Vocal Songs.

Provides:
1. Strict AST + Pure-2D Canvas auditor (numpy/math only; zero 1D waveform or manual DFT).
2. 96-iteration Griffin-Lim inversion (16 kHz, n_fft=1024, hop=128, 12.0 s).
3. Dual-panel diagnostic spectrogram renderer (Waveform + Wideband 0-8 kHz + Narrowband 0-2.2 kHz).
4. Non-LLM Mandarin Audio/DSP Critic (Whisper-large-v3 language="zh" full-mix + phrase diagnostics,
   per-syllable pYIN vocal melody tracking, Krumhansl-Schmuckler key, BPM, and vocal-pocket SNR
   on a remote CPU machine).
"""
import ast
import json
import math
import os
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, stft

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXP6_ZH_DIR = os.path.join(ROOT, "results", "exp6_zh_vocal_songs")
CODE_DIR = os.path.join(EXP6_ZH_DIR, "code")
WAV_DIR = os.path.join(EXP6_ZH_DIR, "wavs")
PNG_DIR = os.path.join(EXP6_ZH_DIR, "pngs")
NPY_DIR = os.path.join(EXP6_ZH_DIR, "npys")
DIAG_DIR = os.path.join(EXP6_ZH_DIR, "diagnostics")
for d in (EXP6_ZH_DIR, CODE_DIR, WAV_DIR, PNG_DIR, NPY_DIR, DIAG_DIR):
    os.makedirs(d, exist_ok=True)

SR = 16000
N_FFT = 1024
HOP = 128
DUR = 12.0
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
N_FRAMES = int(round(DUR * SR / HOP)) + 1
TIMES = np.arange(N_FRAMES) * (HOP / SR)

ZH_SONGS = {
    "zh1_guofeng_moon": {
        "id": "zh1_guofeng_moon",
        "title": "月照山川 (Moon Over Rivers and Mountains)",
        "genre": "Chinese Guofeng Pentatonic Ballad (国风古韵五声抒情)",
        "key": "D major",
        "meter": "4/4",
        "bpm": 84,
        "lyrics": "明月照山川，清风入梦来",
        "pinyin": "míng yuè zhào shān chuān, qīng fēng rù mèng lái",
        "phrases": [
            {
                "text": "明月照山川",
                "pinyin": ["míng", "yuè", "zhào", "shān", "chuān"],
                "tones": [2, 4, 4, 1, 1],
                "t_start": 1.4,
                "t_end": 5.6,
                "notes_midi": [64, 66, 69, 71, 66],  # E4, F#4, A4, B4, F#4 (D maj pentatonic)
            },
            {
                "text": "清风入梦来",
                "pinyin": ["qīng", "fēng", "rù", "mèng", "lái"],
                "tones": [1, 1, 4, 4, 2],
                "t_start": 6.2,
                "t_end": 10.4,
                "notes_midi": [69, 71, 69, 66, 62],  # A4, B4, A4, F#4, D4 (resolves to D4 tonic)
            },
        ],
        "accompaniment_brief": (
            "12.0 s total, 84 BPM 4/4 Chinese Guofeng pentatonic ballad in D major (D-E-F#-A-B): "
            "(1) Intro 0.0-1.4 s & Outro 10.4-12.0 s featuring expressive plucked Guzheng (古筝) pentatonic arpeggios & "
            "sweeping upward/downward pentatonic glissando (bright crisp pluck transients + warm woody harmonic decay), "
            "airy breathy Xiao/Dizi (箫/笛) flute ornament (pure fundamental + soft 2nd/3rd harmonics + subtle breath band), "
            "deep resonant Dagu (大鼓) downbeat pulse on beats 1/3 at exact 84 BPM, and warm low bass roots (D2-A1-B1-G2, 55-147 Hz); "
            "(2) Vocal Phrases 1.4-5.6 s ('明月照山川' = míng yuè zhào shān chuān) and 6.2-10.4 s ('清风入梦来' = qīng fēng rù mèng lái) "
            "sung by a clear, expressive Mandarin voice (D4-B4 = 293-494 Hz with lyrical vibrato, authentic Mandarin initials "
            "/m, zh, sh, ch, q, f, r, l/, crystal-clear vowel/diphthong formant trajectories F1/F2/F3 including /yɛ, au, an, uan, iŋ, ɤŋ, u, ai/, "
            "and subtle tone-aware pitch inflections anchored right on the target MIDI melody notes), with Guzheng/pad harmonics ducked ~12 dB "
            "in 600-3400 Hz during singing so every single Chinese character is effortlessly clear!"
        ),
    },
    "zh2_mandopop_piano": {
        "id": "zh2_mandopop_piano",
        "title": "星光照亮黑夜 (Starlight Lights the Night)",
        "genre": "Mandopop Piano Ballad (华语流行钢琴抒情)",
        "key": "C major",
        "meter": "4/4",
        "bpm": 88,
        "lyrics": "星光照亮黑夜，我在等你回来",
        "pinyin": "xīng guāng zhào liàng hēi yè, wǒ zài děng nǐ huí lái",
        "phrases": [
            {
                "text": "星光照亮黑夜",
                "pinyin": ["xīng", "guāng", "zhào", "liàng", "hēi", "yè"],
                "tones": [1, 1, 4, 4, 1, 4],
                "t_start": 1.4,
                "t_end": 5.6,
                "notes_midi": [64, 67, 69, 67, 64, 62],  # E4, G4, A4, G4, E4, D4
            },
            {
                "text": "我在等你回来",
                "pinyin": ["wǒ", "zài", "děng", "nǐ", "huí", "lái"],
                "tones": [3, 4, 3, 3, 2, 2],
                "t_start": 6.2,
                "t_end": 10.4,
                "notes_midi": [60, 62, 64, 67, 64, 60],  # C4, D4, E4, G4, E4, C4
            },
        ],
        "accompaniment_brief": (
            "12.0 s total, 88 BPM 4/4 emotional Mandopop piano ballad in C major (C - G - Am - F progression): "
            "(1) Intro 0.0-1.4 s & Outro 10.4-12.0 s showcasing warm resonant Acoustic Piano broken chords & gentle arpeggios "
            "(soft felt-hammer attack + realistic piano harmonic decay), lush slow-swell string pad chords, warm deep bass (C2-G1-A1-F1), "
            "and delicate heartbeat pop kick/rimshot pulse locked tightly to 88 BPM; "
            "(2) Vocal Phrases 1.4-5.6 s ('星光照亮黑夜' = xīng guāng zhào liàng hēi yè) and 6.2-10.4 s ('我在等你回来' = wǒ zài děng nǐ huí lái) "
            "sung by an intimate, clear Mandopop vocalist (C4-A4 = 261-440 Hz with expressive vibrato, crisp Mandarin initials "
            "/x, g, zh, l, h, z, d, n/ and distinct diphthongs/triphthongs /iŋ, uaŋ, au, iaŋ, ei, iɛ, uo, ai, ɤŋ, i, uei/), "
            "with piano upper harmonics and strings ducked ~12 dB in 600-3400 Hz during sung phrases for crystal-clear Mandarin diction."
        ),
    },
    "zh3_citypop_rain": {
        "id": "zh3_citypop_rain",
        "title": "小雨慢慢落下 (Gentle Rain Falls Slowly)",
        "genre": "Mandarin City-Pop / Neo-Soul R&B Groove (都市霓虹 R&B)",
        "key": "A minor",
        "meter": "4/4",
        "bpm": 96,
        "lyrics": "小雨慢慢落下，城市灯火闪烁",
        "pinyin": "xiǎo yǔ màn màn luò xià, chéng shì dēng huǒ shǎn shuò",
        "phrases": [
            {
                "text": "小雨慢慢落下",
                "pinyin": ["xiǎo", "yǔ", "màn", "màn", "luò", "xià"],
                "tones": [3, 3, 4, 4, 4, 4],
                "t_start": 1.4,
                "t_end": 5.6,
                "notes_midi": [60, 62, 64, 62, 60, 57],  # C4, D4, E4, D4, C4, A3
            },
            {
                "text": "城市灯火闪烁",
                "pinyin": ["chéng", "shì", "dēng", "huǒ", "shǎn", "shuò"],
                "tones": [2, 4, 1, 3, 3, 4],
                "t_start": 6.2,
                "t_end": 10.4,
                "notes_midi": [60, 62, 64, 67, 64, 57],  # C4, D4, E4, G4, E4, A3
            },
        ],
        "accompaniment_brief": (
            "12.0 s total, 96 BPM 4/4 smooth Mandarin City-Pop / Neo-Soul R&B groove in A minor (Am9 - Dm9 - G13 - E7): "
            "(1) Intro 0.0-1.4 s & Outro 10.4-12.0 s featuring silky Rhodes electric piano jazz chords (warm bell tine attack + pure low-mid harmonics), "
            "bouncy City-Pop synth bass (A1-D2-G1-E1, 55-147 Hz), crisp 96 BPM beats-2/4 snare + tight glossy 8th-note hi-hat groove (5-7.5 kHz), "
            "and shimmering neon synth chime accent in intro/outro; "
            "(2) Vocal Phrases 1.4-5.6 s ('小雨慢慢落下' = xiǎo yǔ màn màn luò xià) and 6.2-10.4 s ('城市灯火闪烁' = chéng shì dēng huǒ shǎn shuò) "
            "sung by a smooth, soulful Mandarin R&B voice (A3-G4 = 220-392 Hz with warm vibrato, super-distinct palatal /x/ vs retroflex /ch, sh/ "
            "fricatives, clear /m, l, d, h/ onsets, and accurate Mandarin vowel trajectories /iau, y, an, uo, ia, ɤŋ, ɨ/), "
            "with Rhodes harmonics tucked ~12 dB in 600-3400 Hz during singing so every Mandarin word cuts through effortlessly."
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


def render_vocal_music_png(wav: np.ndarray, png_path: str, title: str):
    """Render high-res 3-panel visual diagnostic (Waveform + Wideband 0-8 kHz + Narrowband 0-2.2 kHz)."""
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(13.0, 7.2), gridspec_kw={"height_ratios": [0.9, 2.8, 2.8]}, sharex=True)
    t_wav = np.arange(len(wav)) / SR
    ax0.plot(t_wav, wav, color="#1E293B", linewidth=0.45)
    ax0.set_ylim(-1.05, 1.05); ax0.set_ylabel("Amp"); ax0.set_title(title, fontsize=11, fontweight="bold")
    ax0.grid(True, linestyle=":", alpha=0.35)

    w_pre = np.append(wav[0], wav[1:] - 0.95 * wav[:-1])
    fw, tw, Zw = stft(w_pre, fs=SR, window="hann", nperseg=128, noverlap=128 - 32, nfft=1024)
    Sw = 20.0 * np.log10(np.abs(Zw) + 1e-9)
    Sw -= np.max(Sw)
    ax1.pcolormesh(tw, fw, Sw, shading="gouraud", cmap="gray_r", vmin=-65.0, vmax=0.0)
    ax1.set_ylim(0, 8000); ax1.set_ylabel("Wideband (Hz)\n[Formants & Cons.]")
    ax1.set_yticks([0, 1000, 2000, 3000, 4000, 6000, 8000])
    ax1.grid(True, axis="y", linestyle=":", alpha=0.28, color="#2563EB")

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
    render_vocal_music_png(wav, png_p, title=f"Mandarin Vocal Song ({uid}, 16 kHz, 12.0 s)")
    return {"uid": uid, "npy_path": npy_p, "wav_path": wav_p, "png_path": png_p, "code_lines": len(code.splitlines())}


def run_non_llm_zh_critic_batch(items: list):
    """Run 100% Non-LLM Mandarin Audio Critic on a remote CPU machine reached over ssh."""
    rdir = "/tmp/exp6_zh_nonllm_critic"
    ssh_cmd = ["ssh", "-o", "BatchMode=yes", "-p", os.environ.get("CRITIC_SSH_PORT", "22"), "-i", os.environ["CRITIC_SSH_KEY"], os.environ["CRITIC_SSH_HOST"]]
    scp_cmd = ["scp", "-o", "BatchMode=yes", "-P", os.environ.get("CRITIC_SSH_PORT", "22"), "-i", os.environ["CRITIC_SSH_KEY"]]
    subprocess.run(ssh_cmd + [f"mkdir -p {rdir}/wavs"], check=True)

    manifest = []
    wav_paths = []
    for it in items:
        song = ZH_SONGS[it["song_id"]]
        bn = os.path.basename(it["wav_path"])
        wav_paths.append(it["wav_path"])
        manifest.append({
            "uid": it["uid"],
            "song_id": it["song_id"],
            "remote_wav": f"{rdir}/wavs/{bn}",
            "lyrics": song["lyrics"],
            "pinyin": song["pinyin"],
            "key": song["key"],
            "bpm": song["bpm"],
            "phrases": song["phrases"],
        })
    man_local = os.path.join(DIAG_DIR, "_batch_manifest.json")
    with open(man_local, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    remote_script = r'''
import collections, difflib, json, os, re, sys
import librosa
import numpy as np
import torch
import whisper
from scipy.signal import stft

torch.set_num_threads(32)

# Common Traditional -> Simplified map so Whisper script variation doesn't penalize valid Mandarin
T2S = str.maketrans({
    "風": "风", "夢": "梦", "來": "来", "燈": "灯", "閃": "闪", "爍": "烁",
    "點": "点", "聽": "听", "聲": "声", "開": "开", "門": "门", "長": "长",
    "雲": "云", "藍": "蓝", "輕": "轻", "過": "过", "歸": "归", "鄉": "乡",
    "這": "这", "裡": "里", "時": "时", "間": "间", "愛": "爱", "會": "会",
    "遠": "远", "無": "无", "雙": "双", "葉": "叶", "飛": "飞", "歲": "岁",
    "滿": "满", "總": "总", "見": "见", "萬": "万", "響": "响", "東": "东",
    "還": "还", "從": "从", "頭": "头", "淚": "泪", "靜": "静", "畫": "画",
})

def norm_zh(s):
    s = (s or "").translate(T2S)
    return [ch for ch in s if "\u4e00" <= ch <= "\u9fff"]

def levenshtein(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if a[i-1]==b[j-1] else 1))
    return dp[n][m]

man = json.load(open(sys.argv[1], encoding="utf-8"))
model = whisper.load_model("large-v3", device="cpu")
note_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

out = {}
for it in man:
    wav, sr = librosa.load(it["remote_wav"], sr=16000, mono=True)
    # 1. Whisper ASR on full mixed 12.0s song (pure language="zh", no prompt bias)
    w_res = model.transcribe(
        it["remote_wav"],
        language="zh",
        fp16=False,
        condition_on_previous_text=False,
    )
    hyp_txt = (w_res.get("text") or "").strip().translate(T2S)
    segs = w_res.get("segments") or []
    avg_lp = round(float(np.mean([s.get("avg_logprob", -2.0) for s in segs])), 3) if segs else -2.0
    no_sp = round(float(np.mean([s.get("no_speech_prob", 1.0) for s in segs])), 3) if segs else 1.0

    # Also run phrase-windowed Whisper purely as diagnostic detail
    phrase_diags = []
    for p_idx, ph in enumerate(it["phrases"]):
        i0 = max(0, int((ph["t_start"] - 0.15) * sr))
        i1 = min(len(wav), int((ph["t_end"] + 0.15) * sr))
        pw = wav[i0:i1].astype(np.float32)
        pr = model.transcribe(pw, language="zh", fp16=False, condition_on_previous_text=False)
        ptxt = (pr.get("text") or "").strip().translate(T2S)
        phrase_diags.append({"phrase_idx": p_idx + 1, "target": ph["text"], "whisper": ptxt})

    ref_c = norm_zh(it["lyrics"])
    hyp_c = norm_zh(hyp_txt)
    cer = levenshtein(ref_c, hyp_c) / max(len(ref_c), 1)
    char_acc = max(0.0, 1.0 - cer)
    char_sim = difflib.SequenceMatcher(None, "".join(ref_c), "".join(hyp_c)).ratio()

    # Multiset character recall
    hyp_cnt = collections.Counter(hyp_c)
    matched_c = []
    missed_c = []
    for ch in ref_c:
        if hyp_cnt[ch] > 0:
            matched_c.append(ch)
            hyp_cnt[ch] -= 1
        else:
            missed_c.append(ch)
    char_recall = len(matched_c) / max(len(ref_c), 1)

    # 2. Spectral / Key / Tempo / Vocal-Pocket DSP analysis
    f, t, Z = stft(wav, fs=sr, window="hann", nperseg=2048, noverlap=2048-256, nfft=2048)
    P = np.abs(Z)**2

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

    m_ton = (f >= 60.0) & (f <= 3500.0)
    Pt = P[m_ton] + 1e-12
    tonality = float(1.0 - np.median(np.exp(np.mean(np.log(Pt), axis=0)) / np.mean(Pt, axis=0)))

    flux = np.maximum(0.0, np.diff(np.log1p(P), axis=1)).sum(axis=0)
    flux -= flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux)-1:]
    ac /= (ac[0] + 1e-12)
    fps = sr / 256.0
    lmin, lmax = int(round(fps * 60.0 / 150.0)), int(round(fps * 60.0 / 65.0))
    blag = lmin + int(np.argmax(ac[lmin:lmax+1]))
    est_bpm = round(60.0 * fps / blag, 1)
    rhythm_ac = round(float(np.max(ac[lmin:lmax+1])), 3)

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
    sibilant_db = band_db(3800, 7500, voc_mask_t)

    # Vocal melody pYIN tracking + per-syllable table
    wav_hp = librosa.effects.preemphasis(wav, coef=0.5)
    f0, voiced_flag, _ = librosa.pyin(wav_hp, fmin=185.0, fmax=620.0, sr=sr, hop_length=256)
    t_f0 = librosa.times_like(f0, sr=sr, hop_length=256)
    phrase_pitch_errs = []
    contour_rs = []
    syllable_pitch_log = []
    for p_idx, ph in enumerate(it["phrases"]):
        notes = ph["notes_midi"]
        chars = list(ph["text"])
        n_seg = len(notes)
        dt = (ph["t_end"] - ph["t_start"]) / n_seg
        obs_midi = []
        for idx_n, tgt_m in enumerate(notes):
            ts, te = ph["t_start"] + idx_n * dt, ph["t_start"] + (idx_n + 1) * dt
            m_t = (t_f0 >= ts + 0.05) & (t_f0 <= te - 0.05) & np.isfinite(f0)
            ch_lbl = chars[idx_n] if idx_n < len(chars) else f"n{idx_n}"
            if np.any(m_t):
                med_m = float(np.median(librosa.hz_to_midi(f0[m_t])))
                err_c = abs(med_m - tgt_m) * 100.0
                obs_midi.append(med_m)
                phrase_pitch_errs.append(err_c)
                syllable_pitch_log.append(f"{ch_lbl}({ts:.2f}-{te:.2f}s): obs={med_m:.2f} vs tgt={tgt_m} ({err_c:.0f}c)")
            else:
                obs_midi.append(np.nan)
                syllable_pitch_log.append(f"{ch_lbl}({ts:.2f}-{te:.2f}s): UNVOICED vs tgt={tgt_m}")
        valid_pairs = [(o, e) for o, e in zip(obs_midi, notes) if np.isfinite(o)]
        if len(valid_pairs) >= 3 and np.std([x[0] for x in valid_pairs]) > 1e-4 and np.std([x[1] for x in valid_pairs]) > 1e-4:
            contour_rs.append(float(np.corrcoef([x[0] for x in valid_pairs], [x[1] for x in valid_pairs])[0, 1]))
    pitch_mae_c = round(float(np.median(phrase_pitch_errs)), 1) if phrase_pitch_errs else 999.0
    melody_r = round(float(np.mean(contour_rs)), 3) if contour_rs else 0.0

    rms_db = 20.0 * np.log10(np.sqrt(np.mean(P, axis=0) + 1e-12) + 1e-12)
    dyn_db = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1)

    tips = []
    if char_recall < 0.90 or cer > 0.15:
        tips.append(
            f"MANDARIN LYRIC INTELLIGIBILITY NEEDS BOOST: Full-mix Whisper-zh transcribed '{hyp_txt}' vs target '{it['lyrics']}' "
            f"(char recall {100*char_recall:.0f}%, CER {100*cer:.0f}%, missed chars: {missed_c}; phrase-isolated Whisper: {phrase_diags}). "
            "Sharpen F1/F2/F3 formant bandwidths (~55-105 Hz) with stronger peak-to-valley contrast, carve crisp 30-55 ms Mandarin initial consonants "
            "(retroflex /zh, ch, sh/ 2.2-4.2 kHz, palatal /x, q/ 3.2-6.0 kHz, alveolar /z, s/ 4.5-7.5 kHz, labiodental /f/, clear /m, n, l/ murmurs, "
            "stop bursts for /g, d, h/), and add subtle Mandarin lexical-tone onset/contour cues while keeping vowel centers locked to target MIDI pitches."
        )
    else:
        tips.append(
            f"MANDARIN LYRIC INTELLIGIBILITY STRONG: Full-mix Whisper-zh transcribed '{hyp_txt}' "
            f"(char recall {100*char_recall:.0f}%, CER {100*cer:.0f}%, missed: {missed_c}; phrase-isolated: {phrase_diags}). "
            "Keep every recognized character rock-solid while polishing any remaining missed/substituted character."
        )
    if vocal_pocket_contrast_db < 6.0:
        tips.append(
            f"VOCAL MASKING: Vocal-band (600-3200 Hz) contrast vs instrumental intro/outro is {vocal_pocket_contrast_db:+.1f} dB. "
            "Duck accompaniment harmonics in 600-3400 Hz by an additional 6-10 dB during sung phrases while keeping bass (55-220 Hz) rich."
        )
    if pitch_mae_c > 50.0 or melody_r < 0.85:
        tips.append(
            f"MELODY PITCH TRACKING: pYIN median error is {pitch_mae_c:.0f} cents (contour r={melody_r:+.3f}). "
            f"Per-syllable pitch log: {'; '.join(syllable_pitch_log)}. "
            "Align each syllable's vowel nucleus precisely within its target time slice and reinforce vocal F0 + 2nd/3rd harmonics at exact target MIDI frequencies."
        )
    if best_key.lower() != it["key"].lower() or tgt_key_r < 0.72:
        tips.append(
            f"HARMONIC KEY ADHERENCE: Detected key '{best_key}' (r={best_r:.2f}, margin={top2_key_margin:.2f}) vs target '{it['key']}' (r={tgt_key_r:.2f}). "
            f"Reinforce tonic/dominant bass roots and chord voicings in {it['key']}."
        )
    if abs(est_bpm - it["bpm"]) > 4.0 and abs(est_bpm - it["bpm"]*2) > 8.0:
        tips.append(
            f"RHYTHMIC PULSE DRIFT: Estimated BPM is {est_bpm} vs target {it['bpm']} BPM (autocorr={rhythm_ac:.2f}). "
            f"Tighten drum/bass/pluck attack transients cleanly onto the exact {it['bpm']} BPM beat grid (beat period = {60.0/it['bpm']:.4f} s)."
        )
    if sibilant_db < voc_formant_db - 22.0:
        tips.append(
            f"HIGH-FREQUENCY CONSONANTS WEAK: 3.8-7.5 kHz band is {voc_formant_db - sibilant_db:.1f} dB below vocal formants. "
            "Boost Mandarin fricatives (/x, q, sh, ch, z, s, f/) and bright air/percussion shimmer."
        )

    s_lyr = 0.5 * char_recall + 0.5 * char_sim
    s_mel = max(0.0, min(1.0, 0.5 * max(0.0, melody_r) + 0.5 * max(0.0, 1.0 - pitch_mae_c / 300.0)))
    s_key = max(0.0, min(1.0, (tgt_key_r + 0.2) / 1.0))
    s_mix = max(0.0, min(1.0, 0.5 * tonality + 0.5 * max(0.0, min(1.0, (vocal_pocket_contrast_db + 2.0) / 10.0))))
    composite = round(100.0 * (0.45 * s_lyr + 0.25 * s_mel + 0.15 * s_key + 0.15 * s_mix), 1)

    out[it["uid"]] = {
        "whisper_text": hyp_txt,
        "phrase_whispers": phrase_diags,
        "target_lyrics": it["lyrics"],
        "cer": round(cer, 3),
        "char_acc": round(char_acc, 3),
        "char_recall": round(char_recall, 3),
        "char_sim": round(char_sim, 3),
        "missed_chars": missed_c,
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
        "syllable_pitch_log": syllable_pitch_log,
        "vocal_pocket_contrast_db": vocal_pocket_contrast_db,
        "dynamic_range_db": dyn_db,
        "composite_score_100": composite,
        "non_llm_feedback": "\n".join(f"- {x}" for x in tips),
    }

print("JSON_START")
print(json.dumps(out, ensure_ascii=False))
'''
    sc_local = os.path.join(DIAG_DIR, "_remote_nonllm_zh_critic.py")
    with open(sc_local, "w", encoding="utf-8") as f:
        f.write(remote_script)

    subprocess.run(scp_cmd + [man_local, sc_local, f"{os.environ['CRITIC_SSH_HOST']}:{rdir}/"], check=True)
    subprocess.run(scp_cmd + wav_paths + [f"{os.environ['CRITIC_SSH_HOST']}:{rdir}/wavs/"], check=True)

    py_remote = os.environ.get("CRITIC_PYTHON", "python3")  # Python with whisper, librosa and torch on the critic machine
    proc = subprocess.run(
        ssh_cmd + [f"{py_remote} {rdir}/_remote_nonllm_zh_critic.py {rdir}/_batch_manifest.json"],
        capture_output=True, text=True, timeout=360,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote non-LLM ZH critic error:\n{proc.stderr}")
    raw = proc.stdout.split("JSON_START", 1)[1].strip()
    reports = json.loads(raw)
    for uid, rep in reports.items():
        with open(os.path.join(DIAG_DIR, f"{uid}__nonllm.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return reports


if __name__ == "__main__":
    print("Exp 6-ZH Mandarin Critic-Actor engine ready. Songs:", list(ZH_SONGS.keys()))
