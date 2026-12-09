"""Exp 5E: Original Multi-Layer Music Composition via AST-Verified Zero-DSP 2D Spectrogram Painting.

Tasks: 3 distinct 8-second original compositions (Nocturne Synthwave in D Minor,
Chinese Pentatonic 'Moonlit Bamboo', and 3/4 Midnight Jazz Waltz).
Enforces strict AST Zero-DSP verification (numpy/math only, zero waveform/FFT/audio calls),
inverts each painted (513, T) dB spectrogram to 16 kHz WAV via 64-iter Griffin-Lim (CPU),
renders standardized neutral music spectrograms, and computes objective musicality metrics
(Krumhansl-Schmuckler key correlation, harmonic energy ratio, rhythmic beat autocorrelation,
spectral dynamic range, and code audit).
"""
import ast
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy.io import wavfile
from scipy.signal import istft, stft

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(ROOT, "results", "original_music_showcase")
WAV_DIR = os.path.join(OUT_DIR, "wavs")
PNG_DIR = os.path.join(OUT_DIR, "pngs")
NPY_DIR = os.path.join(OUT_DIR, "npys")
CODE_DIR = os.path.join(OUT_DIR, "code")
for d in (OUT_DIR, WAV_DIR, PNG_DIR, NPY_DIR, CODE_DIR):
    os.makedirs(d, exist_ok=True)

SR = 16000
N_FFT = 1024
HOP = 128
DUR = 8.0
FREQS = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
N_FRAMES = int(round(DUR * SR / HOP)) + 1
TIMES = np.arange(N_FRAMES) * (HOP / SR)

KEY_GEMINI = os.environ.get("KEY_GEMINI", "")
BASE_V1BETA = os.environ.get("SPECTROBENCH_GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/models")

TASKS = [
    {
        "id": "orig_nocturne_dminor",
        "title": "Nocturne in D Minor (Lo-Fi Synthwave)",
        "intended_key": "D minor",
        "intended_bpm": 110,
        "prompt_brief": (
            "Compose a brand-new, original 8.0-second musical piece titled 'Nocturne in D Minor' "
            "(around 110 BPM, 4/4 time, lo-fi synthwave / ambient electronic aesthetic). "
            "Include at least THREE distinct musical layers painted directly on the 2D spectrogram: "
            "(1) a deep bassline & warm sustained minor chord progression (e.g., Dm - Bb - F - C or Dm - Gm - Bb - A7), "
            "(2) a memorable, expressive original melody (two 4-second phrases with phrasing, gentle vibrato, and harmonic overtones), and "
            "(3) rhythmic texture (subtle kick thump in 50-120 Hz, snare/clap noise burst, or crisp hi-hat ticks above 4 kHz)."
        ),
    },
    {
        "id": "orig_moonlit_pentatonic",
        "title": "Moonlit Bamboo (Original Chinese Pentatonic)",
        "intended_key": "D major (pentatonic)",
        "intended_bpm": 90,
        "prompt_brief": (
            "Compose a brand-new, original 8.0-second Chinese pentatonic piece titled 'Moonlit Bamboo' "
            "(D major / gong pentatonic scale: D, E, F#, A, B; around 90 BPM, serene guzheng/flute aesthetic). "
            "Paint directly on the 2D spectrogram: "
            "(1) plucked guzheng-like arpeggios with sharp broadband pluck transients and exponential harmonic decay (higher harmonics decaying faster than fundamentals), "
            "(2) a lyrical flute/erhu-like upper melody with subtle pitch-bend ornaments (huayin slides) and gentle vibrato, and "
            "(3) resonant low D2/A2 drone notes anchoring two distinct 4-second call-and-response phrases."
        ),
    },
    {
        "id": "orig_jazz_waltz",
        "title": "Midnight 3/4 Jazz Waltz",
        "intended_key": "C major / A minor",
        "intended_bpm": 135,
        "prompt_brief": (
            "Compose a brand-new, original 8.0-second 3/4-time jazz waltz titled 'Midnight Waltz' "
            "(around 135 BPM, 3 beats per bar, warm Rhodes/upright-bass/ride-cymbal trio feel). "
            "Paint directly on the 2D spectrogram: "
            "(1) an acoustic walking bassline on beats 1-2-3 in the 65-220 Hz range, "
            "(2) warm jazz 7th/9th chord voicings (e.g., Am9 - Dm9 - G13 - Cmaj9) with soft bell-like overtones, "
            "(3) a syncopated original melodic line with bluesy passing tones, and "
            "(4) soft brushed high-frequency ride-cymbal shimmer (3.5-7.5 kHz) emphasizing the 3/4 waltz pulse."
        ),
    },
]

SYSTEM_INSTRUCTION = (
    "You are a composer and acoustic physicist creating ORIGINAL music purely by painting a 2D STFT magnitude spectrogram.\n"
    "Write a single self-contained Python function:\n"
    "```python\n"
    "import numpy as np\n"
    "import math\n\n"
    "def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:\n"
    "    ...\n"
    "```\n"
    "STRICT RULES (enforced by automated AST verifier):\n"
    "1. You may ONLY import `numpy` and `math`. NO scipy, librosa, torchaudio, soundfile, wave, midi, os, subprocess, or np.fft/rfft/stft.\n"
    "2. Do NOT synthesize a 1D time-domain waveform or write a manual DFT matrix. Paint harmonic partials, envelopes, pitch contours, chord stacks, and percussive noise bursts DIRECTLY onto the 2D (513, T) frequency-time canvas!\n"
    "3. `freqs_hz` has shape (513,) spanning 0..8000 Hz (sr=16000, n_fft=1024, df=15.625 Hz); `times_s` has shape (1001,) spanning 0..8.0 s (hop=128 = 8 ms).\n"
    "4. Return a finite 2D float64 array of shape (len(freqs_hz), len(times_s)) in dB within [-80.0, 0.0], peak-normalized near 0.0 dB. Use realistic narrow harmonic peak widths (sigma ~ 12-22 Hz) so Griffin-Lim phase reconstruction produces clean, resonant musical audio!\n"
    "5. Make it genuinely musical, original, well-structured, and pleasant to listen to. Output ONLY a single ```python ... ``` code block (with brief comments inside the code describing your composition)."
)

FORBIDDEN_IMPORTS = {
    "scipy", "librosa", "torchaudio", "soundfile", "wave", "pydub", "midi",
    "mido", "pretty_midi", "music21", "subprocess", "os", "sys", "importlib",
}
FORBIDDEN_CALLS = {"fft", "rfft", "irfft", "ifft", "stft", "istft", "eval", "exec", "__import__", "getattr"}


def ast_audit(code: str):
    """Strict AST + pure-2D canvas audit."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}", {}
    imports = set()
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                imports.add(root_pkg)
                if root_pkg not in ("numpy", "math"):
                    return False, f"Forbidden import: {alias.name}", {}
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            imports.add(root_pkg)
            if root_pkg not in ("numpy", "math"):
                return False, f"Forbidden from-import: {node.module}", {}
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
                if node.func.id in FORBIDDEN_CALLS:
                    return False, f"Forbidden call: {node.func.id}", {}
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
                if node.func.attr in FORBIDDEN_CALLS:
                    return False, f"Forbidden attr call: {node.func.attr}", {}
    has_manual_dft = bool(re.search(r"exp\s*\(\s*[^)]*1j", code) or re.search(r"1j\s*\*", code))
    has_time_waveform = bool(re.search(r"np\.arange\s*\(\s*(?:int\s*\()?\s*(?:16000|sr|fs)\s*\*", code))
    if has_manual_dft:
        return False, "Manual complex DFT detected", {}
    if has_time_waveform:
        return False, "1D time-domain waveform array detected", {}
    return True, "OK", {
        "imports": sorted(imports),
        "lines": len(code.splitlines()),
        "manual_dft": has_manual_dft,
        "time_domain_synth": has_time_waveform,
        "pure_2d_canvas": True,
    }


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick longest block containing paint_spectrogram
        for b in sorted(blocks, key=len, reverse=True):
            if "def paint_spectrogram" in b:
                return b.strip()
        return max(blocks, key=len).strip()
    if "def paint_spectrogram" in text:
        return text[text.index("import") if "import" in text else text.index("def paint_spectrogram"):].strip()
    return ""


def execute_canvas(code: str):
    ns = {"np": np, "math": math}
    exec(compile(code, "<painted_music>", "exec"), ns, ns)
    fn = ns.get("paint_spectrogram")
    if not callable(fn):
        raise ValueError("paint_spectrogram function missing")
    S = np.asarray(fn(FREQS.copy(), TIMES.copy()), dtype=np.float64)
    if S.shape != (len(FREQS), len(TIMES)):
        raise ValueError(f"Wrong shape {S.shape}, expected {(len(FREQS), len(TIMES))}")
    if not np.all(np.isfinite(S)):
        raise ValueError("Non-finite values in spectrogram")
    S = np.clip(S, -80.0, 0.0)
    # Peak-normalize to 0 dB if max is lower than -1 dB
    if np.max(S) < -1.0 and np.max(S) > -75.0:
        S = np.clip(S - np.max(S), -80.0, 0.0)
    return S


def griffin_lim_cpu(S_db: np.ndarray, n_iter: int = 64, seed: int = 42) -> np.ndarray:
    """Fast CPU Griffin-Lim inversion matching sr=16000, n_fft=1024, hop=128 (Hann window)."""
    mag = np.power(10.0, S_db / 20.0)
    # Zero DC & Nyquist edges slightly to avoid clicks
    mag[0, :] *= 0.1
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    spec = mag * phase
    noverlap = N_FFT - HOP
    for _ in range(n_iter):
        _, x = istft(spec, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
        _, _, Z = stft(x, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
        # Align frame count
        T = min(Z.shape[1], mag.shape[1])
        ang = np.angle(Z[:, :T])
        spec = np.zeros_like(mag, dtype=np.complex128)
        spec[:, :T] = mag[:, :T] * np.exp(1j * ang)
    _, wav = istft(spec, fs=SR, window="hann", nperseg=N_FFT, noverlap=noverlap, nfft=N_FFT)
    wav = wav[: int(round(DUR * SR))]
    peak = np.max(np.abs(wav)) + 1e-9
    wav = 0.88 * wav / peak
    # Smooth 20ms fade-in/fade-out
    fade = int(0.02 * SR)
    wav[:fade] *= np.linspace(0, 1, fade)
    wav[-fade:] *= np.linspace(1, 0, fade)
    return wav


def compute_music_metrics(S_db: np.ndarray, wav: np.ndarray):
    """Objective musicality analysis: Krumhansl-Schmuckler key detection, harmonicity, rhythm periodicity, dynamics."""
    # Compute STFT of reconstructed wav for true audio-domain metrics
    f, t, Z = stft(wav, fs=SR, window="hann", nperseg=2048, noverlap=2048 - 256, nfft=2048)
    P = np.abs(Z) ** 2
    # 1. Chroma (12 pitch classes, 65 Hz to 2400 Hz)
    chroma = np.zeros(12)
    mask = (f >= 65.0) & (f <= 2400.0)
    fm = f[mask]
    Pm = P[mask, :].mean(axis=1)
    midi = 69.0 + 12.0 * np.log2(fm / 440.0)
    pcs = np.round(midi).astype(int) % 12
    for pc, energy in zip(pcs, Pm):
        chroma[pc] += energy
    chroma = chroma / (chroma.sum() + 1e-12)

    # Krumhansl-Schmuckler profiles (C=0..B=11)
    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    note_names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    best_key, best_r = "", -2.0
    for shift in range(12):
        for mode, prof in [("major", maj_prof), ("minor", min_prof)]:
            p_rot = np.roll(prof, shift)
            r = float(np.corrcoef(chroma, p_rot)[0, 1])
            if r > best_r:
                best_r = r
                best_key = f"{note_names[shift]} {mode}"

    # 2. Spectral harmonic peakiness (tonal concentration vs flat noise, 60-3500 Hz)
    m_ton = (f >= 60.0) & (f <= 3500.0)
    P_ton = P[m_ton, :] + 1e-12
    geo = np.exp(np.mean(np.log(P_ton), axis=0))
    ari = np.mean(P_ton, axis=0)
    tonality = float(1.0 - np.median(geo / ari))  # 1 = pure tonal harmonics, 0 = flat white noise

    # 3. Rhythmic onset autocorrelation & estimated BPM (60-180 BPM)
    flux = np.maximum(0.0, np.diff(np.log1p(P), axis=1)).sum(axis=0)
    flux = flux - flux.mean()
    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
    ac = ac / (ac[0] + 1e-12)
    fps = SR / 256.0  # 62.5 Hz frame rate
    lag_min = int(round(fps * 60.0 / 170.0))
    lag_max = int(round(fps * 60.0 / 65.0))
    sub_ac = ac[lag_min : lag_max + 1]
    best_lag = lag_min + int(np.argmax(sub_ac))
    est_bpm = round(60.0 * fps / best_lag, 1)
    rhythm_strength = round(float(np.max(sub_ac)), 3)

    # 4. Dynamic range (95th - 10th percentile RMS in dB)
    frame_rms = np.sqrt(np.mean(P, axis=0) + 1e-12)
    rms_db = 20.0 * np.log10(frame_rms + 1e-12)
    dyn_range = round(float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)), 1)

    return {
        "detected_key": best_key,
        "key_corr_r": round(best_r, 3),
        "tonality_1_minus_sfm": round(tonality, 3),
        "est_bpm": est_bpm,
        "rhythm_autocorr": rhythm_strength,
        "dynamic_range_db": dyn_range,
        "top3_pitch_classes": [note_names[i] for i in np.argsort(chroma)[::-1][:3]],
    }


def render_music_png(wav: np.ndarray, png_path: str, title: str):
    """Render clean dual-panel (waveform + 0-4 kHz narrowband music spectrogram) PNG."""
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11.0, 4.6), gridspec_kw={"height_ratios": [1, 3.4]}, sharex=True)
    t_wav = np.arange(len(wav)) / SR
    ax0.plot(t_wav, wav, color="#1E293B", linewidth=0.5)
    ax0.set_ylim(-1.05, 1.05)
    ax0.set_ylabel("Amp")
    ax0.set_title(title, fontsize=11, fontweight="bold")
    ax0.grid(True, linestyle=":", alpha=0.35)

    # Narrowband 60 ms window (960 samples, 2048 FFT) for crystal-clear harmonic pitch & rhythm
    f, t, Z = stft(wav, fs=SR, window="hann", nperseg=960, noverlap=960 - 128, nfft=2048)
    S = 20.0 * np.log10(np.abs(Z) + 1e-9)
    S = S - np.max(S)
    m = f <= 3200.0
    ax1.pcolormesh(t, f[m], S[m, :], shading="gouraud", cmap="gray_r", vmin=-65.0, vmax=0.0)
    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylim(0, 3200)
    ax1.set_yticks([0, 250, 500, 1000, 1500, 2000, 2500, 3000])
    ax1.grid(True, axis="y", linestyle=":", alpha=0.3, color="#2563EB")
    plt.tight_layout()
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def call_claude(prompt: str):
    cmd = [
        os.environ.get("SPECTROBENCH_CLAUDE_CLI", "claude"), "-p", prompt,
        "--model", "claude-opus-5-5",
        "--effort", "high",
        "--no-session-persistence",
        "--tools", "",
        "--output-format", "json",
    ]
    proc = subprocess.run(cmd, cwd="/tmp", capture_output=True, text=True, timeout=240)
    j = json.loads(proc.stdout)
    return j.get("result", "")


def call_gemini_carbon(prompt: str):
    url = f"{BASE_V1BETA}/gemini-4-carbon:generateContent?key={KEY_GEMINI}"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 12288, "temperature": 0.7},
    }
    resp = requests.post(url, json=body, timeout=200)
    resp.raise_for_status()
    d = resp.json()
    parts = d["candidates"][0]["content"]["parts"]
    return "\n".join(p.get("text", "") for p in parts if not p.get("thought"))


def process_composition(model_tag: str, task: dict, raw_text: str):
    code = extract_python_code(raw_text)
    if not code:
        return {"model": model_tag, "task_id": task["id"], "ok": False, "error": "No code extracted"}
    ok_ast, msg_ast, audit_info = ast_audit(code)
    if not ok_ast:
        return {"model": model_tag, "task_id": task["id"], "ok": False, "error": f"AST reject: {msg_ast}"}
    S_db = execute_canvas(code)
    wav = griffin_lim_cpu(S_db, n_iter=64)
    uid = f"{model_tag}__{task['id']}"
    code_p = os.path.join(CODE_DIR, f"{uid}.py")
    npy_p = os.path.join(NPY_DIR, f"{uid}.npy")
    wav_p = os.path.join(WAV_DIR, f"{uid}_gl.wav")
    png_p = os.path.join(PNG_DIR, f"{uid}.png")
    with open(code_p, "w", encoding="utf-8") as f:
        f.write(code + "\n")
    np.save(npy_p, S_db.astype(np.float32))
    wavfile.write(wav_p, SR, (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16))
    render_music_png(wav, png_p, title=f"Original Painted Music ({uid}, 16 kHz, Post Griffin-Lim)")
    metrics = compute_music_metrics(S_db, wav)
    return {
        "model": model_tag, "task_id": task["id"], "title": task["title"],
        "intended_key": task["intended_key"], "intended_bpm": task["intended_bpm"],
        "ok": True, "audit": audit_info, "metrics": metrics,
        "code_path": code_p, "wav_path": wav_p, "png_path": png_p,
    }


def main():
    results_path = os.path.join(OUT_DIR, "exp5e_results.json")
    existing = {}
    if os.path.exists(results_path):
        for r in json.load(open(results_path)):
            if r.get("ok"):
                existing[(r["model"], r["task_id"])] = r

    jobs = []
    for mtag in ("claude-opus-5-5", "gemini-4-carbon"):
        for task in TASKS:
            if (mtag, task["id"]) not in existing:
                jobs.append((mtag, task))

    def run_one(mtag, task):
        prompt = f"{SYSTEM_INSTRUCTION}\n\nCOMPOSITION BRIEF:\n{task['prompt_brief']}"
        t0 = time.time()
        for attempt in range(2):
            try:
                raw = call_claude(prompt) if mtag == "claude-opus-5-5" else call_gemini_carbon(prompt)
                res = process_composition(mtag, task, raw)
                res["elapsed_s"] = round(time.time() - t0, 1)
                if res["ok"]:
                    print(f"[OK] {mtag:16s} | {task['id']:24s} | key={res['metrics']['detected_key']} (r={res['metrics']['key_corr_r']}) | bpm={res['metrics']['est_bpm']} | ton={res['metrics']['tonality_1_minus_sfm']} ({res['elapsed_s']}s)", flush=True)
                    return res
                else:
                    print(f"[RETRY {attempt+1}] {mtag} {task['id']}: {res['error']}", flush=True)
            except Exception as e:
                print(f"[ERR {attempt+1}] {mtag} {task['id']}: {e}", flush=True)
        return {"model": mtag, "task_id": task["id"], "ok": False, "error": "Failed after 2 attempts"}

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, m, t) for m, t in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            existing[(r["model"], r["task_id"])] = r
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)

    print(f"DONE Exp 5E CLI/API batch: {sum(1 for r in existing.values() if r.get('ok'))}/{len(existing)} succeeded.", flush=True)


if __name__ == "__main__":
    main()
