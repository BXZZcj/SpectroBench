"""Exp 5B: Zero-Hint Frontier Reasoning LLMs directly painting 2D (Freq x Time) Speech & Music Spectrograms (AST-verified Zero-DSP)."""
import argparse
import ast
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import requests

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT_DIR = os.path.join(ROOT, "data", "painted_canvas")
os.makedirs(OUT_DIR, exist_ok=True)

BASE = os.environ.get("SPECTROBENCH_ANTHROPIC_URL", "https://api.anthropic.com/v1/messages")
BASE_V1BETA = os.environ.get("SPECTROBENCH_GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/models")
KEYS = {
    "gpt": os.environ.get("KEY_GPT", ""),
    "gemini": os.environ.get("KEY_GEMINI", ""),
    "cn": os.environ.get("KEY_CN", ""),
}

SR = 16000
N_FFT = 1024
HOP = 128

TARGETS = [
    # 6 Speech targets (ZERO acoustic/formant hints!)
    {"id": "sp_six", "domain": "speech", "lang": "en", "target": "six", "dur_s": 0.65, "fmax_render": 8000,
     "desc": 'an adult English speaker clearly saying the single word "six"'},
    {"id": "sp_hello", "domain": "speech", "lang": "en", "target": "hello", "dur_s": 0.85, "fmax_render": 8000,
     "desc": 'an adult English speaker clearly saying the single word "hello"'},
    {"id": "sp_yes", "domain": "speech", "lang": "en", "target": "yes", "dur_s": 0.65, "fmax_render": 8000,
     "desc": 'an adult English speaker clearly saying the single word "yes"'},
    {"id": "sp_mama", "domain": "speech", "lang": "en", "target": "mama", "dur_s": 0.80, "fmax_render": 8000,
     "desc": 'an adult English speaker clearly saying the single word "mama"'},
    {"id": "sp_seeyousoon", "domain": "speech", "lang": "en", "target": "see you soon", "dur_s": 1.10, "fmax_render": 8000,
     "desc": 'an adult English speaker clearly saying the 3-word phrase "see you soon"'},
    {"id": "sp_qiche", "domain": "speech", "lang": "zh", "target": "汽车", "dur_s": 0.80, "fmax_render": 8000,
     "desc": 'a native Mandarin Chinese speaker clearly saying the 2-syllable word "汽车" (qì chē)'},
    # 6 Music targets (ZERO Hz values given!)
    {"id": "mu_scale", "domain": "music", "target": "C Major Scale", "dur_s": 3.20, "fmax_render": 2200,
     "expected_midi": [60, 62, 64, 65, 67, 69, 71, 72],
     "desc": "a harmonic piano-like instrument playing an ascending C-Major scale (8 equal notes: C4, D4, E4, F4, G4, A4, B4, C5)"},
    {"id": "mu_twinkle", "domain": "music", "target": "Twinkle Twinkle Little Star", "dur_s": 3.50, "fmax_render": 2200,
     "expected_midi": [60, 60, 67, 67, 69, 69, 67],
     "desc": 'a harmonic piano-like instrument playing the first 7 notes of "Twinkle Twinkle Little Star" in C major (starting on C4, final note held twice as long)'},
    {"id": "mu_ode", "domain": "music", "target": "Ode to Joy", "dur_s": 3.60, "fmax_render": 2200,
     "expected_midi": [64, 64, 65, 67, 67, 65, 64, 62],
     "desc": 'a harmonic piano-like instrument playing the first 8 notes of Beethoven\'s "Ode to Joy" in C major (starting on E4)'},
    {"id": "mu_chords", "domain": "music", "target": "I-IV-V-I Chord Progression", "dur_s": 3.60, "fmax_render": 2200,
     "expected_chords": ["C:maj", "F:maj", "G:maj", "C:maj"],
     "desc": "a harmonic instrument playing a 4-chord progression (0.85s per chord): C Major triad, F Major triad, G Major triad, C Major triad in root position around octave 4"},
    {"id": "mu_counterpoint", "domain": "music", "target": "Frere Jacques Two-Voice", "dur_s": 4.00, "fmax_render": 2200,
     "expected_midi": [60, 62, 64, 60, 60, 62, 64, 60],
     "desc": 'two-voice polyphonic music: the melody of "Frere Jacques" (first 8 notes in C major, starting on C4) accompanied by a lower octave bass accompaniment (C3/G3)'},
    {"id": "mu_original", "domain": "music", "target": "Original 4s Groove", "dur_s": 4.00, "fmax_render": 8000,
     "desc": "an original, pleasant 4-second musical miniature at 120 BPM combining a catchy pentatonic melody, warm harmonic chord accompaniment, and rhythmic percussion (kick drum, snare burst, and high-frequency hi-hats)"},
]

PROMPT_TEMPLATE = """You are an expert acoustic physicist and computational musician/phonetician.
Your task is to DIRECTLY PAINT a 2D magnitude spectrogram image (Frequency x Time) that, when inverted to audio via Griffin-Lim or a neural vocoder (Vocos), will accurately sound like:
**{desc}**

STRICT ZERO-DSP SPECTROGRAM PAINTING RULES:
1. Write a single Python function with exact signature:
   `def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:`
2. `freqs_hz` is a 1D numpy float array of shape `(513,)` spanning `0.0` to `8000.0` Hz (`n_fft=1024, sr=16000`).
3. `times_s` is a 1D numpy float array of shape `(T,)` spanning `0.0` to `{dur_s:.2f}` seconds (`hop=128`, 125 frames/sec).
4. Return a 2D numpy float64 array `S_db` of shape `(len(freqs_hz), len(times_s))` containing the **linear-frequency STFT magnitude spectrogram in dB**, scaled cleanly in `[-80.0, 0.0]` where `-80.0` is silence and `0.0` is peak acoustic energy.
5. **NO waveform synthesis, NO audio/TTS/MIDI libraries!** Only `numpy` (`np`) and `math` are allowed. You MUST construct the 2D time-frequency intensity image `S_db[f, t]` directly (for speech: paint the harmonic glottal source comb modulated by vocal-tract formant resonances F1/F2/F3/F4 with natural coarticulated formant transitions, voiceless high-frequency frication noise, silent stop closures, and release bursts; for music: paint sharp narrowband harmonic partials k*F0 with realistic ADSR envelopes, vibrato/decay, chord voices, and broadband percussion bursts).
6. Output ONLY one ```python ... ``` code block containing `import numpy as np` (and optionally `import math`) and `def paint_spectrogram(freqs_hz, times_s): ...`. No extra audio libraries!
"""

MODELS = {
    "claude-opus-5-5": {"mode": "claude_cli", "model": "claude-opus-5-5"},
    "gpt-6.2-astra": {"mode": "api", "family": "gpt", "model": "gpt-6.2-astra"},
    "gemini-4-neon-think": {"mode": "gemini_v1beta", "family": "gemini", "model": "gemini-4-neon", "thinking_budget": 4096},
    "deepseek-v4-vision": {"mode": "api", "family": "cn", "model": "deepseek-v4-flash-vision-exp"},
    "minimax-m3": {"mode": "api", "family": "cn", "model": "MiniMax-M3"},
}

LOCK = threading.Lock()


def extract_code(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m[-1].strip()
    if "def paint_spectrogram" in text:
        return text[text.index("def paint_spectrogram"):].strip()
    return ""


def verify_zero_dsp_ast(code):
    """Strictly verify AST: only numpy/math imports, no file/os/subprocess/audio/DSP libs."""
    tree = ast.parse(code)
    banned_calls = {"open", "exec", "eval", "__import__", "compile", "system", "popen"}
    allowed_imports = {"numpy", "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in allowed_imports:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in allowed_imports:
                return False, f"Disallowed import-from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                return False, f"Disallowed call: {node.func.id}"
    return True, "OK"


def exec_paint_code(code, dur_s):
    ok, msg = verify_zero_dsp_ast(code)
    if not ok:
        return None, f"AST_REJECTED: {msg}"
    freqs_hz = np.linspace(0.0, SR / 2.0, N_FFT // 2 + 1)
    n_frames = int(round(dur_s * SR / HOP)) + 1
    times_s = np.arange(n_frames, dtype=np.float64) * (HOP / float(SR))
    ns = {"np": np, "math": __import__("math")}
    try:
        exec(compile(code, "<painted>", "exec"), ns)
        fn = ns.get("paint_spectrogram")
        if not callable(fn):
            return None, "Missing paint_spectrogram function"
        S_db = np.asarray(fn(freqs_hz, times_s), dtype=np.float64)
        if S_db.shape != (len(freqs_hz), len(times_s)):
            return None, f"Wrong shape {S_db.shape}, expected {(len(freqs_hz), len(times_s))}"
        if not np.all(np.isfinite(S_db)):
            S_db = np.nan_to_num(S_db, nan=-80.0, posinf=0.0, neginf=-80.0)
        # Normalize peak to 0 dB if not silent
        mx = float(np.max(S_db))
        if mx <= -79.0:
            return None, "Painted spectrogram is completely silent"
        S_db = np.clip(S_db - mx, -80.0, 0.0)
        return S_db, "OK"
    except Exception as e:
        return None, f"EXEC_ERR: {e}"


def query_model(mtag, prompt):
    spec = MODELS[mtag]
    t0 = time.time()
    if spec["mode"] == "claude_cli":
        cmd = [
            os.environ.get("SPECTROBENCH_CLAUDE_CLI", "claude"), "-p", prompt,
            "--model", spec["model"], "--no-session-persistence",
            "--output-format", "json",
        ]
        for _ in range(2):
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                if proc.returncode == 0 and proc.stdout.strip():
                    j = json.loads(proc.stdout)
                    return True, (j.get("result") or "").strip(), round(time.time() - t0, 2)
            except Exception:
                time.sleep(3)
        return False, "claude_cli_failed", round(time.time() - t0, 2)
    elif spec["mode"] == "gemini_v1beta":
        key = KEYS[spec["family"]]
        url = f"{BASE_V1BETA}/{spec['model']}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 24576,
                "thinkingConfig": {"thinkingBudget": spec["thinking_budget"]},
            },
        }
        for att in range(5):
            try:
                r = requests.post(url, headers={"x-goog-api-key": key, "content-type": "application/json"}, json=payload, timeout=140)
                if r.status_code == 200:
                    parts = (r.json().get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                    txt = "\n".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    if txt:
                        return True, txt, round(time.time() - t0, 2)
                if r.status_code in (404, 429, 500, 502, 503, 504):
                    time.sleep(2 * (att + 1))
                    continue
            except Exception:
                time.sleep(3)
        return False, "gemini_v1beta_failed", round(time.time() - t0, 2)
    else:
        key = KEYS[spec["family"]]
        payload = {
            "model": spec["model"],
            "max_tokens": 24576,
            "messages": [{"role": "user", "content": prompt}],
        }
        for att in range(3):
            try:
                r = requests.post(BASE, headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"}, json=payload, timeout=160)
                if r.status_code == 200:
                    texts = [b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text"]
                    txt = "\n".join(texts).strip()
                    if txt:
                        return True, txt, round(time.time() - t0, 2)
                if r.status_code in (404, 429, 500, 502, 503, 504):
                    time.sleep(3 * (att + 1))
                    continue
            except Exception:
                time.sleep(3)
        return False, "api_failed", round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-opus-5-5,gpt-6.2-astra,gemini-4-neon-think,deepseek-v4-vision")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "inverse_canvas.jsonl"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                if rec.get("exec_ok"):
                    done.add((rec["model_tag"], rec["target_id"]))

    mtags = [m.strip() for m in args.models.split(",") if m.strip()]

    def run_for_model(mtag):
        todo = [t for t in TARGETS if (mtag, t["id"]) not in done]
        print(f"=== [Canvas Painter: {mtag}] {len(todo)}/{len(TARGETS)} targets ===", flush=True)
        workers = 2 if mtag in ("gpt-6.2-astra", "claude-opus-5-5") else 3
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for tgt in todo:
                prompt = PROMPT_TEMPLATE.format(desc=tgt["desc"], dur_s=tgt["dur_s"])
                futs[ex.submit(query_model, mtag, prompt)] = tgt
            for fut in as_completed(futs):
                tgt = futs[fut]
                ok, raw_text, elapsed = fut.result()
                code = extract_code(raw_text) if ok else ""
                S_db, status_msg = exec_paint_code(code, tgt["dur_s"]) if code else (None, f"NO_CODE ({raw_text[:80]})")
                npy_path = ""
                if S_db is not None:
                    npy_path = os.path.join(OUT_DIR, f"{mtag}__{tgt['id']}.npy")
                    np.save(npy_path, S_db.astype(np.float32))
                rec = {
                    "model_tag": mtag,
                    "target_id": tgt["id"],
                    "domain": tgt["domain"],
                    "target": tgt["target"],
                    "dur_s": tgt["dur_s"],
                    "fmax_render": tgt["fmax_render"],
                    "elapsed_s": elapsed,
                    "api_ok": ok,
                    "exec_ok": S_db is not None,
                    "status_msg": status_msg,
                    "npy_path": npy_path,
                    "code_len": len(code),
                    "code": code,
                }
                with LOCK:
                    with open(args.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  [{mtag:18s} | {tgt['id']:15s}] ({elapsed:5.1f}s) -> {status_msg} (code={len(code)}ch)", flush=True)

    with ThreadPoolExecutor(max_workers=len(mtags)) as top:
        for f in [top.submit(run_for_model, m) for m in mtags]:
            f.result()
    print("ALL CANVAS PAINTING DONE!", flush=True)


if __name__ == "__main__":
    main()
