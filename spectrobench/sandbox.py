"""AST Zero-DSP Auditor, Isolated 2D Canvas Executor, Griffin-Lim Reconstructor,
Frequency-Row-Shuffle Null Generator, and D3 Pitch Accuracy (+/-50 cents) Scorer."""
import ast
import json
import math
import os
import re
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft

warnings.filterwarnings("ignore")

ALLOWED_IMPORTS = {"numpy", "math"}
FORBIDDEN_ATTRS = {
    "fft", "rfft", "irfft", "ifft", "fft2", "ifft2", "rfft2", "irfft2",
    "stft", "istft", "melspectrogram", "griffinlim", "pyin",
    "open", "exec", "eval", "__import__", "compile", "system", "popen",
}
NOTE_SEMITONE = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def note_to_hz(note_str):
    m = re.fullmatch(r"([A-G][#b]?)(-?\d)", note_str.strip())
    if not m:
        raise ValueError(f"Invalid note: {note_str}")
    pc, octv = m.group(1), int(m.group(2))
    midi = (octv + 1) * 12 + NOTE_SEMITONE[pc]
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def audit_zero_dsp_ast(code):
    """Static AST audit enforcing strict Pure-2D Zero-DSP Canvas rules."""
    violations = []
    if not code or not code.strip():
        return False, ["empty_code"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, [f"syntax_error:{e.msg}"]

    has_paint_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "paint_spectrogram":
            has_paint_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                violations.append(f"forbidden_from_import:{node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                violations.append(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("__import__", "exec", "eval", "compile", "open"):
                violations.append(f"forbidden_call:{node.func.id}")
    if not has_paint_fn:
        violations.append("missing_paint_spectrogram_def")
    # Also check AST-unparsed code (comment-stripped) for DSP/audio references
    unparsed = ast.unparse(tree)
    if re.search(r"\b(?:np\.fft|numpy\.fft|scipy\.|librosa|torchaudio|soundfile|wave\.open)\b", unparsed):
        violations.append("forbidden_dsp_regex")
    return len(violations) == 0, sorted(set(violations))


def execute_paint_code(code, timeout_frames_max=4000):
    """Execute paint_spectrogram() in restricted numpy+math globals; returns (S_db, err)."""
    ok, viols = audit_zero_dsp_ast(code)
    if not ok:
        return None, f"ast_fail:{','.join(viols)}"
    safe_builtins = {
        "range": range, "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
        "int": int, "float": float, "str": str, "bool": bool, "list": list, "tuple": tuple,
        "dict": dict, "set": set, "frozenset": frozenset, "slice": slice, "pow": pow, "divmod": divmod,
        "map": map, "filter": filter, "iter": iter, "next": next, "complex": complex,
        "ord": ord, "chr": chr, "hash": hash, "repr": repr, "format": format,
        "enumerate": enumerate, "zip": zip, "round": round, "sorted": sorted, "reversed": reversed,
        "any": any, "all": all, "isinstance": isinstance, "issubclass": issubclass,
        "print": lambda *a, **k: None, "Exception": Exception, "ValueError": ValueError,
        "TypeError": TypeError, "KeyError": KeyError, "IndexError": IndexError,
        "RuntimeError": RuntimeError, "AssertionError": AssertionError, "ZeroDivisionError": ZeroDivisionError,
        "__import__": _restricted_import,
    }
    ns = {"__builtins__": safe_builtins, "np": np, "numpy": np, "math": math}
    try:
        exec(compile(code, "<paint_canvas>", "exec"), ns, ns)
        fn = ns.get("paint_spectrogram")
        if not callable(fn):
            return None, "paint_spectrogram_not_callable"
        arr = fn()
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim != 2:
            return None, f"bad_ndim:{arr.ndim}"
        if arr.shape[0] != 513 and arr.shape[1] == 513:
            arr = arr.T
        if arr.shape[0] != 513:
            return None, f"bad_freq_bins:{arr.shape}"
        if arr.shape[1] < 10 or arr.shape[1] > timeout_frames_max:
            return None, f"bad_time_frames:{arr.shape}"
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=-80.0, posinf=0.0, neginf=-80.0)
        # Normalize peak to 0 dB if model output was linear or unshifted, else clip [-80, 0]
        if float(np.max(arr)) > 5.0 and float(np.min(arr)) >= 0.0:
            # Linear magnitude returned -> convert to dB
            arr = 20.0 * np.log10(np.maximum(arr, 1e-10))
        arr = arr - float(np.max(arr))
        arr = np.clip(arr, -80.0, 0.0)
        return arr, ""
    except Exception as e:
        return None, f"exec_err:{type(e).__name__}:{str(e)[:120]}"


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"Sandbox blocks import of {name}")
    return __import__(name, globals, locals, fromlist, level)


def griffin_lim_from_db(S_db, sr=16000, n_fft=1024, hop=128, n_iter=96, seed=0):
    """Reconstruct 16 kHz waveform from (513, T) dB magnitude canvas via 96-iter Griffin-Lim."""
    mag = 10.0 ** (np.clip(S_db, -80.0, 0.0) / 20.0)
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    Z = mag * phase
    for _ in range(n_iter):
        _, y = istft(Z, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
        _, _, Z_est = stft(y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
        # Match shape cleanly
        T = min(mag.shape[1], Z_est.shape[1])
        ang = np.angle(Z_est[:, :T])
        if T < mag.shape[1]:
            pad_ang = np.zeros((mag.shape[0], mag.shape[1] - T))
            ang = np.concatenate([ang, pad_ang], axis=1)
        Z = mag * np.exp(1j * ang)
    _, y = istft(Z, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
    peak = float(np.max(np.abs(y))) + 1e-9
    y = y / peak * 0.95
    return y.astype(np.float64)


def stft_ceiling_roundtrip(wav_path, out_wav, sr=16000, n_fft=1024, hop=128, n_iter=96):
    """Upper bound: real audio -> STFT mag -> 96-iter Griffin-Lim."""
    sr0, d = wavfile.read(wav_path)
    if d.ndim > 1:
        d = d[:, 0]
    y = d.astype(np.float64) / 32768.0
    _, _, Z = stft(y, fs=sr0, window="hann", nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
    S_db = 20.0 * np.log10(np.abs(Z) + 1e-10)
    S_db -= float(np.max(S_db))
    S_db = np.clip(S_db, -80.0, 0.0)
    y_rec = griffin_lim_from_db(S_db, sr=sr0, n_fft=n_fft, hop=hop, n_iter=n_iter, seed=42)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    wavfile.write(out_wav, sr0, np.clip(y_rec * 32767.0, -32768, 32767).astype(np.int16))
    return out_wav


def shuffle_freq_rows(S_db, seed=1234):
    """Lower bound #1: randomly permute all 513 frequency rows."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(S_db.shape[0])
    return S_db[perm, :]


def score_d3_melody_wav(wav_path, target_notes, note_dur_s=0.40, note_durs=None):
    """Evaluate D3 painted melody WAV per note slot via harmonic-sum F0 spectrum.

    Supports both uniform note_dur_s and variable-rhythm note_durs list (mixed rhythmic slots).
    """
    sr, d = wavfile.read(wav_path)
    if d.ndim > 1:
        d = d[:, 0]
    y = d.astype(np.float64) / 32768.0
    n_notes = len(target_notes)
    durs = list(note_durs) if note_durs else [note_dur_s] * n_notes
    # Candidate f0 grid: 150 Hz (D3) to 900 Hz (A5) in 1-cent steps
    f0_grid = 150.0 * (2.0 ** (np.arange(0, 3200) / 1200.0))
    f0_grid = f0_grid[f0_grid <= 900.0]

    est_hzs = []
    target_hzs = [note_to_hz(nt) for nt in target_notes]
    cent_errs = []
    within_50 = 0
    per_note = []

    cur_t = 0.0
    for idx, (tgt_nt, nd) in enumerate(zip(target_notes, durs)):
        t0 = cur_t + 0.08 * nd
        t1 = cur_t + 0.92 * nd
        cur_t += nd
        i0, i1 = int(t0 * sr), min(len(y), int(t1 * sr))
        tgt_f0 = note_to_hz(tgt_nt)
        if i1 - i0 < 256:
            est_f0 = 0.0
            err_c = 600.0
        else:
            seg = y[i0:i1] * np.hanning(i1 - i0)
            nfft = 16384
            spec = np.abs(np.fft.rfft(seg, n=nfft))
            scores = np.zeros_like(f0_grid)
            for h, w in [(1, 1.0), (2, 0.8), (3, 0.6), (4, 0.45), (5, 0.3)]:
                bins = np.round((f0_grid * h) / (sr / nfft)).astype(int)
                valid = bins < len(spec)
                b_lo = np.clip(bins - 1, 0, len(spec) - 1)
                b_hi = np.clip(bins + 1, 0, len(spec) - 1)
                val = np.maximum(spec[np.clip(bins, 0, len(spec) - 1)], np.maximum(spec[b_lo], spec[b_hi]))
                scores += np.where(valid, w * val, 0.0)
            if float(np.max(scores)) < 1e-6:
                est_f0 = 0.0
                err_c = 600.0
            else:
                est_f0 = float(f0_grid[int(np.argmax(scores))])
                err_c = abs(1200.0 * math.log2(max(est_f0, 1e-6) / tgt_f0))
        if err_c <= 50.0:
            within_50 += 1
        est_hzs.append(est_f0)
        cent_errs.append(err_c)
        per_note.append({"idx": idx, "target": tgt_nt, "dur_s": nd, "target_hz": round(tgt_f0, 2), "est_hz": round(est_f0, 2), "err_cents": round(err_c, 1)})

    # Pearson r on log-frequency contour (valid estimated notes)
    est_midi = np.array([69.0 + 12.0 * math.log2(max(h, 20.0) / 440.0) for h in est_hzs])
    tgt_midi = np.array([69.0 + 12.0 * math.log2(h / 440.0) for h in target_hzs])
    if np.std(est_midi) > 1e-6 and np.std(tgt_midi) > 1e-6:
        r_val = float(np.corrcoef(est_midi, tgt_midi)[0, 1])
    else:
        r_val = 0.0

    return {
        "n_notes": n_notes,
        "within_50c_k": within_50,
        "pct_within_50c": round(within_50 / float(n_notes), 4),
        "mae_cents": round(float(np.mean(cent_errs)), 2),
        "contour_r": round(r_val, 4),
        "per_note": per_note,
    }
