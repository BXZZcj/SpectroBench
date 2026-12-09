"""Song 3: "Blue Rain, Sweet Song" (Soul / Blues-Jazz Groove) — VLM Critic Round 1.

Direct 2D magnitude spectrogram painting (513 freq bins x 1501 time frames,
0..8000 Hz, 0..12.0 s) using only numpy and math.

Key: A minor | Meter: 4/4 Swing | Tempo: 96 BPM (beat = 0.625 s, bar = 2.5 s)
Progression (per bar):
  - Bar 1 (0.00-2.50 s): Am9   (Intro + "Blue rain")
  - Bar 2 (2.50-5.00 s): Dm9   ("rain" tail + "falls so" + "slow" onset)
  - Bar 3 (5.00-7.50 s): E7sus4 -> E7#9 turnaround (5.00-6.25 s) -> Am9 ("Sing a")
  - Bar 4 (7.50-10.0 s): Dm9 ("sweet") -> E7#9 turnaround (8.75 s) -> Am9 ("song")
  - Outro (10.0-12.0 s): Clean rolled Am9 Rhodes resolution + warm tonic A2 bass
Lyrics:
  - Phrase 1 (1.38-5.58 s): "Blue rain falls so slow"
  - Phrase 2 (6.22-10.42 s): "Sing a sweet song"
"""

import math
import numpy as np


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _smooth_1d(x: np.ndarray, passes: int = 2) -> np.ndarray:
    """Zero-phase 3-tap binomial smoother (pure NumPy, edge-replicated)."""
    y = x.astype(np.float64, copy=True)
    if y.size < 3:
        return y
    for _ in range(passes):
        y_pad = np.empty(y.size + 2, dtype=np.float64)
        y_pad[0] = y[0]
        y_pad[1:-1] = y
        y_pad[-1] = y[-1]
        y = 0.25 * y_pad[:-2] + 0.50 * y_pad[1:-1] + 0.25 * y_pad[2:]
    return y


def _smooth_step(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    u = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(math.pi * u)


def _interp_kf(
    times_s: np.ndarray,
    keyframes: list,
    smooth_passes: int = 2,
) -> np.ndarray:
    """Piecewise-linear interpolation of (time, value) keyframes with optional smoothing."""
    kt = np.array([p[0] for p in keyframes], dtype=np.float64)
    kv = np.array([p[1] for p in keyframes], dtype=np.float64)
    y = np.interp(times_s, kt, kv)
    if smooth_passes > 0:
        y = _smooth_1d(y, passes=smooth_passes)
    return y


def _cosine_kf(times_s: np.ndarray, keyframes: list) -> np.ndarray:
    """Smooth raised-cosine interpolation between (time, value) keyframes for fluid portamento."""
    y = np.full(times_s.shape, float(keyframes[0][1]), dtype=np.float64)
    for i in range(len(keyframes) - 1):
        t0, v0 = float(keyframes[i][0]), float(keyframes[i][1])
        t1, v1 = float(keyframes[i + 1][0]), float(keyframes[i + 1][1])
        mask = times_s >= t0
        if t1 > t0:
            s = _smooth_step(times_s[mask], t0, t1)
            y[mask] = v0 + (v1 - v0) * s
        else:
            y[mask] = v1
    return y


def _window_cos(
    times_s: np.ndarray,
    t0: float,
    t1: float,
    fade_in: float = 0.018,
    fade_out: float = 0.018,
) -> np.ndarray:
    """Raised-cosine gate active on [t0, t1]."""
    fi = min(fade_in, 0.45 * max(t1 - t0, 1e-6))
    fo = min(fade_out, 0.45 * max(t1 - t0, 1e-6))
    up = _smooth_step(times_s, t0, t0 + fi)
    dn = 1.0 - _smooth_step(times_s, t1 - fo, t1)
    return up * dn


def _highpass_safe(F: np.ndarray, fc: float, order: float = 4.0) -> np.ndarray:
    """Numerically safe high-pass gain (equals 0 cleanly at F=0)."""
    r = np.maximum(F, 0.0) / max(fc, 1e-6)
    rp = r ** order
    return rp / (1.0 + rp)


def _lowpass_safe(F: np.ndarray, fc: float, order: float = 4.0) -> np.ndarray:
    """Numerically safe low-pass gain."""
    r = np.maximum(F, 0.0) / max(fc, 1e-6)
    return 1.0 / (1.0 + (r ** order))


def _make_noise_texture(
    rng: np.random.Generator,
    n_f: int,
    n_t: int,
    t_passes: int = 1,
    f_passes: int = 1,
    contrast: float = 0.46,
) -> np.ndarray:
    """Realistic Rayleigh-like fine magnitude texture centered around 1.0."""
    u = np.maximum(rng.random((n_f, n_t)), 1e-6)
    ray = np.sqrt(-2.0 * np.log(u)) / 1.2533141373
    tex = np.clip(ray, 0.22, 2.25)
    for _ in range(t_passes):
        tex[:, 1:-1] = 0.25 * tex[:, :-2] + 0.50 * tex[:, 1:-1] + 0.25 * tex[:, 2:]
    for _ in range(f_passes):
        tex[1:-1, :] = 0.25 * tex[:-2, :] + 0.50 * tex[1:-1, :] + 0.25 * tex[2:, :]
    tex = (1.0 - contrast) + contrast * tex
    tex /= max(float(np.mean(tex)), 1e-6)
    return tex


def _norm_resonator(F: np.ndarray, fm: np.ndarray, bm: np.ndarray) -> np.ndarray:
    """Unit-peak second-order acoustic vocal-tract formant magnitude response."""
    r = F / fm
    q = bm / fm
    return q / np.sqrt((1.0 - r * r) ** 2 + (r * q) ** 2)


def _paint_vocals(
    F: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
):
    """Paint soulful alto/mezzo lead singing with balanced vowels, nasals, laterals, and tamed fricatives."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # ------------------------------------------------------------------
    # 1. Pitch trajectory (MIDI notes) with 65-95 ms fluid portamento,
    #    expressive blues flat-5 bend on "falls", and 5.5 Hz vibrato
    # ------------------------------------------------------------------
    pitch_kf = [
        (0.00, 55.2),
        # "Blue" (1.38 - 2.10): soulful 85 ms blues scoop G3 -> A3(57)
        (1.38, 55.0),
        (1.45, 55.3),
        (1.55, 57.0),
        (2.06, 57.0),
        # "rain" (2.12 - 2.96): smooth 90 ms upward portamento A3 -> C4(60)
        (2.14, 57.4),
        (2.24, 60.0),
        (2.96, 60.0),
        # "falls" (3.00 - 3.93): scoop into D4(62) -> expressive Eb4(63.15) blue-note bend -> D4 -> tail drop for /z/
        (3.10, 61.1),
        (3.19, 62.0),
        (3.31, 62.0),
        (3.43, 63.15),  # blue-note bend into Eb4!
        (3.56, 63.10),
        (3.67, 62.0),   # resolve to D4
        (3.75, 61.8),
        (3.84, 58.6),   # natural blues relaxation into /z/ voicing bar (~238 Hz)
        (3.94, 58.3),
        # "so" (3.97 - 4.54): smooth blues slide D4(62) -> C4(60)
        (4.08, 62.1),
        (4.18, 61.9),
        (4.30, 61.8),
        (4.40, 60.0),
        (4.54, 60.0),
        # "slow" (4.57 - 5.58): 90 ms portamento C4(60) -> tonic A3(57)
        (4.68, 59.8),
        (4.78, 58.4),
        (4.88, 57.0),
        (5.58, 57.0),
        # Mid-fill breath (5.58 - 6.22)
        (6.22, 58.8),
        # "Sing" (6.22 - 7.06): smooth scoop into C4(60) -> 85 ms rise to D4(62)
        (6.34, 58.8),
        (6.42, 60.0),
        (6.58, 60.0),
        (6.68, 62.0),
        (7.06, 62.0),
        # "a" (7.15 - 7.45): warm lyrical arch around E4(64)
        (7.14, 63.1),
        (7.22, 63.95),
        (7.32, 64.15),
        (7.44, 63.75),
        # "sweet" (7.50 - 9.02): 95 ms soulful scoop E4 -> G4(67) -> 90 ms drop to E4(64)
        (7.61, 64.1),
        (7.72, 66.8),
        (7.78, 67.0),
        (8.46, 67.0),
        (8.56, 64.0),
        (8.86, 64.0),
        # "song" (9.12 - 10.42): 90 ms blues scoop G3 -> sustained tonic A3(57)
        (9.23, 55.2),
        (9.33, 57.0),
        (10.45, 57.0),
        (12.00, 57.0),
    ]
    f0_midi = _smooth_1d(_cosine_kf(times_s, pitch_kf), passes=2)

    # Expressive 5.5 Hz vibrato (±30 to ±38 cents) with ~150 ms onset delay on sustained vowels > 0.4 s
    vib_kf = [
        (0.00, 0.00),
        # "Blue" (vowel starts ~1.60 s -> delay 150 ms -> 1.75 s)
        (1.72, 0.00),
        (1.82, 0.28),
        (2.02, 0.26),
        (2.10, 0.00),
        # "rain" (vowel starts ~2.30 s -> delay 150 ms -> 2.45 s)
        (2.43, 0.00),
        (2.53, 0.28),
        (2.72, 0.24),
        (2.79, 0.00),
        # "falls" (vowel starts ~3.13 s -> delay 150 ms -> 3.28 s)
        (3.26, 0.00),
        (3.36, 0.34),
        (3.62, 0.32),
        (3.71, 0.00),
        # "slow" (vowel starts ~4.82 s -> delay 150 ms -> 4.97 s)
        (4.95, 0.00),
        (5.06, 0.36),
        (5.46, 0.34),
        (5.58, 0.00),
        # "sweet" (vowel starts ~7.76 s -> delay 150 ms -> 7.91 s)
        (7.89, 0.00),
        (8.00, 0.38),
        (8.46, 0.36),
        (8.56, 0.24),
        (8.76, 0.22),
        (8.83, 0.00),
        # "song" (vowel starts ~9.26 s -> delay 150 ms -> 9.41 s, tapers through /ŋ/ fade)
        (9.39, 0.00),
        (9.50, 0.36),
        (9.94, 0.34),
        (10.18, 0.20),
        (10.40, 0.00),
        (12.00, 0.00),
    ]
    vib_depth = _cosine_kf(times_s, vib_kf)
    vib_wave = np.sin(2.0 * math.pi * 5.5 * times_s)
    f0_hz = 440.0 * (2.0 ** ((f0_midi + vib_depth * vib_wave - 69.0) / 12.0))

    # ------------------------------------------------------------------
    # 2. Formant trajectories (F1..F4, B1..B4) & per-formant relative weights (A1..A4)
    #    Explicit F2/F3 weights guarantee strong F2 and unmistakable F3 on back vowels!
    # ------------------------------------------------------------------
    # Row: (t, F1, F2, F3, F4, B1, B2, B3, B4, A1, A2, A3, A4)
    formant_rows = [
        (0.00,  355,  900, 2250, 3600, 108, 138, 175, 200, 1.00, 0.78, 0.52, 0.18),
        # "Blue": /b/ locus -> /l/ (1.48-1.56, F1=350 F2=1000 F3=2700) -> 40 ms glide -> /u/ (F2=900 F3=2250)
        (1.38,  250,  760, 2100, 3550, 105, 135, 175, 200, 0.90, 0.58, 0.38, 0.14),
        (1.46,  280,  860, 2350, 3600, 108, 138, 175, 200, 0.92, 0.65, 0.44, 0.15),
        (1.49,  350, 1000, 2700, 3680, 115, 142, 175, 200, 0.92, 0.72, 0.54, 0.16),  # /l/ core
        (1.56,  350, 1000, 2700, 3680, 115, 142, 175, 200, 0.92, 0.72, 0.54, 0.16),
        (1.60,  365,  905, 2260, 3620, 112, 136, 172, 200, 1.00, 0.80, 0.54, 0.18),  # /u/ arrived (40 ms trans)
        (2.06,  355,  865, 2240, 3600, 112, 136, 172, 200, 1.00, 0.78, 0.52, 0.18),
        # "rain": /r/ (F3=1600) -> /eɪ/ diagonal sweep -> /n/ (2.78-2.96)
        (2.13,  430, 1280, 1600, 3550, 112, 138, 165, 200, 0.94, 0.76, 0.64, 0.18),  # /r/
        (2.24,  445, 1340, 1620, 3560, 112, 138, 165, 200, 0.96, 0.80, 0.66, 0.18),
        (2.32,  550, 2020, 2680, 3720, 114, 140, 175, 200, 1.00, 0.84, 0.58, 0.20),  # /e/
        (2.54,  500, 2260, 2860, 3760, 110, 138, 175, 200, 1.00, 0.86, 0.60, 0.20),
        (2.74,  415, 2460, 2980, 3800, 108, 136, 175, 200, 0.96, 0.84, 0.60, 0.20),  # /ɪ/ offglide
        (2.80,  270, 1650, 2320, 3600,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),  # /n/
        (2.96,  265, 1620, 2300, 3600,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),
        # "falls": /f/ -> /ɔ/ (F1=610 F2=950 F3=2500) -> 40 ms glide -> /l/ (3.71-3.80) -> /z/
        (3.10,  575,  940, 2480, 3640, 116, 138, 175, 200, 0.98, 0.82, 0.56, 0.18),
        (3.16,  615,  955, 2500, 3650, 116, 138, 175, 200, 1.00, 0.84, 0.58, 0.20),  # /ɔ/ core
        (3.67,  605,  950, 2500, 3650, 116, 138, 175, 200, 1.00, 0.84, 0.58, 0.20),
        (3.71,  355, 1000, 2700, 3680, 118, 144, 175, 200, 0.92, 0.74, 0.56, 0.16),  # /l/ (40 ms trans)
        (3.80,  350, 1010, 2700, 3680, 118, 144, 175, 200, 0.92, 0.74, 0.56, 0.16),
        (3.84,  300, 1550, 2650, 3650, 100, 140, 175, 200, 0.85, 0.50, 0.35, 0.14),  # /z/
        (3.94,  300, 1550, 2650, 3650, 100, 140, 175, 200, 0.85, 0.50, 0.35, 0.14),
        # "so": /s/ -> /oʊ/ high-contrast F2 & F3
        (4.09,  525, 1030, 2520, 3640, 116, 140, 175, 200, 1.00, 0.84, 0.56, 0.18),
        (4.15,  535, 1005, 2500, 3640, 116, 140, 175, 200, 1.00, 0.84, 0.56, 0.18),  # /o/
        (4.32,  505,  945, 2480, 3620, 114, 138, 175, 200, 1.00, 0.82, 0.54, 0.18),
        (4.51,  390,  800, 2440, 3580, 110, 134, 172, 200, 0.96, 0.80, 0.52, 0.16),  # /ʊ/
        # "slow": /s/ -> /l/ (4.68-4.76, F1=350 F2=1000 F3=2700) -> 40 ms glide -> /oʊ/ (F2=900 F3=2450)
        (4.67,  355, 1000, 2700, 3680, 125, 145, 175, 200, 0.94, 0.74, 0.56, 0.16),  # /l/ core
        (4.76,  355, 1000, 2700, 3680, 125, 145, 175, 200, 0.94, 0.74, 0.56, 0.16),
        (4.80,  520,  930, 2460, 3620, 116, 140, 175, 200, 1.00, 0.84, 0.58, 0.18),  # /o/ arrived (40 ms trans)
        (5.22,  500,  900, 2450, 3620, 116, 138, 175, 200, 1.00, 0.84, 0.58, 0.18),
        (5.54,  385,  800, 2430, 3580, 110, 134, 172, 200, 0.96, 0.80, 0.54, 0.16),  # /ʊ/
        # "Sing": /s/ -> /ɪ/ -> /ŋ/ (6.80-7.04)
        (6.34,  475, 2220, 2920, 3760, 114, 140, 175, 200, 1.00, 0.86, 0.60, 0.20),
        (6.40,  475, 2260, 2940, 3760, 114, 140, 175, 200, 1.00, 0.86, 0.60, 0.20),  # /ɪ/
        (6.77,  465, 2340, 2950, 3760, 114, 140, 175, 200, 0.98, 0.86, 0.60, 0.20),
        (6.82,  270, 1980, 2320, 3620,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),  # /ŋ/
        (7.05,  265, 1940, 2300, 3600,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),
        # "a": natural schwa (F1=500, F2=1500, F3=2500) with 30 ms coarticulated transitions in & out!
        (7.15,  390, 1760, 2420, 3640, 130, 155, 185, 205, 0.92, 0.74, 0.52, 0.16),  # 30 ms onset from /ŋ/
        (7.19,  505, 1500, 2500, 3660, 142, 162, 190, 205, 1.00, 0.84, 0.58, 0.18),  # schwa core
        (7.40,  505, 1500, 2500, 3660, 142, 162, 190, 205, 1.00, 0.84, 0.58, 0.18),
        (7.44,  435, 1680, 2600, 3680, 132, 155, 185, 205, 0.92, 0.74, 0.52, 0.16),  # 30 ms offset into /s/
        # "sweet": /s/ -> /w/ rounded glide -> /i/ soaring sustained -> /t/ closure
        (7.61,  355,  760, 2420, 3620, 110, 136, 175, 200, 0.96, 0.78, 0.52, 0.16),  # /w/ start
        (7.68,  360, 1080, 2560, 3680, 110, 138, 175, 200, 0.98, 0.80, 0.56, 0.18),  # /w/ sweep
        (7.78,  360, 2500, 3100, 3860, 112, 142, 178, 200, 0.96, 0.88, 0.66, 0.22),  # /i/ arrived
        (8.76,  360, 2520, 3120, 3860, 112, 142, 178, 200, 0.96, 0.88, 0.66, 0.22),
        (8.83,  330, 2120, 2920, 3800, 110, 145, 180, 200, 0.92, 0.76, 0.56, 0.18),  # alveolar /t/ transition
        # "song": /s/ -> /ɔ/ (F1=610 F2=1000 F3=2550) -> /ŋ/ 400 ms fadeout (9.96-10.40)
        (9.23,  585,  995, 2540, 3640, 116, 138, 175, 200, 0.98, 0.84, 0.56, 0.18),
        (9.29,  615, 1000, 2550, 3650, 118, 142, 178, 200, 1.00, 0.86, 0.58, 0.20),  # /ɔ/ core
        (9.94,  605,  995, 2550, 3650, 118, 142, 178, 200, 1.00, 0.86, 0.58, 0.20),
        (9.99,  265, 1320, 2320, 3600,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),  # /ŋ/ velar nasal
        (10.44, 260, 1280, 2300, 3580,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),
        (12.00, 260, 1280, 2300, 3580,  90, 145, 180, 205, 0.90, 0.45, 0.35, 0.14),
    ]
    ft = np.array([r[0] for r in formant_rows], dtype=np.float64)
    F1 = _smooth_1d(np.interp(times_s, ft, [r[1] for r in formant_rows]), passes=2)
    F2 = _smooth_1d(np.interp(times_s, ft, [r[2] for r in formant_rows]), passes=2)
    F3 = _smooth_1d(np.interp(times_s, ft, [r[3] for r in formant_rows]), passes=2)
    F4 = _smooth_1d(np.interp(times_s, ft, [r[4] for r in formant_rows]), passes=2)
    B1 = _smooth_1d(np.interp(times_s, ft, [r[5] for r in formant_rows]), passes=2)
    B2 = _smooth_1d(np.interp(times_s, ft, [r[6] for r in formant_rows]), passes=2)
    B3 = _smooth_1d(np.interp(times_s, ft, [r[7] for r in formant_rows]), passes=2)
    B4 = _smooth_1d(np.interp(times_s, ft, [r[8] for r in formant_rows]), passes=2)
    A1 = _smooth_1d(np.interp(times_s, ft, [r[9] for r in formant_rows]), passes=2)
    A2 = _smooth_1d(np.interp(times_s, ft, [r[10] for r in formant_rows]), passes=2)
    A3 = _smooth_1d(np.interp(times_s, ft, [r[11] for r in formant_rows]), passes=2)
    A4 = _smooth_1d(np.interp(times_s, ft, [r[12] for r in formant_rows]), passes=2)

    # ------------------------------------------------------------------
    # 3. Articulation envelopes: voicing, nasality, laterality, voice-bar closure
    # ------------------------------------------------------------------
    voiced_kf = [
        (0.00, 0.00),
        (1.37, 0.00),
        # "Blue" (/b/ voice bar -> /l/ -> rich /u/)
        (1.39, 0.76),  # strong /b/ voice bar (filtered by closure shelf)
        (1.46, 0.76),
        (1.49, 0.80),  # /l/ clearly legible!
        (1.56, 0.82),
        (1.61, 0.98),  # /u/ strong vowel!
        (2.04, 0.92),
        (2.11, 0.34),  # brief natural dip into /r/
        # "rain" (/r/ -> /eɪ/ -> strong /n/ murmur)
        (2.15, 0.68),  # /r/
        (2.25, 0.82),
        (2.32, 0.98),  # /eɪ/
        (2.74, 0.92),
        (2.79, 0.82),  # /n/ strong nasal murmur (shaped by H_nasal)
        (2.93, 0.68),
        (2.97, 0.00),
        # "falls" (/f/ unvoiced 3.00-3.11)
        (3.10, 0.00),
        (3.14, 0.98),  # /ɔ/
        (3.48, 1.00),  # blues flat-5 peak
        (3.66, 0.94),
        (3.71, 0.82),  # /l/ clearly visible!
        (3.79, 0.80),
        (3.81, 0.82),  # /z/ strong voicing bar (shaped by H_voicebar!)
        (3.91, 0.68),
        (3.94, 0.00),
        # "so" (/s/ unvoiced 3.97-4.10)
        (4.09, 0.00),
        (4.13, 0.96),  # /oʊ/
        (4.36, 0.90),
        (4.49, 0.62),
        (4.54, 0.00),
        # "slow" (/s/ unvoiced 4.57-4.68)
        (4.66, 0.00),
        (4.69, 0.82),  # /l/ clearly visible!
        (4.76, 0.84),
        (4.81, 0.98),  # /oʊ/ sustained
        (5.36, 0.94),
        (5.50, 0.56),
        (5.58, 0.00),
        # Mid-fill turnaround silence (5.58-6.22)
        (6.33, 0.00),
        # "Sing" (/s/ unvoiced 6.22-6.34)
        (6.37, 0.98),  # /ɪ/
        (6.76, 0.94),
        (6.81, 0.82),  # /ŋ/ strong nasal murmur!
        (7.00, 0.66),
        (7.07, 0.00),
        # "a" (7.15-7.44): gentle organic arch envelope, NOT a flat block!
        (7.15, 0.00),
        (7.21, 0.72),
        (7.30, 0.82),
        (7.38, 0.68),
        (7.45, 0.00),
        # "sweet" (/s/ unvoiced 7.50-7.61)
        (7.60, 0.00),
        (7.65, 0.78),  # /w/
        (7.77, 1.00),  # /i/ soaring G4 peak
        (8.46, 1.00),
        (8.56, 0.92),  # /i/ E4 drop
        (8.78, 0.80),
        (8.83, 0.00),  # /t/ silent stop closure (8.83 - 8.94)
        # "song" (/s/ unvoiced 9.12-9.24)
        (9.23, 0.00),
        (9.27, 0.98),  # /ɔ/
        (9.74, 1.00),
        (9.94, 0.92),
        (9.99, 0.80),  # /ŋ/ 400 ms smooth nasal fadeout (10.0 - 10.4 s)
        (10.16, 0.56),
        (10.30, 0.28),
        (10.42, 0.00),
        (12.00, 0.00),
    ]
    voiced_amp = _interp_kf(times_s, voiced_kf, smooth_passes=1)
    # Subtle natural vibrato-coupled amplitude shimmer (+-6%)
    voiced_amp = voiced_amp * (1.0 + 0.06 * (vib_depth / 0.38) * np.sin(2.0 * math.pi * 5.5 * times_s + 0.5))

    nasal_kf = [
        (0.00, 0.0),
        (2.74, 0.0), (2.79, 1.0), (2.96, 1.0), (2.99, 0.0),    # "rain" /n/
        (6.76, 0.0), (6.81, 1.0), (7.06, 1.0), (7.10, 0.0),    # "Sing" /ŋ/
        (9.93, 0.0), (9.99, 1.0), (10.44, 1.0), (10.48, 0.0),  # "song" /ŋ/
        (12.00, 0.0),
    ]
    nasality = _interp_kf(times_s, nasal_kf, smooth_passes=1)

    lat_kf = [
        (0.00, 0.0),
        (1.46, 0.0), (1.49, 1.0), (1.56, 1.0), (1.60, 0.0),    # "Blue" /l/
        (3.67, 0.0), (3.71, 1.0), (3.80, 1.0), (3.83, 0.0),    # "falls" /l/
        (4.65, 0.0), (4.68, 1.0), (4.76, 1.0), (4.80, 0.0),    # "slow" /l/
        (12.00, 0.0),
    ]
    laterality = _interp_kf(times_s, lat_kf, smooth_passes=1)

    # Dedicated voice-bar regime for /b/ prevoicing (1.38-1.46) and /z/ voicing bar (3.81-3.93)
    closure_kf = [
        (0.00, 0.0),
        (1.37, 0.0), (1.39, 1.0), (1.46, 1.0), (1.485, 0.0),   # /b/ voice bar
        (3.79, 0.0), (3.82, 1.0), (3.92, 1.0), (3.95, 0.0),    # /z/ voice bar
        (12.00, 0.0),
    ]
    closure = _interp_kf(times_s, closure_kf, smooth_passes=1)

    # ------------------------------------------------------------------
    # 4. Paint sharp glottal harmonics * calibrated parallel vocal-tract filter
    #    (Guarantees strong F0, bright F1/F2/F3 on ALL vowels, unmistakable
    #     nasal murmurs + anti-formant gaps, clear /l/, and /z/ voice bar!)
    # ------------------------------------------------------------------
    vocal_voiced = np.zeros((n_f, n_t), dtype=np.float64)
    active = voiced_amp > 1e-4
    idx = np.where(active)[0]

    if idx.size > 0:
        f0_v = f0_hz[idx][None, :]  # (1, Nv)
        clo_v = closure[idx][None, :]
        nas_v = nasality[idx][None, :]
        lat_v = laterality[idx][None, :]

        # Discrete harmonic comb: realistic window width (~14 Hz) so every harmonic & vibrato wave gleams!
        harm_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        f0_bar_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        for k in range(1, 32):
            fk = k * f0_v
            if float(np.min(fk)) > 7900.0:
                break
            sig = 13.8 + 0.12 * (k - 1)
            g = np.exp(-0.5 * ((F - fk) / sig) ** 2)
            harm_comb += g
            if k == 1:
                # Slightly wider fundamental line for /b/ & /z/ voicing bars (150-265 Hz)
                f0_bar_comb = np.exp(-0.5 * ((F - fk) / 19.5) ** 2)

        # Unit-peak vocal-tract formant resonators
        P1 = _norm_resonator(F, F1[idx][None, :], B1[idx][None, :])
        P2 = _norm_resonator(F, F2[idx][None, :], B2[idx][None, :])
        P3 = _norm_resonator(F, F3[idx][None, :], B3[idx][None, :])
        P4 = _norm_resonator(F, F4[idx][None, :], B4[idx][None, :])

        # Parallel-summed formant envelope: gives exact control over F1, F2, F3, F4
        # so back vowels never suffer -43 dB F3 collapse!
        H_formants = np.sqrt(
            (A1[idx][None, :] * P1) ** 2
            + (A2[idx][None, :] * P2) ** 2
            + (A3[idx][None, :] * P3) ** 2
            + (A4[idx][None, :] * P4) ** 2
        )

        # Gentle glottal chest floor at F0 so the melody fundamental is crisp everywhere
        f0_presence = 0.48 * np.exp(-0.5 * ((F - f0_v) / 52.0) ** 2)
        top_roll = _lowpass_safe(F, 4350.0, order=5.0) * _highpass_safe(F, 115.0, order=4.0)
        H_oral = np.maximum(H_formants, f0_presence) * top_roll

        # Lateral anti-resonance notch around 1850 Hz to carve /l/ cleanly between F2(1000) & F3(2700)
        lat_notch = 1.0 - 0.78 * lat_v * np.exp(-0.5 * ((F - 1850.0) / 280.0) ** 2)
        H_oral = H_oral * lat_notch

        # Explicit textbook nasal transfer function (/n/, /ŋ/):
        #   - Strong 200-300 Hz nasal murmur (tracks F0 smoothly within 220-295 Hz)
        #   - Clean -18 to -24 dB anti-formant gap across 800-2000 Hz
        #   - Weak nasal F3 around 2300 Hz
        n1_freq = np.clip(f0_v, 220.0, 295.0)
        N1 = _norm_resonator(F, n1_freq, np.full((1, idx.size), 82.0))
        N3 = _norm_resonator(F, np.full((1, idx.size), 2300.0), np.full((1, idx.size), 185.0))
        nas_gap = 1.0 - 0.88 * np.exp(-0.5 * ((F - 1380.0) / 480.0) ** 2)
        H_nasal = (
            np.sqrt((0.76 * N1) ** 2 + (0.28 * N3) ** 2)
            * nas_gap
            * _lowpass_safe(F, 3150.0, order=4.5)
            * _highpass_safe(F, 130.0, order=4.0)
        )

        # Explicit voicing bar for /b/ and /z/ (strong 140-270 Hz bar, clean cut above 420 Hz)
        H_vbar = (
            0.70
            * _highpass_safe(F, 125.0, order=4.0)
            * _lowpass_safe(F, 310.0, order=5.0)
        )

        # Smooth crossfade between oral, nasal, and voice-bar regimes
        oral_spec = harm_comb * H_oral
        # Gentle per-frame normalization so vowels stay consistently rich even when F1/F2
        # sit halfway between two harmonics (e.g. "a" schwa on E4 or "Blue" on A3)
        oral_fpeak = _smooth_1d(np.max(oral_spec, axis=0), passes=3)
        oral_spec = oral_spec / (np.maximum(oral_fpeak, 0.25)[None, :] ** 0.70)
        oral_peak = float(np.max(oral_spec))
        if oral_peak > 0.0:
            oral_spec /= oral_peak

        nasal_spec = harm_comb * H_nasal
        # Boost F0 fundamental cleanly on nasal murmur and voice bar
        nasal_spec = np.maximum(nasal_spec, 0.62 * f0_bar_comb * _lowpass_safe(F, 340.0, order=4.0))
        vbar_spec = f0_bar_comb * H_vbar

        voiced_core = (
            (1.0 - clo_v) * ((1.0 - nas_v) * oral_spec + nas_v * nasal_spec)
            + clo_v * vbar_spec
        )

        # Ultra-delicate velvety glottal breath (-45 dB, zero grey wash in formant pocket!)
        breath_tex = _make_noise_texture(rng, n_f, idx.size, t_passes=1, f_passes=1, contrast=0.40)
        breath_band = _highpass_safe(F, 1500.0, order=3.0) * _lowpass_safe(F, 4300.0, order=3.5)
        aspiration = 0.0055 * H_oral * breath_band * breath_tex * (1.0 - nas_v) * (1.0 - clo_v)

        amp_v = voiced_amp[idx][None, :]
        vocal_voiced[:, idx] = np.sqrt((voiced_core * amp_v) ** 2 + (aspiration * amp_v) ** 2)

    # ------------------------------------------------------------------
    # 5. Paint Parseval-balanced unvoiced & transient consonants
    #    (Vowels dominate waveform; /s/ strictly > 4.2 kHz; /f/ soft & diffuse!)
    # ------------------------------------------------------------------
    vocal_cons = np.zeros((n_f, n_t), dtype=np.float64)
    fric_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.46)

    # /s/ & /z/ sibilant shape: STRICTLY 4.5-7.9 kHz, >40 dB rejection below 3.5 kHz!
    s_shape = (
        _highpass_safe(F, 4700.0, order=12.0)
        * _smooth_step(F, 3750.0, 4450.0)
        * _lowpass_safe(F, 7850.0, order=6.0)
        * (0.68 + 0.45 * np.exp(-0.5 * ((F - 6150.0) / 1150.0) ** 2))
    )
    s_shape /= max(float(np.max(s_shape)), 1e-6)

    # /f/ labiodental shape: flat, soft, diffuse broadband 1.5-7.9 kHz (cut -12+ dB vs r0!)
    f_shape = (
        _highpass_safe(F, 1500.0, order=3.5)
        * _lowpass_safe(F, 7850.0, order=4.5)
        * (0.85 + 0.15 * np.exp(-0.5 * ((F - 4400.0) / 2400.0) ** 2))
    )
    f_shape /= max(float(np.max(f_shape)), 1e-6)

    # /b/ labial release burst: compact low-mid pop (350-1900 Hz)
    b_burst_shape = (
        _highpass_safe(F, 320.0, order=3.0)
        * _lowpass_safe(F, 1950.0, order=3.5)
        * np.exp(-0.5 * ((F - 920.0) / 520.0) ** 2)
    )
    b_burst_shape /= max(float(np.max(b_burst_shape)), 1e-6)

    # /t/ alveolar release burst (2.8-7.8 kHz) + gentle aspiration
    t_burst_shape = (
        _highpass_safe(F, 2850.0, order=5.0)
        * _lowpass_safe(F, 7850.0, order=5.0)
        * (0.70 + 0.40 * np.exp(-0.5 * ((F - 5250.0) / 1450.0) ** 2))
    )
    t_burst_shape /= max(float(np.max(t_burst_shape)), 1e-6)

    t_asp_shape = (
        _highpass_safe(F, 2200.0, order=3.5)
        * _lowpass_safe(F, 7400.0, order=4.0)
    )
    t_asp_shape /= max(float(np.max(t_asp_shape)), 1e-6)

    # /b/ release burst in "Blue" (1.455 - 1.488 s)
    b_env = _window_cos(times_s, 1.455, 1.488, fade_in=0.007, fade_out=0.014)
    vocal_cons += 0.072 * b_burst_shape * b_env[None, :] * fric_tex

    # /f/ in "falls" (3.00 - 3.11 s): soft, diffuse, -18 dB vs r0!
    f_env = _window_cos(times_s, 3.00, 3.11, fade_in=0.020, fade_out=0.022)
    vocal_cons += 0.022 * f_shape * f_env[None, :] * fric_tex

    # /z/ sibilant in "falls" (3.81 - 3.93 s): paired with strong 150-260 Hz voice bar!
    z_env = _window_cos(times_s, 3.81, 3.93, fade_in=0.018, fade_out=0.020)
    vocal_cons += 0.045 * s_shape * z_env[None, :] * fric_tex

    # /s/ segments: Parseval-calibrated well below vowels (~0.35x RMS), strictly 4.5-7.9 kHz
    s_segments = [
        (3.97, 4.10, 0.056),  # "so"
        (4.57, 4.68, 0.054),  # "slow"
        (6.22, 6.34, 0.056),  # "Sing"
        (7.50, 7.61, 0.056),  # "sweet"
        (9.12, 9.24, 0.056),  # "song"
    ]
    s_total_env = np.zeros(n_t, dtype=np.float64)
    for t0, t1, amp in s_segments:
        env = _window_cos(times_s, t0, t1, fade_in=0.018, fade_out=0.020)
        vocal_cons += amp * s_shape * env[None, :] * fric_tex
        s_total_env = np.maximum(s_total_env, env)

    # /t/ alveolar release burst (8.942 - 8.976 s) + soft aspiration tail (8.96 - 9.02 s)
    t_burst_env = _window_cos(times_s, 8.942, 8.976, fade_in=0.006, fade_out=0.012)
    dt_asp = np.maximum(times_s - 8.958, 0.0)
    t_asp_mask = np.where(
        (times_s >= 8.958) & (times_s <= 9.025),
        np.exp(-dt_asp / 0.020) * _smooth_step(times_s, 8.958, 8.966) * (1.0 - _smooth_step(times_s, 9.005, 9.025)),
        0.0,
    )
    vocal_cons += (0.058 * t_burst_shape * t_burst_env[None, :] + 0.022 * t_asp_shape * t_asp_mask[None, :]) * fric_tex

    # Combine voiced and consonant layers in power
    vocal_mag = np.sqrt(vocal_voiced ** 2 + vocal_cons ** 2)

    # Vocal presence mask for dynamic formant-pocket ducking (1.36-5.62 & 6.18-10.44 s)
    vocal_presence = np.maximum(
        _window_cos(times_s, 1.35, 5.62, fade_in=0.08, fade_out=0.08),
        _window_cos(times_s, 6.18, 10.44, fade_in=0.08, fade_out=0.10),
    )

    # Consonant mask (extra hi-hat/snare clearance during fricatives & /t/ closure+burst)
    t_clear_env = _window_cos(times_s, 8.82, 9.04, fade_in=0.02, fade_out=0.03)
    sibilant_mask = np.maximum.reduce([s_total_env, f_env, z_env, t_clear_env])

    return vocal_mag, vocal_presence, sibilant_mask


def _paint_walking_bass(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint crisp, articulated upright walking bass on the 96 BPM (0.625 s) beat grid."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    bass_mag = np.zeros((n_f, n_t), dtype=np.float64)

    # Quarter-note walking line starting from A2 (110 Hz), with clean ~145 ms rhythmic
    # articulation gaps between notes so every walking pitch step is clearly visible!
    # (t_start, duration, midi_note, velocity)
    notes = [
        # Bar 1 (0.00 - 2.50 s, Am9): classic ascending walk A2 - C3 - D3 - E3
        (0.000, 0.46, 45, 0.98),  # A2 (110.0 Hz)
        (0.625, 0.46, 48, 0.90),  # C3 (130.8 Hz)
        (1.250, 0.46, 50, 0.94),  # D3 (146.8 Hz)
        (1.875, 0.46, 52, 0.88),  # E3 (164.8 Hz)
        # Bar 2 (2.50 - 5.00 s, Dm9): clear harmonic shift to D3 - F3 - E3 - C3
        (2.500, 0.46, 50, 0.96),  # D3 (146.8 Hz)
        (3.125, 0.46, 53, 0.88),  # F3 (174.6 Hz)
        (3.750, 0.46, 52, 0.92),  # E3 (164.8 Hz)
        (4.375, 0.46, 48, 0.88),  # C3 (130.8 Hz)
        # Bar 3 (5.00 - 7.50 s, E7sus4 -> E7#9 turnaround -> Am9)
        (5.000, 0.46, 45, 0.94),  # A2 (110.0 Hz, grounds "slow")
        (5.625, 0.30, 52, 0.96),  # E3 (164.8 Hz, turnaround)
        (5.980, 0.22, 44, 0.86),  # G#2 (103.8 Hz, leading-tone walk)
        (6.250, 0.46, 45, 0.96),  # A2 (110.0 Hz, Am9)
        (6.875, 0.46, 48, 0.88),  # C3 (130.8 Hz)
        # Bar 4 (7.50 - 10.00 s, Dm9 -> E7#9 -> Am9)
        (7.500, 0.46, 50, 0.94),  # D3 (146.8 Hz, Dm9)
        (8.125, 0.46, 53, 0.88),  # F3 (174.6 Hz)
        (8.750, 0.44, 52, 0.94),  # E3 (164.8 Hz, E7#9)
        (9.375, 0.46, 45, 0.96),  # A2 (110.0 Hz, Am9 under "song")
        # Cadence & Clean Outro (10.00 - 12.00 s): E2 pickup -> warm resolving tonic A2
        (10.000, 0.36, 40, 0.86),  # E2 (82.4 Hz)
        (10.480, 1.42, 45, 0.98),  # A2 (110.0 Hz) warm resolving outro tonic
    ]

    # Focused woody upright harmonics (kept below ~550 Hz so vocal pocket stays spotless!)
    harm_weights = [1.00, 0.56, 0.20, 0.06]

    for t0, dur, midi, vel in notes:
        t1 = min(t0 + dur + 0.05, times_s[-1])
        mask = (times_s >= t0) & (times_s <= t1)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue

        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        # Subtle string-pluck pitch settle (+0.7% in 20 ms)
        f_inst = f0 * (1.0 + 0.007 * np.exp(-dt / 0.020))

        atk = 1.0 - np.exp(-dt / 0.008)
        rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.035, t0 + dur + 0.035)
        tau_base = 0.88 if dur > 0.8 else 0.26

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        for k, w in enumerate(harm_weights, start=1):
            fk = k * f_inst[None, :]
            tau_k = tau_base / (1.0 + 0.65 * (k - 1))
            env_k = atk * np.exp(-dt / tau_k) * rel
            # Crisp narrow line width so walking steps never smear together!
            sig = 10.2 + 0.4 * (k - 1)
            note_spec += (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)

        # Gentle pizzicato finger-pluck attack transient (100-360 Hz, 14 ms)
        pluck_env = np.exp(-dt / 0.012) * (1.0 - np.exp(-dt / 0.003))
        pluck_shape = _highpass_safe(F, 95.0, order=3.0) * _lowpass_safe(F, 360.0, order=3.0)
        note_spec += (0.075 * pluck_env[None, :]) * pluck_shape

        # Clean balance: fuller in Intro/Turnaround/Outro, crisp pocket under vocals
        pocket_gain = 0.42 - 0.10 * vocal_presence[idx]
        bass_mag[:, idx] = np.sqrt(bass_mag[:, idx] ** 2 + (vel * pocket_gain[None, :] * note_spec) ** 2)

    # Extra high-cut on bass above 520 Hz during vocals to keep formant pocket spotless
    bass_pocket = 1.0 - vocal_presence[None, :] * 0.70 * _smooth_step(F, 420.0, 620.0)
    return bass_mag * bass_pocket


def _paint_rhodes(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint crisp mid-register Fender Rhodes jazz chords (220-660 Hz) changing cleanly per bar."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    rhodes_raw = np.zeros((n_f, n_t), dtype=np.float64)

    # Rootless mid-register voicings (220-660 Hz) with generous spacing (>40 Hz)
    # so chord changes per bar are razor-sharp and NEVER smear into the 80-190 Hz bass!
    AM9_CHORD = [57, 60, 64, 67, 71]      # A3(220), C4(262), E4(330), G4(392), B4(494)
    AM9_OUTRO = [57, 60, 64, 67, 71, 76]  # + E5(659) lush bell shimmer for Intro & Outro
    DM9_CHORD = [62, 65, 69, 72, 76]      # D4(294), F4(349), A4(440), C5(523), E5(659)
    E7SUS4    = [59, 62, 64, 69]          # B3(247), D4(294), E4(330), A4(440) (fits "slow" A3!)
    E7SHARP9  = [56, 62, 67, 71, 76]      # G#3(208), D4(294), G4(392), B4(494), E5(659)

    # (t_start, duration, midi_list, roll_step_s, velocity, bell_amount)
    # Crisp bar-boundary changes at 0.0, 2.5, 5.0 (5.625 turnaround), 6.25, 7.5, 8.75, 10.45 s!
    chords = [
        # Bar 1 (0.00 - 2.50 s): Am9 — lush rolled bell intro + crisp swing comp
        (0.020, 1.05, AM9_OUTRO, 0.024, 0.96, 0.95),
        (1.250, 0.85, AM9_CHORD, 0.018, 0.68, 0.35),
        # Bar 2 (2.50 - 5.00 s): Dm9 — unmistakable upward chord shift at 2.50 s!
        (2.500, 1.05, DM9_CHORD, 0.020, 0.78, 0.45),
        (3.750, 0.95, DM9_CHORD, 0.018, 0.70, 0.35),
        # Bar 3 (5.00 - 7.50 s): E7sus4 (5.00) -> E7#9 turnaround bloom (5.625) -> Am9 (6.25)
        (5.000, 0.52, E7SUS4,    0.018, 0.74, 0.40),
        (5.625, 0.54, E7SHARP9,  0.016, 0.96, 0.90),  # Mid-fill turnaround bloom!
        (6.250, 1.00, AM9_CHORD, 0.018, 0.74, 0.40),
        # Bar 4 (7.50 - 10.00 s): Dm9 (7.50) -> E7#9 (8.75) -> Am9 (9.375)
        (7.500, 1.00, DM9_CHORD, 0.020, 0.76, 0.42),
        (8.750, 0.54, E7SHARP9,  0.016, 0.78, 0.55),
        (9.375, 0.88, AM9_CHORD, 0.020, 0.74, 0.40),
        # Outro (10.45 - 12.00 s): Gorgeous, clean rolled Am9 Rhodes resolution carrying the outro!
        (10.450, 1.48, AM9_OUTRO, 0.030, 1.00, 0.95),
    ]

    # Warm Rhodes tone: strong fundamental, gentle 2nd/3rd harmonics (minimal spill into >1.5 kHz)
    harm_weights = [1.00, 0.26, 0.09, 0.03]
    tremolo = 1.0 + 0.12 * np.sin(2.0 * math.pi * 3.4 * times_s)

    for t_chord, dur, midi_list, roll_step, vel, bell_amt in chords:
        for i_note, midi in enumerate(midi_list):
            t0 = t_chord + i_note * roll_step
            t1 = min(t0 + dur + 0.12, times_s[-1])
            mask = (times_s >= t0) & (times_s <= t1)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue

            dt = times_s[idx] - t0
            f0 = _midi_to_hz(midi)
            atk = 1.0 - np.exp(-dt / 0.009)
            rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.04, t0 + dur + 0.10)
            tau_body = 1.15 if dur > 1.2 else 0.58

            note_bal = 0.82 if (i_note == len(midi_list) - 1 and len(midi_list) >= 6) else 1.0

            note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
            for k, w in enumerate(harm_weights, start=1):
                fk = k * f0
                if fk > 6000.0:
                    break
                tau_k = tau_body / (1.0 + 0.90 * (k - 1))
                env_k = atk * np.exp(-dt / tau_k) * rel * tremolo[idx]
                sig = 11.2 + 0.35 * (k - 1)
                note_spec += (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)

            # Subtle Rhodes tine bell ping on attack (fast 48 ms decay)
            if bell_amt > 0.0:
                bell_env = bell_amt * (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.048) * rel
                for mult, bw in [(2.76, 0.055), (5.40, 0.036)]:
                    fb = f0 * mult
                    if 900.0 <= fb <= 4200.0:
                        note_spec += (bw * bell_env[None, :]) * np.exp(-0.5 * ((F - fb) / 16.0) ** 2)

            gain = 0.33 * vel * note_bal
            rhodes_raw[:, idx] = np.sqrt(rhodes_raw[:, idx] ** 2 + (gain * note_spec) ** 2)

    # Strong vocal-pocket unmasking:
    #   - -16.5 dB dynamic notch across 600-3500 Hz during sung phrases!
    #   - -6.5 dB gentle tuck on 200-600 Hz during sung phrases so vocal F0/F1 gleam!
    #   - Full lush presence in Intro (0-1.35 s), Mid-Fill (5.62-6.18 s), and Outro (10.45-12.0 s)!
    pocket_band = _smooth_step(F, 520.0, 680.0) * (1.0 - _smooth_step(F, 3350.0, 3850.0))
    duck_db = -16.5 * vocal_presence[None, :] * pocket_band - 6.5 * vocal_presence[None, :] * (1.0 - pocket_band)
    duck_gain = 10.0 ** (duck_db / 20.0)

    return rhodes_raw * duck_gain


def _paint_swing_drums(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    sibilant_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Paint crisp 96 BPM (beat = 0.625 s) jazz-blues groove: kick (1&3), snare (2&4), tight hi-hat (8ths)."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    beat = 0.625  # 96 BPM -> bar = 2.500 s

    # ------------------------------------------------------------------
    # 1. Punchy warm Kick on beats 1 & 3 (50-110 Hz, 80 ms decay)
    #    Beats 0, 2, 4, 6, 8, 10, 12, 14, 16 (every 1.250 s up to 10.0 s)
    # ------------------------------------------------------------------
    kick_mag = np.zeros((n_f, n_t), dtype=np.float64)
    for b in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        t_k = b * beat
        t_end = min(t_k + 0.22, times_s[-1])
        mask = (times_s >= t_k) & (times_s <= t_end)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        dt = times_s[idx] - t_k
        # Pitch-swept acoustic kick thump: 108 Hz -> 58 Hz in 24 ms, crisp 80 ms decay
        f_kick = 58.0 + 50.0 * np.exp(-dt / 0.022)
        env_thump = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.052) * (1.0 - _smooth_step(dt, 0.14, 0.21))
        thump = np.exp(-0.5 * ((F - f_kick[None, :]) / 17.0) ** 2) * _highpass_safe(F, 38.0, order=4.0)
        # Brief warm beater tap (130-260 Hz, 14 ms)
        env_tap = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.011)
        tap = 0.26 * np.exp(-0.5 * ((F - 175.0) / 45.0) ** 2)

        vel = 0.48 if (b in (0, 8, 16)) else 0.42
        kick_mag[:, idx] = np.maximum(kick_mag[:, idx], vel * (thump * env_thump[None, :] + tap * env_tap[None, :]))

    # ------------------------------------------------------------------
    # 2. Crisp Snare on beats 2 & 4 (0.625 + n*1.25 s):
    #    180 Hz resonant body + 2-6 kHz wire tail (120 ms decay, zero inter-beat wash!)
    # ------------------------------------------------------------------
    snare_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.45)
    snare_body_shape = (
        np.exp(-0.5 * ((F - 180.0) / 17.0) ** 2)
        + 0.34 * np.exp(-0.5 * ((F - 315.0) / 22.0) ** 2)
    )
    snare_wire_shape = (
        _highpass_safe(F, 1950.0, order=5.0)
        * _lowpass_safe(F, 6100.0, order=5.0)
        * (0.68 + 0.42 * np.exp(-0.5 * ((F - 3850.0) / 1200.0) ** 2))
    )
    snare_wire_shape /= max(float(np.max(snare_wire_shape)), 1e-6)

    snare_body_env = np.zeros(n_t, dtype=np.float64)
    snare_wire_env = np.zeros(n_t, dtype=np.float64)
    for b in (1, 3, 5, 7, 9, 11, 13, 15):
        t_s = b * beat  # 0.625, 1.875, 3.125, 4.375, 5.625, 6.875, 8.125, 9.375 s
        dt = np.maximum(times_s - t_s, 0.0)
        active_s = (times_s >= t_s) & (times_s <= t_s + 0.24)
        # Tight 120 ms decay so each backbeat stands out crisply with clean air between beats
        hb = np.where(active_s, (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.048) * (1.0 - _smooth_step(dt, 0.14, 0.22)), 0.0)
        hw = np.where(active_s, (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.056) * (1.0 - _smooth_step(dt, 0.15, 0.23)), 0.0)
        vel = 1.00 if (b in (1, 9)) else 0.86  # slightly bolder in Intro & Mid-Fill
        snare_body_env = np.maximum(snare_body_env, vel * hb)
        snare_wire_env = np.maximum(snare_wire_env, vel * hw)

    # Dynamic tuck during singing & vocal sibilants while staying ~-6 to -9 dB relative to vocal
    body_gain = 0.42 * (1.0 - 0.20 * vocal_presence)
    wire_gain_db = -24.5 - 3.0 * vocal_presence - 9.0 * sibilant_mask
    wire_gain = 10.0 ** (wire_gain_db / 20.0)

    snare_mag = np.sqrt(
        (snare_body_shape * (snare_body_env * body_gain)[None, :]) ** 2
        + (snare_wire_shape * (snare_wire_env * wire_gain)[None, :] * snare_tex) ** 2
    )

    # ------------------------------------------------------------------
    # 3. Crisp Jazz Hi-Hat on eighth notes (6.4-7.95 kHz, tight 32 ms ticks,
    #    stops cleanly at 10.0 s so Outro 10.4-12.0 s has ZERO noise block!)
    # ------------------------------------------------------------------
    hat_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.44)
    hat_band = (
        _highpass_safe(F, 6550.0, order=9.0)
        * _smooth_step(F, 5900.0, 6500.0)
        * _lowpass_safe(F, 7950.0, order=6.0)
    )
    hat_band /= max(float(np.max(hat_band)), 1e-6)

    hat_env = np.zeros(n_t, dtype=np.float64)
    for b in range(16):
        # On-beat eighth (every 0.625 s)
        t_on = b * beat
        dt = np.maximum(times_s - t_on, 0.0)
        h_on = np.where(
            (times_s >= t_on) & (times_s <= t_on + 0.11),
            (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.028) * (1.0 - _smooth_step(dt, 0.065, 0.105)),
            0.0,
        )
        vel_on = 0.95 if (b % 2 == 1) else 0.78
        hat_env = np.maximum(hat_env, vel_on * h_on)

        # Swung off-beat eighth (jazz swing feel ~0.355 s after beat, crisp and tight)
        t_off = t_on + 0.355
        if t_off <= 9.85:
            dt2 = np.maximum(times_s - t_off, 0.0)
            h_off = np.where(
                (times_s >= t_off) & (times_s <= t_off + 0.09),
                (1.0 - np.exp(-dt2 / 0.003)) * np.exp(-dt2 / 0.022) * (1.0 - _smooth_step(dt2, 0.055, 0.088)),
                0.0,
            )
            hat_env = np.maximum(hat_env, 0.62 * h_off)

    # Clean, delicate hi-hat level (-27 dB per bin -> ~-15 dB RMS, deeply ducked on vocal sibilants)
    hat_gain_db = -27.0 - 2.5 * vocal_presence - 11.0 * sibilant_mask
    hat_gain = 10.0 ** (hat_gain_db / 20.0)
    hat_mag = hat_band * (hat_env * hat_gain)[None, :] * hat_tex

    return np.sqrt(kick_mag ** 2 + snare_mag ** 2 + hat_mag ** 2)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Paint a 12.0 s Soul/Blues-Jazz vocal song spectrogram in [-80.0, 0.0] dB."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    F = freqs[:, None]  # (513, 1)

    rng = np.random.default_rng(202604)

    vocal_mag, vocal_presence, sibilant_mask = _paint_vocals(F, times, rng)
    bass_mag = _paint_walking_bass(F, times, vocal_presence)
    rhodes_mag = _paint_rhodes(F, times, vocal_presence)
    drums_mag = _paint_swing_drums(F, times, vocal_presence, sibilant_mask, rng)

    # Whisper-quiet warm low-frequency room floor (< -80 dB above 1 kHz: zero grey noise wash!)
    room_tex = _make_noise_texture(rng, freqs.size, times.size, t_passes=2, f_passes=2, contrast=0.25)
    room_mag = 4.5e-5 * _lowpass_safe(F, 900.0, order=2.5) * room_tex

    # Combine uncorrelated musical layers in power
    total_mag = np.sqrt(
        vocal_mag ** 2
        + bass_mag ** 2
        + rhodes_mag ** 2
        + drums_mag ** 2
        + room_mag ** 2
    )

    # Clean DC guard + smooth global fade-in (12 ms) and outro fade-out (320 ms)
    dc_guard = _highpass_safe(F, 28.0, order=4.0)
    global_fade = _smooth_step(times, 0.0, 0.012) * (1.0 - _smooth_step(times, 11.68, 12.00))
    total_mag = total_mag * dc_guard * global_fade[None, :]

    # Peak-normalize cleanly to 0.0 dB and map to [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 0.0:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64)
    spec_db -= float(np.max(spec_db))
    spec_db = np.clip(spec_db, -80.0, 0.0)
    return spec_db
