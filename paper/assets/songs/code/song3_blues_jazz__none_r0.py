"""Song 3: "Blue Rain, Sweet Song" (Soul / Blues-Jazz Groove).

Direct 2D STFT magnitude spectrogram painting (513 freq bins x 1501 time frames,
0..8000 Hz, 0..12.0 s) using only numpy and math.

Key: A minor | Meter: 4/4 Swing | Tempo: 96 BPM (beat = 0.625 s) | Duration: 12.0 s
Progression: Am9 - Dm9 - E7#9 - Am9
Lyrics:
  - Intro   (0.0-1.4 s): Upright walking bass (A2-C3-D3-E3), Rhodes Am9 bell chord, brushed ride
  - Phrase 1(1.4-5.6 s): "Blue rain falls so slow" [A3, C4, D4, Eb4, D4, C4, A3]
  - Mid-Fill(5.6-6.2 s): Rhodes Dm9 -> E7#9 turnaround + walking bass climb
  - Phrase 2(6.2-10.4 s): "Sing a sweet song" [C4, D4, E4, G4, E4, A3]
  - Outro  (10.4-12.0 s): Rolled Rhodes Am9 resolution + tonic A2 bass + brushed ride shimmer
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


def _smooth_step(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    u = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(math.pi * u)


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
    contrast: float = 0.48,
) -> np.ndarray:
    """Realistic Rayleigh-like fine magnitude texture centered around 1.0."""
    u = np.maximum(rng.random((n_f, n_t)), 1e-6)
    ray = np.sqrt(-2.0 * np.log(u)) / 1.2533141373
    tex = np.clip(ray, 0.20, 2.30)
    for _ in range(t_passes):
        tex[:, 1:-1] = 0.25 * tex[:, :-2] + 0.50 * tex[:, 1:-1] + 0.25 * tex[:, 2:]
    for _ in range(f_passes):
        tex[1:-1, :] = 0.25 * tex[:-2, :] + 0.50 * tex[1:-1, :] + 0.25 * tex[2:, :]
    tex = (1.0 - contrast) + contrast * tex
    tex /= max(float(np.mean(tex)), 1e-6)
    return tex


def _resonator(F: np.ndarray, fm: np.ndarray, bm: np.ndarray) -> np.ndarray:
    """All-pole second-order acoustic vocal-tract formant magnitude response."""
    r = F / fm
    q_term = r * (bm / fm)
    return 1.0 / np.sqrt((1.0 - r * r) ** 2 + q_term * q_term)


def _paint_vocals(
    F: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
):
    """Paint soulful alto/mezzo lead singing for Phrase 1 & Phrase 2."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # ------------------------------------------------------------------
    # 1. Pitch trajectory (MIDI notes) + soulful blues scoops & vibrato
    # Phrase 1: "Blue rain falls so slow" -> [A3(57), C4(60), D4(62), Eb4(63), D4(62), C4(60), A3(57)]
    # Phrase 2: "Sing a sweet song"       -> [C4(60), D4(62), E4(64), G4(67), E4(64), A3(57)]
    # ------------------------------------------------------------------
    pitch_kf = [
        (0.00, 56.0),
        # "Blue" (1.40 - 2.13): blues scoop G3 -> A3(57)
        (1.38, 55.4),
        (1.46, 56.1),
        (1.56, 56.9),
        (1.64, 57.0),
        (2.08, 57.0),
        (2.14, 57.6),
        # "rain" (2.16 - 2.97): scoop into C4(60)
        (2.18, 59.0),
        (2.28, 60.0),
        (2.82, 60.0),
        (2.97, 60.0),
        # "falls" (3.00 - 3.92): D4(62) -> expressive blues flat-5 scoop Eb4(63) -> D4(62)
        (3.12, 61.3),
        (3.22, 62.0),
        (3.36, 62.05),
        (3.47, 63.0),
        (3.64, 62.95),
        (3.76, 62.1),
        (3.92, 62.0),
        # "so" (3.97 - 4.53): bluesy slide off flat-5 Eb4/D4 -> C4(60)
        (4.09, 62.75),
        (4.18, 62.0),
        (4.30, 61.85),
        (4.42, 60.15),
        (4.53, 60.0),
        # "slow" (4.57 - 5.58): scoop C4(60) -> tonic A3(57)
        (4.70, 59.8),
        (4.80, 58.2),
        (4.90, 57.0),
        (5.58, 57.0),
        # Mid-fill silence (5.58 - 6.22)
        (6.20, 59.0),
        # "Sing" (6.22 - 7.12): C4(60) -> D4(62)
        (6.35, 59.2),
        (6.44, 60.0),
        (6.60, 60.0),
        (6.74, 62.0),
        (7.12, 62.0),
        # "a" (7.16 - 7.45): E4(64)
        (7.16, 63.5),
        (7.24, 64.0),
        (7.45, 64.0),
        # "sweet" (7.50 - 9.03): scoop into G4(67) -> drop to E4(64)
        (7.63, 64.6),
        (7.76, 66.85),
        (7.82, 67.0),
        (8.46, 67.0),
        (8.56, 64.05),
        (8.86, 64.0),
        # "song" (9.10 - 10.42): blues scoop G3 -> sustained tonic A3(57)
        (9.23, 55.2),
        (9.35, 56.9),
        (9.42, 57.0),
        (10.45, 57.0),
        (12.00, 57.0),
    ]
    f0_midi = _interp_kf(times_s, pitch_kf, smooth_passes=2)

    # Expressive 5.2 Hz vibrato depth (in semitones), delayed on sustained vowels
    vib_kf = [
        (0.00, 0.00),
        (1.74, 0.00),
        (1.86, 0.22),  # "Blue"
        (2.06, 0.20),
        (2.14, 0.00),
        (2.48, 0.00),
        (2.60, 0.20),  # "rain"
        (2.78, 0.16),
        (2.84, 0.00),
        (3.40, 0.00),
        (3.50, 0.22),  # "falls" flat-5 bloom
        (3.64, 0.16),
        (3.72, 0.00),
        (5.02, 0.00),
        (5.16, 0.30),  # "slow" tonic sustain
        (5.46, 0.26),
        (5.58, 0.00),
        (7.86, 0.00),
        (8.00, 0.34),  # "sweet" rich soulful vibrato on G4
        (8.44, 0.32),
        (8.54, 0.14),
        (8.76, 0.12),
        (8.85, 0.00),
        (9.46, 0.00),
        (9.60, 0.30),  # "song" sustained tonic A3
        (10.05, 0.20),
        (10.35, 0.06),
        (10.45, 0.00),
        (12.00, 0.00),
    ]
    vib_depth = _interp_kf(times_s, vib_kf, smooth_passes=2)
    vib_wave = np.sin(2.0 * math.pi * 5.2 * times_s)
    f0_hz = 440.0 * (2.0 ** ((f0_midi + vib_depth * vib_wave - 69.0) / 12.0))

    # ------------------------------------------------------------------
    # 2. Formant trajectories F1, F2, F3, F4 (Hz) & bandwidths B1..B4 (Hz)
    # Calibrated for an expressive alto/mezzo jazz vocalist so harmonics
    # k*F0(t) illuminate unmistakable English vowels and transitions.
    # ------------------------------------------------------------------
    # Each row: (t, F1, F2, F3, F4, B1, B2, B3, B4)
    formant_rows = [
        (0.00,  360,  950, 2550, 3650,  75, 105, 140, 185),
        # "Blue" (/b/ bilabial locus -> /l/ -> /u/)
        (1.38,  240,  720, 2050, 3550,  75, 110, 145, 185),
        (1.46,  250,  740, 2100, 3550,  75, 110, 145, 185),
        (1.51,  380, 1060, 2750, 3700,  80, 110, 145, 185),  # /l/
        (1.60,  380, 1040, 2740, 3700,  80, 110, 145, 185),
        (1.66,  365,  950, 2550, 3650,  72, 100, 140, 185),  # /u/
        (2.08,  355,  860, 2520, 3620,  72,  98, 140, 185),
        # "rain" (/r/ dramatic F3=1600 -> /eɪ/ diphthong -> /n/)
        (2.16,  435, 1280, 1600, 3550,  80, 110, 130, 185),  # /r/ onset
        (2.26,  445, 1300, 1600, 3550,  80, 110, 130, 185),  # /r/ core
        (2.34,  560, 2060, 2700, 3750,  82, 110, 140, 185),  # /e/ onset
        (2.54,  515, 2260, 2860, 3780,  78, 108, 140, 185),  # /e->ɪ/
        (2.78,  415, 2480, 3000, 3820,  72, 105, 140, 185),  # /ɪ/ offglide
        (2.84,  285, 1780, 2660, 3650,  64, 135, 160, 195),  # /n/
        (2.97,  285, 1750, 2650, 3650,  64, 135, 160, 195),
        # "falls" (/f/ -> /ɔ/ -> dark /l/ -> /z/)
        (3.10,  580,  940, 2540, 3650,  85, 105, 145, 185),
        (3.17,  635,  965, 2560, 3650,  85, 105, 145, 185),  # /ɔ/
        (3.60,  625,  955, 2560, 3650,  85, 105, 145, 185),
        (3.67,  450,  880, 2680, 3660,  80, 110, 145, 185),  # dark /l/
        (3.78,  440,  960, 2700, 3660,  80, 115, 145, 185),
        (3.84,  340, 1680, 2720, 3680,  75, 125, 150, 190),  # /z/ alveolar
        (3.94,  340, 1680, 2720, 3680,  75, 125, 150, 190),
        # "so" (/s/ -> /oʊ/ diphthong)
        (4.08,  535, 1050, 2580, 3650,  82, 105, 140, 185),
        (4.14,  545, 1020, 2550, 3650,  82, 105, 140, 185),  # /o/
        (4.29,  530,  980, 2540, 3640,  80, 102, 140, 185),
        (4.50,  390,  780, 2500, 3600,  74,  98, 140, 185),  # /ʊ/ rounding
        # "slow" (/s/ -> /l/ -> /oʊ/ sustained)
        (4.70,  390, 1100, 2750, 3700,  78, 110, 145, 185),  # /l/
        (4.83,  395, 1040, 2740, 3700,  78, 110, 145, 185),
        (4.90,  535,  995, 2550, 3650,  82, 105, 140, 185),  # /o/
        (5.18,  520,  965, 2540, 3640,  80, 102, 140, 185),
        (5.54,  385,  780, 2500, 3600,  74,  98, 140, 185),  # /ʊ/ rounding
        # "Sing" (/s/ -> /ɪ/ -> /ŋ/)
        (6.34,  480, 2220, 2940, 3780,  76, 108, 140, 185),
        (6.40,  485, 2250, 2950, 3780,  76, 108, 140, 185),  # /ɪ/
        (6.80,  480, 2280, 2950, 3780,  76, 108, 140, 185),
        (6.86,  285, 2120, 2520, 3680,  64, 140, 160, 195),  # /ŋ/ velar pinch
        (7.12,  280, 2050, 2500, 3650,  64, 140, 160, 195),
        # "a" (/ə/ unstressed schwa)
        (7.16,  615, 1520, 2720, 3700,  88, 115, 145, 185),
        (7.44,  615, 1520, 2720, 3700,  88, 115, 145, 185),
        # "sweet" (/s/ -> /w/ rounded glide -> /i/ sustained -> alveolar /t/ closure)
        (7.63,  360,  790, 2450, 3650,  74, 100, 140, 185),  # /w/ rounded start
        (7.69,  365,  940, 2540, 3680,  74, 102, 140, 185),  # /w/ sweeping up
        (7.80,  365, 2500, 3100, 3900,  72, 105, 138, 180),  # /i/ arrived!
        (8.76,  365, 2520, 3120, 3900,  72, 105, 138, 180),  # /i/ sustained
        (8.85,  330, 2120, 2920, 3820,  74, 115, 145, 185),  # alveolar /t/ closing
        # "song" (/s/ -> /ɔ/ -> /ŋ/ sustained tonic fade)
        (9.23,  625,  975, 2580, 3650,  85, 105, 145, 185),
        (9.30,  635,  970, 2580, 3650,  85, 105, 145, 185),  # /ɔ/
        (9.95,  625,  965, 2560, 3650,  85, 105, 145, 185),
        (10.03, 275, 1320, 2360, 3620,  62, 140, 160, 195),  # /ŋ/ velar nasal
        (10.45, 270, 1280, 2340, 3600,  62, 140, 160, 195),
        (12.00, 270, 1280, 2340, 3600,  62, 140, 160, 195),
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

    # ------------------------------------------------------------------
    # 3. Articulation envelopes: voicing, nasality, laterality, closure
    # ------------------------------------------------------------------
    voiced_kf = [
        (0.00, 0.00),
        (1.38, 0.00),
        # "Blue"
        (1.40, 0.22),  # /b/ voice bar
        (1.46, 0.22),
        (1.50, 0.66),  # /l/
        (1.60, 0.68),
        (1.65, 0.94),  # /u/
        (2.04, 0.88),
        (2.12, 0.22),  # soft dip into /r/
        # "rain"
        (2.16, 0.56),  # /r/
        (2.26, 0.72),
        (2.33, 0.96),  # /eɪ/
        (2.76, 0.88),
        (2.84, 0.48),  # /n/
        (2.94, 0.36),
        (2.97, 0.00),
        # "falls" (/f/ unvoiced 3.00-3.13)
        (3.11, 0.00),
        (3.16, 0.95),  # /ɔ/
        (3.48, 1.00),  # blues flat-5 peak
        (3.62, 0.90),
        (3.67, 0.64),  # dark /l/
        (3.77, 0.60),
        (3.81, 0.28),  # /z/ voicing
        (3.90, 0.22),
        (3.93, 0.00),
        # "so" (/s/ unvoiced 3.97-4.10)
        (4.08, 0.00),
        (4.13, 0.94),  # /oʊ/
        (4.36, 0.86),
        (4.50, 0.55),
        (4.54, 0.00),
        # "slow" (/s/ unvoiced 4.57-4.71)
        (4.69, 0.00),
        (4.73, 0.64),  # /l/
        (4.84, 0.68),
        (4.90, 0.96),  # /oʊ/
        (5.32, 0.90),
        (5.48, 0.45),
        (5.58, 0.00),
        # Mid-fill silence
        (6.34, 0.00),
        # "Sing" (/s/ unvoiced 6.22-6.36)
        (6.39, 0.95),  # /ɪ/
        (6.78, 0.92),
        (6.86, 0.48),  # /ŋ/
        (7.06, 0.36),
        (7.13, 0.00),
        # "a"
        (7.16, 0.00),
        (7.20, 0.72),  # /ə/
        (7.40, 0.68),
        (7.46, 0.00),
        # "sweet" (/s/ unvoiced 7.50-7.64)
        (7.62, 0.00),
        (7.67, 0.72),  # /w/
        (7.79, 0.98),  # /i/ G4 peak
        (8.44, 0.98),
        (8.54, 0.88),  # /i/ E4 drop
        (8.80, 0.74),
        (8.85, 0.00),  # /t/ silent stop closure (8.85 - 8.95)
        # "song" (/s/ unvoiced 9.10-9.25)
        (9.23, 0.00),
        (9.28, 0.96),  # /ɔ/
        (9.72, 0.98),
        (9.95, 0.88),
        (10.03, 0.48),  # /ŋ/ nasal fadeout
        (10.26, 0.30),
        (10.42, 0.00),
        (12.00, 0.00),
    ]
    voiced_amp = _interp_kf(times_s, voiced_kf, smooth_passes=1)
    # Subtle amplitude tremolo coupled to vocal vibrato (+-8%)
    voiced_amp = voiced_amp * (1.0 + 0.08 * (vib_depth / 0.34) * np.sin(2.0 * math.pi * 5.2 * times_s + 0.6))

    nasal_kf = [
        (0.00, 0.0),
        (2.79, 0.0), (2.85, 1.0), (2.96, 1.0), (2.99, 0.0),   # "rain" /n/
        (6.81, 0.0), (6.87, 1.0), (7.12, 1.0), (7.15, 0.0),   # "Sing" /ŋ/
        (9.96, 0.0), (10.03, 1.0), (10.44, 1.0), (10.48, 0.0), # "song" /ŋ/
        (12.00, 0.0),
    ]
    nasality = _interp_kf(times_s, nasal_kf, smooth_passes=1)

    nzero_kf = [
        (0.00, 1250.0),
        (4.00, 1250.0),  # /n/ alveolar nasal anti-resonance
        (6.00, 1650.0),  # /ŋ/ velar nasal anti-resonance
        (12.00, 1600.0),
    ]
    nasal_zero_hz = _interp_kf(times_s, nzero_kf, smooth_passes=0)

    lat_kf = [
        (0.00, 0.0),
        (1.48, 0.0), (1.51, 0.85), (1.60, 0.85), (1.65, 0.0),  # "Blue" /l/
        (3.62, 0.0), (3.67, 0.85), (3.78, 0.85), (3.82, 0.0),  # "falls" /l/
        (4.70, 0.0), (4.73, 0.85), (4.84, 0.85), (4.89, 0.0),  # "slow" /l/
        (12.00, 0.0),
    ]
    laterality = _interp_kf(times_s, lat_kf, smooth_passes=1)

    # Low-pass voicing closure shelf for /b/ voice bar and /z/ low voicing
    closure_kf = [
        (0.00, 0.0),
        (1.39, 1.0), (1.46, 1.0), (1.49, 0.0),  # /b/ voiced bilabial closure
        (3.78, 0.0), (3.82, 0.72), (3.92, 0.72), (3.95, 0.0),  # /z/ low voicing
        (12.00, 0.0),
    ]
    closure = _interp_kf(times_s, closure_kf, smooth_passes=1)

    # ------------------------------------------------------------------
    # 4. Paint discrete glottal harmonics * source-filter vocal tract
    # ------------------------------------------------------------------
    vocal_voiced = np.zeros((n_f, n_t), dtype=np.float64)
    active = voiced_amp > 1e-4
    idx = np.where(active)[0]

    if idx.size > 0:
        f0_v = f0_hz[idx][None, :]  # (1, Nv)
        harm_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        for k in range(1, 34):
            fk = k * f0_v
            if float(np.min(fk)) > 8150.0:
                break
            # Realistic STFT Hann-window width + slight high-harmonic jitter/vibrato broadening
            sig = 15.2 + 0.14 * (k - 1)
            harm_comb += np.exp(-0.5 * ((F - fk) / sig) ** 2)

        # Cascaded 4-formant vocal-tract resonator transfer function
        H_poles = (
            _resonator(F, F1[idx][None, :], B1[idx][None, :])
            * _resonator(F, F2[idx][None, :], B2[idx][None, :])
            * _resonator(F, F3[idx][None, :], B3[idx][None, :])
            * _resonator(F, F4[idx][None, :], B4[idx][None, :])
        )

        # Glottal tilt + lip radiation + higher-pole / singer's presence + warm top rolloff
        lip_rad = F / (F + 95.0)
        glottal_tilt = (270.0 / (F + 270.0)) ** 1.05
        hpc_presence = 1.0 + 1.35 * ((F / 2900.0) ** 2) / (1.0 + (F / 3700.0) ** 3.2)
        top_roll = _lowpass_safe(F, 4550.0, order=4.0)
        G_net = lip_rad * glottal_tilt * hpc_presence * top_roll

        H_oral = H_poles * G_net
        oral_spec = harm_comb * H_oral

        # Gentle per-frame normalization so vowels stay rich across A3..G4
        # while keeping natural ~1-2 dB warmth on open vowels over close vowels
        frame_peak = _smooth_1d(np.max(oral_spec, axis=0), passes=3)
        norm_oral = oral_spec / (np.maximum(frame_peak, 1e-6)[None, :] ** 0.84)
        global_peak = float(np.max(norm_oral))
        if global_peak > 0.0:
            norm_oral /= global_peak

        # Nasal anti-resonance (zero) + strong damping above 470 Hz
        nas_v = nasality[idx][None, :]
        nz_v = nasal_zero_hz[idx][None, :]
        nas_zero = 1.0 - 0.88 * nas_v * np.exp(-0.5 * ((F - nz_v) / 310.0) ** 2)
        nas_shelf = (1.0 - nas_v) + nas_v * (0.12 + 0.88 * _lowpass_safe(F, 470.0, order=2.6))

        # Lateral anti-resonance around 2050 Hz
        lat_v = laterality[idx][None, :]
        lat_zero = 1.0 - 0.65 * lat_v * np.exp(-0.5 * ((F - 2050.0) / 310.0) ** 2)

        # Voiced stop/fricative low-frequency voice-bar shelf
        clo_v = closure[idx][None, :]
        clo_shelf = (1.0 - clo_v) + clo_v * _lowpass_safe(F, 360.0, order=3.5)

        voiced_core = norm_oral * nas_zero * nas_shelf * lat_zero * clo_shelf

        # Velvety breathy glottal aspiration (filtered by vocal tract, -25 dB)
        breath_tex = _make_noise_texture(rng, n_f, idx.size, t_passes=1, f_passes=1, contrast=0.45)
        H_breath = H_oral / (np.maximum(np.max(H_oral, axis=0, keepdims=True), 1e-6))
        breath_band = _highpass_safe(F, 1100.0, order=2.5) * _lowpass_safe(F, 4800.0, order=3.0)
        aspiration = 0.042 * H_breath * breath_band * breath_tex * (1.0 - 0.8 * nas_v) * (1.0 - clo_v)

        amp_v = voiced_amp[idx][None, :]
        vocal_voiced[:, idx] = np.sqrt((voiced_core * amp_v) ** 2 + (aspiration * amp_v) ** 2)

    # ------------------------------------------------------------------
    # 5. Paint unvoiced & transient consonants (/b/ burst, /f/, /z/, /s/, /t/)
    # ------------------------------------------------------------------
    vocal_cons = np.zeros((n_f, n_t), dtype=np.float64)
    fric_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.50)

    # /s/ & /z/ spectral shape: crisp high-frequency alveolar sibilance (4.2-7.8 kHz),
    # steep low-cut below 4 kHz so it never sounds like /sh/!
    s_shape = (
        _highpass_safe(F, 4250.0, order=6.0)
        * _lowpass_safe(F, 7650.0, order=5.0)
        * (0.65 + 0.55 * np.exp(-0.5 * ((F - 6050.0) / 1150.0) ** 2))
    )
    s_shape /= max(float(np.max(s_shape)), 1e-6)

    # /f/ spectral shape: softer, diffuse labiodental broadband (1.6-7.6 kHz)
    f_shape = (
        _highpass_safe(F, 1650.0, order=3.0)
        * _lowpass_safe(F, 7400.0, order=3.5)
        * (0.75 + 0.30 * np.exp(-0.5 * ((F - 4200.0) / 1900.0) ** 2))
    )
    f_shape /= max(float(np.max(f_shape)), 1e-6)

    # /b/ labial release burst: lower-mid transient (250-2200 Hz)
    b_burst_shape = (
        _highpass_safe(F, 260.0, order=2.5)
        * _lowpass_safe(F, 2100.0, order=3.0)
        * np.exp(-0.5 * ((F - 880.0) / 620.0) ** 2)
    )
    b_burst_shape /= max(float(np.max(b_burst_shape)), 1e-6)

    # /t/ alveolar release burst + aspiration (2.6-7.8 kHz)
    t_burst_shape = (
        _highpass_safe(F, 2750.0, order=4.5)
        * _lowpass_safe(F, 7700.0, order=4.5)
        * (0.65 + 0.50 * np.exp(-0.5 * ((F - 5100.0) / 1500.0) ** 2))
    )
    t_burst_shape /= max(float(np.max(t_burst_shape)), 1e-6)

    t_asp_shape = (
        _highpass_safe(F, 2100.0, order=3.0)
        * _lowpass_safe(F, 7200.0, order=3.5)
    )
    t_asp_shape /= max(float(np.max(t_asp_shape)), 1e-6)

    # /b/ release burst in "Blue" (1.455 - 1.495 s)
    b_env = _window_cos(times_s, 1.455, 1.495, fade_in=0.008, fade_out=0.018)
    vocal_cons += 0.23 * b_burst_shape * b_env[None, :] * fric_tex

    # /f/ in "falls" (3.00 - 3.14 s)
    f_env = _window_cos(times_s, 3.00, 3.14, fade_in=0.022, fade_out=0.024)
    vocal_cons += 0.19 * f_shape * f_env[None, :] * fric_tex

    # /z/ sibilant in "falls" (3.79 - 3.93 s)
    z_env = _window_cos(times_s, 3.79, 3.93, fade_in=0.020, fade_out=0.022)
    vocal_cons += 0.29 * s_shape * z_env[None, :] * fric_tex

    # /s/ in "so" (3.97 - 4.11 s), "slow" (4.57 - 4.71 s),
    #        "Sing" (6.22 - 6.37 s), "sweet" (7.50 - 7.64 s), "song" (9.10 - 9.25 s)
    s_segments = [
        (3.97, 4.11, 0.42),
        (4.57, 4.71, 0.43),
        (6.22, 6.37, 0.44),
        (7.50, 7.64, 0.44),
        (9.10, 9.25, 0.44),
    ]
    s_total_env = np.zeros(n_t, dtype=np.float64)
    for t0, t1, amp in s_segments:
        env = _window_cos(times_s, t0, t1, fade_in=0.020, fade_out=0.022)
        vocal_cons += amp * s_shape * env[None, :] * fric_tex
        s_total_env = np.maximum(s_total_env, env)

    # /t/ alveolar release burst (8.948 - 8.982 s) + aspiration tail (8.965 - 9.030 s)
    t_burst_env = _window_cos(times_s, 8.948, 8.982, fade_in=0.006, fade_out=0.014)
    dt_asp = np.maximum(times_s - 8.962, 0.0)
    t_asp_mask = np.where(
        (times_s >= 8.962) & (times_s <= 9.035),
        np.exp(-dt_asp / 0.024) * _smooth_step(times_s, 8.962, 8.970) * (1.0 - _smooth_step(times_s, 9.015, 9.035)),
        0.0,
    )
    vocal_cons += (0.38 * t_burst_shape * t_burst_env[None, :] + 0.16 * t_asp_shape * t_asp_mask[None, :]) * fric_tex

    # Combine voiced and consonant layers in power
    vocal_mag = np.sqrt(vocal_voiced ** 2 + vocal_cons ** 2)

    # Vocal presence mask (for Rhodes vocal-pocket ducking in 600-3500 Hz)
    vocal_presence = np.maximum(
        _window_cos(times_s, 1.32, 5.64, fade_in=0.10, fade_out=0.10),
        _window_cos(times_s, 6.14, 10.50, fade_in=0.10, fade_out=0.12),
    )

    # Consonant mask (extra brushed-ride ducking during fricatives & /t/ closure+burst)
    t_clear_env = _window_cos(times_s, 8.83, 9.06, fade_in=0.02, fade_out=0.03)
    sibilant_mask = np.maximum.reduce([s_total_env, f_env, z_env, t_clear_env])

    return vocal_mag, vocal_presence, sibilant_mask


def _paint_walking_bass(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint warm pizzicato upright walking bass (82-165 Hz fundamentals)."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    bass_mag = np.zeros((n_f, n_t), dtype=np.float64)

    # (t_start, duration, midi_note, velocity)
    # 96 BPM (beat = 0.625 s), swing feel, Am9 - Dm9 - E7#9 - Am9
    notes = [
        # Intro (0.0 - 1.4 s): classic blues-jazz walk A2 - C3 - D3 - E3
        (0.000, 0.43, 45, 0.96),  # A2 (110.0 Hz)
        (0.417, 0.22, 48, 0.80),  # C3 (130.8 Hz) swung skip
        (0.625, 0.43, 50, 0.92),  # D3 (146.8 Hz)
        (1.042, 0.22, 52, 0.84),  # E3 (164.8 Hz) swung pickup
        # Phrase 1 (1.4 - 5.6 s): walking Am9 groove
        (1.250, 0.61, 45, 0.96),  # A2
        (1.875, 0.61, 48, 0.86),  # C3
        (2.500, 0.61, 40, 0.94),  # E2 (82.4 Hz) warm low root
        (3.125, 0.61, 43, 0.88),  # G2 (98.0 Hz)
        (3.750, 0.61, 45, 0.92),  # A2
        (4.375, 0.61, 48, 0.86),  # C3
        (5.000, 0.59, 45, 0.92),  # A2 grounding "slow"
        # Mid-fill (5.6 - 6.2 s): Dm9 -> E7#9 walking climb D3 - D#3 - E3
        (5.600, 0.23, 50, 0.95),  # D3 (146.8 Hz)
        (5.820, 0.17, 51, 0.88),  # D#3 (155.6 Hz) chromatic walk
        (5.980, 0.27, 52, 0.96),  # E3 (164.8 Hz) dominant climb
        # Phrase 2 (6.2 - 10.4 s): Am9 -> Dm9 -> E7#9 -> Am9
        (6.250, 0.61, 45, 0.95),  # A2 (Am9)
        (6.875, 0.61, 48, 0.86),  # C3 (Am9)
        (7.500, 0.61, 50, 0.92),  # D3 (Dm9)
        (8.125, 0.61, 48, 0.86),  # C3 (Dm9/C)
        (8.750, 0.38, 40, 0.94),  # E2 (E7#9)
        (9.120, 0.26, 44, 0.82),  # G#2 swung leading-tone pickup
        (9.375, 0.61, 45, 0.96),  # A2 (Am9 tonic under "song")
        (10.000, 0.49, 40, 0.84), # E2 cadence pickup
        # Outro (10.4 - 12.0 s): warm resolving tonic A2
        (10.500, 1.48, 45, 0.98), # A2 sustained decay
    ]

    # Harmonic weights for rich woody acoustic upright bass
    harm_weights = [1.00, 0.72, 0.34, 0.14, 0.055, 0.022]

    for t0, dur, midi, vel in notes:
        t1 = min(t0 + dur + 0.08, times_s[-1])
        mask = (times_s >= t0) & (times_s <= t1)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue

        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        # Subtle string-pluck pitch settle (+0.9% decaying in 24 ms)
        f_inst = f0 * (1.0 + 0.009 * np.exp(-dt / 0.024))

        atk = 1.0 - np.exp(-dt / 0.012)
        rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.03, t0 + dur + 0.06)
        tau_base = 0.95 if dur > 0.8 else 0.42

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        for k, w in enumerate(harm_weights, start=1):
            fk = k * f_inst[None, :]
            tau_k = tau_base / (1.0 + 0.55 * (k - 1))
            env_k = atk * np.exp(-dt / tau_k) * rel
            sig = 14.0 + 0.5 * (k - 1)
            note_spec += (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)

        # Subtle woody finger-pluck attack transient (90-420 Hz, 22 ms)
        pluck_env = np.exp(-dt / 0.018) * (1.0 - np.exp(-dt / 0.004))
        pluck_shape = _highpass_safe(F, 85.0, order=2.5) * _lowpass_safe(F, 430.0, order=2.5)
        note_spec += (0.14 * pluck_env[None, :]) * pluck_shape

        # Slightly fuller in Intro/Mid-Fill/Outro, warm pocket under vocals
        pocket_gain = 0.60 - 0.13 * vocal_presence[idx]
        bass_mag[:, idx] = np.sqrt(bass_mag[:, idx] ** 2 + (vel * pocket_gain[None, :] * note_spec) ** 2)

    return bass_mag


def _paint_rhodes(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint warm Fender Rhodes bell chords with tremolo and vocal-pocket ducking."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    rhodes_raw = np.zeros((n_f, n_t), dtype=np.float64)

    # Open-voiced jazz chords so every chord tone sits cleanly separated in STFT bins
    AM9_BELL = [45, 52, 55, 60, 64, 71]  # A2, E3, G3, C4, E4, B4
    AM9_WARM = [45, 52, 55, 60, 64]      # A2, E3, G3, C4, E4
    DM9 = [50, 53, 57, 60, 64]           # D3, F3, A3, C4, E4
    E7SHARP9 = [52, 56, 62, 67]          # E3, G#3, D4, G4

    # (t_start, duration, midi_list, roll_step_s, velocity, bell_amount)
    chords = [
        # Intro (0.0-1.4 s): lush rolled Am9 bell chord + subtle swing comp
        (0.020, 1.15, AM9_BELL, 0.026, 0.96, 1.00),
        (1.042, 0.65, AM9_WARM, 0.016, 0.68, 0.55),
        # Phrase 1 (1.4-5.6 s): warm supportive cushion (vocal-pocket ducked!)
        (1.875, 1.35, AM9_WARM, 0.020, 0.72, 0.40),
        (3.125, 1.35, AM9_WARM, 0.020, 0.74, 0.40),
        (4.375, 1.25, AM9_WARM, 0.022, 0.72, 0.40),
        # Mid-Fill (5.6-6.2 s): rich Dm9 -> E7#9 turnaround bloom!
        (5.600, 0.36, DM9,      0.018, 0.95, 0.90),
        (5.910, 0.38, E7SHARP9, 0.016, 0.96, 0.95),
        # Phrase 2 (6.2-10.4 s): Am9 -> Dm9 -> E7#9 -> Am9
        (6.250, 1.28, AM9_WARM, 0.020, 0.74, 0.40),
        (7.500, 1.25, DM9,      0.022, 0.76, 0.45),
        (8.750, 0.65, E7SHARP9, 0.018, 0.74, 0.50),
        (9.375, 1.12, AM9_WARM, 0.022, 0.74, 0.45),
        # Outro (10.4-12.0 s): gorgeous resolving rolled Am9 bell chord fadeout
        (10.480, 1.50, AM9_BELL, 0.032, 0.98, 1.05),
    ]

    harm_weights = [1.00, 0.34, 0.14, 0.06, 0.024]
    # Signature 3.2 Hz Rhodes vibrato/tremolo
    tremolo = 1.0 + 0.11 * np.sin(2.0 * math.pi * 3.2 * times_s)

    for t_chord, dur, midi_list, roll_step, vel, bell_amt in chords:
        for i_note, midi in enumerate(midi_list):
            t0 = t_chord + i_note * roll_step
            t1 = min(t0 + dur + 0.14, times_s[-1])
            mask = (times_s >= t0) & (times_s <= t1)
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue

            dt = times_s[idx] - t0
            f0 = _midi_to_hz(midi)
            atk = 1.0 - np.exp(-dt / 0.010)
            rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.04, t0 + dur + 0.12)
            tau_body = 1.25 if dur > 1.2 else 0.78

            # Slightly gentler weight on topmost extension so chord stays velvety
            note_bal = 0.78 if (i_note == len(midi_list) - 1 and len(midi_list) >= 6) else 1.0

            note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
            for k, w in enumerate(harm_weights, start=1):
                fk = k * f0
                if fk > 7800.0:
                    break
                tau_k = tau_body / (1.0 + 0.85 * (k - 1))
                env_k = atk * np.exp(-dt / tau_k) * rel * tremolo[idx]
                sig = 15.0 + 0.4 * (k - 1)
                note_spec += (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)

            # Classic Rhodes metallic tine bell ping on attack (fast 55 ms decay)
            if bell_amt > 0.0:
                bell_env = bell_amt * (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.055) * rel
                for mult, bw in [(2.76, 0.065), (5.40, 0.050)]:
                    fb = f0 * mult
                    if 900.0 <= fb <= 4600.0:
                        note_spec += (bw * bell_env[None, :]) * np.exp(-0.5 * ((F - fb) / 22.0) ** 2)

            gain = (0.31 * vel * note_bal)
            rhodes_raw[:, idx] = np.sqrt(rhodes_raw[:, idx] ** 2 + (gain * note_spec) ** 2)

    # Vocal-pocket mixing: duck Rhodes in 600-3500 Hz by ~13.5 dB during sung phrases,
    # keeping Intro, Mid-Fill, and Outro lush and full!
    pocket_band = _smooth_step(F, 480.0, 700.0) * (1.0 - _smooth_step(F, 3300.0, 3850.0))
    duck_db = -13.5 * vocal_presence[None, :] * pocket_band - 3.5 * vocal_presence[None, :] * (1.0 - pocket_band)
    duck_gain = 10.0 ** (duck_db / 20.0)

    return rhodes_raw * duck_gain


def _paint_brushed_drums(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    sibilant_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Paint gentle jazz brushed ride shimmer (4.8-7.5 kHz), soft brush backbeat, feathered kick."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # 1. Brushed ride cymbal shimmer (4.8 - 7.5 kHz) on 96 BPM swing grid
    ride_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.45)
    ride_band = (
        _highpass_safe(F, 4750.0, order=5.0)
        * _lowpass_safe(F, 7550.0, order=5.0)
        * (0.65 + 0.45 * np.exp(-0.5 * ((F - 6100.0) / 950.0) ** 2))
    )
    # Subtle metallic cymbal ring resonances inside the shimmer band
    for fc_ring in (5240.0, 5890.0, 6620.0, 7180.0):
        ride_band += 0.14 * np.exp(-0.5 * ((F - fc_ring) / 48.0) ** 2)
    ride_band /= max(float(np.max(ride_band)), 1e-6)

    beat = 0.625  # 96 BPM
    ride_env = np.zeros(n_t, dtype=np.float64)
    # Classic jazz "spang-a-lang" swing ride hits across beats 0..16
    for b in range(17):
        t_hit = b * beat
        # Main quarter-note beat tap
        if t_hit <= 10.4:
            dt = np.maximum(times_s - t_hit, 0.0)
            h = np.where(times_s >= t_hit, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.19), 0.0)
            vel = 0.92 if (b % 2 == 1) else 0.72
            ride_env = np.maximum(ride_env, vel * h)
        # Swung eighth-note skip on beats 1, 3, 5, 7, 9, 11, 13, 15 (2/3 of beat)
        if b % 2 == 1:
            t_skip = t_hit + (2.0 / 3.0) * beat
            if t_skip <= 10.2:
                dt = np.maximum(times_s - t_skip, 0.0)
                h = np.where(times_s >= t_skip, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.11), 0.0)
                ride_env = np.maximum(ride_env, 0.58 * h)

    # Outro gentle brushed shimmer swell and fadeout (10.48 - 11.98 s)
    dt_out = np.maximum(times_s - 10.48, 0.0)
    out_swell = np.where(
        times_s >= 10.48,
        (1.0 - np.exp(-dt_out / 0.045)) * np.exp(-dt_out / 0.62) * (1.0 - _smooth_step(times_s, 11.70, 11.98)),
        0.0,
    )
    ride_env = np.maximum(ride_env, 0.95 * out_swell)

    # Gentle ride level: ~-16 dB in Intro/Mid-Fill/Outro, ~-21.5 dB during singing,
    # and deeply ducked (~-31 dB) during vocal /s, f, z, t/ so it never confuses sibilants!
    ride_gain_db = -16.0 - 5.5 * vocal_presence - 9.5 * sibilant_mask
    ride_gain = 10.0 ** (ride_gain_db / 20.0)
    ride_mag = ride_band * (ride_env * ride_gain)[None, :] * ride_tex

    # 2. Very soft brushed snare backbeat (beats 2 & 4, subtle glue)
    snare_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=2, contrast=0.40)
    snare_band = (
        _highpass_safe(F, 1800.0, order=3.0)
        * _lowpass_safe(F, 4400.0, order=3.5)
        * np.exp(-0.5 * ((F - 2950.0) / 950.0) ** 2)
    )
    snare_band /= max(float(np.max(snare_band)), 1e-6)
    snare_env = np.zeros(n_t, dtype=np.float64)
    for b in (1, 3, 5, 7, 9, 11, 13, 15):
        t_s = b * beat
        dt = np.maximum(times_s - t_s, 0.0)
        h = np.where(times_s >= t_s, (1.0 - np.exp(-dt / 0.012)) * np.exp(-dt / 0.085), 0.0)
        snare_env = np.maximum(snare_env, h)
    snare_gain_db = -25.0 - 7.5 * vocal_presence - 6.0 * sibilant_mask
    snare_mag = snare_band * (snare_env * (10.0 ** (snare_gain_db / 20.0)))[None, :] * snare_tex

    # 3. Feathered warm jazz kick pulse (beats 1 & 3, 55-95 Hz, well below vocals)
    kick_band = np.exp(-0.5 * ((F - 68.0) / 22.0) ** 2) * _highpass_safe(F, 35.0, order=3.0)
    kick_env = np.zeros(n_t, dtype=np.float64)
    for b in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        t_k = b * beat
        dt = np.maximum(times_s - t_k, 0.0)
        h = np.where(times_s >= t_k, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.065), 0.0)
        kick_env = np.maximum(kick_env, h)
    kick_mag = 0.14 * kick_band * kick_env[None, :]

    return np.sqrt(ride_mag ** 2 + snare_mag ** 2 + kick_mag ** 2)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Paint a 12.0 s Soul/Blues-Jazz vocal song spectrogram in [-80.0, 0.0] dB."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    F = freqs[:, None]  # (513, 1)

    rng = np.random.default_rng(202603)

    vocal_mag, vocal_presence, sibilant_mask = _paint_vocals(F, times, rng)
    bass_mag = _paint_walking_bass(F, times, vocal_presence)
    rhodes_mag = _paint_rhodes(F, times, vocal_presence)
    drums_mag = _paint_brushed_drums(F, times, vocal_presence, sibilant_mask, rng)

    # Subtle warm jazz-club room ambiance floor (~-72 dB)
    room_tex = _make_noise_texture(rng, freqs.size, times.size, t_passes=2, f_passes=2, contrast=0.30)
    room_mag = 2.4e-4 * _lowpass_safe(F, 3500.0, order=1.5) * room_tex

    # Combine uncorrelated musical layers in power
    total_mag = np.sqrt(
        vocal_mag ** 2
        + bass_mag ** 2
        + rhodes_mag ** 2
        + drums_mag ** 2
        + room_mag ** 2
    )

    # Clean DC rolloff + gentle global fade-in (12 ms) and fade-out (250 ms)
    dc_guard = _highpass_safe(F, 28.0, order=4.0)
    global_fade = _smooth_step(times, 0.0, 0.012) * (1.0 - _smooth_step(times, 11.75, 12.00))
    total_mag = total_mag * dc_guard * global_fade[None, :]

    # Normalize peak to 0.0 dB and map cleanly to [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 0.0:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64)
    spec_db -= float(np.max(spec_db))
    spec_db = np.clip(spec_db, -80.0, 0.0)
    return spec_db
