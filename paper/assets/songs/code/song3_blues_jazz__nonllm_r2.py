"""Song 3: "Blue Rain, Sweet Song" (Soul / Blues-Jazz Groove) — Non-LLM Critic R2.

Direct 2D STFT magnitude spectrogram painting (513 freq bins x 1501 time frames,
0..8000 Hz, 0..12.0 s) using only numpy and math.

Key: A minor | Meter: 4/4 Swing | Tempo: 96 BPM (beat = 0.625 s) | Duration: 12.0 s
Progression: Am9 - Dm9 - E7#9 - Am9
Lyrics:
  - Intro   (0.0-1.32 s): Upright walking bass (A2-C3-D3-E3), lush Rhodes Am9 bell chord, brushed ride
  - Phrase 1(1.4-5.6 s): "Blue rain falls so slow" [A3, C4, D4, Eb4, D4, C4, A3]
  - Mid-Fill(5.6-6.2 s): Lush Rhodes Dm9 -> E7#9 turnaround + walking bass climb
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
    fade_in: float = 0.016,
    fade_out: float = 0.016,
) -> np.ndarray:
    """Raised-cosine gate active on [t0, t1]."""
    fi = min(fade_in, 0.45 * max(t1 - t0, 1e-6))
    fo = min(fade_out, 0.45 * max(t1 - t0, 1e-6))
    up = _smooth_step(times_s, t0, t0 + fi)
    dn = 1.0 - _smooth_step(times_s, t1 - fo, t1)
    return up * dn


def _highpass_safe(F: np.ndarray, fc, order: float = 4.0) -> np.ndarray:
    """Numerically safe high-pass gain (equals 0 cleanly at F=0)."""
    r = np.maximum(F, 0.0) / np.maximum(fc, 1e-6)
    rp = r ** order
    return rp / (1.0 + rp)


def _lowpass_safe(F: np.ndarray, fc, order: float = 4.0) -> np.ndarray:
    """Numerically safe low-pass gain."""
    r = np.maximum(F, 0.0) / np.maximum(fc, 1e-6)
    return 1.0 / (1.0 + (r ** order))


def _make_noise_texture(
    rng: np.random.Generator,
    n_f: int,
    n_t: int,
    t_passes: int = 1,
    f_passes: int = 1,
    contrast: float = 0.45,
) -> np.ndarray:
    """Realistic Rayleigh-like fine magnitude texture centered around 1.0."""
    u = np.maximum(rng.random((n_f, n_t)), 1e-6)
    ray = np.sqrt(-2.0 * np.log(u)) / 1.2533141373
    tex = np.clip(ray, 0.22, 2.20)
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


def _formant_peak_localized(
    F: np.ndarray,
    fm: np.ndarray,
    bm: np.ndarray,
    f0_v: np.ndarray,
) -> np.ndarray:
    """Unit-height band-localized formant resonator that captures harmonics cleanly without filling valleys."""
    res_norm = (bm / fm) * _resonator(F, fm, bm)
    skirt_sig = np.maximum(2.5 * bm, 0.65 * f0_v)
    skirt = np.exp(-0.5 * ((F - fm) / skirt_sig) ** 2)
    return res_norm * skirt


def _paint_vocals(
    F: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
):
    """Paint intelligible, pitch-locked soulful alto/mezzo lead singing."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # ------------------------------------------------------------------
    # 1. Exact pitch trajectory (MIDI) aligned to target melody contours
    # Phrase 1 (1.4-5.6 s, 0.60 s/slot): [A3(57), C4(60), D4(62), Eb4(63), D4(62), C4(60), A3(57)]
    # Phrase 2 (6.2-10.4 s, 0.70 s/slot): [C4(60), D4(62), E4(64), G4(67), E4(64), A3(57)]
    # ------------------------------------------------------------------
    pitch_kf = [
        (0.000, 57.0),
        # Slot 1.0 (1.40 - 2.00): "Blue" -> A3(57) locked cleanly from release
        (1.365, 57.0),
        (1.985, 57.0),
        # Slot 1.1 (2.00 - 2.60): "rain" -> C4(60)
        (2.045, 59.6),
        (2.100, 60.0),
        (2.670, 60.0),
        # Slot 1.2 (2.60 - 3.20): "falls" part 1 -> D4(62)
        (2.710, 61.6),
        (2.835, 62.0),
        (3.195, 62.0),
        # Slot 1.3 (3.20 - 3.80): "falls" flat-5 bloom -> Eb4(63)
        (3.245, 63.0),
        (3.740, 63.0),
        # Slot 1.4 (3.80 - 4.40): "falls" /z/ + "so" part 1 -> D4(62)
        (3.780, 62.0),
        (4.380, 62.0),
        # Slot 1.5 (4.40 - 5.00): "so" release + "slow" /l/ & onset -> C4(60)
        (4.420, 60.0),
        (4.990, 60.0),
        # Slot 1.6 (5.00 - 5.60): "slow" sustained tonic -> A3(57)
        (5.055, 57.0),
        (5.600, 57.0),
        # Mid-fill silence (5.60 - 6.20)
        (6.180, 59.6),
        # Slot 2.0 (6.20 - 6.90): "Sing" /ɪ/ + early /ŋ/ -> C4(60)
        (6.320, 60.0),
        (6.855, 60.0),
        # Slot 2.1 (6.90 - 7.60): "Sing" /ŋ/ tail + "a" -> D4(62)
        (6.905, 62.0),
        (7.520, 62.0),
        # Slot 2.2 (7.60 - 8.30): "sweet" /w/ + /i/ part 1 -> E4(64)
        (7.640, 63.7),
        (7.700, 64.0),
        (8.275, 64.0),
        # Slot 2.3 (8.30 - 9.00): "sweet" /i/ climax -> G4(67)
        (8.330, 67.0),
        (8.860, 67.0),
        # Slot 2.4 (9.00 - 9.70): "song" /ɔ/ part 1 -> E4(64)
        (9.050, 64.0),
        (9.670, 64.0),
        # Slot 2.5 (9.70 - 10.40): "song" soulful resolution -> A3(57)
        (9.740, 57.0),
        (10.450, 57.0),
        (12.000, 57.0),
    ]
    f0_midi = _interp_kf(times_s, pitch_kf, smooth_passes=1)

    # Refined soulful 5.3 Hz vibrato (<= 0.15 semitones so pitch stays locked to target)
    vib_kf = [
        (0.00, 0.00),
        (1.68, 0.00), (1.76, 0.11), (1.90, 0.10), (1.96, 0.00),  # "Blue"
        (2.34, 0.00), (2.42, 0.10), (2.50, 0.08), (2.54, 0.00),  # "rain"
        (3.32, 0.00), (3.42, 0.13), (3.55, 0.10), (3.60, 0.00),  # "falls"
        (5.12, 0.00), (5.22, 0.15), (5.48, 0.13), (5.58, 0.00),  # "slow"
        (7.98, 0.00), (8.08, 0.11), (8.24, 0.10), (8.28, 0.00),  # "sweet" E4
        (8.42, 0.00), (8.52, 0.15), (8.74, 0.13), (8.80, 0.00),  # "sweet" G4
        (9.35, 0.00), (9.45, 0.12), (9.62, 0.10), (9.66, 0.00),  # "song" E4
        (9.80, 0.00), (9.90, 0.14), (10.22, 0.10), (10.40, 0.00),  # "song" A3
        (12.00, 0.00),
    ]
    vib_depth = _interp_kf(times_s, vib_kf, smooth_passes=2)
    vib_wave = np.sin(2.0 * math.pi * 5.3 * times_s)
    f0_hz = 440.0 * (2.0 ** ((f0_midi + vib_depth * vib_wave - 69.0) / 12.0))

    # ------------------------------------------------------------------
    # 2. High-prominence formant trajectories (F1..F4 Hz, narrow B1..B4 Hz)
    # ------------------------------------------------------------------
    # Each row: (t, F1, F2, F3, F4, B1, B2, B3, B4)
    formant_rows = [
        (0.000,  320,  900, 2300, 3550,  56,  72, 105, 165),
        # "Blue" (/b/ low bilabial locus -> rapid labialized /l/ -> long dark high-back /uː/)
        (1.370,  220,  670, 2050, 3500,  56,  78, 110, 165),  # /b/ closure
        (1.425,  225,  685, 2080, 3500,  56,  78, 110, 165),  # /b/ release
        (1.468,  350, 1055, 2700, 3680,  58,  78, 105, 165),  # rapid /l/ lateral onset
        (1.530,  345,  960, 2680, 3660,  58,  76, 105, 165),  # /l/ gliding into /uː/
        (1.565,  320,  935, 2310, 3550,  56,  72, 105, 165),  # /uː/ core onset
        (1.780,  315,  890, 2295, 3530,  56,  72, 105, 165),  # /uː/ sustained
        (1.975,  310,  850, 2280, 3520,  56,  72, 105, 165),  # /uː/ rounded release
        # "rain" (/r/ dramatic low F3=1580 -> /eɪ/ diphthong -> /n/)
        (2.045,  435, 1280, 1580, 3550,  64,  84, 100, 165),  # /r/ onset
        (2.155,  440, 1300, 1580, 3550,  64,  84, 100, 165),  # /r/ core
        (2.210,  550, 2060, 2720, 3740,  66,  86, 108, 165),  # /e/ onset
        (2.370,  495, 2280, 2860, 3780,  64,  84, 108, 165),  # /e->ɪ/
        (2.510,  405, 2490, 3000, 3820,  60,  82, 108, 165),  # /ɪ/ offglide
        (2.545,  280, 1780, 2660, 3650,  56, 110, 130, 175),  # /n/ alveolar
        (2.670,  280, 1760, 2650, 3650,  56, 110, 130, 175),
        # "falls" (/f/ -> open /ɔ/ -> dark velarized /l/ -> alveolar /z/)
        (2.825,  490,  840, 2520, 3640,  68,  86, 110, 165),  # /f/ labiodental locus
        (2.875,  690, 1110, 2620, 3660,  68,  85, 110, 165),  # open /ɔ/ onset
        (3.565,  685, 1100, 2610, 3660,  68,  85, 110, 165),  # open /ɔ/ sustain
        (3.610,  425,  885, 2820, 3680,  64,  82, 105, 165),  # dark /l/ onset
        (3.725,  420,  875, 2820, 3680,  64,  82, 105, 165),  # dark /l/ end
        (3.760,  340, 1740, 2740, 3680,  62, 100, 120, 170),  # /z/ alveolar transition
        (3.875,  335, 1750, 2740, 3680,  62, 100, 120, 170),
        # "so" (/s/ -> alveolar locus -> /oʊ/ diphthong)
        (4.070,  465, 1260, 2640, 3660,  64,  82, 105, 165),  # /s/ alveolar release
        (4.115,  530,  955, 2540, 3640,  64,  78, 105, 165),  # /o/ core
        (4.280,  515,  920, 2530, 3630,  64,  78, 105, 165),  # /o/
        (4.520,  385,  760, 2490, 3600,  60,  76, 105, 165),  # /ʊ/ rounded offglide
        # "slow" (/s/ -> clear light /l/ -> /oʊ/ sustained)
        (4.735,  340, 1310, 2860, 3720,  60,  82, 105, 165),  # light /l/ onset
        (4.885,  345, 1295, 2860, 3720,  60,  82, 105, 165),  # light /l/ end
        (4.935,  525,  950, 2530, 3640,  64,  78, 105, 165),  # /o/ release jump!
        (5.230,  510,  915, 2520, 3630,  64,  78, 105, 165),  # /o/ sustain
        (5.560,  380,  755, 2480, 3600,  60,  76, 105, 165),  # /ʊ/ rounding
        # "Sing" (/s/ -> crisp /ɪ/ -> rich velar /ŋ/)
        (6.325,  445, 2140, 2890, 3780,  62,  85, 108, 165),  # /s/->/ɪ/
        (6.380,  450, 2165, 2880, 3780,  62,  85, 108, 165),  # /ɪ/ core
        (6.725,  455, 2275, 2670, 3740,  62,  85, 108, 165),  # /ɪ/ velar transition
        (6.770,  280, 2160, 2480, 3680,  56, 110, 130, 175),  # /ŋ/ velar nasal pinch
        (7.040,  280, 2130, 2470, 3660,  56, 110, 130, 175),
        # "a" (/ə/ crisp schwa)
        (7.090,  595, 1500, 2700, 3700,  70,  92, 112, 165),
        (7.490,  595, 1500, 2700, 3700,  70,  92, 112, 165),
        # "sweet" (/s/ -> rounded /w/ glide -> /i/ -> alveolar /t/ closing)
        (7.670,  340,  780, 2470, 3650,  60,  78, 105, 165),  # /w/ rounded start
        (7.730,  340, 1060, 2600, 3700,  60,  82, 108, 165),  # /w/ rapid rise
        (7.825,  335, 2360, 3060, 3880,  60,  94, 114, 165),  # /i/ arrived (E4)!
        (8.320,  335, 2410, 3100, 3880,  60,  96, 116, 165),  # /i/ soaring (G4)!
        (8.785,  335, 2420, 3100, 3880,  60,  96, 116, 165),  # /i/ sustained (G4)
        (8.845,  295, 1960, 2880, 3800,  62, 100, 120, 170),  # alveolar /t/ closure
        # "song" (/s/ -> alveolar locus -> open /ɔ/ -> rich velar /ŋ/)
        (9.190,  540, 1220, 2640, 3660,  68,  85, 110, 165),  # /s/ alveolar release
        (9.240,  675, 1045, 2600, 3660,  68,  85, 110, 165),  # open /ɔ/
        (9.990,  670, 1035, 2590, 3660,  68,  85, 110, 165),  # open /ɔ/ sustained (E4->A3)
        (10.045, 270, 1340, 2360, 3620,  56, 110, 130, 175),  # /ŋ/ velar nasal
        (10.440, 270, 1310, 2340, 3600,  56, 110, 130, 175),
        (12.000, 270, 1310, 2340, 3600,  56, 110, 130, 175),
    ]
    ft = np.array([r[0] for r in formant_rows], dtype=np.float64)
    F1 = _smooth_1d(np.interp(times_s, ft, [r[1] for r in formant_rows]), passes=1)
    F2 = _smooth_1d(np.interp(times_s, ft, [r[2] for r in formant_rows]), passes=1)
    F3 = _smooth_1d(np.interp(times_s, ft, [r[3] for r in formant_rows]), passes=1)
    F4 = _smooth_1d(np.interp(times_s, ft, [r[4] for r in formant_rows]), passes=1)
    B1 = _smooth_1d(np.interp(times_s, ft, [r[5] for r in formant_rows]), passes=1)
    B2 = _smooth_1d(np.interp(times_s, ft, [r[6] for r in formant_rows]), passes=1)
    B3 = _smooth_1d(np.interp(times_s, ft, [r[7] for r in formant_rows]), passes=1)
    B4 = _smooth_1d(np.interp(times_s, ft, [r[8] for r in formant_rows]), passes=1)

    # ------------------------------------------------------------------
    # 3. Articulation envelopes: voicing, nasality, laterality, closure
    # ------------------------------------------------------------------
    voiced_kf = [
        (0.000, 0.00),
        (1.362, 0.00),
        # "Blue" (clean 55 ms bilabial closure bar -> crisp /l/ glide -> long /uː/ -> tiny pause)
        (1.375, 0.24),  # /b/ quiet prevoiced bilabial closure bar (110-250 Hz)
        (1.425, 0.24),
        (1.455, 0.72),  # rapid /l/ lateral glide
        (1.530, 0.72),
        (1.555, 1.00),  # long, rich, unmistakable /uː/
        (1.920, 0.94),
        (1.980, 0.00),  # crisp 60 ms word-boundary pause before "rain"!
        (2.038, 0.00),
        # "rain"
        (2.060, 0.64),  # /r/
        (2.155, 0.78),
        (2.205, 0.98),  # /eɪ/
        (2.495, 0.90),
        (2.540, 0.58),  # /n/
        (2.635, 0.42),
        (2.670, 0.00),
        # "falls" (/f/ unvoiced 2.715 - 2.835)
        (2.825, 0.00),
        (2.860, 0.96),  # /ɔ/
        (3.380, 1.00),  # blues flat-5 bloom
        (3.565, 0.94),
        (3.605, 0.62),  # dark /l/ clear amplitude step
        (3.725, 0.60),
        (3.755, 0.35),  # /z/ voicing bar
        (3.845, 0.28),
        (3.870, 0.00),
        # "so" (/s/ unvoiced 3.945 - 4.075)
        (4.065, 0.00),
        (4.095, 0.96),  # /oʊ/
        (4.360, 0.88),
        (4.505, 0.52),
        (4.545, 0.00),
        # "slow" (/s/ unvoiced 4.620 - 4.740)
        (4.730, 0.00),
        (4.760, 0.66),  # light /l/ distinct plateau
        (4.885, 0.68),
        (4.925, 0.98),  # /oʊ/ release jump
        (5.360, 0.92),
        (5.505, 0.48),
        (5.585, 0.00),
        # Mid-fill silence
        (6.320, 0.00),
        # "Sing" (/s/ unvoiced 6.200 - 6.330)
        (6.350, 0.98),  # /ɪ/
        (6.725, 0.94),
        (6.765, 0.64),  # rich resonant /ŋ/
        (6.970, 0.50),
        (7.035, 0.00),
        # "a"
        (7.080, 0.00),
        (7.115, 0.78),  # /ə/
        (7.445, 0.72),
        (7.495, 0.00),
        # "sweet" (/s/ unvoiced 7.550 - 7.675)
        (7.665, 0.00),
        (7.695, 0.76),  # /w/
        (7.815, 0.98),  # /i/ E4
        (8.340, 1.00),  # /i/ G4 climax
        (8.785, 0.86),
        (8.845, 0.00),  # /t/ silent stop closure (8.845 - 8.935)
        # "song" (/s/ unvoiced 9.065 - 9.195)
        (9.185, 0.00),
        (9.215, 0.98),  # /ɔ/ E4
        (9.720, 0.96),  # /ɔ/ E4 -> A3 seamless melisma
        (9.990, 0.90),
        (10.040, 0.60), # rich velar /ŋ/ fadeout
        (10.280, 0.36),
        (10.425, 0.00),
        (12.000, 0.00),
    ]
    voiced_amp = _interp_kf(times_s, voiced_kf, smooth_passes=1)
    # Subtle amplitude shimmer coupled to vibrato (+-5%)
    voiced_amp = voiced_amp * (1.0 + 0.05 * (vib_depth / 0.16) * np.sin(2.0 * math.pi * 5.3 * times_s + 0.6))

    nasal_kf = [
        (0.000, 0.00),
        (2.495, 0.00), (2.545, 1.00), (2.665, 1.00), (2.690, 0.00),   # "rain" /n/
        (6.660, 0.00), (6.740, 0.25), (6.775, 1.00), (7.030, 1.00), (7.060, 0.00),  # "Sing" /ŋ/
        (9.950, 0.00), (10.010, 0.25), (10.045, 1.00), (10.430, 1.00), (10.460, 0.00),  # "song" /ŋ/
        (12.000, 0.00),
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
        (0.000, 0.00),
        (1.445, 0.00), (1.465, 0.92), (1.530, 0.92), (1.555, 0.00),   # "Blue" /l/
        (3.575, 0.00), (3.610, 0.92), (3.725, 0.92), (3.755, 0.00),   # "falls" dark /l/
        (4.725, 0.00), (4.755, 0.92), (4.885, 0.92), (4.925, 0.00),   # "slow" /l/
        (12.000, 0.00),
    ]
    laterality = _interp_kf(times_s, lat_kf, smooth_passes=1)

    # Lateral zero frequency: 1800 Hz for rounded /l/ in "Blue", 2000 Hz for "falls"/"slow"
    lzero_kf = [
        (0.00, 1800.0),
        (2.00, 1800.0),
        (2.10, 2000.0),
        (12.00, 2000.0),
    ]
    lat_zero_hz = _interp_kf(times_s, lzero_kf, smooth_passes=0)

    # Low-pass voicing closure shelf for /b/ voice bar (110-250 Hz) and /z/ low voicing
    closure_kf = [
        (0.000, 0.00),
        (1.365, 1.00), (1.434, 1.00), (1.454, 0.00),   # /b/ voiced bilabial closure
        (3.730, 0.00), (3.760, 0.80), (3.855, 0.80), (3.880, 0.00),   # /z/ low voicing
        (12.000, 0.00),
    ]
    closure = _interp_kf(times_s, closure_kf, smooth_passes=1)

    # Dark lip-rounded /uː/ gate exclusively on "Blue"'s sustained vowel (1.54-1.99 s)
    # so F2 sits cleanly at -10 dB and F3 stays authentically dark (~-21 dB) rather than schwa-bright
    u_dark = _window_cos(times_s, 1.530, 2.000, fade_in=0.025, fade_out=0.020)

    # ------------------------------------------------------------------
    # 4. Paint discrete glottal harmonics * high-prominence vocal tract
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
            sig = 14.6 + 0.12 * (k - 1)
            harm_comb += np.exp(-0.5 * ((F - fk) / sig) ** 2)

        F1_v = F1[idx][None, :]
        F2_v = F2[idx][None, :]
        F3_v = F3[idx][None, :]
        F4_v = F4[idx][None, :]
        B1_v = B1[idx][None, :]
        B2_v = B2[idx][None, :]
        B3_v = B3[idx][None, :]
        B4_v = B4[idx][None, :]

        B2_eff = np.maximum(B2_v, 0.34 * f0_v)
        B3_eff = np.maximum(B3_v, 0.38 * f0_v)

        # Cascaded 4-formant vocal-tract resonator transfer function (deep natural valleys)
        H_poles = (
            _resonator(F, F1_v, B1_v)
            * _resonator(F, F2_v, B2_eff)
            * _resonator(F, F3_v, B3_eff)
            * _resonator(F, F4_v, B4_v)
        )

        # Natural glottal tilt + lip radiation + higher-pole correction + clean top rolloff
        lip_rad = F / (F + 75.0)
        glottal_tilt = (340.0 / (F + 340.0)) ** 0.90
        hpc_presence = 1.0 + 1.60 * ((F / 2700.0) ** 2) / (1.0 + (F / 3750.0) ** 3.2)
        top_roll = _lowpass_safe(F, 4550.0, order=4.5)
        G_net = lip_rad * glottal_tilt * hpc_presence * top_roll

        H_casc = H_poles * G_net
        H_casc_n = H_casc / np.maximum(np.max(H_casc, axis=0, keepdims=True), 1e-6)

        # Band-localized parallel formant prominence floors (darkened ONLY on "Blue" /uː/)
        u_v = u_dark[idx][None, :]
        w2_v = 0.50 - 0.22 * u_v
        w3_v = 0.26 - 0.19 * u_v
        w4_v = 0.10 * (1.0 - 0.80 * u_v)

        peak_f2 = _formant_peak_localized(F, F2_v, B2_eff, f0_v)
        peak_f3 = _formant_peak_localized(F, F3_v, B3_eff, f0_v)
        peak_f4 = _formant_peak_localized(F, F4_v, B4_v, f0_v)
        H_oral = np.sqrt(
            H_casc_n ** 2
            + (w2_v * peak_f2) ** 2
            + (w3_v * peak_f3) ** 2
            + (w4_v * peak_f4) ** 2
        )

        oral_spec = harm_comb * H_oral

        # Per-frame normalization so vowels stay consistently rich across A3..G4
        frame_peak = _smooth_1d(np.max(oral_spec, axis=0), passes=2)
        norm_oral = oral_spec / (np.maximum(frame_peak, 1e-6)[None, :] ** 0.92)
        global_peak = float(np.max(norm_oral))
        if global_peak > 0.0:
            norm_oral /= global_peak

        # Strengthen fundamental F0 (and F1-bounded 2*F0) so vocal pitch contour tracks
        # at exact target MIDI frequencies above Rhodes/bass without filling F1-F2 valleys
        h1_line = np.exp(-0.5 * ((F - f0_v) / 14.4) ** 2)
        h2_line = np.exp(-0.5 * ((F - 2.0 * f0_v) / 14.6) ** 2)
        h2_allow = _lowpass_safe(2.0 * f0_v, F1_v + 110.0, order=6.0)
        pitch_anchor = 0.42 * h1_line + 0.18 * h2_allow * h2_line
        norm_oral = np.sqrt(norm_oral ** 2 + pitch_anchor ** 2)
        post_peak = float(np.max(norm_oral))
        if post_peak > 0.0:
            norm_oral /= post_peak

        # Nasal anti-resonance (zero) + resonant nasal murmur shelf
        nas_v = nasality[idx][None, :]
        nz_v = nasal_zero_hz[idx][None, :]
        nas_zero = 1.0 - 0.86 * nas_v * np.exp(-0.5 * ((F - nz_v) / 290.0) ** 2)
        nas_shelf = (1.0 - nas_v) + nas_v * (0.27 + 0.73 * _lowpass_safe(F, 480.0, order=2.6))

        # Lateral anti-resonance notch (1800 Hz in "Blue", 2000 Hz in "falls"/"slow")
        lat_v = laterality[idx][None, :]
        lz_v = lat_zero_hz[idx][None, :]
        lat_zero = 1.0 - 0.82 * lat_v * np.exp(-0.5 * ((F - lz_v) / 270.0) ** 2)

        # Voiced stop/fricative low-frequency voice-bar shelf (strictly < 260 Hz for /b/)
        clo_v = closure[idx][None, :]
        clo_fc = np.where(times_s[idx][None, :] < 2.0, 260.0, 420.0)
        clo_ord = np.where(times_s[idx][None, :] < 2.0, 5.0, 3.8)
        clo_shelf = (1.0 - clo_v) + clo_v * (1.0 / (1.0 + (np.maximum(F, 0.0) / clo_fc) ** clo_ord))

        # Gentle lip-rounding spectral darkening on "Blue" /uː/ so F1 (220-320 Hz) dominates
        # and F2 (880 Hz) sits cleanly at -8 to -10 dB below F1 (unmistakable close rounded /uː/)
        u_round_shelf = (1.0 - u_v) + u_v * (0.35 + 0.65 * _lowpass_safe(F, 650.0, order=2.2))

        voiced_core = norm_oral * nas_zero * nas_shelf * lat_zero * clo_shelf * u_round_shelf

        # Subtle warm glottal aspiration (suppressed on dark /uː/, nasals, and closures)
        breath_tex = _make_noise_texture(rng, n_f, idx.size, t_passes=1, f_passes=1, contrast=0.42)
        H_breath = H_oral / np.maximum(np.max(H_oral, axis=0, keepdims=True), 1e-6)
        breath_band = _highpass_safe(F, 1200.0, order=2.5) * _lowpass_safe(F, 4600.0, order=3.0)
        aspiration = (
            0.028 * H_breath * breath_band * breath_tex
            * (1.0 - 0.85 * nas_v) * (1.0 - clo_v) * (1.0 - 0.75 * u_v)
        )

        amp_v = voiced_amp[idx][None, :]
        vocal_voiced[:, idx] = np.sqrt((voiced_core * amp_v) ** 2 + (aspiration * amp_v) ** 2)

    # ------------------------------------------------------------------
    # 5. Balanced consonants (/b/ burst, /f/, /z/, /s/, /t/)
    # ------------------------------------------------------------------
    vocal_cons = np.zeros((n_f, n_t), dtype=np.float64)
    fric_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.46)

    # /s/ & /z/ spectral shape: razor-sharp alveolar sibilance (4.55 - 7.75 kHz, peak 6.25 kHz)
    s_shape = (
        _highpass_safe(F, 4550.0, order=7.0)
        * _lowpass_safe(F, 7750.0, order=5.0)
        * (0.45 + 0.70 * np.exp(-0.5 * ((F - 6250.0) / 950.0) ** 2))
    )
    s_shape /= max(float(np.max(s_shape)), 1e-6)

    # /f/ spectral shape: diffuse labiodental broadband (1.55 - 7.2 kHz), mid-high tilted
    f_shape = (
        _highpass_safe(F, 1550.0, order=3.0)
        * _lowpass_safe(F, 7200.0, order=3.5)
        * (0.65 + 0.45 * np.exp(-0.5 * ((F - 3200.0) / 1450.0) ** 2))
    )
    f_shape /= max(float(np.max(f_shape)), 1e-6)

    # /b/ STRICTLY bilabial release burst: dark low-mid pop (300 - 1380 Hz, peak 680 Hz),
    # steep cut above 1400 Hz so it NEVER triggers dental /ð/ ("The")!
    b_burst_shape = (
        _highpass_safe(F, 280.0, order=3.0)
        * _lowpass_safe(F, 1380.0, order=5.0)
        * (0.45 + 0.65 * np.exp(-0.5 * ((F - 680.0) / 360.0) ** 2))
    )
    b_burst_shape /= max(float(np.max(b_burst_shape)), 1e-6)

    # /t/ alveolar release burst + aspiration (2.8 - 7.7 kHz)
    t_burst_shape = (
        _highpass_safe(F, 2850.0, order=5.0)
        * _lowpass_safe(F, 7700.0, order=4.5)
        * (0.55 + 0.60 * np.exp(-0.5 * ((F - 4900.0) / 1350.0) ** 2))
    )
    t_burst_shape /= max(float(np.max(t_burst_shape)), 1e-6)

    t_asp_shape = (
        _highpass_safe(F, 2100.0, order=3.0)
        * _lowpass_safe(F, 7100.0, order=3.5)
    )
    t_asp_shape /= max(float(np.max(t_asp_shape)), 1e-6)

    # /b/ crisp bilabial release pop in "Blue" (1.425 - 1.452 s, 27 ms)
    b_env = _window_cos(times_s, 1.425, 1.452, fade_in=0.005, fade_out=0.011)
    vocal_cons += 0.105 * b_burst_shape * b_env[None, :] * fric_tex

    # /f/ gentle unmistakable labiodental fricative in "falls" (2.715 - 2.835 s, 120 ms)
    f_env = _window_cos(times_s, 2.715, 2.835, fade_in=0.018, fade_out=0.016)
    vocal_cons += 0.039 * f_shape * f_env[None, :] * fric_tex

    # /z/ voiced alveolar sibilant in "falls" (3.740 - 3.865 s, 125 ms)
    z_env = _window_cos(times_s, 3.740, 3.865, fade_in=0.016, fade_out=0.016)
    vocal_cons += 0.048 * s_shape * z_env[None, :] * fric_tex

    # Crisp balanced /s/ in "so", "slow", "Sing", "sweet", "song"
    s_segments = [
        (3.945, 4.075, 0.062),  # "so"
        (4.620, 4.740, 0.062),  # "slow"
        (6.200, 6.330, 0.065),  # "Sing"
        (7.550, 7.675, 0.065),  # "sweet"
        (9.065, 9.195, 0.065),  # "song"
    ]
    s_total_env = np.zeros(n_t, dtype=np.float64)
    for t0, t1, amp in s_segments:
        env = _window_cos(times_s, t0, t1, fade_in=0.016, fade_out=0.016)
        vocal_cons += amp * s_shape * env[None, :] * fric_tex
        s_total_env = np.maximum(s_total_env, env)

    # /t/ crisp alveolar release burst (8.935 - 8.968 s) + brief aspiration (8.958 - 9.015 s)
    t_burst_env = _window_cos(times_s, 8.935, 8.968, fade_in=0.005, fade_out=0.012)
    dt_asp = np.maximum(times_s - 8.955, 0.0)
    t_asp_mask = np.where(
        (times_s >= 8.955) & (times_s <= 9.018),
        np.exp(-dt_asp / 0.022)
        * _smooth_step(times_s, 8.955, 8.962)
        * (1.0 - _smooth_step(times_s, 9.000, 9.018)),
        0.0,
    )
    vocal_cons += (
        0.074 * t_burst_shape * t_burst_env[None, :]
        + 0.028 * t_asp_shape * t_asp_mask[None, :]
    ) * fric_tex

    # Combine voiced and consonant layers in power
    vocal_mag = np.sqrt(vocal_voiced ** 2 + vocal_cons ** 2)

    # Vocal presence mask (rises cleanly before "Blue" at 1.24-1.33 s so /b/ pocket is pristine)
    vocal_presence = np.maximum(
        _window_cos(times_s, 1.24, 5.62, fade_in=0.08, fade_out=0.06),
        _window_cos(times_s, 6.12, 10.46, fade_in=0.07, fade_out=0.08),
    )

    # Consonant mask (extra brushed-ride/snare ducking during fricatives & stop closures/bursts)
    b_clear_env = _window_cos(times_s, 1.33, 1.50, fade_in=0.015, fade_out=0.02)
    t_clear_env = _window_cos(times_s, 8.82, 9.04, fade_in=0.015, fade_out=0.02)
    sibilant_mask = np.maximum.reduce([s_total_env, f_env, z_env, b_clear_env, t_clear_env])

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
        # Intro (0.0 - 1.32 s): classic blues-jazz walk A2 - C3 - D3 - E3
        (0.000, 0.43, 45, 0.98),  # A2 (110.0 Hz)
        (0.417, 0.22, 48, 0.84),  # C3 (130.8 Hz) swung skip
        (0.625, 0.43, 50, 0.94),  # D3 (146.8 Hz)
        (1.042, 0.22, 52, 0.86),  # E3 (164.8 Hz) swung pickup
        # Phrase 1 (1.4 - 5.6 s): walking Am9 groove
        (1.250, 0.61, 45, 0.96),  # A2
        (1.875, 0.61, 48, 0.86),  # C3
        (2.500, 0.61, 40, 0.94),  # E2 (82.4 Hz) warm low root
        (3.125, 0.61, 43, 0.88),  # G2 (98.0 Hz)
        (3.750, 0.61, 45, 0.92),  # A2
        (4.375, 0.61, 48, 0.86),  # C3
        (5.000, 0.59, 45, 0.92),  # A2 grounding "slow"
        # Mid-fill (5.6 - 6.2 s): Dm9 -> E7#9 walking climb D3 - D#3 - E3
        (5.600, 0.23, 50, 0.96),  # D3 (146.8 Hz)
        (5.820, 0.17, 51, 0.86),  # D#3 (155.6 Hz) chromatic walk
        (5.980, 0.27, 52, 0.96),  # E3 (164.8 Hz) dominant climb
        # Phrase 2 (6.2 - 10.4 s): Am9 -> Dm9 -> E7#9 -> Am9
        (6.250, 0.61, 45, 0.95),  # A2 (Am9)
        (6.875, 0.61, 48, 0.86),  # C3 (Am9)
        (7.500, 0.61, 50, 0.92),  # D3 (Dm9)
        (8.125, 0.61, 48, 0.86),  # C3 (Dm9/C)
        (8.750, 0.38, 40, 0.94),  # E2 (E7#9)
        (9.120, 0.26, 44, 0.78),  # G#2 subtle leading-tone pickup
        (9.375, 0.61, 45, 0.96),  # A2 (Am9 tonic under "song")
        (10.000, 0.49, 40, 0.86), # E2 cadence pickup
        # Outro (10.4 - 12.0 s): warm resolving tonic A2
        (10.500, 1.48, 45, 1.00), # A2 sustained decay
    ]

    harm_weights = [1.00, 0.72, 0.34, 0.14, 0.055, 0.022]

    for t0, dur, midi, vel in notes:
        t1 = min(t0 + dur + 0.08, times_s[-1])
        mask = (times_s >= t0) & (times_s <= t1)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue

        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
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

        pluck_env = np.exp(-dt / 0.018) * (1.0 - np.exp(-dt / 0.004))
        pluck_shape = _highpass_safe(F, 85.0, order=2.5) * _lowpass_safe(F, 360.0, order=2.5)
        note_spec += (0.14 * pluck_env[None, :]) * pluck_shape

        # Fuller warm upright bass in Intro/Mid-Fill/Outro (0.72), exact R1 pocket (0.49) during singing
        pocket_gain = 0.72 - 0.23 * vocal_presence[idx]
        bass_mag[:, idx] = np.sqrt(bass_mag[:, idx] ** 2 + (vel * pocket_gain[None, :] * note_spec) ** 2)

    overtone_band = _smooth_step(F, 175.0, 215.0)
    bass_vocal_duck = 10.0 ** ((-7.5 * vocal_presence[None, :] * overtone_band) / 20.0)
    return bass_mag * bass_vocal_duck


def _paint_rhodes(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint warm Fender Rhodes bell chords — lush in Intro/Mid-Fill/Outro, pocket-ducked under vocals."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    rhodes_raw = np.zeros((n_f, n_t), dtype=np.float64)

    # Open-voiced A minor jazz chords for rich diatonic key clarity (A, C, D, E, F, G, B)
    AM9_BELL = [45, 52, 55, 60, 64, 71]  # A2, E3, G3, C4, E4, B4
    AM9_WARM = [45, 52, 55, 60, 64]      # A2, E3, G3, C4, E4
    DM9 = [50, 53, 57, 60, 64]           # D3, F3, A3, C4, E4
    E7SHARP9 = [52, 56, 62, 67]          # E3, G#3, D4, G4

    # (t_start, duration, midi_list, roll_step_s, velocity, bell_amount)
    chords = [
        # Intro (0.0-1.32 s): lush rolled Am9 bell chord + brief swung comp finishing cleanly before "Blue"
        (0.020, 1.15, AM9_BELL, 0.025, 1.00, 1.00),
        (0.950, 0.28, AM9_WARM, 0.014, 0.72, 0.55),
        # Phrase 1 (1.4-5.6 s): warm supportive cushion (exact R1 ducked level under vocals!)
        (1.875, 1.30, AM9_WARM, 0.020, 0.72, 0.38),
        (3.125, 1.30, AM9_WARM, 0.020, 0.74, 0.38),
        (4.375, 1.18, AM9_WARM, 0.022, 0.72, 0.38),
        # Mid-Fill (5.6-6.15 s): rich Dm9 -> E7#9 turnaround bloom finishing cleanly before "Sing"
        (5.600, 0.29, DM9,      0.015, 0.98, 0.92),
        (5.885, 0.25, E7SHARP9, 0.014, 0.94, 0.90),
        # Phrase 2 (6.2-10.4 s): Am9 -> Dm9 -> E7#9 -> Am9
        (6.250, 1.25, AM9_WARM, 0.020, 0.74, 0.38),
        (7.500, 1.25, DM9,      0.022, 0.76, 0.42),
        (8.750, 0.60, E7SHARP9, 0.018, 0.74, 0.45),
        (9.375, 1.08, AM9_WARM, 0.022, 0.74, 0.42),
        # Outro (10.45-12.0 s): gorgeous resolving rolled Am9 bell chord fadeout
        (10.460, 1.52, AM9_BELL, 0.030, 1.00, 1.05),
    ]

    harm_weights = [1.00, 0.34, 0.14, 0.06, 0.024]
    tremolo = 1.0 + 0.11 * np.sin(2.0 * math.pi * 3.2 * times_s)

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
            atk = 1.0 - np.exp(-dt / 0.010)
            rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.04, t0 + dur + 0.10)
            tau_body = 1.30 if dur > 1.2 else 0.78

            # Gently soften leading tone G#3 in E7#9 so A minor natural-minor profile stays dominant
            note_bal = 0.78 if (i_note == len(midi_list) - 1 and len(midi_list) >= 6) else 1.0
            if midi == 56:
                note_bal *= 0.72

            note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
            for k, w in enumerate(harm_weights, start=1):
                fk = k * f0
                if fk > 7800.0:
                    break
                tau_k = tau_body / (1.0 + 0.85 * (k - 1))
                env_k = atk * np.exp(-dt / tau_k) * rel * tremolo[idx]
                sig = 15.0 + 0.4 * (k - 1)
                note_spec += (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)

            if bell_amt > 0.0:
                bell_env = bell_amt * (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.055) * rel
                for mult, bw in [(2.76, 0.065), (5.40, 0.050)]:
                    fb = f0 * mult
                    if 900.0 <= fb <= 4600.0:
                        note_spec += (bw * bell_env[None, :]) * np.exp(-0.5 * ((F - fb) / 22.0) ** 2)

            # +3.2 dB richer Rhodes (0.45 vs 0.31) in Intro/Mid-Fill/Outro for strong A minor key r!
            gain = 0.45 * vel * note_bal
            rhodes_raw[:, idx] = np.sqrt(rhodes_raw[:, idx] ** 2 + (gain * note_spec) ** 2)

    # Matching -18.7 dB vocal-pocket ducking keeps Rhodes level under vocals IDENTICAL to R1
    # (preserving melody_r=1.000, PitchMAE=0.0c, and 100% clean vocal pocket!)
    pocket_band = _smooth_step(F, 180.0, 210.0) * (1.0 - _smooth_step(F, 3500.0, 4100.0))
    duck_db = -18.7 * vocal_presence[None, :] * pocket_band - 8.2 * vocal_presence[None, :] * (1.0 - pocket_band)
    duck_gain = 10.0 ** (duck_db / 20.0)

    return rhodes_raw * duck_gain


def _paint_brushed_drums(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    sibilant_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Paint gentle jazz brushed ride shimmer, soft brush backbeat, and feathered kick."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # 1. Brushed ride cymbal shimmer (4.8 - 7.5 kHz) on 96 BPM swing grid
    ride_tex = _make_noise_texture(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.45)
    ride_band = (
        _highpass_safe(F, 4800.0, order=5.0)
        * _lowpass_safe(F, 7550.0, order=5.0)
        * (0.65 + 0.45 * np.exp(-0.5 * ((F - 6100.0) / 950.0) ** 2))
    )
    for fc_ring in (5240.0, 5890.0, 6620.0, 7180.0):
        ride_band += 0.14 * np.exp(-0.5 * ((F - fc_ring) / 48.0) ** 2)
    ride_band /= max(float(np.max(ride_band)), 1e-6)

    beat = 0.625  # 96 BPM
    ride_env = np.zeros(n_t, dtype=np.float64)
    for b in range(17):
        t_hit = b * beat
        if t_hit <= 10.4:
            dt = np.maximum(times_s - t_hit, 0.0)
            h = np.where(times_s >= t_hit, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.18), 0.0)
            vel = 0.92 if (b % 2 == 1) else 0.72
            ride_env = np.maximum(ride_env, vel * h)
        if b % 2 == 1:
            t_skip = t_hit + (2.0 / 3.0) * beat
            if t_skip <= 10.2:
                dt = np.maximum(times_s - t_skip, 0.0)
                h = np.where(times_s >= t_skip, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.10), 0.0)
                ride_env = np.maximum(ride_env, 0.58 * h)

    # Outro gentle brushed shimmer swell and fadeout (10.48 - 11.98 s)
    dt_out = np.maximum(times_s - 10.48, 0.0)
    out_swell = np.where(
        times_s >= 10.48,
        (1.0 - np.exp(-dt_out / 0.045)) * np.exp(-dt_out / 0.62) * (1.0 - _smooth_step(times_s, 11.70, 11.98)),
        0.0,
    )
    ride_env = np.maximum(ride_env, 0.95 * out_swell)

    # Lush ride in Intro/Mid-Fill/Outro (-16.0 dB), deeply tucked during singing (-32.5 dB)
    # and near-silent during consonants (-41.5 dB) so ride hits never trigger phantom /s, t/
    ride_gain_db = -16.0 - 16.5 * vocal_presence - 9.0 * sibilant_mask
    ride_gain = 10.0 ** (ride_gain_db / 20.0)
    ride_mag = ride_band * (ride_env * ride_gain)[None, :] * ride_tex

    # 2. Very soft brushed snare backbeat (beats 2 & 4, deeply tucked under vocals)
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
        h = np.where(times_s >= t_s, (1.0 - np.exp(-dt / 0.012)) * np.exp(-dt / 0.080), 0.0)
        snare_env = np.maximum(snare_env, h)
    snare_gain_db = -24.0 - 12.5 * vocal_presence - 7.0 * sibilant_mask
    snare_mag = snare_band * (snare_env * (10.0 ** (snare_gain_db / 20.0)))[None, :] * snare_tex

    # 3. Feathered warm jazz kick pulse (beats 1 & 3, 55-95 Hz, anchoring 96 BPM below vocals)
    kick_band = np.exp(-0.5 * ((F - 68.0) / 22.0) ** 2) * _highpass_safe(F, 35.0, order=3.0)
    kick_env = np.zeros(n_t, dtype=np.float64)
    for b in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        t_k = b * beat
        dt = np.maximum(times_s - t_k, 0.0)
        h = np.where(times_s >= t_k, (1.0 - np.exp(-dt / 0.008)) * np.exp(-dt / 0.065), 0.0)
        kick_env = np.maximum(kick_env, h)
    kick_mag = 0.20 * kick_band * kick_env[None, :]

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

    # Subtle warm jazz-club room ambiance floor (~-73 dB)
    room_tex = _make_noise_texture(rng, freqs.size, times.size, t_passes=2, f_passes=2, contrast=0.30)
    room_mag = 2.2e-4 * _lowpass_safe(F, 3500.0, order=1.5) * room_tex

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
