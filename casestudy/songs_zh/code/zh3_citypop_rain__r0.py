"""Exp 6-ZH Song 3: 《小雨慢慢落下》 (Gentle Rain Falls Slowly) — Round 0.

Mandarin City-Pop / Neo-Soul R&B Groove (都市霓虹 R&B) painted directly onto a
2D STFT magnitude spectrogram canvas (513 freq bins x 1501 time frames,
0..8000 Hz, 0..12.0 s) using ONLY math and numpy.

Key: A minor (Am9 - Dm9 - G13 - E7 - Am9)
Meter / Tempo: 4/4, 96 BPM (beat period = 0.625000 s, bar = 2.500000 s)
Lyrics (12 Mandarin syllables, 0.70 s each):
  - Phrase 1 (1.40 - 5.60 s): "小雨慢慢落下" (xiǎo yǔ màn màn luò xià)
    MIDI: [60, 62, 64, 62, 60, 57] (C4, D4, E4, D4, C4, A3)
  - Phrase 2 (6.20 - 10.40 s): "城市灯火闪烁" (chéng shì dēng huǒ shǎn shuò)
    MIDI: [60, 62, 64, 67, 64, 57] (C4, D4, E4, G4, E4, A3)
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


def _cosine_kf(times_s: np.ndarray, keyframes: list) -> np.ndarray:
    """Smooth raised-cosine interpolation between (time, value) keyframes."""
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
    fade_in: float = 0.014,
    fade_out: float = 0.014,
) -> np.ndarray:
    """Raised-cosine gate active on [t0, t1] with click-free edges."""
    fi = min(fade_in, 0.45 * max(t1 - t0, 1e-6))
    fo = min(fade_out, 0.45 * max(t1 - t0, 1e-6))
    up = _smooth_step(times_s, t0, t0 + fi)
    dn = 1.0 - _smooth_step(times_s, t1 - fo, t1)
    return up * dn


def _highpass_safe(F: np.ndarray, fc: float, order: float = 4.0) -> np.ndarray:
    """Numerically safe smooth high-pass response (0 at DC)."""
    r = np.maximum(F, 0.0) / max(fc, 1e-6)
    rp = r ** order
    return rp / (1.0 + rp)


def _lowpass_safe(F: np.ndarray, fc: float, order: float = 4.0) -> np.ndarray:
    """Numerically safe smooth low-pass response."""
    r = np.maximum(F, 0.0) / max(fc, 1e-6)
    return 1.0 / (1.0 + (r ** order))


def _make_rayleigh_speckle(
    rng: np.random.Generator,
    n_f: int,
    n_t: int,
    t_passes: int = 1,
    f_passes: int = 1,
    contrast: float = 0.48,
) -> np.ndarray:
    """Correlated Rayleigh magnitude speckle normalized to unit mean."""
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


def _lorentz_resonator(F: np.ndarray, fm: np.ndarray, bm: np.ndarray) -> np.ndarray:
    """Unit-peak narrow Lorentzian/second-order vocal-tract formant resonator."""
    r = F / np.maximum(fm, 50.0)
    q = np.maximum(bm, 25.0) / np.maximum(fm, 50.0)
    return q / np.sqrt((1.0 - r * r) ** 2 + (r * q) ** 2)


def _apply_vocal_reverb_tail(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep Mandarin diction dry and crisp while blooming a gentle hall tail into the outro."""
    n_f, n_t = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_t > 1 else 0.008

    tau_f = 0.14 + 0.30 / (1.0 + np.power(freqs / 1500.0, 1.8))
    alpha_f = np.exp(-dt / tau_f)
    in_gain = 1.0 - alpha_f

    dry_pow = vocal_dry * vocal_dry
    rev_pow = np.zeros_like(dry_pow)
    state = np.zeros(n_f, dtype=np.float64)
    for ti in range(n_t):
        state = alpha_f * state + in_gain * dry_pow[:, ti]
        rev_pow[:, ti] = state

    if n_f >= 3:
        diff = rev_pow.copy()
        diff[1:-1, :] = 0.20 * rev_pow[:-2, :] + 0.60 * rev_pow[1:-1, :] + 0.20 * rev_pow[2:, :]
        rev_pow = diff

    # Ultra-clean during singing (-38 dB), silky studio bloom on final tonic release (10.35-11.45 s)
    bloom = _smooth_step(times, 10.32, 10.52)
    tail_fade = 1.0 - _smooth_step(times, 11.15, 11.55)
    wet_t = 0.010 + 0.20 * bloom * tail_fade
    hp_rev = _highpass_safe(freqs, 210.0, order=3.0)
    rev_mag = np.sqrt(np.maximum(rev_pow, 0.0)) * (wet_t[None, :] * hp_rev[:, None])
    return np.hypot(vocal_dry, rev_mag)


def _paint_mandarin_vocals(
    F: np.ndarray,
    freqs: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
):
    """Paint soulful Mandarin City-Pop / R&B vocals for:
       Phrase 1 (1.40 - 5.60 s): 小 雨 慢 慢 落 下  [60, 62, 64, 62, 60, 57]
       Phrase 2 (6.20 - 10.40 s): 城 市 灯 火 闪 烁  [60, 62, 64, 67, 64, 57]
    """
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # ------------------------------------------------------------------
    # 1. Tone-Aware Melody Pitch Contour (MIDI)
    #    Every syllable's vowel nucleus is locked cleanly to its target MIDI
    #    note while preserving subtle, natural Mandarin lexical tone cues.
    # ------------------------------------------------------------------
    pitch_kf = [
        (0.000, 59.40),
        # 1) 小 xiǎo (1.40-2.10, T3, MIDI 60 = C4): subtle T3 dip -> core locked 60.0
        (1.400, 59.35),
        (1.485, 59.35),
        (1.560, 59.55),
        (1.620, 60.00),
        (2.050, 60.00),
        # 2) 雨 yǔ (2.10-2.80, T3, MIDI 62 = D4): subtle T3 dip -> core locked 62.0
        (2.095, 61.25),
        (2.140, 61.30),
        (2.220, 61.75),
        (2.260, 62.00),
        (2.750, 62.00),
        # 3) 慢 màn (2.80-3.50, T4, MIDI 64 = E4): crisp high start -> locked 64.0 -> T4 tail fall
        (2.795, 64.25),
        (2.870, 64.35),
        (2.945, 64.00),
        (3.310, 64.00),
        (3.400, 63.35),
        (3.470, 62.75),
        # 4) 慢 màn (3.50-4.20, T4, MIDI 62 = D4): crisp separation -> locked 62.0 -> T4 tail fall
        (3.500, 62.25),
        (3.575, 62.35),
        (3.645, 62.00),
        (4.010, 62.00),
        (4.100, 61.35),
        (4.170, 60.80),
        # 5) 落 luò (4.20-4.90, T4, MIDI 60 = C4): lateral /l/ -> locked 60.0 -> T4 release
        (4.195, 60.25),
        (4.270, 60.30),
        (4.335, 60.00),
        (4.715, 60.00),
        (4.805, 59.35),
        (4.870, 58.80),
        # 6) 下 xià (4.90-5.60, T4, MIDI 57 = A3): palatal /x/ -> locked 57.0 -> gentle T4 release
        (4.900, 57.30),
        (4.985, 57.30),
        (5.050, 57.00),
        (5.430, 57.00),
        (5.520, 56.55),
        (5.585, 56.20),
        # Interlude breath (5.60-6.20)
        (6.180, 58.90),
        # 7) 城 chéng (6.20-6.90, T2, MIDI 60 = C4): /ch/ -> gentle T2 rise -> locked 60.0
        (6.290, 58.95),
        (6.375, 59.65),
        (6.430, 60.00),
        (6.810, 60.00),
        (6.865, 60.15),
        # 8) 市 shì (6.90-7.60, T4, MIDI 62 = D4): /sh/ -> apical [ʅ] locked 62.0 -> T4 release
        (6.900, 62.30),
        (6.995, 62.35),
        (7.075, 62.00),
        (7.425, 62.00),
        (7.505, 61.35),
        (7.560, 60.85),
        # 9) 灯 dēng (7.60-8.30, T1, MIDI 64 = E4): /d/ -> rock-steady flat Tone 1 at 64.0
        (7.600, 64.00),
        (8.265, 64.00),
        # 10) 火 huǒ (8.30-9.00, T3, MIDI 67 = G4): /h/ -> subtle T3 dip -> climax locked 67.0
        (8.300, 66.30),
        (8.380, 66.30),
        (8.465, 66.65),
        (8.515, 67.00),
        (8.965, 67.00),
        # 11) 闪 shǎn (9.00-9.70, T3, MIDI 64 = E4): /sh/ -> subtle T3 dip -> core locked 64.0
        (9.000, 63.35),
        (9.095, 63.35),
        (9.180, 63.70),
        (9.225, 64.00),
        (9.670, 64.00),
        # 12) 烁 shuò (9.70-10.40, T4, MIDI 57 = A3): /sh/ -> soulful tonic A3 57.0 + gentle release
        (9.700, 57.30),
        (9.790, 57.30),
        (9.860, 57.00),
        (10.290, 57.00),
        (10.355, 56.55),
        (10.400, 56.25),
        (12.000, 56.25),
    ]
    f0_midi = _smooth_1d(_cosine_kf(times_s, pitch_kf), passes=1)

    # Expressive R&B vibrato (subtle on held vowels, soulful bloom on phrase endings 下/火/烁)
    vib_kf = [
        (0.000, 0.00),
        # 雨 yǔ
        (2.420, 0.00), (2.540, 0.16), (2.700, 0.14), (2.750, 0.00),
        # 落 luò
        (4.520, 0.00), (4.620, 0.16), (4.740, 0.12), (4.800, 0.00),
        # 下 xià (Phrase 1 tonic landing)
        (5.190, 0.00), (5.300, 0.24), (5.440, 0.22), (5.540, 0.08), (5.590, 0.00),
        # 火 huǒ (G4 climax)
        (8.660, 0.00), (8.770, 0.20), (8.910, 0.18), (8.965, 0.00),
        # 烁 shuò (Phrase 2 final tonic A3 with soulful R&B vibrato!)
        (9.980, 0.00), (10.090, 0.26), (10.220, 0.30), (10.330, 0.22), (10.400, 0.00),
        (12.000, 0.00),
    ]
    vib_depth = _cosine_kf(times_s, vib_kf)
    vib_phase = 2.0 * math.pi * 5.45 * times_s + 0.30 * np.sin(2.0 * math.pi * 0.55 * times_s)
    f0_hz = 440.0 * (2.0 ** ((f0_midi + vib_depth * np.sin(vib_phase) - 69.0) / 12.0))

    # ------------------------------------------------------------------
    # 2. Dynamic Mandarin Formant Trajectories (F1..F4, B1..B4, A1..A4)
    #    Narrow crisp bandwidths (B1: 58-68 Hz, B2: 78-96 Hz, B3: 105-120 Hz)
    # ------------------------------------------------------------------
    # Row: (t, F1, F2, F3, F4, B1, B2, B3, B4, A1, A2, A3, A4)
    formant_rows = [
        (0.000,  300, 2220, 2920, 3720,  60,  84, 110, 155, 0.96, 0.84, 0.52, 0.16),
        # 1) 小 xiǎo: /x/ -> /i/ (300/2220) -> /a/ (770/1260) -> /u/ (360/780)
        (1.485,  300, 2220, 2920, 3720,  58,  84, 110, 155, 0.96, 0.84, 0.52, 0.16),  # /i/
        (1.575,  320, 2180, 2880, 3700,  60,  86, 112, 155, 0.96, 0.84, 0.50, 0.15),
        (1.645,  770, 1260, 2580, 3600,  66,  88, 115, 155, 1.00, 0.84, 0.46, 0.14),  # /a/ arrived
        (1.835,  760, 1240, 2560, 3580,  66,  88, 115, 155, 1.00, 0.84, 0.46, 0.14),
        (1.915,  440,  860, 2400, 3520,  60,  82, 112, 155, 0.98, 0.82, 0.42, 0.13),  # gliding to /u/
        (2.045,  360,  780, 2360, 3500,  58,  80, 110, 155, 0.96, 0.80, 0.40, 0.13),  # /u/ offglide
        # 2) 雨 yǔ: distinct high front rounded /y/ (F1=285, F2=2020, F3=2380)
        (2.100,  285, 2035, 2390, 3580,  58,  80, 102, 155, 0.94, 0.84, 0.66, 0.16),  # /y/ tight F2/F3!
        (2.420,  285, 2020, 2380, 3580,  58,  80, 102, 155, 0.94, 0.84, 0.66, 0.16),
        (2.740,  290, 2005, 2370, 3560,  58,  82, 104, 155, 0.94, 0.82, 0.64, 0.15),
        # 3) 慢 màn #1: /m/ (250 murmur, bilabial locus) -> /a/ (780/1260/2580) -> /n/ coda
        (2.800,  265,  940, 2340, 3500,  58, 105, 130, 160, 0.90, 0.44, 0.26, 0.10),  # /m/ murmur
        (2.865,  340,  960, 2380, 3520,  60,  96, 124, 158, 0.94, 0.64, 0.34, 0.12),  # /m/ release
        (2.925,  780, 1260, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),  # /a/ open core
        (3.290,  775, 1270, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),
        (3.345,  450, 1620, 2520, 3560,  62,  94, 122, 158, 0.94, 0.72, 0.38, 0.12),  # alveolar /n/ glide
        (3.365,  265, 1620, 2360, 3500,  58, 110, 135, 162, 0.90, 0.40, 0.25, 0.10),  # /n/ coda
        (3.465,  260, 1580, 2340, 3500,  58, 110, 135, 162, 0.90, 0.40, 0.25, 0.10),
        # 4) 慢 màn #2: crisp separation -> /m/ -> /a/ (780/1260) -> /n/ coda
        (3.505,  265,  940, 2340, 3500,  58, 105, 130, 160, 0.90, 0.44, 0.26, 0.10),  # /m/ #2
        (3.570,  340,  960, 2380, 3520,  60,  96, 124, 158, 0.94, 0.64, 0.34, 0.12),
        (3.630,  780, 1260, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),  # /a/ core
        (3.995,  775, 1270, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),
        (4.045,  450, 1620, 2520, 3560,  62,  94, 122, 158, 0.94, 0.72, 0.38, 0.12),  # alveolar glide
        (4.065,  265, 1620, 2360, 3500,  58, 110, 135, 162, 0.90, 0.40, 0.25, 0.10),  # /n/ coda
        (4.165,  265, 1500, 2400, 3520,  58, 108, 132, 160, 0.90, 0.42, 0.26, 0.10),
        # 5) 落 luò: /l/ (330/1150/2680) -> /u/ (340/740) -> /o/ (520/920/2450)
        (4.200,  330, 1150, 2680, 3620,  62,  86, 115, 155, 0.92, 0.76, 0.50, 0.14),  # /l/
        (4.260,  330, 1140, 2670, 3620,  62,  86, 115, 155, 0.92, 0.76, 0.50, 0.14),
        (4.295,  340,  740, 2360, 3520,  58,  80, 112, 155, 0.96, 0.80, 0.42, 0.13),  # /u/ glide
        (4.380,  355,  760, 2380, 3520,  58,  82, 112, 155, 0.98, 0.82, 0.44, 0.13),
        (4.440,  520,  920, 2450, 3550,  62,  84, 114, 155, 1.00, 0.86, 0.46, 0.14),  # /o/ warm core
        (4.800,  520,  915, 2450, 3550,  62,  84, 114, 155, 1.00, 0.86, 0.46, 0.14),
        (4.865,  480,  890, 2440, 3540,  62,  84, 114, 155, 0.96, 0.82, 0.44, 0.13),
        # 6) 下 xià: /x/ -> /i/ (300/2220) -> /a/ (780/1280)
        (4.985,  300, 2220, 2920, 3720,  58,  84, 110, 155, 0.96, 0.84, 0.52, 0.16),  # /i/ glide
        (5.090,  325, 2170, 2870, 3700,  60,  86, 112, 155, 0.96, 0.84, 0.50, 0.15),
        (5.160,  780, 1280, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),  # /a/ core
        (5.580,  770, 1265, 2560, 3580,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),
        # 7) 城 chéng: /ch/ -> /ɤ/ (480/1180/2550) -> /ŋ/ coda
        (6.290,  440, 1340, 2220, 3540,  62,  86, 112, 155, 0.96, 0.82, 0.52, 0.14),  # retroflex onset
        (6.350,  480, 1180, 2550, 3580,  62,  86, 114, 155, 1.00, 0.86, 0.48, 0.14),  # /ɤ/ core
        (6.645,  480, 1170, 2540, 3580,  62,  86, 114, 155, 1.00, 0.86, 0.48, 0.14),
        (6.690,  265, 1140, 2280, 3500,  58, 112, 136, 162, 0.90, 0.40, 0.25, 0.10),  # /ŋ/ coda
        (6.860,  260, 1120, 2260, 3480,  58, 112, 136, 162, 0.90, 0.40, 0.25, 0.10),
        # 8) 市 shì: /sh/ -> retroflex apical vowel [ʅ] (F1=380, F2=1420, F3=2150)
        (6.990,  380, 1435, 2140, 3520,  60,  84, 106, 155, 0.98, 0.86, 0.72, 0.16),  # [ʅ] crisp!
        (7.280,  380, 1420, 2150, 3520,  60,  84, 106, 155, 0.98, 0.86, 0.72, 0.16),
        (7.555,  380, 1410, 2165, 3520,  60,  84, 106, 155, 0.96, 0.84, 0.68, 0.15),
        # 9) 灯 dēng: /d/ alveolar locus (1700 Hz) -> /ɤ/ (480/1180/2550) -> /ŋ/ coda
        (7.622,  350, 1700, 2680, 3620,  60,  86, 114, 155, 0.96, 0.84, 0.48, 0.14),  # /d/ alveolar locus!
        (7.685,  480, 1180, 2550, 3580,  62,  86, 114, 155, 1.00, 0.86, 0.48, 0.14),  # /ɤ/ core
        (8.040,  480, 1170, 2540, 3580,  62,  86, 114, 155, 1.00, 0.86, 0.48, 0.14),
        (8.080,  265, 1140, 2280, 3500,  58, 112, 136, 162, 0.90, 0.40, 0.25, 0.10),  # /ŋ/ coda
        (8.260,  260, 1120, 2260, 3480,  58, 112, 136, 162, 0.90, 0.40, 0.25, 0.10),
        # 10) 火 huǒ: /h/ -> /u/ (340/740) -> /o/ (530/920)
        (8.380,  340,  740, 2350, 3520,  58,  80, 112, 155, 0.96, 0.82, 0.44, 0.13),  # /u/ glide
        (8.485,  365,  765, 2375, 3520,  58,  82, 112, 155, 0.98, 0.84, 0.44, 0.13),
        (8.545,  530,  920, 2450, 3550,  62,  84, 114, 155, 1.00, 0.86, 0.46, 0.14),  # /o/ climax core
        (8.960,  525,  910, 2445, 3550,  62,  84, 114, 155, 1.00, 0.86, 0.46, 0.14),
        # 11) 闪 shǎn: /sh/ -> /a/ (780/1280) -> /n/ coda
        (9.095,  660, 1380, 2240, 3560,  64,  88, 112, 155, 0.98, 0.84, 0.50, 0.14),  # retroflex onset
        (9.155,  780, 1280, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),  # /a/ open core
        (9.500,  770, 1290, 2580, 3600,  66,  88, 115, 155, 1.00, 0.86, 0.48, 0.14),
        (9.545,  450, 1620, 2520, 3560,  62,  94, 122, 158, 0.94, 0.72, 0.38, 0.12),  # alveolar /n/ glide
        (9.565,  265, 1620, 2360, 3500,  58, 110, 135, 162, 0.90, 0.40, 0.25, 0.10),  # /n/ coda
        (9.665,  260, 1580, 2340, 3500,  58, 110, 135, 162, 0.90, 0.40, 0.25, 0.10),
        # 12) 烁 shuò: /sh/ -> /u/ (340/750) -> /o/ (520/920) tonic resolution
        (9.790,  340,  750, 2260, 3520,  58,  80, 110, 155, 0.96, 0.82, 0.44, 0.13),  # /u/ glide
        (9.895,  360,  775, 2360, 3520,  58,  82, 112, 155, 0.98, 0.84, 0.44, 0.13),
        (9.950,  520,  920, 2450, 3550,  62,  84, 114, 155, 1.00, 0.86, 0.46, 0.14),  # /o/ tonic core
        (10.390, 515,  905, 2440, 3540,  62,  84, 114, 155, 0.98, 0.84, 0.44, 0.14),
        (12.000, 515,  905, 2440, 3540,  62,  84, 114, 155, 0.98, 0.84, 0.44, 0.14),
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
    A1 = _smooth_1d(np.interp(times_s, ft, [r[9] for r in formant_rows]), passes=1)
    A2 = _smooth_1d(np.interp(times_s, ft, [r[10] for r in formant_rows]), passes=1)
    A3 = _smooth_1d(np.interp(times_s, ft, [r[11] for r in formant_rows]), passes=1)
    A4 = _smooth_1d(np.interp(times_s, ft, [r[12] for r in formant_rows]), passes=1)

    # ------------------------------------------------------------------
    # 3. Voicing, Nasality, and Laterality Articulation Envelopes
    # ------------------------------------------------------------------
    voiced_kf = [
        (0.000, 0.00),
        # 1) 小 xiǎo (/x/ unvoiced 1.400-1.485 -> voiced 1.485-2.060)
        (1.475, 0.00),
        (1.500, 0.88),
        (1.640, 1.00),
        (1.940, 0.90),
        (2.045, 0.56),
        (2.075, 0.03),  # clean syllable boundary before 雨
        # 2) 雨 yǔ (voiced 2.105-2.755)
        (2.100, 0.03),
        (2.130, 0.94),
        (2.420, 0.98),
        (2.700, 0.86),
        (2.765, 0.14),  # crisp boundary before 慢 /m/
        # 3) 慢 màn #1 (/m/ 2.800-2.865 -> /a/ 2.870-3.345 -> /n/ 3.355-3.465)
        (2.795, 0.72),  # /m/ murmur onset
        (2.855, 0.76),
        (2.895, 0.98),  # /a/ burst open
        (3.260, 0.98),
        (3.350, 0.82),  # /n/ coda
        (3.445, 0.58),
        (3.470, 0.02),  # 30 ms CRISP syllable separation between 慢 and 慢!
        # 4) 慢 màn #2 (/m/ 3.505-3.570 -> /a/ 3.575-4.045 -> /n/ 4.055-4.165)
        (3.500, 0.02),
        (3.515, 0.72),  # second /m/ murmur
        (3.565, 0.76),
        (3.600, 0.98),  # /a/
        (3.960, 0.96),
        (4.055, 0.80),  # /n/ coda
        (4.150, 0.54),
        (4.180, 0.10),  # crisp boundary before 落 /l/
        # 5) 落 luò (/l/ 4.200-4.260 -> /u/ -> /o/ 4.270-4.865)
        (4.205, 0.76),  # /l/
        (4.258, 0.80),
        (4.310, 0.96),  # /u/ -> /o/
        (4.560, 1.00),
        (4.800, 0.84),
        (4.865, 0.00),  # 35 ms silence before 下 /x/
        # 6) 下 xià (/x/ unvoiced 4.900-4.985 -> /i/ -> /a/ 4.985-5.580)
        (4.975, 0.00),
        (5.000, 0.90),
        (5.170, 1.00),
        (5.440, 0.94),
        (5.550, 0.56),
        (5.595, 0.00),  # clean end of Phrase 1
        # Mid-phrase instrumental breath (5.60-6.20) + 7) 城 /ch/ unvoiced (6.200-6.292)
        (6.282, 0.00),
        (6.305, 0.94),  # /ɤ/
        (6.620, 0.98),
        (6.685, 0.82),  # /ŋ/ coda
        (6.825, 0.56),
        (6.865, 0.00),  # 35 ms silence before 市 /sh/
        # 8) 市 shì (/sh/ unvoiced 6.900-6.990 -> apical [ʅ] 6.995-7.555)
        (6.982, 0.00),
        (7.008, 0.95),
        (7.320, 0.96),
        (7.500, 0.72),
        (7.558, 0.00),  # 42 ms silent stop closure before 灯 /d/!
        # 9) 灯 dēng (/d/ burst 7.600-7.624 -> immediate voiced /ɤ/ -> /ŋ/)
        (7.615, 0.00),
        (7.632, 0.96),  # sharp unaspirated /d/ vowel onset!
        (7.980, 0.98),
        (8.075, 0.82),  # /ŋ/ coda
        (8.220, 0.58),
        (8.265, 0.00),  # 35 ms silence before 火 /h/
        # 10) 火 huǒ (/h/ unvoiced 8.300-8.375 -> /u/ -> /o/ 8.380-8.960)
        (8.368, 0.00),
        (8.392, 0.92),
        (8.560, 1.00),  # G4 melodic peak!
        (8.880, 0.94),
        (8.962, 0.00),  # 38 ms silence before 闪 /sh/
        # 11) 闪 shǎn (/sh/ unvoiced 9.000-9.090 -> /a/ -> /n/ 9.095-9.665)
        (9.082, 0.00),
        (9.108, 0.96),
        (9.460, 0.98),
        (9.555, 0.82),  # /n/ coda
        (9.640, 0.56),
        (9.670, 0.00),  # 30 ms silence before 烁 /sh/
        # 12) 烁 shuò (/sh/ unvoiced 9.700-9.785 -> /u/ -> /o/ 9.790-10.395)
        (9.778, 0.00),
        (9.802, 0.92),
        (9.960, 1.00),  # soulful tonic A3 landing!
        (10.250, 0.94),
        (10.355, 0.52),
        (10.405, 0.00),
        (12.000, 0.00),
    ]
    voiced_amp = _smooth_1d(_cosine_kf(times_s, voiced_kf), passes=1)
    voiced_amp *= 1.0 + 0.04 * (vib_depth / 0.30) * np.sin(vib_phase + 0.35)

    nasal_kf = [
        (0.000, 0.0),
        (2.775, 0.0), (2.798, 1.0), (2.860, 1.0), (2.885, 0.0),  # 慢 #1 /m/
        (3.335, 0.0), (3.360, 1.0), (3.465, 1.0), (3.485, 0.0),  # 慢 #1 /n/
        (3.495, 0.0), (3.512, 1.0), (3.565, 1.0), (3.590, 0.0),  # 慢 #2 /m/
        (4.040, 0.0), (4.065, 1.0), (4.165, 1.0), (4.185, 0.0),  # 慢 #2 /n/
        (6.660, 0.0), (6.688, 1.0), (6.860, 1.0), (6.880, 0.0),  # 城 /ŋ/
        (8.055, 0.0), (8.080, 1.0), (8.260, 1.0), (8.280, 0.0),  # 灯 /ŋ/
        (9.540, 0.0), (9.565, 1.0), (9.665, 1.0), (9.685, 0.0),  # 闪 /n/
        (12.000, 0.0),
    ]
    nasality = _cosine_kf(times_s, nasal_kf)

    lat_kf = [
        (0.000, 0.0),
        (4.185, 0.0), (4.205, 1.0), (4.260, 1.0), (4.290, 0.0),  # 落 /l/
        (12.000, 0.0),
    ]
    laterality = _cosine_kf(times_s, lat_kf)

    # ------------------------------------------------------------------
    # 4. Glottal Harmonics x Narrowband Formants (with strong F0/2F0/3F0)
    # ------------------------------------------------------------------
    vocal_voiced = np.zeros((n_f, n_t), dtype=np.float64)
    idx = np.where(voiced_amp > 1e-4)[0]

    if idx.size > 0:
        f0_v = f0_hz[idx][None, :]
        nas_v = nasality[idx][None, :]
        lat_v = laterality[idx][None, :]

        # Crisp STFT-matched harmonic comb (Hann n_fft=1024 resolution)
        harm_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        f0_low_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        f0_bar_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        for k in range(1, 28):
            fk = k * f0_v
            if float(np.min(fk)) > 6000.0:
                break
            sig = 13.4 + 0.11 * (k - 1)
            g = np.exp(-0.5 * ((F - fk) / sig) ** 2)
            harm_comb += g
            if k == 1:
                f0_bar_comb = np.exp(-0.5 * ((F - fk) / 17.5) ** 2)
                f0_low_comb += 0.56 * g
            elif k == 2:
                f0_low_comb += 0.36 * g
            elif k == 3:
                f0_low_comb += 0.22 * g

        # Narrowband Lorentzian formant filters (BW ~ 60-115 Hz)
        P1 = _lorentz_resonator(F, F1[idx][None, :], 1.08 * B1[idx][None, :])
        P2 = _lorentz_resonator(F, F2[idx][None, :], 1.06 * B2[idx][None, :])
        P3 = _lorentz_resonator(F, F3[idx][None, :], 1.04 * B3[idx][None, :])
        P4 = _lorentz_resonator(F, F4[idx][None, :], B4[idx][None, :])

        # Sharp inter-formant valley carve between F1 and F2 for effortless vowel separation
        f12_mid = 0.5 * (F1[idx][None, :] + F2[idx][None, :])
        f12_gap = np.maximum(F2[idx][None, :] - F1[idx][None, :], 260.0)
        valley_carve = 1.0 - 0.58 * np.exp(-0.5 * ((F - f12_mid) / (0.16 * f12_gap)) ** 2)

        H_formants = np.sqrt(
            (A1[idx][None, :] * P1) ** 2
            + (A2[idx][None, :] * P2) ** 2
            + (A3[idx][None, :] * P3) ** 2
            + (A4[idx][None, :] * P4) ** 2
        ) * valley_carve

        # Strong fundamental + 2F0/3F0 anchor so pYIN tracks every syllable (incl. A3=220 Hz) cleanly
        f0_floor = (
            0.54 * np.exp(-0.5 * ((F - f0_v) / 38.0) ** 2)
            + 0.34 * np.exp(-0.5 * ((F - 2.0 * f0_v) / 42.0) ** 2)
            + 0.22 * np.exp(-0.5 * ((F - 3.0 * f0_v) / 48.0) ** 2)
        )

        # Warm soulful presence around 2.85 kHz + clean vocal spectral tilt above 3.6 kHz
        presence = 1.0 + 0.42 * np.exp(-0.5 * ((F - 2850.0) / 380.0) ** 2)
        tilt_hi = (3500.0 / np.maximum(F, 3500.0)) ** 2.1
        top_cut = _lowpass_safe(F, 4250.0, order=6.0) * _highpass_safe(F, 140.0, order=4.0)
        vocal_tilt = presence * tilt_hi * top_cut

        H_oral = np.maximum(H_formants, f0_floor) * vocal_tilt

        # Lateral /l/ anti-resonance notch around 1850 Hz
        lat_notch = 1.0 - 0.80 * lat_v * np.exp(-0.5 * ((F - 1850.0) / 250.0) ** 2)
        H_oral = H_oral * lat_notch

        # Authentic nasal murmur (/m/, /n/, /ŋ/): bold 250 Hz band + deep -20 dB antiformant 800-1900 Hz
        n1_freq = np.clip(f0_v, 220.0, 320.0)
        N1 = _lorentz_resonator(F, n1_freq, np.full((1, idx.size), 72.0))
        N3 = _lorentz_resonator(F, np.full((1, idx.size), 2320.0), np.full((1, idx.size), 145.0))
        nas_lp = 0.08 + 0.92 * _lowpass_safe(F, 490.0, order=4.5)
        nas_zero = 1.0 - 0.90 * np.exp(-0.5 * ((F - 1320.0) / 470.0) ** 2)
        H_nasal = (
            np.sqrt((0.84 * N1) ** 2 + (0.14 * N3) ** 2)
            * nas_lp
            * nas_zero
            * _lowpass_safe(F, 2800.0, order=5.0)
            * _highpass_safe(F, 145.0, order=4.0)
        )

        oral_raw = np.hypot(harm_comb * H_oral, 0.42 * f0_low_comb * _lowpass_safe(F, 1100.0, order=4.0))
        full_peak = np.full(n_t, 0.38, dtype=np.float64)
        full_peak[idx] = np.maximum(np.max(oral_raw, axis=0), 0.38)
        full_peak = _smooth_1d(full_peak, passes=4)
        oral_spec = oral_raw / (full_peak[idx][None, :] ** 0.62)
        om = float(np.max(oral_spec))
        if om > 0.0:
            oral_spec /= om

        nasal_spec = np.maximum(
            harm_comb * H_nasal,
            0.66 * f0_bar_comb * _lowpass_safe(F, 360.0, order=4.5),
        )
        voiced_core = (1.0 - nas_v) * oral_spec + nas_v * nasal_spec

        # Subtle silky breathiness in vocal formant region + apical sheen on 市 [ʅ]
        breath_tex = _make_rayleigh_speckle(rng, n_f, idx.size, t_passes=1, f_passes=1, contrast=0.44)
        breath_band = _highpass_safe(F, 1500.0, order=3.0) * _lowpass_safe(F, 4000.0, order=4.5)
        aspiration = 0.009 * H_oral * breath_band * breath_tex * (1.0 - nas_v)

        # Gentle apical retroflex buzz on 市 [ʅ] (6.995-7.40 s)
        shi_apical_t = _window_cos(times_s[idx], 6.995, 7.420, fade_in=0.015, fade_out=0.080)
        shi_band = (
            _highpass_safe(F, 2150.0, order=5.0)
            * _lowpass_safe(F, 4150.0, order=5.0)
            * np.exp(-0.5 * ((F - 2950.0) / 560.0) ** 2)
        )
        apical_fric = 0.032 * shi_band * shi_apical_t[None, :] * breath_tex

        amp_v = voiced_amp[idx][None, :]
        vocal_voiced[:, idx] = np.hypot(voiced_core * amp_v, np.hypot(aspiration * amp_v, apical_fric))

    # ------------------------------------------------------------------
    # 5. Crisp Mandarin Initial Consonants (Correlated Rayleigh Speckle!)
    #    - Palatal /x/ (小, 下): 3.2 - 6.0 kHz, peak 4.4 kHz (85 ms)
    #    - Retroflex Affricate /ch/ (城): burst + aspirated 2.2 - 4.3 kHz, peak 3.0 kHz (90 ms)
    #    - Retroflex /sh/ (市, 闪, 烁): 2.2 - 4.2 kHz, peak 3.0 kHz (85-90 ms)
    #    - Unaspirated Alveolar Stop /d/ (灯): crisp 22 ms burst 2.8 - 4.6 kHz
    #    - Velar Fricative /h/ (火): breathy 1.3 - 3.6 kHz, peak 2.15 kHz (75 ms)
    # ------------------------------------------------------------------
    vocal_cons = np.zeros((n_f, n_t), dtype=np.float64)
    fric_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.48)
    burst_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=0, f_passes=1, contrast=0.52)

    # Palatal /x/ [ɕ]: high centroid 4.4 kHz inside 3.2 - 6.0 kHz
    x_shape = (
        _highpass_safe(F, 3200.0, order=9.0)
        * _smooth_step(F, 2700.0, 3250.0)
        * _lowpass_safe(F, 6100.0, order=6.0)
        * (0.30 + 0.70 * np.exp(-0.5 * ((F - 4400.0) / 760.0) ** 2))
    )
    x_shape /= max(float(np.max(x_shape)), 1e-6)

    # Retroflex /sh/ [ʂ]: lower centroid 3.0 kHz inside 2.2 - 4.2 kHz
    sh_shape = (
        _highpass_safe(F, 2150.0, order=8.0)
        * _smooth_step(F, 1800.0, 2200.0)
        * _lowpass_safe(F, 4350.0, order=6.5)
        * (0.28 + 0.72 * np.exp(-0.5 * ((F - 3000.0) / 560.0) ** 2))
    )
    sh_shape /= max(float(np.max(sh_shape)), 1e-6)

    # Lip-rounded retroflex /sh/ before /u/ (烁 shuò): slightly lower peak 2.85 kHz
    sh_round_shape = (
        _highpass_safe(F, 2050.0, order=8.0)
        * _smooth_step(F, 1750.0, 2120.0)
        * _lowpass_safe(F, 4200.0, order=6.5)
        * (0.28 + 0.72 * np.exp(-0.5 * ((F - 2850.0) / 540.0) ** 2))
    )
    sh_round_shape /= max(float(np.max(sh_round_shape)), 1e-6)

    # Retroflex affricate /ch/ [tʂʰ]: sharp burst + strongly aspirated 2.2 - 4.3 kHz + breathy tail
    ch_burst_shape = (
        _highpass_safe(F, 2000.0, order=6.5)
        * _lowpass_safe(F, 4800.0, order=5.5)
        * (0.35 + 0.65 * np.exp(-0.5 * ((F - 3100.0) / 720.0) ** 2))
    )
    ch_burst_shape /= max(float(np.max(ch_burst_shape)), 1e-6)

    ch_asp_shape = (
        _highpass_safe(F, 1450.0, order=4.5)
        * _lowpass_safe(F, 4400.0, order=5.5)
        * (0.35 + 0.65 * np.exp(-0.5 * ((F - 2950.0) / 680.0) ** 2))
    )
    ch_asp_shape /= max(float(np.max(ch_asp_shape)), 1e-6)

    # Unaspirated alveolar stop /d/: crisp 22 ms burst in 2.8 - 4.6 kHz
    d_burst_shape = (
        _highpass_safe(F, 2650.0, order=7.5)
        * _smooth_step(F, 2200.0, 2750.0)
        * _lowpass_safe(F, 4850.0, order=5.5)
        * (0.32 + 0.68 * np.exp(-0.5 * ((F - 3650.0) / 640.0) ** 2))
    )
    d_burst_shape /= max(float(np.max(d_burst_shape)), 1e-6)

    # Velar breathy fricative /h/ (火 huǒ): 1.3 - 3.6 kHz, peak 2.15 kHz + warm cavity body
    h_shape = (
        _highpass_safe(F, 1200.0, order=4.5)
        * _lowpass_safe(F, 3750.0, order=5.0)
        * (0.30 + 0.70 * np.exp(-0.5 * ((F - 2150.0) / 680.0) ** 2))
    )
    h_shape /= max(float(np.max(h_shape)), 1e-6)

    cons_mask = np.zeros(n_t, dtype=np.float64)

    def _add_cons(shape_f, t0, t1, amp, tex, fi=0.015, fo=0.015, gauss_sig_frac=0.34):
        nonlocal vocal_cons, cons_mask
        tc = 0.5 * (t0 + t1)
        sig_t = gauss_sig_frac * max(t1 - t0, 1e-4)
        env = np.exp(-0.5 * ((times_s - tc) / sig_t) ** 2) * _window_cos(
            times_s, t0, t1, fade_in=fi, fade_out=fo
        )
        em = float(np.max(env))
        if em > 1e-8:
            env = env / em
        patch = amp * shape_f * env[None, :] * tex
        vocal_cons = np.hypot(vocal_cons, patch)
        cons_mask = np.maximum(cons_mask, env)

    # 1) 小 /x/ (1.400 - 1.485 s, 85 ms)
    _add_cons(x_shape, 1.400, 1.485, 0.165, fric_tex, fi=0.014, fo=0.014)
    # 6) 下 /x/ (4.900 - 4.985 s, 85 ms)
    _add_cons(x_shape, 4.900, 4.985, 0.168, fric_tex, fi=0.014, fo=0.014)
    # 7) 城 /ch/: crisp burst (6.200 - 6.222 s) + aspirated retroflex frication (6.215 - 6.292 s)
    _add_cons(ch_burst_shape, 6.200, 6.224, 0.175, burst_tex, fi=0.005, fo=0.008, gauss_sig_frac=0.42)
    _add_cons(ch_asp_shape, 6.214, 6.292, 0.155, fric_tex, fi=0.010, fo=0.014, gauss_sig_frac=0.38)
    # 8) 市 /sh/ (6.900 - 6.990 s, 90 ms)
    _add_cons(sh_shape, 6.900, 6.990, 0.165, fric_tex, fi=0.016, fo=0.014)
    # 9) 灯 /d/: crisp unaspirated 22 ms alveolar burst (7.600 - 7.624 s) after 40 ms closure!
    _add_cons(d_burst_shape, 7.600, 7.624, 0.155, burst_tex, fi=0.005, fo=0.008, gauss_sig_frac=0.45)
    # Also keep closure window clean for drums/hi-hats
    cons_mask = np.maximum(cons_mask, _window_cos(times_s, 7.555, 7.630, fade_in=0.010, fade_out=0.010))
    # 10) 火 /h/ (8.300 - 8.375 s, 75 ms)
    _add_cons(h_shape, 8.300, 8.375, 0.115, fric_tex, fi=0.014, fo=0.014)
    # 11) 闪 /sh/ (9.000 - 9.090 s, 90 ms)
    _add_cons(sh_shape, 9.000, 9.090, 0.165, fric_tex, fi=0.016, fo=0.014)
    # 12) 烁 /sh/ (9.700 - 9.785 s, 85 ms, rounded)
    _add_cons(sh_round_shape, 9.700, 9.785, 0.162, fric_tex, fi=0.016, fo=0.014)

    # Combine voiced and consonant layers incoherently, then apply subtle outro studio bloom
    vocal_dry = np.hypot(vocal_voiced, vocal_cons)
    vocal_mag = _apply_vocal_reverb_tail(vocal_dry, freqs, times_s)

    # Vocal presence mask for dynamic mid-band pocket ducking (1.40-5.60 s & 6.20-10.40 s)
    vocal_presence = np.maximum(
        _window_cos(times_s, 1.35, 5.63, fade_in=0.06, fade_out=0.06),
        _window_cos(times_s, 6.16, 10.43, fade_in=0.06, fade_out=0.08),
    )

    return vocal_mag, vocal_presence, cons_mask


def _paint_citypop_bass(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint bouncy punchy City-Pop / Neo-Soul synth bass locked tightly to 96 BPM
    (beat = 0.625 s) across A1-D2-G1-E1 with strong octave body for clear A minor key."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    bass_mag = np.zeros((n_f, n_t), dtype=np.float64)
    beat = 0.625

    # (beat_idx, dur_s, midi_root, velocity, sub_ratio)
    # Root MIDI in 38..48 (D2..C3), paired with A1/G1/E1 sub so A-C-E and D-F-A sit richly in 65-350 Hz!
    bass_events = [
        # Bar 1 (0.000 - 2.500 s, Am9): bold A minor tonic anchor!
        (0.0, 0.48, 45, 1.05, 0.68),  # A2 (110 Hz) + A1 sub (55 Hz)
        (1.0, 0.44, 45, 0.94, 0.58),  # A2 bouncy pulse
        (2.0, 0.48, 45, 1.02, 0.68),  # A2
        (3.0, 0.44, 48, 0.90, 0.42),  # C3 (minor 3rd!)
        # Bar 2 (2.500 - 5.000 s, Dm9 -> G13 -> Am9)
        (4.0, 0.48, 38, 1.00, 0.30),  # D2 (73.4 Hz) Dm9
        (5.0, 0.46, 41, 0.98, 0.25),  # F2 (87.3 Hz, strong minor 6th for A minor!)
        (6.0, 0.46, 43, 0.84, 0.48),  # G2 (98.0 Hz) + G1 sub (49 Hz) G13
        (7.0, 0.46, 45, 0.98, 0.62),  # A2 tonic pickup
        # Bar 3 (5.000 - 7.500 s, Am9 -> E7 mid-fill -> Am9)
        (8.0, 0.48, 45, 1.02, 0.68),  # A2 under 下
        (9.0, 0.48, 40, 0.96, 0.48),  # E2 (82.4 Hz) + E1 sub E7 turnaround!
        (10.0, 0.48, 45, 1.04, 0.68), # A2 Phrase 2 downbeat
        (11.0, 0.44, 48, 0.90, 0.42), # C3
        # Bar 4 (7.500 - 10.000 s, Dm9 -> F/G13 -> E7 -> Am9)
        (12.0, 0.48, 41, 0.98, 0.25), # F2/Dm9 bass (reinforces F in A minor!)
        (13.0, 0.46, 43, 0.84, 0.48), # G2 G13
        (14.0, 0.48, 40, 0.94, 0.48), # E2 E7 dominant!
        (15.0, 0.48, 45, 1.04, 0.68), # A2 Am9 tonic!
        # Outro (10.000 - 12.000 s, Am9 resolution)
        (16.0, 0.48, 45, 1.02, 0.68), # A2 beat 1
        (17.0, 1.25, 45, 1.06, 0.72), # A2 warm sustained tonic fade
    ]

    # Synth-bass harmonic envelope: bold 1f & 2f (exact octave chroma!) + punchy 3f/4f
    harm_weights = [1.00, 0.72, 0.22, 0.14]

    for b_idx, dur, midi, vel, sub_r in bass_events:
        t0 = b_idx * beat
        t1 = min(t0 + dur + 0.08, times_s[-1])
        idx = np.where((times_s >= t0) & (times_s <= t1))[0]
        if idx.size == 0:
            continue

        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        # Subtle punchy pitch drop on synth bass attack
        f_inst = f0 * (1.0 + 0.012 * np.exp(-dt / 0.018))
        atk = _smooth_step(dt, 0.0, 0.009)
        rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.015, t0 + dur + 0.070)
        tau_base = 0.88 if dur > 0.75 else 0.36

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        # Warm sub-octave fundamental (A1=55 Hz, G1=49 Hz, E1=41.2 Hz)
        f_sub = 0.5 * f_inst
        if f0 >= 78.0:
            env_sub = atk * np.exp(-dt / (1.15 * tau_base)) * rel
            sub_g = np.exp(-0.5 * ((F - f_sub[None, :]) / 11.5) ** 2) * _highpass_safe(F, 34.0, order=4.0)
            note_spec = np.hypot(note_spec, (sub_r * env_sub[None, :]) * sub_g)

        for k, w in enumerate(harm_weights, start=1):
            fk = k * f_inst[None, :]
            tau_k = tau_base / (1.0 + 0.65 * (k - 1))
            env_k = atk * np.exp(-dt / tau_k) * rel
            sig = 10.6 + 0.40 * (k - 1)
            note_spec = np.hypot(note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2))

        # Punchy City-Pop synth bass filter pop transient (120-520 Hz, 16 ms) locked to 96 BPM!
        pop_env = _smooth_step(dt, 0.0, 0.005) * np.exp(-dt / 0.015)
        pop_f = _highpass_safe(F, 110.0, order=3.0) * _lowpass_safe(F, 520.0, order=3.0)
        note_spec = np.hypot(note_spec, (0.15 * pop_env[None, :]) * pop_f)

        pocket_gain = 0.72 - 0.10 * vocal_presence[idx]
        bass_mag[:, idx] = np.hypot(bass_mag[:, idx], vel * pocket_gain[None, :] * note_spec)

    # Keep vocal formant band cleanly unmasked above 520 Hz during singing
    bass_pocket = 1.0 - vocal_presence[None, :] * 0.72 * _smooth_step(F, 460.0, 680.0)
    return bass_mag * bass_pocket


def _paint_rhodes(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint lush Rhodes electric piano chords (Am9 - Dm9 - G13 - E7 - Am9)
    with warm sine-like 1f/2f/3f harmonics, bell-tine attack pings (4x-5.4x),
    and deep ~13.5 dB vocal-pocket ducking in 600-3500 Hz."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    rhodes_raw = np.zeros((n_f, n_t), dtype=np.float64)
    beat = 0.625

    # Distinct lush Neo-Soul / City-Pop voicings strongly reinforcing A minor (A-C-E, D-F-A, E)
    AM9_INTRO = [45, 57, 60, 64, 67, 71]      # A2, A3, C4, E4, G4, B4
    AM9_COMP  = [45, 57, 60, 64, 67, 71]      # A2, A3, C4, E4, G4, B4 (warm tonic anchor!)
    DM9_COMP  = [50, 53, 57, 60, 65]          # D3, F3, A3, C4, F4 (rich subdominant D-F-A!)
    G13_COMP  = [43, 53, 59, 64]              # G2, F3, B3, E4 (smooth G13 shell)
    E7_COMP   = [52, 56, 59, 62, 64]          # E3, G#3, B3, D4, E4 (dominant E7)
    AM9_OUTRO = [45, 57, 60, 64, 67, 71, 69]  # + A4 warm tonic resolution!

    # (beat_pos, dur_s, chord_midis, roll_step_s, vel, tine_amt) — locked cleanly to 96 BPM grid!
    chords = [
        # Bar 1 (Intro + 小/雨): Am9
        (0.00, 0.56, AM9_INTRO, 0.016, 1.00, 0.92),
        (1.00, 0.48, AM9_COMP,  0.012, 0.88, 0.65),
        (2.00, 0.50, AM9_COMP,  0.012, 0.86, 0.55),
        (3.00, 0.44, AM9_COMP,  0.012, 0.78, 0.35),
        # Bar 2 (雨/慢/慢/落): Dm9 -> G13 -> Am9
        (4.00, 0.52, DM9_COMP,  0.013, 0.90, 0.48),
        (5.00, 0.48, DM9_COMP,  0.013, 0.86, 0.42),
        (6.00, 0.46, G13_COMP,  0.013, 0.74, 0.38),
        (7.00, 0.48, AM9_COMP,  0.013, 0.86, 0.42),
        # Bar 3 (下 + Mid-Fill E7 + 城/市 Am9)
        (8.00, 0.48, AM9_COMP,  0.013, 0.88, 0.45),
        (9.00, 0.52, E7_COMP,   0.015, 0.94, 0.85),  # crisp E7 mid-fill turnaround!
        (10.00, 0.50, AM9_COMP, 0.013, 0.86, 0.45),
        (11.00, 0.46, AM9_COMP, 0.013, 0.80, 0.36),
        # Bar 4 (灯 Dm9 -> 火 G13 -> 闪 E7 -> 烁 Am9)
        (12.00, 0.50, DM9_COMP, 0.013, 0.88, 0.45),
        (13.00, 0.46, G13_COMP, 0.013, 0.74, 0.38),
        (14.00, 0.48, E7_COMP,  0.013, 0.84, 0.48),
        (15.00, 0.52, AM9_COMP, 0.013, 0.90, 0.45),
        # Outro (10.00 - 11.95 s): Lush rolled Am9 tonic resolution!
        (16.00, 0.50, AM9_COMP,  0.014, 0.92, 0.68),
        (17.00, 1.35, AM9_OUTRO, 0.024, 1.05, 0.95),
    ]

    harm_weights = [1.00, 0.28, 0.09, 0.03]
    tremolo = 1.0 + 0.09 * np.sin(2.0 * math.pi * 3.2 * times_s)

    for b_pos, dur, midi_list, roll_step, vel, tine_amt in chords:
        t_chord = b_pos * beat
        for i_note, midi in enumerate(midi_list):
            t0 = t_chord + i_note * roll_step
            t1 = min(t0 + dur + 0.10, times_s[-1])
            idx = np.where((times_s >= t0) & (times_s <= t1))[0]
            if idx.size == 0:
                continue

            dt = times_s[idx] - t0
            f0 = _midi_to_hz(midi)
            atk = _smooth_step(dt, 0.0, 0.011)
            rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.025, t0 + dur + 0.090)
            tau_body = 1.05 if dur > 0.95 else 0.32

            # Strongly favor A minor pillars (A tonic, C minor-3rd, F minor-6th, D subdominant)
            pc = midi % 12
            if pc == 9:      # A
                note_bal = 1.32
            elif pc == 5:    # F
                note_bal = 1.24
            elif pc == 0:    # C
                note_bal = 1.10
            elif pc == 2:    # D
                note_bal = 1.00
            elif pc == 4:    # E
                note_bal = 0.86
            else:            # G, G#, B
                note_bal = 0.80

            note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
            for k, w in enumerate(harm_weights, start=1):
                fk = k * f0
                if fk > 4200.0:
                    break
                tau_k = tau_body / (1.0 + 0.90 * (k - 1))
                env_k = atk * np.exp(-dt / tau_k) * rel * tremolo[idx]
                sig = 11.0 + 0.35 * (k - 1)
                note_spec = np.hypot(
                    note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)
                )

            # Classic Rhodes electric-bell tine ping (4.0x and 5.4x fundamental, fast 38 ms ping!)
            if tine_amt > 0.0:
                tine_env = tine_amt * _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / 0.038) * rel
                for mult, tw in [(4.00, 0.060), (5.42, 0.034)]:
                    ft = f0 * mult
                    if 900.0 <= ft <= 3800.0:
                        note_spec = np.hypot(
                            note_spec, (tw * tine_env[None, :]) * np.exp(-0.5 * ((F - ft) / 16.5) ** 2)
                        )

            gain = 0.42 * vel * note_bal
            rhodes_raw[:, idx] = np.hypot(rhodes_raw[:, idx], gain * note_spec)

    # Vocal-pocket ducking: ~13.8 dB cut in 600-3500 Hz during singing so vocal formants shine (+8 to +12 dB)!
    mid_pocket = _smooth_step(F, 540.0, 700.0) * (1.0 - _smooth_step(F, 3300.0, 3800.0))
    low_mid = _smooth_step(F, 360.0, 500.0) * (1.0 - _smooth_step(F, 540.0, 700.0))
    duck_db = (
        -13.8 * vocal_presence[None, :] * mid_pocket
        - 6.5 * vocal_presence[None, :] * low_mid
        - 3.0 * vocal_presence[None, :] * np.maximum(1.0 - mid_pocket - low_mid, 0.0)
    )
    intro_outro_tame = 1.0 - 0.14 * (1.0 - vocal_presence[None, :]) * mid_pocket
    return rhodes_raw * (10.0 ** (duck_db / 20.0)) * intro_outro_tame


def _paint_neon_chime(
    F: np.ndarray,
    times_s: np.ndarray,
) -> np.ndarray:
    """Paint dreamy retro City-Pop neon bell-chime arpeggio motif strictly in
    Intro (0.00 - 1.35 s) and Outro (10.45 - 11.90 s) in A minor."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    chime_mag = np.zeros((n_f, n_t), dtype=np.float64)

    # Intro rising raindrop arpeggio (A4 - C5 - E5 - A5) & Outro resolving fade (E5 - C5 - A4 - A5)
    # (t_start, dur_s, midi, vel)
    chime_notes = [
        # Intro (0.00 - 1.35 s): delicate neon raindrop motif aligned to 96 BPM
        (0.000, 0.46, 69, 0.90),  # A4 (440 Hz)
        (0.312, 0.44, 72, 0.84),  # C5 (523 Hz)
        (0.625, 0.46, 76, 0.78),  # E5 (659 Hz)
        (0.938, 0.36, 81, 0.82),  # A5 (880 Hz)
        (1.095, 0.25, 72, 0.70),  # C5 -> tapers cleanly by 1.35 s!
        # Outro (10.45 - 11.90 s): dreamy resolving sparkle fade
        (10.625, 0.65, 76, 0.78), # E5
        (10.938, 0.65, 72, 0.80), # C5
        (11.250, 0.65, 69, 0.92), # A4 tonic sparkle
        (11.400, 0.50, 81, 0.74), # A5 delicate high shimmer
    ]

    for t0, dur, midi, vel in chime_notes:
        t1 = min(t0 + dur, times_s[-1])
        idx = np.where((times_s >= t0) & (times_s <= t1))[0]
        if idx.size == 0:
            continue
        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        atk = _smooth_step(dt, 0.0, 0.009)
        rel = 1.0 - _smooth_step(times_s[idx], t1 - 0.060, t1)

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        # Dreamy DX7 glassy bell ratios: 1f, 2f, 3f + fast sparkle 4.18f
        for mult, w, tau in [(1.0, 1.00, 0.34), (2.0, 0.28, 0.19), (3.0, 0.11, 0.11), (4.18, 0.06, 0.042)]:
            fk = mult * f0
            if fk > 6400.0:
                continue
            env_k = atk * np.exp(-dt / tau) * rel
            sig = 11.5 + 0.6 * mult
            note_spec = np.hypot(note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2))

        chime_mag[:, idx] = np.hypot(chime_mag[:, idx], 0.24 * vel * note_spec)

    # Hard clean gate outside intro (0-1.36 s) and outro (10.44-11.92 s)
    gate = np.maximum(
        _window_cos(times_s, 0.00, 1.36, fade_in=0.01, fade_out=0.06),
        _window_cos(times_s, 10.44, 11.92, fade_in=0.04, fade_out=0.14),
    )
    return chime_mag * gate[None, :]


def _paint_citypop_drums(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    cons_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Paint tight 96 BPM (beat = 0.625 s) City-Pop / Neo-Soul drum groove:
    - Punchy kick on beats 1 & 3
    - Snappy crisp snare on beats 2 & 4 (180-260 Hz body + 1.8-6.5 kHz wire snap)
    - Silky brushed 8th-note hi-hats (5.2-7.6 kHz, gently tucked under vocal sibilants)"""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    beat = 0.625

    # ------------------------------------------------------------------
    # 1. Tight Punchy Kick on Beats 1 & 3 (0.00, 1.25, 2.50, ..., 10.00 s)
    # ------------------------------------------------------------------
    kick_mag = np.zeros((n_f, n_t), dtype=np.float64)
    for b in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        t_k = b * beat
        t_end = min(t_k + 0.22, times_s[-1])
        idx = np.where((times_s >= t_k) & (times_s <= t_end))[0]
        if idx.size == 0:
            continue
        dt = times_s[idx] - t_k
        # Fast City-Pop R&B sub pitch sweep: 115 Hz -> 52 Hz
        f_kick = 52.0 + 63.0 * np.exp(-dt / 0.019)
        env_thump = _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / 0.056) * (1.0 - _smooth_step(dt, 0.14, 0.21))
        thump = np.exp(-0.5 * ((F - f_kick[None, :]) / 16.0) ** 2) * _highpass_safe(F, 34.0, order=4.0)

        # Tight beater punch (120-280 Hz) + subtle crisp attack (850-1800 Hz)
        env_punch = _smooth_step(dt, 0.0, 0.005) * np.exp(-dt / 0.015)
        punch = 0.40 * np.exp(-0.5 * ((F - 160.0) / 46.0) ** 2)
        click_gain = 0.095 * (1.0 - 0.55 * vocal_presence[idx])
        click = click_gain[None, :] * np.exp(-0.5 * ((F - 1250.0) / 400.0) ** 2)

        vel = 0.84 if (b in (0, 8, 16)) else 0.78
        hit = vel * (thump * env_thump[None, :] + (punch + click) * env_punch[None, :])
        kick_mag[:, idx] = np.hypot(kick_mag[:, idx], hit)

    # ------------------------------------------------------------------
    # 2. Snappy Crisp Snare on Beats 2 & 4 (0.625, 1.875, ..., 10.625 s)
    #    180-260 Hz drum body + 1.8-6.5 kHz wire snap!
    # ------------------------------------------------------------------
    snare_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.46)
    snare_body_f = (
        np.exp(-0.5 * ((F - 215.0) / 26.0) ** 2)
        + 0.36 * np.exp(-0.5 * ((F - 350.0) / 32.0) ** 2)
    )
    snare_wire_f = (
        _highpass_safe(F, 1850.0, order=6.0)
        * _smooth_step(F, 1450.0, 1900.0)
        * _lowpass_safe(F, 6500.0, order=5.0)
        * (0.52 + 0.48 * np.exp(-0.5 * ((F - 3650.0) / 1150.0) ** 2))
    )
    snare_wire_f /= max(float(np.max(snare_wire_f)), 1e-6)

    snare_body_env = np.zeros(n_t, dtype=np.float64)
    snare_wire_env = np.zeros(n_t, dtype=np.float64)
    for b in (1, 3, 5, 7, 9, 11, 13, 15, 17):
        t_s = b * beat
        dt = np.maximum(times_s - t_s, 0.0)
        act = (times_s >= t_s) & (times_s <= t_s + 0.20)
        hb = np.where(act, _smooth_step(dt, 0.0, 0.007) * np.exp(-dt / 0.044) * (1.0 - _smooth_step(dt, 0.13, 0.195)), 0.0)
        hw = np.where(act, _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / 0.050) * (1.0 - _smooth_step(dt, 0.13, 0.195)), 0.0)
        vel = 1.00 if (b in (1, 9)) else (0.74 if b == 17 else 0.94)
        snare_body_env = np.maximum(snare_body_env, vel * hb)
        snare_wire_env = np.maximum(snare_wire_env, vel * hw)

    body_gain = 0.62 * (1.0 - 0.16 * vocal_presence)
    wire_gain_db = -14.8 - 3.2 * vocal_presence - 11.5 * cons_mask
    wire_gain = 10.0 ** (wire_gain_db / 20.0)

    snare_mag = np.hypot(
        snare_body_f * (snare_body_env * body_gain)[None, :],
        snare_wire_f * (snare_wire_env * wire_gain)[None, :] * snare_tex,
    )

    # ------------------------------------------------------------------
    # 3. Silky Brushed 8th-Note Hi-Hats (5.2 - 7.6 kHz, exact 96 BPM grid)
    #    Accented on quarter beats (k*0.625), lighter on offbeat 8ths so
    #    96 BPM autocorrelation peak locks cleanly!
    # ------------------------------------------------------------------
    hh_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=1, f_passes=1, contrast=0.46)
    hh_band = (
        _highpass_safe(F, 5200.0, order=8.0)
        * _smooth_step(F, 4750.0, 5250.0)
        * _lowpass_safe(F, 7650.0, order=6.5)
        * (0.58 + 0.42 * np.exp(-0.5 * ((F - 6400.0) / 860.0) ** 2))
    )
    for fc_ring in (5620.0, 6360.0, 7180.0):
        hh_band += 0.14 * np.exp(-0.5 * ((F - fc_ring) / 52.0) ** 2)
    hh_band /= max(float(np.max(hh_band)), 1e-6)

    hh_env = np.zeros(n_t, dtype=np.float64)
    # 8th-note hits from 0.000 s through 10.9375 s (tapers smoothly into clean outro)
    for step_8 in range(36):
        t_h = step_8 * (0.5 * beat)
        if t_h > 10.95:
            break
        is_onbeat = (step_8 % 2) == 0
        vel = 1.00 if is_onbeat else 0.46
        tau = 0.044 if is_onbeat else 0.030
        dt = np.maximum(times_s - t_h, 0.0)
        act = (times_s >= t_h) & (times_s <= t_h + 0.14)
        h = np.where(act, _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / tau) * (1.0 - _smooth_step(dt, 0.095, 0.138)), 0.0)
        out_taper = 1.0 - 0.60 * _smooth_step(times_s, 10.0, 11.0)
        hh_env = np.maximum(hh_env, vel * h * out_taper)

    # Gently below vocal sibilants during singing (-16.5 dB intro/fill, -20.5 dB verse, -12.5 dB during fricatives!)
    hh_gain_db = -16.5 - 4.0 * vocal_presence - 12.5 * cons_mask
    hh_gain = 10.0 ** (hh_gain_db / 20.0)
    hh_mag = hh_band * (hh_env * hh_gain)[None, :] * hh_tex

    return np.hypot(np.hypot(kick_mag, snare_mag), hh_mag)


def paint_spectrogram(freqs, times):
    """Paint 《小雨慢慢落下》 (Mandarin City-Pop / Neo-Soul R&B, 12.0 s, 96 BPM, A minor)
    directly onto a 2D STFT magnitude canvas in [-80.0, 0.0] dB (float64)."""
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    F = freqs_arr[:, None]  # (513, 1)

    rng = np.random.default_rng(2026096)

    vocal_mag, vocal_presence, cons_mask = _paint_mandarin_vocals(F, freqs_arr, times_arr, rng)
    bass_mag = _paint_citypop_bass(F, times_arr, vocal_presence)
    rhodes_mag = _paint_rhodes(F, times_arr, vocal_presence)
    chime_mag = _paint_neon_chime(F, times_arr)
    drums_mag = _paint_citypop_drums(F, times_arr, vocal_presence, cons_mask, rng)

    # Whisper-quiet warm studio ambience floor (far below -75 dB above 1 kHz)
    room_tex = _make_rayleigh_speckle(rng, freqs_arr.size, times_arr.size, t_passes=2, f_passes=2, contrast=0.22)
    room_mag = 4.5e-5 * _lowpass_safe(F, 820.0, order=2.5) * room_tex

    # Incoherent energy summation across all musical stems via np.hypot
    inst_mag = np.hypot(np.hypot(bass_mag, rhodes_mag), np.hypot(chime_mag, drums_mag))
    total_mag = np.hypot(np.hypot(vocal_mag, inst_mag), room_mag)

    # Clean DC guard + click-free global fade-in (14 ms) and outro fade-out (320 ms)
    dc_guard = _highpass_safe(F, 28.0, order=4.0)
    global_fade = _smooth_step(times_arr, 0.0, 0.014) * (1.0 - _smooth_step(times_arr, 11.68, 12.00))
    total_mag = total_mag * dc_guard * global_fade[None, :]

    peak = float(np.max(total_mag))
    if peak > 0.0:
        total_mag = total_mag / peak

    S_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    S_db = np.clip(S_db, -80.0, 0.0).astype(np.float64)
    S_db -= float(np.max(S_db))
    S_db = np.clip(S_db, -80.0, 0.0)
    return S_db
