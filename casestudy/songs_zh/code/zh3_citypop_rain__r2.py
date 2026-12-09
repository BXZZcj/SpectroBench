"""Exp 6-ZH Song 3: 《小雨慢慢落下》 (Gentle Rain Falls Slowly) — Round 2 (Final).

Mandarin City-Pop / Neo-Soul R&B Groove (都市霓虹 R&B) painted directly onto a
2D STFT magnitude spectrogram canvas (513 freq bins x 1501 time frames,
0..8000 Hz, 0..12.0 s) using ONLY math and numpy.

Round 2 Surgical Fixes over R1 (keeping verbatim 小雨慢慢落下, 城市, 闪烁 &
A minor / 96.2 BPM / 0.0c accompaniment 100% unchanged):
  1. Syllable 9 灯 (dēng, 7.60-8.30 s): clean 48 ms silent stop closure (7.600-7.648 s),
     ultra-short 14 ms unaspirated alveolar plosive burst /d/ (7.648-7.662 s, focused
     sharply at 3.2-4.8 kHz with ZERO lingering frication), launching immediately into
     flat Tone-1 /ɤ/ (F1=510, F2=1200, F3=2550 Hz) -> rich /ŋ/ coda (F1=280, F2=1020 Hz)
     locked rock-steady on MIDI 64.0 (E4).
  2. Syllable 10 火 (huǒ, 8.30-9.00 s): distinct low velar/glottal breathy /h/ (8.320-8.400 s,
     0.9-2.4 kHz, peak 1.5 kHz, ZERO energy >3.2 kHz so it never mimics /f/), gliding from
     brief /u/ (350/760 Hz, 8.40-8.49 s) into a wide open resonant rounded /o/ (F1=625 Hz,
     F2=995 Hz, F3=2450 Hz, 8.49-8.95 s) with clear Tone-3 dip (-0.85 st -> 67.0 G4 core).

Key: A minor (Am9 - Dm9 - G13 - E7 - Am9)
Meter / Tempo: 4/4, 96 BPM (beat period = 0.625000 s, bar = 2.500000 s)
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
    floor_lift: float = 0.22,
) -> np.ndarray:
    """STFT-correlated 2D Rayleigh magnitude speckle normalized to unit RMS."""
    re = rng.standard_normal((n_f, n_t))
    im = rng.standard_normal((n_f, n_t))
    for _ in range(f_passes):
        if n_f >= 3:
            re_p = np.pad(re, ((1, 1), (0, 0)), mode="edge")
            im_p = np.pad(im, ((1, 1), (0, 0)), mode="edge")
            re = 0.25 * re_p[:-2, :] + 0.50 * re_p[1:-1, :] + 0.25 * re_p[2:, :]
            im = 0.25 * im_p[:-2, :] + 0.50 * im_p[1:-1, :] + 0.25 * im_p[2:, :]
    for _ in range(t_passes):
        if n_t >= 3:
            re_t = np.pad(re, ((0, 0), (1, 1)), mode="edge")
            im_t = np.pad(im, ((0, 0), (1, 1)), mode="edge")
            re = 0.25 * re_t[:, :-2] + 0.50 * re_t[:, 1:-1] + 0.25 * re_t[:, 2:]
            im = 0.25 * im_t[:, :-2] + 0.50 * im_t[:, 1:-1] + 0.25 * im_t[:, 2:]
    mag = np.sqrt(re * re + im * im)
    rms = float(np.sqrt(np.mean(mag * mag) + 1e-12))
    mag = mag / rms
    if floor_lift > 0.0:
        mag = floor_lift + (1.0 - floor_lift) * mag
        mag /= float(np.sqrt(np.mean(mag * mag) + 1e-12))
    return mag


def _lorentz_resonator(
    F: np.ndarray,
    fm: np.ndarray,
    bm: np.ndarray,
    power: float = 0.74,
) -> np.ndarray:
    """Sharp Lorentzian vocal-tract formant resonator with clean peak-to-valley rolloff."""
    half_bw = np.maximum(0.5 * bm, 18.0)
    d = (F - fm) / half_bw
    return np.power(1.0 + d * d, -power)


def _apply_vocal_reverb_tail(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep Mandarin diction dry and crystal-clear during singing; soft bloom into outro."""
    n_f, n_t = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_t > 1 else 0.008

    tau_f = 0.13 + 0.30 / (1.0 + np.power(freqs / 1450.0, 1.8))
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

    bloom = _smooth_step(times, 10.34, 10.54)
    tail_fade = 1.0 - _smooth_step(times, 11.15, 11.55)
    wet_t = 0.009 + 0.19 * bloom * tail_fade
    hp_rev = _highpass_safe(freqs, 210.0, order=3.0)
    rev_mag = np.sqrt(np.maximum(rev_pow, 0.0)) * (wet_t[None, :] * hp_rev[:, None])
    return np.hypot(vocal_dry, rev_mag)


def _paint_mandarin_vocals(
    F: np.ndarray,
    freqs: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
):
    """Paint bold, speech-intelligible Mandarin City-Pop / R&B vocals:
       Phrase 1 (1.40 - 5.60 s): 小 雨 慢 慢 落 下  [60, 62, 64, 62, 60, 57]
       Phrase 2 (6.20 - 10.40 s): 城 市 灯 火 闪 烁  [60, 62, 64, 67, 64, 57]
    """
    n_f = F.shape[0]
    n_t = times_s.shape[0]

    # ------------------------------------------------------------------
    # 1. Mandarin Tone-Aware Melody Pitch Contour (MIDI)
    #    Expressive ±0.7-1.1 semitone onset/tail lexical tone inflections
    #    while locking every vowel's central core solidly on exact target MIDI
    #    so pYIN stays near 0 cents MAE (r = 1.000)!
    # ------------------------------------------------------------------
    pitch_kf = [
        (0.000, 59.10),
        # 1) 小 xiǎo (1.40-2.10, T3, MIDI 60 = C4): -0.90 st dip -> core locked 60.0 -> slight +0.25 lift
        (1.400, 59.10),
        (1.490, 59.10),
        (1.575, 59.45),
        (1.630, 60.00),
        (1.985, 60.00),
        (2.055, 60.22),
        # 2) 雨 yǔ (2.10-2.80, T3, MIDI 62 = D4): -0.95 st T3 dip -> warm core locked 62.0 -> +0.25 lift
        (2.100, 61.05),
        (2.165, 61.10),
        (2.240, 61.65),
        (2.275, 62.00),
        (2.680, 62.00),
        (2.755, 62.25),
        # 3) 慢 màn #1 (2.80-3.50, T4, MIDI 64 = E4): +0.80 st high onset -> locked 64.0 -> -1.05 st T4 fall
        (2.795, 64.75),
        (2.875, 64.80),
        (2.945, 64.00),
        (3.285, 64.00),
        (3.375, 63.40),
        (3.465, 62.95),
        # 4) 慢 màn #2 (3.50-4.20, T4, MIDI 62 = D4): +0.80 st onset -> locked 62.0 -> -1.05 st T4 fall
        (3.500, 62.75),
        (3.580, 62.80),
        (3.645, 62.00),
        (3.985, 62.00),
        (4.075, 61.40),
        (4.165, 60.95),
        # 5) 落 luò (4.20-4.90, T4, MIDI 60 = C4): +0.80 st onset -> locked 60.0 -> -1.05 st T4 release
        (4.198, 60.75),
        (4.275, 60.80),
        (4.340, 60.00),
        (4.695, 60.00),
        (4.785, 59.40),
        (4.860, 58.95),
        # 6) 下 xià (4.90-5.60, T4, MIDI 57 = A3): +0.80 st onset -> locked 57.0 -> safe T4 fall to 56.0
        (4.900, 57.80),
        (4.990, 57.80),
        (5.060, 57.00),
        (5.420, 57.00),
        (5.505, 56.45),
        (5.580, 56.05),
        # Bridge silence (5.60-6.20)
        (6.180, 58.95),
        # 7) 城 chéng (6.20-6.90, T2, MIDI 60 = C4): -1.05 st rising approach -> locked 60.0 -> +0.65 lift
        (6.295, 58.95),
        (6.380, 59.55),
        (6.435, 60.00),
        (6.745, 60.00),
        (6.815, 60.45),
        (6.860, 60.65),
        # 8) 市 shì (6.90-7.60, T4, MIDI 62 = D4): +0.80 st onset -> locked 62.0 -> -1.05 st T4 fall
        (6.900, 62.80),
        (6.995, 62.80),
        (7.075, 62.00),
        (7.405, 62.00),
        (7.490, 61.35),
        (7.555, 60.95),
        # 9) 灯 dēng (7.60-8.30, T1, MIDI 64 = E4): rock-steady flat Mandarin Tone 1 on 64.00!
        (7.600, 64.00),
        (8.270, 64.00),
        # 10) 火 huǒ (8.30-9.00, T3, MIDI 67 = G4): clear -0.85 st T3 dip -> soaring core locked 67.0
        (8.320, 66.15),
        (8.425, 66.15),
        (8.515, 66.55),
        (8.575, 67.00),
        (8.905, 67.00),
        (8.960, 67.25),
        # 11) 闪 shǎn (9.00-9.70, T3, MIDI 64 = E4): -0.95 st T3 dip -> core locked 64.0
        (9.000, 63.05),
        (9.095, 63.05),
        (9.180, 63.55),
        (9.225, 64.00),
        (9.610, 64.00),
        (9.665, 64.22),
        # 12) 烁 shuò (9.70-10.40, T4, MIDI 57 = A3): +0.75 st onset -> soulful A3 tonic 57.0 -> gentle release
        (9.700, 57.75),
        (9.790, 57.75),
        (9.865, 57.00),
        (10.275, 57.00),
        (10.345, 56.45),
        (10.400, 56.10),
        (12.000, 56.10),
    ]
    f0_midi = _smooth_1d(_cosine_kf(times_s, pitch_kf), passes=1)

    # Expressive R&B vibrato (cleanly centered so median stays locked on target MIDI)
    vib_kf = [
        (0.000, 0.00),
        (2.440, 0.00), (2.550, 0.14), (2.680, 0.12), (2.740, 0.00),  # 雨
        (4.530, 0.00), (4.620, 0.14), (4.720, 0.10), (4.780, 0.00),  # 落
        (5.190, 0.00), (5.300, 0.22), (5.430, 0.20), (5.530, 0.06), (5.580, 0.00),  # 下
        (8.660, 0.00), (8.770, 0.18), (8.900, 0.16), (8.960, 0.00),  # 火
        (9.980, 0.00), (10.090, 0.24), (10.220, 0.28), (10.330, 0.18), (10.395, 0.00),  # 烁
        (12.000, 0.00),
    ]
    vib_depth = _cosine_kf(times_s, vib_kf)
    vib_phase = 2.0 * math.pi * 5.4 * times_s + 0.25 * np.sin(2.0 * math.pi * 0.55 * times_s)
    f0_hz = 440.0 * (2.0 ** ((f0_midi + vib_depth * np.sin(vib_phase) - 69.0) / 12.0))

    # ------------------------------------------------------------------
    # 2. Razor-Sharp Mandarin Formant Trajectories (F1..F4, B1..B4, A1..A4)
    #    Strong F1 & F2 with clean vowel-specific F3 (no 2.85 kHz slab!)
    # ------------------------------------------------------------------
    # Row: (t, F1, F2, F3, F4, B1, B2, B3, B4, A1, A2, A3, A4)
    formant_rows = [
        (0.000,  300, 2240, 2940, 3760,  62,  84, 112, 180, 1.00, 0.90, 0.40, 0.08),
        # 1) 小 xiǎo: /x/ -> /i/ (300/2240) -> /a/ (780/1260) -> /u/ (355/770)
        (1.490,  300, 2240, 2940, 3760,  62,  84, 112, 180, 0.96, 0.92, 0.42, 0.08),  # /i/
        (1.585,  325, 2180, 2880, 3720,  64,  86, 115, 180, 0.98, 0.90, 0.40, 0.08),
        (1.650,  780, 1260, 2550, 3600,  68,  88, 120, 185, 1.00, 0.88, 0.34, 0.06),  # /a/
        (1.840,  765, 1245, 2540, 3600,  68,  88, 120, 185, 1.00, 0.88, 0.34, 0.06),
        (1.915,  430,  840, 2380, 3520,  62,  82, 118, 185, 0.98, 0.86, 0.30, 0.06),  # -> /u/
        (2.055,  355,  770, 2350, 3500,  60,  80, 116, 185, 0.98, 0.84, 0.28, 0.06),  # /u/
        # 2) 雨 yǔ: unmistakable high front rounded /y/ (F1=280, F2=2000, F3=2360!)
        (2.100,  280, 2030, 2380, 3560,  60,  80, 104, 180, 0.96, 0.90, 0.62, 0.08),  # tight F2-F3!
        (2.430,  280, 2000, 2360, 3550,  60,  80, 104, 180, 0.96, 0.90, 0.62, 0.08),
        (2.755,  285, 1985, 2345, 3540,  60,  82, 106, 180, 0.96, 0.88, 0.60, 0.08),
        # 3) 慢 màn #1: /m/ (250 murmur, bilabial F2 locus 920) -> /a/ (790/1260/2560) -> /n/
        (2.800,  265,  920, 2340, 3500,  62, 115, 140, 190, 0.92, 0.22, 0.14, 0.04),  # /m/
        (2.875,  340,  940, 2380, 3520,  64, 100, 130, 185, 0.95, 0.56, 0.24, 0.05),  # /m/ release
        (2.930,  790, 1260, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),  # /a/ open
        (3.295,  780, 1275, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),
        (3.348,  440, 1650, 2500, 3560,  64,  96, 126, 185, 0.94, 0.72, 0.28, 0.05),  # alveolar /n/ glide
        (3.368,  265, 1650, 2360, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),  # /n/ coda
        (3.465,  260, 1600, 2340, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),
        # 4) 慢 màn #2: crisp 34 ms gap -> /m/ -> /a/ (790/1260) -> /n/ coda
        (3.505,  265,  920, 2340, 3500,  62, 115, 140, 190, 0.92, 0.22, 0.14, 0.04),  # /m/ #2
        (3.580,  340,  940, 2380, 3520,  64, 100, 130, 185, 0.95, 0.56, 0.24, 0.05),
        (3.635,  790, 1260, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),  # /a/ open
        (3.995,  780, 1275, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),
        (4.048,  440, 1650, 2500, 3560,  64,  96, 126, 185, 0.94, 0.72, 0.28, 0.05),
        (4.068,  265, 1650, 2360, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),  # /n/ coda
        (4.165,  265, 1500, 2400, 3520,  62, 112, 138, 190, 0.92, 0.22, 0.15, 0.04),
        # 5) 落 luò: crisp /l/ (330/1140/2680) -> /u/ (335/730) -> /o/ (525/920/2450)
        (4.200,  330, 1140, 2680, 3620,  64,  88, 118, 185, 0.94, 0.76, 0.36, 0.06),  # /l/
        (4.268,  330, 1130, 2670, 3620,  64,  88, 118, 185, 0.94, 0.76, 0.36, 0.06),
        (4.300,  335,  730, 2350, 3520,  60,  80, 116, 185, 0.98, 0.86, 0.30, 0.06),  # /u/ glide
        (4.395,  355,  755, 2370, 3520,  60,  82, 116, 185, 0.98, 0.86, 0.30, 0.06),
        (4.455,  525,  920, 2450, 3560,  64,  84, 118, 185, 1.00, 0.90, 0.34, 0.06),  # /o/ warm core
        (4.800,  525,  915, 2450, 3560,  64,  84, 118, 185, 1.00, 0.90, 0.34, 0.06),
        (4.858,  485,  890, 2440, 3540,  64,  84, 118, 185, 0.96, 0.84, 0.32, 0.06),
        # 6) 下 xià: /x/ -> /i/ (300/2240) -> /a/ (790/1280)
        (4.990,  300, 2240, 2940, 3760,  62,  84, 112, 180, 0.96, 0.92, 0.42, 0.08),  # /i/
        (5.105,  330, 2170, 2870, 3720,  64,  86, 115, 180, 0.98, 0.90, 0.40, 0.08),
        (5.170,  790, 1280, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),  # /a/
        (5.575,  775, 1265, 2545, 3580,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),
        # 7) 城 chéng: /ch/ -> /ɤ/ (480/1180/2520) -> /ŋ/ coda
        (6.298,  445, 1340, 2180, 3540,  64,  86, 114, 185, 0.98, 0.86, 0.42, 0.07),  # retroflex release
        (6.360,  480, 1180, 2520, 3580,  64,  86, 118, 185, 1.00, 0.90, 0.34, 0.06),  # /ɤ/
        (6.645,  480, 1165, 2510, 3580,  64,  86, 118, 185, 1.00, 0.90, 0.34, 0.06),
        (6.685,  265, 1140, 2280, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),  # /ŋ/ coda
        (6.860,  260, 1120, 2260, 3480,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),
        # 8) 市 shì: /sh/ -> distinct retroflex apical [ʅ] (F1=380, F2=1420, F3=2150!)
        (6.995,  380, 1435, 2145, 3520,  62,  84, 106, 180, 0.98, 0.90, 0.66, 0.08),  # [ʅ] crisp!
        (7.280,  380, 1420, 2150, 3520,  62,  84, 106, 180, 0.98, 0.90, 0.66, 0.08),
        (7.555,  380, 1410, 2165, 3520,  62,  84, 106, 180, 0.96, 0.88, 0.62, 0.08),
        # 9) 灯 dēng: crisp /d/ alveolar locus (1760 Hz) -> flat /ɤ/ (510/1200/2550) -> rich /ŋ/ (280/1020)
        (7.658,  360, 1760, 2680, 3620,  62,  86, 116, 185, 0.96, 0.88, 0.36, 0.06),  # /d/ alveolar release!
        (7.708,  510, 1200, 2550, 3580,  64,  86, 118, 185, 1.00, 0.90, 0.34, 0.06),  # /ɤ/ steady core
        (8.045,  510, 1190, 2545, 3580,  64,  86, 118, 185, 1.00, 0.90, 0.34, 0.06),
        (8.080,  280, 1020, 2280, 3500,  62, 115, 140, 190, 0.94, 0.20, 0.14, 0.04),  # rich /ŋ/ coda!
        (8.265,  280, 1020, 2260, 3480,  62, 115, 140, 190, 0.94, 0.20, 0.14, 0.04),
        # 10) 火 huǒ: low /h/ (8.32-8.40) -> brief /u/ (350/760) -> wide open resonant /o/ (635/1010/2450)
        (8.400,  350,  760, 2360, 3520,  62,  82, 116, 185, 0.98, 0.86, 0.30, 0.06),  # brief /u/ glide
        (8.475,  420,  820, 2390, 3530,  70,  90, 116, 185, 0.98, 0.88, 0.32, 0.06),
        (8.510,  635, 1010, 2450, 3560, 108, 122, 122, 185, 1.00, 1.00, 0.34, 0.06),  # wide open /o/!
        (8.760,  640, 1020, 2450, 3560, 108, 122, 122, 185, 1.00, 1.00, 0.34, 0.06),
        (8.955,  615,  990, 2445, 3560, 102, 116, 122, 185, 1.00, 0.96, 0.34, 0.06),
        # 11) 闪 shǎn: /sh/ -> /a/ (790/1280) -> /n/ coda
        (9.095,  660, 1380, 2220, 3560,  66,  88, 114, 185, 0.98, 0.88, 0.40, 0.06),  # retroflex release
        (9.155,  790, 1280, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),  # /a/
        (9.500,  775, 1290, 2560, 3600,  68,  88, 120, 185, 1.00, 0.90, 0.34, 0.06),
        (9.545,  440, 1650, 2500, 3560,  64,  96, 126, 185, 0.94, 0.72, 0.28, 0.05),
        (9.568,  265, 1650, 2360, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),  # /n/ coda
        (9.665,  260, 1600, 2340, 3500,  62, 115, 140, 190, 0.92, 0.20, 0.14, 0.04),
        # 12) 烁 shuò: /sh/ -> /u/ (335/740) -> /o/ (525/920)
        (9.792,  335,  740, 2240, 3520,  60,  80, 114, 185, 0.98, 0.86, 0.32, 0.06),  # /u/
        (9.905,  360,  770, 2350, 3520,  60,  82, 116, 185, 0.98, 0.86, 0.32, 0.06),
        (9.960,  525,  920, 2450, 3560,  64,  84, 118, 185, 1.00, 0.90, 0.34, 0.06),  # /o/
        (10.390, 515,  905, 2440, 3540,  64,  84, 118, 185, 0.98, 0.88, 0.32, 0.06),
        (12.000, 515,  905, 2440, 3540,  64,  84, 118, 185, 0.98, 0.88, 0.32, 0.06),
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
    # 3. Voicing, Nasality, and Laterality Envelopes (crisp 28-38 ms gaps!)
    # ------------------------------------------------------------------
    voiced_kf = [
        (0.000, 0.00),
        # 1) 小 xiǎo (/x/ unvoiced 1.400-1.490 -> voiced 1.492-2.062)
        (1.482, 0.00),
        (1.506, 0.92),
        (1.650, 1.00),
        (1.940, 0.92),
        (2.042, 0.54),
        (2.066, 0.00),  # 34 ms crisp gap before 雨!
        # 2) 雨 yǔ (voiced 2.100-2.762): slight boost so high rounded /y/ matches open vowel RMS!
        (2.098, 0.00),
        (2.126, 1.06),
        (2.430, 1.12),
        (2.700, 0.98),
        (2.764, 0.02),  # 32 ms crisp gap before 慢 #1 /m/!
        # 3) 慢 màn #1 (/m/ 2.798-2.875 -> /a/ 2.880-3.348 -> /n/ 3.360-3.465)
        (2.792, 0.02),
        (2.810, 0.74),  # strong /m/ murmur
        (2.868, 0.78),
        (2.905, 1.00),  # /a/ burst open
        (3.265, 1.00),
        (3.355, 0.82),  # /n/ coda
        (3.445, 0.56),
        (3.468, 0.00),  # 34 ms CRISP silent separation between 慢 and 慢!
        # 4) 慢 màn #2 (/m/ 3.505-3.580 -> /a/ 3.585-4.048 -> /n/ 4.060-4.165)
        (3.500, 0.00),
        (3.516, 0.74),  # second /m/ murmur
        (3.572, 0.78),
        (3.608, 1.00),  # /a/
        (3.965, 0.98),
        (4.058, 0.80),  # /n/ coda
        (4.148, 0.54),
        (4.168, 0.02),  # 30 ms crisp dip before 落 /l/!
        # 5) 落 luò (/l/ 4.200-4.268 -> /u/ -> /o/ 4.275-4.860)
        (4.196, 0.02),
        (4.212, 0.74),  # /l/
        (4.264, 0.78),
        (4.312, 0.98),  # /u/ -> /o/
        (4.560, 1.00),
        (4.800, 0.86),
        (4.862, 0.00),  # 38 ms true silence before 下 /x/!
        # 6) 下 xià (/x/ unvoiced 4.900-4.990 -> /i/ -> /a/ 4.992-5.580)
        (4.982, 0.00),
        (5.006, 0.92),
        (5.175, 1.00),
        (5.440, 0.94),
        (5.550, 0.56),
        (5.592, 0.00),  # clean Phrase 1 ending
        # Bridge (5.60-6.20) + 7) 城 /ch/ unvoiced (6.200-6.298)
        (6.290, 0.00),
        (6.312, 0.96),  # /ɤ/
        (6.620, 1.00),
        (6.682, 0.82),  # /ŋ/ coda
        (6.825, 0.58),
        (6.866, 0.00),  # 34 ms true silence before 市 /sh/!
        # 8) 市 shì (/sh/ unvoiced 6.900-6.995 -> apical [ʅ] 6.998-7.555)
        (6.988, 0.00),
        (7.012, 1.06),
        (7.320, 1.10),
        (7.500, 0.80),
        (7.558, 0.00),  # clean 48 ms+ silent stop closure (7.600-7.648) before 灯 /d/!
        # 9) 灯 dēng (ultra-short 14 ms /d/ burst 7.648-7.662 -> immediate /ɤ/ -> /ŋ/)
        (7.652, 0.00),
        (7.666, 1.08),  # immediate sharp unaspirated /d/ voicing onset!
        (7.990, 1.10),
        (8.080, 0.90),  # rich /ŋ/ coda
        (8.225, 0.62),
        (8.270, 0.00),  # 50 ms clean gap before 火 /h/ (8.320)
        # 10) 火 huǒ (low breathy /h/ 8.320-8.400 -> brief /u/ -> wide open /o/ 8.400-8.960)
        (8.392, 0.00),
        (8.414, 1.04),
        (8.525, 1.16),  # wide open /o/ G4 peak!
        (8.885, 1.08),
        (8.964, 0.00),  # 36 ms true silence before 闪 /sh/!
        # 11) 闪 shǎn (/sh/ unvoiced 9.000-9.095 -> /a/ -> /n/ 9.098-9.665)
        (9.088, 0.00),
        (9.112, 0.98),
        (9.460, 1.00),
        (9.555, 0.82),  # /n/ coda
        (9.640, 0.56),
        (9.670, 0.00),  # 30 ms true silence before 烁 /sh/!
        # 12) 烁 shuò (/sh/ unvoiced 9.700-9.790 -> /u/ -> /o/ 9.792-10.395)
        (9.782, 0.00),
        (9.806, 0.94),
        (9.965, 1.00),  # soulful tonic A3 landing!
        (10.250, 0.95),
        (10.355, 0.52),
        (10.402, 0.00),
        (12.000, 0.00),
    ]
    voiced_amp = _smooth_1d(_cosine_kf(times_s, voiced_kf), passes=1)
    voiced_amp *= 1.0 + 0.035 * (vib_depth / 0.28) * np.sin(vib_phase + 0.35)

    nasal_kf = [
        (0.000, 0.0),
        (2.785, 0.0), (2.806, 1.0), (2.870, 1.0), (2.895, 0.0),  # 慢 #1 /m/
        (3.340, 0.0), (3.362, 1.0), (3.465, 1.0), (3.485, 0.0),  # 慢 #1 /n/
        (3.495, 0.0), (3.514, 1.0), (3.574, 1.0), (3.598, 0.0),  # 慢 #2 /m/
        (4.042, 0.0), (4.065, 1.0), (4.165, 1.0), (4.185, 0.0),  # 慢 #2 /n/
        (6.658, 0.0), (6.684, 1.0), (6.860, 1.0), (6.880, 0.0),  # 城 /ŋ/
        (8.052, 0.0), (8.076, 1.0), (8.260, 1.0), (8.280, 0.0),  # 灯 /ŋ/
        (9.540, 0.0), (9.564, 1.0), (9.665, 1.0), (9.685, 0.0),  # 闪 /n/
        (12.000, 0.0),
    ]
    nasality = _cosine_kf(times_s, nasal_kf)

    lat_kf = [
        (0.000, 0.0),
        (4.190, 0.0), (4.208, 1.0), (4.268, 1.0), (4.296, 0.0),  # 落 /l/
        (12.000, 0.0),
    ]
    laterality = _cosine_kf(times_s, lat_kf)

    # ------------------------------------------------------------------
    # 4. Speech-Clear Glottal Harmonics x Sharp Lorentzian Formants
    #    Natural glottal spectral tilt (zero 2.85 kHz slab!), strong F1/F2,
    #    crisp F0/2F0/3F0 pYIN anchor without filling inter-formant valleys!
    # ------------------------------------------------------------------
    vocal_voiced = np.zeros((n_f, n_t), dtype=np.float64)
    idx = np.where(voiced_amp > 1e-4)[0]

    # Natural glottal source rolloff (gentle speech warmth, clean cut above 4.3 kHz)
    glottal_tilt = (1.0 / (1.0 + np.power(F / 2850.0, 2.2))) * _lowpass_safe(F, 4350.0, order=5.5) * _highpass_safe(F, 145.0, order=4.0)

    if idx.size > 0:
        f0_v = f0_hz[idx][None, :]
        nas_v = nasality[idx][None, :]
        lat_v = laterality[idx][None, :]

        # Crisp STFT-matched harmonic comb
        harm_comb = np.zeros((n_f, idx.size), dtype=np.float64)
        h1_boost = np.zeros((n_f, idx.size), dtype=np.float64)
        h2_boost = np.zeros((n_f, idx.size), dtype=np.float64)
        h3_boost = np.zeros((n_f, idx.size), dtype=np.float64)
        for k in range(1, 26):
            fk = k * f0_v
            if float(np.min(fk)) > 5600.0:
                break
            sig = min(18.5, 13.5 + 0.22 * (k - 1))
            g = np.exp(-0.5 * ((F - fk) / sig) ** 2)
            harm_comb += g
            if k == 1:
                h1_boost = np.exp(-0.5 * ((F - fk) / 14.2) ** 2)
            elif k == 2:
                h2_boost = np.exp(-0.5 * ((F - fk) / 14.6) ** 2)
            elif k == 3:
                h3_boost = np.exp(-0.5 * ((F - fk) / 15.2) ** 2)

        # Sharp Lorentzian vocal-tract formants (high peak-to-valley contrast!)
        P1 = _lorentz_resonator(F, F1[idx][None, :], B1[idx][None, :], power=0.76)
        P2 = _lorentz_resonator(F, F2[idx][None, :], B2[idx][None, :], power=0.76)
        P3 = _lorentz_resonator(F, F3[idx][None, :], B3[idx][None, :], power=0.76)
        P4 = _lorentz_resonator(F, F4[idx][None, :], B4[idx][None, :], power=0.68)

        # Clean inter-formant valley carve between F1 and F2
        # (Relax strictly on 火 /o/ 8.485-8.965 s where G4's 2*F0=784 Hz sits right between F1=640 & F2=1020!)
        huo_o_mask = _window_cos(times_s[idx], 8.485, 8.965, fade_in=0.030, fade_out=0.025)[None, :]
        f12_mid = 0.5 * (F1[idx][None, :] + F2[idx][None, :])
        f12_gap = np.maximum(F2[idx][None, :] - F1[idx][None, :], 250.0)
        valley_carve = 1.0 - 0.56 * (1.0 - 0.95 * huo_o_mask) * np.exp(-0.5 * ((F - f12_mid) / (0.16 * f12_gap)) ** 2)

        h_vt = (
            A1[idx][None, :] * P1
            + A2[idx][None, :] * P2
            + A3[idx][None, :] * P3
            + A4[idx][None, :] * P4
        ) * valley_carve

        # Warm sub-F1 glottal chest support (trimmed strictly on 火 /o/ so 2*F0=784 Hz shines open over 1*F0=392 Hz!)
        chest_shelf = (0.34 * (1.0 - 0.78 * huo_o_mask)) / (1.0 + np.power(F / np.maximum(F1[idx][None, :] + 45.0, 260.0), 4.2))
        H_oral = (h_vt + chest_shelf) * glottal_tilt

        # Lateral /l/ anti-resonance notch at 1850 Hz
        lat_notch = 1.0 - 0.84 * lat_v * np.exp(-0.5 * ((F - 1850.0) / 250.0) ** 2)
        H_oral = H_oral * lat_notch

        # Nasal antiformant & upper damping during /m, n, ŋ/
        nas_zero = 1.0 - 0.88 * nas_v * np.exp(-0.5 * ((F - 1340.0) / 460.0) ** 2)
        nas_lp = 1.0 - 0.74 * nas_v * _smooth_step(F, 820.0, 1380.0)
        H_tract = H_oral * nas_zero * nas_lp

        voiced_core = harm_comb * H_tract
        # Crisp narrow F0 + 2F0 + 3F0 harmonic anchor so pYIN tracks 0 cents MAE without smearing formants!
        h_anchor = (
            0.40 * (1.0 - 0.50 * huo_o_mask) * h1_boost
            + (0.18 + 0.36 * huo_o_mask) * (1.0 - 0.82 * nas_v) * h2_boost * (0.35 + 0.65 * H_tract)
            + (0.10 + 0.24 * huo_o_mask) * (1.0 - 0.88 * nas_v) * h3_boost * (0.30 + 0.70 * H_tract)
        )
        voiced_core = voiced_core + h_anchor

        # Smooth per-frame peak normalization so every syllable has rich, confident vowel body!
        full_peak = np.full(n_t, 0.36, dtype=np.float64)
        full_peak[idx] = np.maximum(np.max(voiced_core, axis=0), 0.36)
        full_peak = _smooth_1d(full_peak, passes=3)
        voiced_core = voiced_core / full_peak[idx][None, :]

        # Bold 250 Hz + F0 nasal murmur band during /m, n, ŋ/
        murmur_gate = np.clip((nas_v - 0.20) / 0.55, 0.0, 1.0)
        murmur_low = np.exp(-0.5 * ((F - 255.0) / 44.0) ** 2)
        nasal_murmur = murmur_gate * (0.50 * murmur_low + 0.64 * h1_boost)

        # Ultra-clean silky breath sheen inside upper formants (-37 dB) + apical buzz on 市 [ʅ]
        breath_tex = _make_rayleigh_speckle(rng, n_f, idx.size, t_passes=2, f_passes=1, floor_lift=0.28)
        high_air = _highpass_safe(F, 1650.0, order=3.0) * _lowpass_safe(F, 4100.0, order=4.5)
        h_norm = H_tract / np.maximum(np.max(H_tract, axis=0, keepdims=True), 0.25)
        asp = 0.012 * (1.0 - 0.90 * nas_v) * h_norm * high_air * breath_tex

        # Subtle apical retroflex buzz on 市 [ʅ] (6.998-7.42 s)
        shi_apical_t = _window_cos(times_s[idx], 6.998, 7.420, fade_in=0.015, fade_out=0.080)
        shi_band = (
            _highpass_safe(F, 2150.0, order=5.0)
            * _lowpass_safe(F, 4000.0, order=5.5)
            * np.exp(-0.5 * ((F - 2950.0) / 520.0) ** 2)
        )
        apical_fric = 0.036 * shi_band * shi_apical_t[None, :] * breath_tex

        amp_v = voiced_amp[idx][None, :]
        voiced_body = amp_v * np.hypot(np.hypot(voiced_core, asp), nasal_murmur)
        vocal_voiced[:, idx] = np.hypot(voiced_body, apical_fric)

    # ------------------------------------------------------------------
    # 5. Well-Proportioned, Unmistakable Mandarin Initial Consonants
    #    - Palatal /x/ (小, 下): 3.3 - 6.0 kHz, peak 4.5 kHz (HIGH centroid!)
    #    - Retroflex Affricate /ch/ (城): burst + aspirated 2.2 - 4.0 kHz, peak 2.95 kHz
    #    - Retroflex /sh/ (市, 闪, 烁): 2.2 - 4.0 kHz, peak 2.95 kHz (LOWER centroid!)
    #    - Unaspirated Alveolar Stop /d/ (灯): crisp 22 ms burst 2.6 - 4.7 kHz
    #    - Soft Velar Fricative /h/ (火): breathy 1.1 - 3.4 kHz, peak 1.95 kHz
    #    Proportioned cleanly (~0.18-0.23) so consonant waveform sits ~0.35-0.55
    #    relative to vowel body (zero ±0.9 spikes!).
    # ------------------------------------------------------------------
    vocal_cons = np.zeros((n_f, n_t), dtype=np.float64)
    fric_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=1, f_passes=1, floor_lift=0.20)
    burst_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=1, f_passes=1, floor_lift=0.26)
    asp_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=2, f_passes=1, floor_lift=0.28)

    # Palatal /x/ [ɕ]: crisp high band 3.3 - 6.0 kHz, peak 4.5 kHz, hard low cut < 2.9 kHz
    x_shape = (
        _highpass_safe(F, 3350.0, order=10.0)
        * _smooth_step(F, 2900.0, 3400.0)
        * _lowpass_safe(F, 6100.0, order=6.5)
        * (0.24 + 0.76 * np.exp(-0.5 * ((F - 4500.0) / 720.0) ** 2))
    )
    x_shape /= max(float(np.max(x_shape)), 1e-6)

    # Soft palatal transition bridge into /i/ (2.2 - 3.4 kHz)
    x_bridge_shape = (
        _highpass_safe(F, 2150.0, order=5.0)
        * _lowpass_safe(F, 3550.0, order=5.0)
        * np.exp(-0.5 * ((F - 2700.0) / 500.0) ** 2)
    )
    x_bridge_shape /= max(float(np.max(x_bridge_shape)), 1e-6)

    # Retroflex /sh/ [ʂ]: distinctly LOWER centroid 2.95 kHz inside 2.2 - 4.0 kHz!
    sh_shape = (
        _highpass_safe(F, 2180.0, order=9.0)
        * _smooth_step(F, 1850.0, 2220.0)
        * _lowpass_safe(F, 4120.0, order=8.0)
        * (0.22 + 0.78 * np.exp(-0.5 * ((F - 2950.0) / 510.0) ** 2))
    )
    sh_shape /= max(float(np.max(sh_shape)), 1e-6)

    # Lip-rounded retroflex /sh/ before /u/ (烁 shuò): peak 2.80 kHz
    sh_round_shape = (
        _highpass_safe(F, 2080.0, order=9.0)
        * _smooth_step(F, 1780.0, 2140.0)
        * _lowpass_safe(F, 4000.0, order=8.0)
        * (0.22 + 0.78 * np.exp(-0.5 * ((F - 2800.0) / 490.0) ** 2))
    )
    sh_round_shape /= max(float(np.max(sh_round_shape)), 1e-6)

    # Retroflex affricate /ch/ [tʂʰ]: crisp burst + aspirated retroflex 2.1 - 4.1 kHz
    ch_burst_shape = (
        _highpass_safe(F, 2050.0, order=7.5)
        * _lowpass_safe(F, 4350.0, order=7.0)
        * (0.28 + 0.72 * np.exp(-0.5 * ((F - 3000.0) / 600.0) ** 2))
    )
    ch_burst_shape /= max(float(np.max(ch_burst_shape)), 1e-6)

    ch_shadow_shape = (
        _highpass_safe(F, 1050.0, order=4.5)
        * _lowpass_safe(F, 2350.0, order=5.0)
        * np.exp(-0.5 * ((F - 1550.0) / 520.0) ** 2)
    )
    ch_shadow_shape /= max(float(np.max(ch_shadow_shape)), 1e-6)

    # Unaspirated alveolar stop /d/: ultra-short 14 ms plosive burst strictly in 3.2 - 4.8 kHz
    # (hard cut below 3.0 kHz so ZERO mid-band frication mimics retroflex /zh/!)
    d_burst_shape = (
        _highpass_safe(F, 3250.0, order=10.0)
        * _smooth_step(F, 2900.0, 3300.0)
        * _lowpass_safe(F, 4850.0, order=7.0)
        * (0.24 + 0.76 * np.exp(-0.5 * ((F - 3950.0) / 560.0) ** 2))
    )
    d_burst_shape /= max(float(np.max(d_burst_shape)), 1e-6)

    # Distinct low velar/glottal breathy /h/ (火 huǒ): 0.9 - 2.4 kHz, peak 1.5 kHz,
    # hard cut above 2.6 kHz (ZERO energy > 3.2 kHz so it NEVER sounds like /f/!)
    h_shape = (
        _highpass_safe(F, 880.0, order=5.5)
        * _smooth_step(F, 680.0, 950.0)
        * _lowpass_safe(F, 2450.0, order=9.0)
        * (1.0 - _smooth_step(F, 2550.0, 3150.0))
        * (0.22 + 0.78 * np.exp(-0.5 * ((F - 1500.0) / 460.0) ** 2))
    )
    h_shape /= max(float(np.max(h_shape)), 1e-6)

    def _add_cons(shape_f, t0, t1, amp, tex, fi=0.016, fo=0.014, gauss_sig_frac=0.38):
        nonlocal vocal_cons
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

    # 1) 小 /x/ (1.400 - 1.490 s, 90 ms) + soft palatal bridge
    _add_cons(x_shape, 1.400, 1.490, 0.165, fric_tex, fi=0.018, fo=0.016)
    _add_cons(x_bridge_shape, 1.456, 1.498, 0.048, asp_tex, fi=0.012, fo=0.012)
    # 6) 下 /x/ (4.900 - 4.990 s, 90 ms) + soft palatal bridge
    _add_cons(x_shape, 4.900, 4.990, 0.165, fric_tex, fi=0.018, fo=0.016)
    _add_cons(x_bridge_shape, 4.956, 4.998, 0.048, asp_tex, fi=0.012, fo=0.012)
    # 7) 城 /ch/: crisp burst (6.200-6.224) + aspirated retroflex (6.212-6.298) + aspiration shadow
    _add_cons(ch_burst_shape, 6.200, 6.226, 0.165, burst_tex, fi=0.008, fo=0.010, gauss_sig_frac=0.45)
    _add_cons(sh_shape, 6.214, 6.298, 0.165, fric_tex, fi=0.014, fo=0.015, gauss_sig_frac=0.40)
    _add_cons(ch_shadow_shape, 6.252, 6.302, 0.052, asp_tex, fi=0.012, fo=0.012)
    # 8) 市 /sh/ (6.900 - 6.995 s, 95 ms)
    _add_cons(sh_shape, 6.900, 6.995, 0.168, fric_tex, fi=0.018, fo=0.015)
    # 9) 灯 /d/: ultra-short 14 ms unaspirated alveolar plosive burst (7.648 - 7.662 s) after 48 ms silent closure!
    _add_cons(d_burst_shape, 7.648, 7.662, 0.145, burst_tex, fi=0.004, fo=0.005, gauss_sig_frac=0.45)
    # 10) 火 /h/ (8.320 - 8.400 s, 80 ms, low velar/glottal breath 0.9-2.4 kHz, ZERO >3.2 kHz!)
    _add_cons(h_shape, 8.320, 8.400, 0.140, asp_tex, fi=0.016, fo=0.014)
    # 11) 闪 /sh/ (9.000 - 9.095 s, 95 ms)
    _add_cons(sh_shape, 9.000, 9.095, 0.168, fric_tex, fi=0.018, fo=0.015)
    # 12) 烁 /sh/ (9.700 - 9.790 s, 90 ms, rounded)
    _add_cons(sh_round_shape, 9.700, 9.790, 0.165, fric_tex, fi=0.018, fo=0.015)

    # Combine confident vocal vowel body + well-proportioned consonants (0.35-0.55 vs vowel!) + outro bloom
    vocal_dry = np.hypot(1.30 * vocal_voiced, 1.00 * vocal_cons)
    vocal_mag = _apply_vocal_reverb_tail(vocal_dry, freqs, times_s)

    # Smooth vocal phrase presence gate (1.36-5.62 s & 6.17-10.43 s)
    vocal_presence = np.maximum(
        _window_cos(times_s, 1.35, 5.63, fade_in=0.05, fade_out=0.05),
        _window_cos(times_s, 6.16, 10.44, fade_in=0.05, fade_out=0.07),
    )

    return vocal_mag, vocal_presence, f0_hz, voiced_amp


def _paint_citypop_bass(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
) -> np.ndarray:
    """Paint bouncy punchy City-Pop / Neo-Soul synth bass locked tightly to 96 BPM
    (beat = 0.625 s) across A1-D2-G1-E1, warm & clean below 450 Hz during singing."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    bass_mag = np.zeros((n_f, n_t), dtype=np.float64)
    beat = 0.625

    bass_events = [
        # Bar 1 (0.000 - 2.500 s, Am9): bold A minor tonic anchor!
        (0.0, 0.48, 45, 1.04, 0.65),  # A2 (110 Hz) + A1 sub (55 Hz)
        (1.0, 0.44, 45, 0.94, 0.55),  # A2
        (2.0, 0.48, 45, 1.00, 0.65),  # A2
        (3.0, 0.44, 48, 0.88, 0.40),  # C3
        # Bar 2 (2.500 - 5.000 s, Dm9 -> G13 -> Am9)
        (4.0, 0.48, 38, 1.00, 0.28),  # D2 (73.4 Hz) Dm9
        (5.0, 0.46, 41, 0.98, 0.24),  # F2 (87.3 Hz, strong minor 6th!)
        (6.0, 0.46, 43, 0.84, 0.46),  # G2 (98.0 Hz) + G1 sub G13
        (7.0, 0.46, 45, 0.96, 0.60),  # A2
        # Bar 3 (5.000 - 7.500 s, Am9 -> E7 bridge -> Am9)
        (8.0, 0.48, 45, 1.00, 0.65),  # A2 under 下
        (9.0, 0.48, 40, 0.96, 0.46),  # E2 (82.4 Hz) + E1 sub E7 bridge!
        (10.0, 0.48, 45, 1.02, 0.65), # A2 Phrase 2 downbeat
        (11.0, 0.44, 48, 0.88, 0.40), # C3
        # Bar 4 (7.500 - 10.000 s, Dm9 -> G13 -> E7 -> Am9)
        (12.0, 0.48, 41, 0.98, 0.24), # F2/Dm9
        (13.0, 0.46, 43, 0.84, 0.46), # G2 G13
        (14.0, 0.48, 40, 0.94, 0.46), # E2 E7 dominant
        (15.0, 0.48, 45, 1.02, 0.65), # A2 Am9 tonic
        # Outro (10.000 - 12.000 s, Am9 resolution)
        (16.0, 0.48, 45, 1.00, 0.65), # A2 beat 1
        (17.0, 1.25, 45, 1.04, 0.70), # A2 warm sustained tonic fade
    ]

    harm_weights = [1.00, 0.72, 0.20, 0.10]

    for b_idx, dur, midi, vel, sub_r in bass_events:
        t0 = b_idx * beat
        # Bouncy tighter City-Pop synth bass decay on beat grid (warm sustain on final outro note)
        eff_dur = dur if dur > 0.75 else 0.36
        t1 = min(t0 + eff_dur + 0.06, times_s[-1])
        idx = np.where((times_s >= t0) & (times_s <= t1))[0]
        if idx.size == 0:
            continue

        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        f_inst = f0 * (1.0 + 0.014 * np.exp(-dt / 0.016))
        atk = _smooth_step(dt, 0.0, 0.007)
        rel = 1.0 - _smooth_step(times_s[idx], t0 + eff_dur - 0.015, t0 + eff_dur + 0.055)
        tau_base = 0.88 if dur > 0.75 else 0.25

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        f_sub = 0.5 * f_inst
        if f0 >= 78.0:
            env_sub = atk * np.exp(-dt / (1.15 * tau_base)) * rel
            sub_g = np.exp(-0.5 * ((F - f_sub[None, :]) / 11.5) ** 2) * _highpass_safe(F, 34.0, order=4.0)
            note_spec = np.hypot(note_spec, (sub_r * env_sub[None, :]) * sub_g)

        for k, w in enumerate(harm_weights, start=1):
            fk = k * f_inst[None, :]
            tau_k = tau_base / (1.0 + 0.65 * (k - 1))
            env_k = atk * np.exp(-dt / tau_k) * rel
            sig = 10.8 + 0.40 * (k - 1)
            note_spec = np.hypot(note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2))

        # Punchy warm synth bass attack pop (95-440 Hz, strictly below vocal formants, locks 96 BPM!)
        pop_env = _smooth_step(dt, 0.0, 0.005) * np.exp(-dt / 0.015)
        pop_f = _highpass_safe(F, 95.0, order=3.0) * _lowpass_safe(F, 440.0, order=3.5)
        note_spec = np.hypot(note_spec, (0.20 * pop_env[None, :]) * pop_f)

        pocket_gain = 0.96 - 0.08 * vocal_presence[idx]
        bass_mag[:, idx] = np.hypot(bass_mag[:, idx], vel * pocket_gain[None, :] * note_spec)

    # Cleanly roll off bass upper partials above 440 Hz during singing
    bass_pocket = 1.0 - vocal_presence[None, :] * 0.86 * _smooth_step(F, 380.0, 540.0)
    return bass_mag * bass_pocket


def _paint_rhodes(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    f0_hz: np.ndarray,
    voiced_amp: np.ndarray,
) -> np.ndarray:
    """Paint lush Rhodes electric piano chords (Am9 - Dm9 - G13 - E7 - Am9)
    with warm <550 Hz chord body during singing, deep -15 dB vocal-pocket ducking
    in 600-3500 Hz, and sparkling electric-bell tine pings in Intro/Bridge/Outro."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    rhodes_raw = np.zeros((n_f, n_t), dtype=np.float64)
    beat = 0.625

    AM9_INTRO = [45, 57, 60, 64, 67, 71]      # A2, A3, C4, E4, G4, B4
    AM9_COMP  = [45, 57, 60, 64, 67, 71]
    DM9_COMP  = [50, 53, 57, 60, 65]          # D3, F3, A3, C4, F4
    G13_COMP  = [43, 53, 59, 64]              # G2, F3, B3, E4
    E7_COMP   = [52, 56, 59, 62, 64]          # E3, G#3, B3, D4, E4
    AM9_OUTRO = [45, 57, 60, 64, 67, 71, 69]  # + A4 warm resolution

    # (beat_pos, dur_s, chord_midis, roll_step_s, vel, tine_amt) — tight 96 BPM comping stabs!
    chords = [
        # Bar 1 (Intro + 小/雨): Am9
        (0.00, 0.44, AM9_INTRO, 0.014, 1.00, 0.88),
        (1.00, 0.40, AM9_COMP,  0.005, 0.90, 0.65),
        (2.00, 0.38, AM9_COMP,  0.004, 0.86, 0.25),
        (3.00, 0.36, AM9_COMP,  0.004, 0.80, 0.00),
        # Bar 2 (雨/慢/慢/落): Dm9 -> G13 -> Am9
        (4.00, 0.38, DM9_COMP,  0.004, 0.90, 0.00),
        (5.00, 0.38, DM9_COMP,  0.004, 0.86, 0.00),
        (6.00, 0.36, G13_COMP,  0.004, 0.76, 0.00),
        (7.00, 0.38, AM9_COMP,  0.004, 0.86, 0.00),
        # Bar 3 (下 + Bridge E7 + 城/市 Am9)
        (8.00, 0.38, AM9_COMP,  0.004, 0.88, 0.00),
        (9.00, 0.44, E7_COMP,   0.008, 0.98, 0.85),  # crisp E7 bridge turnaround!
        (10.00, 0.38, AM9_COMP, 0.004, 0.86, 0.00),
        (11.00, 0.36, AM9_COMP, 0.004, 0.80, 0.00),
        # Bar 4 (灯 Dm9 -> 火 G13 -> 闪 E7 -> 烁 Am9)
        (12.00, 0.38, DM9_COMP, 0.004, 0.88, 0.00),
        (13.00, 0.36, G13_COMP, 0.004, 0.76, 0.00),
        (14.00, 0.38, E7_COMP,  0.004, 0.84, 0.00),
        (15.00, 0.38, AM9_COMP, 0.004, 0.90, 0.00),
        # Outro (10.00 - 11.95 s): Lush rolled Am9 tonic resolution!
        (16.00, 0.40, AM9_COMP, 0.005, 0.92, 0.35),
        (17.00, 1.35, AM9_OUTRO, 0.022, 1.04, 0.92),
    ]

    harm_weights = [1.00, 0.26, 0.08, 0.025]
    tremolo = 1.0 + 0.08 * np.sin(2.0 * math.pi * 3.2 * times_s)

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
            atk = _smooth_step(dt, 0.0, 0.007)
            rel = 1.0 - _smooth_step(times_s[idx], t0 + dur - 0.020, t0 + dur + 0.060)
            tau_body = 1.05 if dur > 0.95 else 0.24

            # Favor A minor harmonic pillars (A tonic, F minor-6th, C minor-3rd, D subdominant)
            pc = midi % 12
            if pc == 9:
                note_bal = 1.38
            elif pc == 5:
                note_bal = 1.28
            elif pc == 0:
                note_bal = 1.12
            elif pc == 2:
                note_bal = 1.00
            elif pc == 4:
                note_bal = 0.84
            else:
                note_bal = 0.78

            note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
            for k, w in enumerate(harm_weights, start=1):
                fk = k * f0
                if fk > 4000.0:
                    break
                tau_k = tau_body / (1.0 + 0.92 * (k - 1))
                env_k = atk * np.exp(-dt / tau_k) * rel * tremolo[idx]
                sig = 11.2 + 0.35 * (k - 1)
                note_spec = np.hypot(
                    note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2)
                )

            # Electric-bell tine pings strictly in Intro/Bridge/Outro (zero clutter during vocals!)
            if tine_amt > 0.0:
                tine_env = tine_amt * _smooth_step(dt, 0.0, 0.008) * np.exp(-dt / 0.042) * rel
                for mult, tw in [(4.00, 0.068), (5.42, 0.036)]:
                    ft = f0 * mult
                    if 900.0 <= ft <= 3600.0:
                        note_spec = np.hypot(
                            note_spec, (tw * tine_env[None, :]) * np.exp(-0.5 * ((F - ft) / 16.5) ** 2)
                        )

            gain = 0.58 * vel * note_bal
            rhodes_raw[:, idx] = np.hypot(rhodes_raw[:, idx], gain * note_spec)

    # Deep vocal-pocket ducking: warm <550 Hz chord cushion, -16 dB in 600-3500 Hz, -24 dB > 2200 Hz!
    mid_pocket = _smooth_step(F, 520.0, 660.0) * (1.0 - _smooth_step(F, 2100.0, 2500.0))
    hi_clear = _smooth_step(F, 2000.0, 2400.0)
    low_mid = _smooth_step(F, 360.0, 480.0) * (1.0 - _smooth_step(F, 520.0, 660.0))
    duck_db = (
        -16.5 * vocal_presence[None, :] * mid_pocket
        - 24.0 * vocal_presence[None, :] * hi_clear
        - 6.5 * vocal_presence[None, :] * low_mid
        - 3.5 * vocal_presence[None, :] * np.maximum(1.0 - mid_pocket - hi_clear - low_mid, 0.0)
    )

    # Extra dynamic -5.0 dB harmonic-collision notch right on active vocal k * F0(t) in 260-3500 Hz
    v_idx = np.where(voiced_amp > 0.06)[0]
    if v_idx.size > 0:
        f0_v = f0_hz[v_idx]
        env_v = np.clip(voiced_amp[v_idx], 0.0, 1.0)
        prox = np.zeros((n_f, v_idx.size), dtype=np.float64)
        for k in range(1, 10):
            fk = k * f0_v
            if float(np.min(fk)) > 3600.0:
                break
            prox = np.maximum(prox, np.exp(-0.5 * ((F - fk[None, :]) / 24.0) ** 2))
        n_band = _smooth_step(F, 230.0, 300.0) * (1.0 - _smooth_step(F, 3300.0, 3700.0))
        duck_db[:, v_idx] -= 5.0 * prox * (env_v[None, :] * n_band)

    return rhodes_raw * (10.0 ** (duck_db / 20.0))


def _paint_neon_chime(
    F: np.ndarray,
    times_s: np.ndarray,
) -> np.ndarray:
    """Paint dreamy retro City-Pop neon bell-chime arpeggio motif strictly in
    Intro (0.00 - 1.35 s) and Outro (10.45 - 11.90 s) in A minor."""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    chime_mag = np.zeros((n_f, n_t), dtype=np.float64)

    chime_notes = [
        # Intro (0.00 - 1.35 s): dreamy A minor neon raindrop motif
        (0.000, 0.46, 69, 0.88),  # A4 (440 Hz)
        (0.312, 0.44, 72, 0.82),  # C5 (523 Hz)
        (0.625, 0.46, 76, 0.78),  # E5 (659 Hz)
        (0.938, 0.36, 81, 0.80),  # A5 (880 Hz)
        (1.095, 0.25, 72, 0.68),  # C5
        # Outro (10.45 - 11.90 s): dreamy resolving sparkle fade
        (10.625, 0.65, 76, 0.76), # E5
        (10.938, 0.65, 72, 0.78), # C5
        (11.250, 0.65, 69, 0.90), # A4 tonic sparkle
        (11.400, 0.50, 81, 0.72), # A5 delicate shimmer
    ]

    for t0, dur, midi, vel in chime_notes:
        t1 = min(t0 + dur, times_s[-1])
        idx = np.where((times_s >= t0) & (times_s <= t1))[0]
        if idx.size == 0:
            continue
        dt = times_s[idx] - t0
        f0 = _midi_to_hz(midi)
        atk = _smooth_step(dt, 0.0, 0.011)
        rel = 1.0 - _smooth_step(times_s[idx], t1 - 0.060, t1)

        note_spec = np.zeros((n_f, idx.size), dtype=np.float64)
        for mult, w, tau in [(1.0, 1.00, 0.34), (2.0, 0.26, 0.19), (3.0, 0.10, 0.11), (4.18, 0.05, 0.042)]:
            fk = mult * f0
            if fk > 6200.0:
                continue
            env_k = atk * np.exp(-dt / tau) * rel
            sig = 11.5 + 0.6 * mult
            note_spec = np.hypot(note_spec, (w * env_k[None, :]) * np.exp(-0.5 * ((F - fk) / sig) ** 2))

        chime_mag[:, idx] = np.hypot(chime_mag[:, idx], 0.28 * vel * note_spec)

    gate = np.maximum(
        _window_cos(times_s, 0.00, 1.35, fade_in=0.01, fade_out=0.06),
        _window_cos(times_s, 10.45, 11.92, fade_in=0.04, fade_out=0.14),
    )
    return chime_mag * gate[None, :]


def _paint_citypop_drums(
    F: np.ndarray,
    times_s: np.ndarray,
    vocal_presence: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Paint tight 96 BPM (beat = 0.625 s) City-Pop / Neo-Soul drum groove:
    - Intro (0-1.35 s), Bridge (5.65-6.15 s), Outro (10.45-12.0 s):
      full punchy kick + crisp snare (body + wire snap) + glossy 8th-note hi-hats
      (smoothly shaped to prevent ±0.88 needle spikes!).
    - During singing (1.40-5.60 s & 6.20-10.40 s):
      ALL hi-hat & snare high-frequency noise (>2.2 kHz) ducked by -24 dB so
      2.2-8.0 kHz is spotless for Mandarin consonants, while warm kick (55-135 Hz,
      beats 1 & 3) and soft low snare body (170-270 Hz, beats 2 & 4) lock 96 BPM!"""
    n_f = F.shape[0]
    n_t = times_s.shape[0]
    beat = 0.625

    # Clean instrumental-only gate for >2.2 kHz drum sparkle (Intro, Bridge, Outro ONLY!)
    hi_drum_gate = np.maximum.reduce([
        _window_cos(times_s, 0.00, 1.34, fade_in=0.01, fade_out=0.05),
        _window_cos(times_s, 5.64, 6.14, fade_in=0.03, fade_out=0.05),
        _window_cos(times_s, 10.46, 11.20, fade_in=0.04, fade_out=0.18),
    ])
    # Duck >2.2 kHz drums by -40 dB (0.010) during singing -> ZERO hi-hat/snare streaks in 2.2-8.0 kHz!
    hi_drum_duck = 0.010 + 0.990 * hi_drum_gate

    # ------------------------------------------------------------------
    # 1. Warm Punchy Kick on Beats 1 & 3 (55-135 Hz, tight 96 BPM pulse)
    # ------------------------------------------------------------------
    kick_mag = np.zeros((n_f, n_t), dtype=np.float64)
    for b in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        t_k = b * beat
        t_end = min(t_k + 0.22, times_s[-1])
        idx = np.where((times_s >= t_k) & (times_s <= t_end))[0]
        if idx.size == 0:
            continue
        dt = times_s[idx] - t_k
        # Punchy warm R&B sub pitch sweep: 120 Hz -> 55 Hz
        f_kick = 55.0 + 65.0 * np.exp(-dt / 0.018)
        env_thump = _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / 0.048) * (1.0 - _smooth_step(dt, 0.13, 0.20))
        thump = np.exp(-0.5 * ((F - f_kick[None, :]) / 17.0) ** 2) * _highpass_safe(F, 36.0, order=4.0)

        # Warm punchy beater body strictly inside 95-175 Hz (zero >260 Hz clutter during singing!)
        env_punch = _smooth_step(dt, 0.0, 0.005) * np.exp(-dt / 0.016)
        punch = 0.52 * np.exp(-0.5 * ((F - 130.0) / 30.0) ** 2)

        vel = 1.02 if (b in (0, 8, 16)) else 0.96
        hit = vel * (thump * env_thump[None, :] + punch * env_punch[None, :])
        kick_mag[:, idx] = np.hypot(kick_mag[:, idx], hit)

    # ------------------------------------------------------------------
    # 2. Warm Low Snare Body (170-270 Hz) + Intro/Bridge/Outro Wire Snap
    #    ZERO >2.2 kHz snare wire hash during singing!
    # ------------------------------------------------------------------
    snare_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=2, f_passes=1, floor_lift=0.24)
    snare_body_f = (
        np.exp(-0.5 * ((F - 215.0) / 34.0) ** 2)
        * _highpass_safe(F, 145.0, order=4.0)
        * _lowpass_safe(F, 330.0, order=4.5)
    )
    snare_body_f /= max(float(np.max(snare_body_f)), 1e-6)

    snare_wire_f = (
        _highpass_safe(F, 1950.0, order=6.5)
        * _smooth_step(F, 1550.0, 2000.0)
        * _lowpass_safe(F, 6400.0, order=5.5)
        * (0.48 + 0.52 * np.exp(-0.5 * ((F - 3600.0) / 1100.0) ** 2))
    )
    snare_wire_f /= max(float(np.max(snare_wire_f)), 1e-6)

    snare_body_env = np.zeros(n_t, dtype=np.float64)
    snare_wire_env = np.zeros(n_t, dtype=np.float64)
    for b in (1, 3, 5, 7, 9, 11, 13, 15, 17):
        t_s = b * beat
        dt = np.maximum(times_s - t_s, 0.0)
        act = (times_s >= t_s) & (times_s <= t_s + 0.19)
        # Crisp warm body onset (6 ms) + smooth wire onset (14 ms, zero needle spikes!)
        hb = np.where(act, _smooth_step(dt, 0.0, 0.006) * np.exp(-dt / 0.040) * (1.0 - _smooth_step(dt, 0.12, 0.185)), 0.0)
        hw = np.where(act, _smooth_step(dt, 0.0, 0.014) * np.exp(-dt / 0.050) * (1.0 - _smooth_step(dt, 0.13, 0.185)), 0.0)
        vel = 1.00 if (b in (1, 9)) else (0.78 if b == 17 else 0.96)
        snare_body_env = np.maximum(snare_body_env, vel * hb)
        snare_wire_env = np.maximum(snare_wire_env, vel * hw)

    # Warm tight low snare body on beats 2 & 4 locks 96 BPM cleanly without touching vocal formants!
    body_gain = 0.80 - 0.10 * vocal_presence
    # Crisp snare wire ONLY in Intro/Bridge/Outro; -40 dB during singing!
    wire_gain = 0.105 * hi_drum_duck

    snare_mag = np.hypot(
        snare_body_f * (snare_body_env * body_gain)[None, :],
        snare_wire_f * (snare_wire_env * wire_gain)[None, :] * snare_tex,
    )

    # ------------------------------------------------------------------
    # 3. Glossy 8th-Note Hi-Hats (5.2 - 7.6 kHz)
    #    Full silky groove in Intro (0-1.35 s), Bridge (5.65-6.15 s), Outro (10.45-11.2 s);
    #    ducked -40 dB during singing -> ZERO vertical drum bars in 2.2-8.0 kHz!
    # ------------------------------------------------------------------
    hh_tex = _make_rayleigh_speckle(rng, n_f, n_t, t_passes=2, f_passes=1, floor_lift=0.24)
    hh_band = (
        _highpass_safe(F, 5200.0, order=8.0)
        * _smooth_step(F, 4750.0, 5250.0)
        * _lowpass_safe(F, 7650.0, order=6.5)
        * (0.56 + 0.44 * np.exp(-0.5 * ((F - 6400.0) / 860.0) ** 2))
    )
    for fc_ring in (5620.0, 6360.0, 7180.0):
        hh_band += 0.12 * np.exp(-0.5 * ((F - fc_ring) / 52.0) ** 2)
    hh_band /= max(float(np.max(hh_band)), 1e-6)

    hh_env = np.zeros(n_t, dtype=np.float64)
    for step_8 in range(36):
        t_h = step_8 * (0.5 * beat)
        if t_h > 11.05:
            break
        is_onbeat = (step_8 % 2) == 0
        vel = 1.00 if is_onbeat else 0.50
        tau = 0.044 if is_onbeat else 0.032
        dt = np.maximum(times_s - t_h, 0.0)
        act = (times_s >= t_h) & (times_s <= t_h + 0.14)
        h = np.where(act, _smooth_step(dt, 0.0, 0.011) * np.exp(-dt / tau) * (1.0 - _smooth_step(dt, 0.095, 0.138)), 0.0)
        out_taper = 1.0 - 0.55 * _smooth_step(times_s, 10.45, 11.15)
        hh_env = np.maximum(hh_env, vel * h * out_taper)

    hh_gain = 0.095 * hi_drum_duck
    hh_mag = hh_band * (hh_env * hh_gain)[None, :] * hh_tex

    return np.hypot(np.hypot(kick_mag, snare_mag), hh_mag)


def paint_spectrogram(freqs, times):
    """Paint 《小雨慢慢落下》 (Mandarin City-Pop / Neo-Soul R&B, 12.0 s, 96 BPM, A minor)
    directly onto a 2D STFT magnitude canvas in [-80.0, 0.0] dB (float64)."""
    freqs_arr = np.asarray(freqs, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    F = freqs_arr[:, None]  # (513, 1)

    rng = np.random.default_rng(2026196)

    vocal_mag, vocal_presence, f0_hz, voiced_amp = _paint_mandarin_vocals(F, freqs_arr, times_arr, rng)
    bass_mag = _paint_citypop_bass(F, times_arr, vocal_presence)
    rhodes_mag = _paint_rhodes(F, times_arr, vocal_presence, f0_hz, voiced_amp)
    chime_mag = _paint_neon_chime(F, times_arr)
    drums_mag = _paint_citypop_drums(F, times_arr, vocal_presence, rng)

    # Whisper-quiet warm studio ambience floor
    room_tex = _make_rayleigh_speckle(rng, freqs_arr.size, times_arr.size, t_passes=2, f_passes=2, floor_lift=0.30)
    room_mag = 4.5e-5 * _lowpass_safe(F, 820.0, order=2.5) * room_tex

    # Incoherent energy summation across all musical stems via np.hypot
    inst_mag = np.hypot(np.hypot(bass_mag, rhodes_mag), np.hypot(chime_mag, drums_mag))
    total_mag = np.hypot(np.hypot(vocal_mag, inst_mag), room_mag)

    # Clean DC guard + click-free global fade-in (14 ms) and outro fade-out (360 ms)
    dc_guard = _highpass_safe(F, 28.0, order=4.0)
    global_fade = _smooth_step(times_arr, 0.0, 0.014) * (1.0 - _smooth_step(times_arr, 11.64, 12.00))
    total_mag = total_mag * dc_guard * global_fade[None, :]

    peak = float(np.max(total_mag))
    if peak > 0.0:
        total_mag = total_mag / peak

    S_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    S_db = np.clip(S_db, -80.0, 0.0).astype(np.float64)
    S_db -= float(np.max(S_db))
    S_db = np.clip(S_db, -80.0, 0.0)
    return S_db
