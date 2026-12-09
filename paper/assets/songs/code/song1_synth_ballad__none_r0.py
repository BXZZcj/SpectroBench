import math
import numpy as np


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _kf(
    t: float,
    midi: float,
    amp: float,
    f1: float,
    f2: float,
    f3: float,
    f4: float = 3900.0,
    b1: float = 80.0,
    b2: float = 115.0,
    b3: float = 148.0,
    b4: float = 210.0,
    a2: float = 0.72,
    a3: float = 0.35,
    a4: float = 0.17,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1720.0,
) -> tuple:
    return (
        t,
        midi,
        amp,
        f1,
        f2,
        f3,
        f4,
        b1,
        b2,
        b3,
        b4,
        a2,
        a3,
        a4,
        vib,
        nasal,
        fzero,
    )


def _make_noise_texture(n_freqs: int, n_times: int, seed: int) -> np.ndarray:
    """Create STFT-realistic correlated Rayleigh magnitude speckle (RMS = 1)."""
    rng = np.random.default_rng(seed)
    raw = np.sqrt(rng.exponential(1.0, size=(n_freqs, n_times)))
    sm = raw.copy()
    if n_times >= 3:
        sm[:, 1:-1] = 0.25 * raw[:, :-2] + 0.50 * raw[:, 1:-1] + 0.25 * raw[:, 2:]
    sm2 = sm.copy()
    if n_freqs >= 3:
        sm2[1:-1, :] = 0.25 * sm[:-2, :] + 0.50 * sm[1:-1, :] + 0.25 * sm[2:, :]
    rms = float(np.sqrt(np.mean(sm2 * sm2)))
    return sm2 / max(rms, 1e-8)


def _bandpass_profile(
    freqs: np.ndarray,
    f_lo: float,
    f_hi: float,
    slope_lo: float = 260.0,
    slope_hi: float = 320.0,
) -> np.ndarray:
    lo = 1.0 / (1.0 + np.exp(-np.clip((freqs - f_lo) / slope_lo, -40.0, 40.0)))
    hi = 1.0 / (1.0 + np.exp(np.clip((freqs - f_hi) / slope_hi, -40.0, 40.0)))
    return lo * hi


def _paint_fricative(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    noise_tex: np.ndarray,
    t0: float,
    t1: float,
    f_lo: float,
    f_hi: float,
    f_peak: float,
    peak_bw: float,
    amp: float,
    attack: float = 0.018,
    release: float = 0.018,
    floor_mix: float = 0.25,
    slope_lo: float = 240.0,
    slope_hi: float = 340.0,
) -> None:
    idx = np.where((times >= t0) & (times <= t1))[0]
    if idx.size == 0:
        return
    t_seg = times[idx]
    dur = max(t1 - t0, 1e-4)
    atk = min(attack, 0.45 * dur)
    rel = min(release, 0.45 * dur)

    env_t = np.ones_like(t_seg)
    if atk > 1e-5:
        u_a = np.clip((t_seg - t0) / atk, 0.0, 1.0)
        env_t *= 0.5 - 0.5 * np.cos(math.pi * u_a)
    if rel > 1e-5:
        u_r = np.clip((t1 - t_seg) / rel, 0.0, 1.0)
        env_t *= 0.5 - 0.5 * np.cos(math.pi * u_r)

    bp = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=slope_lo, slope_hi=slope_hi)
    peak_shape = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
    spec_f = bp * (floor_mix + (1.0 - floor_mix) * peak_shape)
    sp_max = float(np.max(spec_f))
    if sp_max > 1e-8:
        spec_f = spec_f / sp_max

    patch = amp * spec_f[:, None] * env_t[None, :] * noise_tex[:, idx]
    canvas[:, idx] = np.hypot(canvas[:, idx], patch)


def _paint_burst(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    noise_tex: np.ndarray,
    t_burst: float,
    dur: float,
    f_lo: float,
    f_hi: float,
    f_peak: float,
    peak_bw: float,
    amp: float,
    tau: float = 0.016,
    floor_mix: float = 0.30,
) -> None:
    t_end = t_burst + dur
    idx = np.where((times >= t_burst) & (times <= t_end))[0]
    if idx.size == 0:
        return
    dt = times[idx] - t_burst
    atk = 1.0 - np.exp(-dt / 0.0035)
    dec = np.exp(-dt / max(tau, 1e-4))
    tail_u = np.clip((t_end - times[idx]) / min(0.014, 0.4 * dur), 0.0, 1.0)
    tail = 0.5 - 0.5 * np.cos(math.pi * tail_u)
    env_t = atk * dec * tail
    em = float(np.max(env_t))
    if em > 1e-8:
        env_t = env_t / em

    bp = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=220.0, slope_hi=360.0)
    peak_shape = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
    spec_f = bp * (floor_mix + (1.0 - floor_mix) * peak_shape)
    sp_max = float(np.max(spec_f))
    if sp_max > 1e-8:
        spec_f = spec_f / sp_max

    patch = amp * spec_f[:, None] * env_t[None, :] * noise_tex[:, idx]
    canvas[:, idx] = np.hypot(canvas[:, idx], patch)


def _lorentz_resonator(
    f_col: np.ndarray,
    fc: np.ndarray,
    bw: np.ndarray,
    power: float = 0.65,
) -> np.ndarray:
    half_bw = np.maximum(0.5 * bw, 15.0)
    d = (f_col - fc[None, :]) / half_bw[None, :]
    return np.power(1.0 + d * d, -power)


def _build_vocal_layers(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_vocal: np.ndarray,
    noise_asp: np.ndarray,
) -> np.ndarray:
    """Paint intelligible English singing voice: glottal harmonics + formants + consonants."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    # Keyframe tracks for voiced segments (16 parameters excluding timestamp)
    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    # Phrase 1 (1.40 - 5.60 s): "Starlight shines so bright"
    # Melody: [D4(62), F4(65), A4(69), G4(67), F4(65), D4(62)]
    # Phrase 2 (6.20 - 10.40 s): "Stay with me tonight"
    # Melody: [F4(65), G4(67), A4(69), Bb4(70), A4(69), D4(62)]
    islands = [
        # Island 1: "Star-light" voiced core (/ɑrlaɪ/)
        [
            _kf(1.615, 61.40, 0.00, 720, 1750, 2720, b1=85, a2=0.70, a3=0.35),
            _kf(1.645, 61.95, 0.84, 830, 1340, 2720, b1=85, a2=0.76, a3=0.35),
            _kf(1.700, 62.00, 0.91, 840, 1230, 2700, b1=85, a2=0.76, a3=0.35, vib=4.0),
            _kf(1.880, 62.00, 0.93, 840, 1230, 2700, b1=85, a2=0.76, a3=0.35, vib=18.0),
            _kf(2.020, 62.00, 0.89, 800, 1250, 2600, b1=85, a2=0.74, a3=0.36, vib=14.0),
            _kf(2.140, 62.00, 0.72, 520, 1300, 1740, b1=80, b2=110, b3=130, a2=0.65, a3=0.44, vib=4.0),
            _kf(2.225, 62.60, 0.46, 440, 1220, 2150, b1=80, a2=0.42, a3=0.26, vib=0.0),
            _kf(2.295, 64.40, 0.52, 380, 1150, 2850, b1=85, a2=0.30, a3=0.28, nasal=0.20, fzero=2050.0),
            _kf(2.365, 65.00, 0.78, 640, 1310, 2800, b1=85, a2=0.68, a3=0.34, nasal=0.0),
            _kf(2.440, 65.00, 0.92, 760, 1390, 2780, b1=85, a2=0.78, a3=0.35, vib=10.0),
            _kf(2.680, 65.00, 0.90, 760, 1390, 2780, b1=85, a2=0.78, a3=0.35, vib=19.0),
            _kf(2.860, 65.00, 0.84, 560, 1880, 2870, b1=80, b2=120, a2=0.70, a3=0.35, vib=14.0),
            _kf(2.990, 64.95, 0.72, 410, 2260, 2950, b1=75, b2=120, a2=0.66, a3=0.34, vib=6.0),
            _kf(3.020, 64.90, 0.38, 380, 1980, 2880, b1=75, a2=0.52, a3=0.28),
            _kf(3.040, 64.90, 0.00, 380, 1950, 2880, b1=75, a2=0.45, a3=0.25),
        ],
        # Island 2: "shines" voiced core (/aɪnz/)
        [
            _kf(3.515, 68.60, 0.00, 680, 1820, 2720, b1=85, a2=0.72, a3=0.36),
            _kf(3.550, 69.00, 0.86, 840, 1420, 2720, b1=85, a2=0.78, a3=0.36, vib=4.0),
            _kf(3.620, 69.00, 0.97, 860, 1340, 2720, b1=85, a2=0.80, a3=0.36, vib=14.0),
            _kf(3.790, 69.00, 0.95, 850, 1380, 2740, b1=85, a2=0.78, a3=0.36, vib=20.0),
            _kf(3.900, 69.00, 0.88, 620, 1850, 2880, b1=80, b2=120, a2=0.72, a3=0.36, vib=14.0),
            _kf(3.990, 69.00, 0.78, 450, 2220, 3020, b1=75, b2=120, a2=0.68, a3=0.35, vib=6.0),
            _kf(4.020, 69.00, 0.45, 420, 1850, 2700, b1=95, a2=0.12, a3=0.08, a4=0.04, nasal=0.92, fzero=1720.0),
            _kf(4.100, 68.95, 0.36, 410, 1800, 2700, b1=95, a2=0.10, a3=0.06, a4=0.03, nasal=0.65, fzero=1720.0),
            _kf(4.185, 68.90, 0.22, 390, 1750, 2650, b1=95, a2=0.06, a3=0.04, a4=0.02, nasal=0.30, fzero=1720.0),
            _kf(4.215, 68.90, 0.00, 390, 1750, 2650, b1=95, a2=0.05, a3=0.03, a4=0.02),
        ],
        # Island 3: "so bright" voiced core (/oʊ/ -> /b/ voice bar -> /raɪ/)
        [
            _kf(4.405, 67.00, 0.00, 480, 1350, 2680, b1=80, a2=0.64, a3=0.18, a4=0.09),
            _kf(4.435, 67.00, 0.79, 470, 960, 2680, b1=80, b2=105, a2=0.65, a3=0.18, a4=0.09),
            _kf(4.540, 67.00, 0.86, 460, 910, 2680, b1=80, b2=105, a2=0.62, a3=0.16, a4=0.08, vib=12.0),
            _kf(4.680, 67.00, 0.79, 395, 785, 2620, b1=75, b2=100, a2=0.55, a3=0.12, a4=0.06, vib=10.0),
            _kf(4.755, 66.80, 0.44, 360, 740, 2550, b1=75, a2=0.35, a3=0.08, a4=0.04),
            _kf(4.780, 65.50, 0.14, 330, 800, 2500, b1=90, a2=0.03, a3=0.02, a4=0.01),
            _kf(4.835, 65.00, 0.13, 330, 850, 2400, b1=90, a2=0.03, a3=0.02, a4=0.01),
            _kf(4.860, 65.00, 0.66, 420, 1080, 1740, b1=80, b2=110, b3=130, a2=0.62, a3=0.44, a4=0.15),
            _kf(4.920, 65.00, 0.79, 460, 1160, 1750, b1=80, b2=110, b3=130, a2=0.68, a3=0.45, a4=0.16),
            _kf(4.990, 65.00, 0.91, 760, 1390, 2760, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=8.0),
            _kf(5.170, 65.00, 0.93, 760, 1390, 2760, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=15.0),
            _kf(5.265, 62.00, 0.88, 640, 1740, 2840, b1=82, b2=120, a2=0.72, a3=0.35, a4=0.17, vib=10.0),
            _kf(5.420, 62.00, 0.82, 415, 2260, 2940, b1=75, b2=120, a2=0.66, a3=0.34, a4=0.16, vib=18.0),
            _kf(5.480, 61.90, 0.40, 390, 1980, 2880, b1=75, a2=0.50, a3=0.25, a4=0.12),
            _kf(5.500, 61.90, 0.00, 390, 1950, 2880, b1=75, a2=0.45, a3=0.22, a4=0.10),
        ],
        # Island 4: "Stay with" voiced core (/eɪwɪ/)
        [
            _kf(6.415, 64.50, 0.00, 520, 1900, 2800, b1=80, a2=0.72, a3=0.36, a4=0.18),
            _kf(6.450, 65.00, 0.86, 560, 2110, 2810, b1=80, b2=115, a2=0.76, a3=0.36, a4=0.18),
            _kf(6.580, 65.00, 0.94, 560, 2110, 2810, b1=80, b2=115, a2=0.76, a3=0.36, a4=0.18, vib=16.0),
            _kf(6.750, 65.00, 0.92, 510, 2240, 2880, b1=78, b2=118, a2=0.74, a3=0.36, a4=0.18, vib=19.0),
            _kf(6.940, 65.00, 0.84, 385, 2450, 3050, b1=75, b2=120, a2=0.72, a3=0.35, a4=0.18, vib=12.0),
            _kf(7.030, 65.60, 0.45, 380, 1450, 2700, b1=78, a2=0.50, a3=0.22, a4=0.10),
            _kf(7.105, 66.80, 0.54, 380, 780, 2550, b1=78, b2=100, a2=0.58, a3=0.16, a4=0.07),
            _kf(7.195, 67.00, 0.82, 430, 2220, 2800, b1=78, b2=118, a2=0.76, a3=0.34, a4=0.16, vib=4.0),
            _kf(7.360, 67.00, 0.82, 430, 2260, 2820, b1=78, b2=118, a2=0.76, a3=0.34, a4=0.16, vib=10.0),
            _kf(7.435, 67.00, 0.48, 420, 1850, 2750, b1=78, a2=0.55, a3=0.26, a4=0.12),
            _kf(7.460, 67.00, 0.00, 420, 1800, 2750, b1=78, a2=0.45, a3=0.22, a4=0.10),
        ],
        # Island 5: "me" (/mi/)
        [
            _kf(7.560, 68.80, 0.00, 410, 1250, 2600, b1=95, a2=0.09, a3=0.06, a4=0.03, nasal=0.95, fzero=1250.0),
            _kf(7.590, 69.00, 0.44, 410, 1250, 2600, b1=95, a2=0.09, a3=0.06, a4=0.03, nasal=0.95, fzero=1250.0),
            _kf(7.690, 69.00, 0.46, 410, 1350, 2650, b1=95, a2=0.11, a3=0.07, a4=0.03, nasal=0.92, fzero=1250.0),
            _kf(7.745, 69.00, 0.92, 425, 2580, 3080, f4=4000, b1=75, b2=115, a2=0.72, a3=0.44, a4=0.22, nasal=0.0, vib=4.0),
            _kf(7.850, 69.00, 0.98, 425, 2640, 3100, f4=4000, b1=75, b2=115, a2=0.74, a3=0.46, a4=0.22, vib=16.0),
            _kf(8.200, 69.00, 0.94, 425, 2640, 3100, f4=4000, b1=75, b2=115, a2=0.74, a3=0.46, a4=0.22, vib=21.0),
            _kf(8.310, 68.95, 0.45, 425, 2580, 3060, f4=3980, b1=75, a2=0.65, a3=0.38, a4=0.18, vib=6.0),
            _kf(8.345, 68.95, 0.00, 425, 2500, 3050, f4=3950, b1=75, a2=0.55, a3=0.32, a4=0.15),
        ],
        # Island 6: "to-night" voiced core (/ənaɪ/, Bb4 -> A4 -> resolving D4)
        [
            _kf(8.495, 69.80, 0.00, 480, 1780, 2780, b1=85, b2=120, a2=0.68, a3=0.32, a4=0.16),
            _kf(8.535, 70.00, 0.72, 490, 1390, 2780, b1=85, b2=120, a2=0.70, a3=0.32, a4=0.16),
            _kf(8.720, 70.00, 0.76, 490, 1390, 2780, b1=85, b2=120, a2=0.70, a3=0.32, a4=0.16, vib=10.0),
            _kf(8.855, 69.50, 0.58, 450, 1680, 2740, b1=90, a2=0.42, a3=0.20, a4=0.10, nasal=0.45, fzero=1750.0),
            _kf(8.895, 69.00, 0.45, 420, 1820, 2720, b1=95, a2=0.10, a3=0.07, a4=0.03, nasal=0.95, fzero=1750.0),
            _kf(9.005, 69.00, 0.48, 420, 1820, 2720, b1=95, a2=0.12, a3=0.08, a4=0.04, nasal=0.92, fzero=1750.0),
            _kf(9.060, 69.00, 0.94, 840, 1420, 2730, b1=85, a2=0.80, a3=0.38, a4=0.18, nasal=0.0, vib=4.0),
            _kf(9.160, 69.00, 1.00, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=18.0),
            _kf(9.530, 69.00, 0.98, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=24.0),
            _kf(9.650, 62.00, 0.95, 830, 1360, 2740, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=12.0),
            _kf(9.850, 62.00, 0.92, 780, 1480, 2780, b1=85, a2=0.76, a3=0.36, a4=0.17, vib=25.0),
            _kf(10.040, 62.00, 0.86, 520, 1980, 2890, b1=80, b2=120, a2=0.70, a3=0.35, a4=0.16, vib=22.0),
            _kf(10.200, 62.00, 0.74, 415, 2280, 2940, b1=75, b2=120, a2=0.66, a3=0.34, a4=0.16, vib=12.0),
            _kf(10.255, 61.90, 0.36, 390, 1980, 2880, b1=75, a2=0.50, a3=0.25, a4=0.12),
            _kf(10.280, 61.90, 0.00, 390, 1950, 2880, b1=75, a2=0.45, a3=0.22, a4=0.10),
        ],
    ]

    for island in islands:
        for i in range(len(island) - 1):
            kf0 = island[i]
            kf1 = island[i + 1]
            t0 = kf0[0]
            t1 = kf1[0]
            if t1 <= t0:
                continue
            mask = (times >= t0) & (times <= t1)
            if not np.any(mask):
                continue
            u = (times[mask] - t0) / (t1 - t0)
            w = 0.5 - 0.5 * np.cos(math.pi * u)
            for p_idx in range(16):
                tracks[p_idx, mask] = (1.0 - w) * kf0[p_idx + 1] + w * kf1[p_idx + 1]
            active[mask] = True

    vocal_voiced = np.zeros((n_freqs, n_times), dtype=np.float64)
    idx = np.where(active & (tracks[1] > 1e-4))[0]
    if idx.size > 0:
        t_act = times[idx]
        midi_t = tracks[0, idx]
        amp_t = tracks[1, idx]
        f1_t = tracks[2, idx]
        f2_t = tracks[3, idx]
        f3_t = tracks[4, idx]
        f4_t = tracks[5, idx]
        b1_t = tracks[6, idx]
        b2_t = tracks[7, idx]
        b3_t = tracks[8, idx]
        b4_t = tracks[9, idx]
        a2_t = tracks[10, idx]
        a3_t = tracks[11, idx]
        a4_t = tracks[12, idx]
        vib_t = tracks[13, idx]
        nasal_t = tracks[14, idx]
        fzero_t = tracks[15, idx]

        # Natural singing vibrato at 5.2 Hz
        vib_semi = (vib_t / 100.0) * np.sin(2.0 * math.pi * 5.2 * t_act)
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)

        # Vocal-tract formant resonators (F1..F4 + sub-F1 chest passband + nasal antiformant)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.65)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.65)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.65)
        l4 = _lorentz_resonator(f_col, f4_t, b4_t, power=0.65)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4
        chest_shelf = 0.25 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 70.0, 200.0), 4.0)
        )
        h_vt = h_vt + chest_shelf

        # Nasal antiformant notch
        notch = 1.0 - 0.85 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 280.0) ** 2
        )
        h_vt = h_vt * notch

        # Normalize peak formant gain per frame for consistent syllable dynamics
        h_peak = np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        h_vt = h_vt / h_peak

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f_max = float(freqs[-1]) + 100.0
        for k in range(1, 28):
            fk = k * f0_act
            if float(np.min(fk)) > f_max:
                break
            sigma_k = min(21.5, 14.8 + 0.32 * k)
            glottal_w = 1.0 / (1.0 + np.power(fk / 4300.0, 2.4))
            diff = (f_col - fk[None, :]) / sigma_k
            comb += glottal_w[None, :] * np.exp(-0.5 * diff * diff)

        # Subtle airy pop breathiness shaped by the same vocal tract formants
        high_air = 0.35 + 0.65 / (1.0 + np.exp(-np.clip((f_col - 1400.0) / 350.0, -40.0, 40.0)))
        asp = (
            0.055
            * (1.0 - 0.65 * nasal_t[None, :])
            * h_vt
            * high_air
            * noise_asp[:, idx]
        )

        vocal_voiced[:, idx] = amp_t[None, :] * np.hypot(comb * h_vt, asp)

    # Unvoiced consonants (sibilants, fricatives, stop bursts & aspiration)
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Phrase 1: "Starlight shines so bright"
    # "Star": /s/ (1.40 - 1.54), /t/ closure (1.54 - 1.585), /t/ burst (1.585 - 1.625)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.400, 1.540, 4300.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.020, release=0.015,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.585, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    # "-light": /t/ closure (3.040 - 3.095), /t/ burst (3.095 - 3.160)
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.095, 0.065, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.020,
    )
    # "shines": /ʃ/ (3.320 - 3.525, concentrated 2.2-6.1 kHz peaking ~3.15 kHz)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.320, 3.525, 2150.0, 6100.0, 3150.0, 880.0, amp=0.28, attack=0.025, release=0.018, floor_mix=0.20,
    )
    # "shines" final /z/ frication (4.100 - 4.220, layered over voice bar)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.100, 4.220, 4300.0, 7800.0, 6200.0, 1200.0, amp=0.17, attack=0.016, release=0.020,
    )
    # "so": /s/ (4.280 - 4.415)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.280, 4.415, 4400.0, 7900.0, 6400.0, 1150.0, amp=0.28, attack=0.018, release=0.015,
    )
    # "bright": /b/ low-mid diffuse burst (4.835 - 4.865)
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.835, 0.030, 450.0, 2800.0, 1150.0, 680.0, amp=0.17, tau=0.013, floor_mix=0.35,
    )
    # "bright": final /t/ closure (5.500 - 5.545), /t/ burst (5.545 - 5.600)
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        5.545, 0.055, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.018,
    )

    # Phrase 2: "Stay with me tonight"
    # "Stay": /s/ (6.200 - 6.340), /t/ closure (6.340 - 6.385), /t/ burst (6.385 - 6.425)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.200, 6.340, 4400.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.020, release=0.015,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.385, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    # "with": final soft dental /θ/ (7.460 - 7.560)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        7.460, 7.560, 1800.0, 7600.0, 5100.0, 1950.0, amp=0.115, attack=0.015, release=0.015, floor_mix=0.55,
    )
    # "to-": aspirated /t/ closure (8.400 - 8.445), burst + aspiration (8.445 - 8.505)
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        8.445, 0.060, 2300.0, 7600.0, 4500.0, 1500.0, amp=0.27, tau=0.024,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        8.460, 8.505, 1100.0, 3800.0, 1650.0, 750.0, amp=0.10, attack=0.008, release=0.012, floor_mix=0.35,
    )
    # "-night": final /t/ closure (10.280 - 10.335), /t/ burst (10.335 - 10.400)
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        10.335, 0.065, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.28, tau=0.020,
    )

    return np.hypot(vocal_voiced, vocal_unvoiced)


def _build_vocal_activity(times: np.ndarray) -> np.ndarray:
    """Smooth [0, 1] envelope marking Phrase 1 (1.4-5.6 s) and Phrase 2 (6.2-10.4 s)."""
    v_act = np.zeros_like(times)
    for t_on, t_off in ((1.36, 5.62), (6.16, 10.42)):
        rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - (t_on - 0.06)) / 0.10, 0.0, 1.0))
        fall = 0.5 - 0.5 * np.cos(math.pi * np.clip(((t_off + 0.08) - times) / 0.12, 0.0, 1.0))
        v_act = np.maximum(v_act, rise * fall)
    return v_act


def _build_bass_layer(freqs: np.ndarray, times: np.ndarray, v_act: np.ndarray) -> np.ndarray:
    """Warm pulsing analog synthwave bass (60 - 380 Hz)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # (t0, t1, root_midi, sub_boost_k2)
    # Chords: Dm9 (0-3.6), Bbmaj7 (3.6-6.0), Fmaj7 (6.0-8.4), Csus2 (8.4-9.0), A7 (9.0-9.6), Dm9 (9.6-12.0)
    bass_prog = [
        (0.00, 3.60, 38.0, 0.85),   # D2 (73.4 Hz)
        (3.60, 6.00, 34.0, 1.18),   # Bb1 (58.3 Hz) with warm octave Bb2
        (6.00, 8.40, 41.0, 0.82),   # F2 (87.3 Hz)
        (8.40, 9.00, 36.0, 1.05),   # C2 (65.4 Hz)
        (9.00, 9.60, 33.0, 1.22),   # A1 (55.0 Hz) with warm octave A2
        (9.60, 12.00, 38.0, 0.85),  # D2 (73.4 Hz)
    ]

    # 8th-note synthwave pulse at 100 BPM (step = 0.30 s) through 10.20 s, then sustained pedal
    step = 0.30
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 230.0, dtype=np.float64)

    for n in range(34):  # 0.00 to 9.90 s (ending at 10.20 s)
        ts = n * step
        te = ts + step
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.0 if (n % 2 == 0) else 0.78
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.014, 0.0, 1.0))
        dec = 0.42 + 0.58 * np.exp(-dt / 0.14)
        pulse_env[idx] = accent * atk * dec
        cutoff_t[idx] = 220.0 + 270.0 * np.exp(-dt / 0.075)

    # Sustained resolving pedal in Outro (10.20 - 12.00 s)
    out_idx = np.where(times >= 10.20)[0]
    if out_idx.size > 0:
        dt_o = times[out_idx] - 10.20
        atk_o = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt_o / 0.04, 0.0, 1.0))
        pulse_env[out_idx] = (0.55 + 0.45 * atk_o) * np.exp(-dt_o / 2.2)
        cutoff_t[out_idx] = 250.0 + 110.0 * np.exp(-dt_o / 0.6)

    # Slightly warmer bass filter during vocals so upper bass harmonics stay clear of F1
    cutoff_t = cutoff_t * (1.0 - 0.18 * v_act)
    level_t = (0.42 - 0.06 * v_act) * pulse_env

    for t0, t1, midi_root, k2_w in bass_prog:
        fade = 0.045
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 > 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        f0 = _midi_to_hz(midi_root)
        fc_seg = cutoff_t[idx]
        patch = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for k in range(1, 8):
            fk = k * f0
            if fk > 1200.0:
                break
            harm_w = 0.85 if k == 1 else (k2_w if k == 2 else (1.0 / (k ** 1.15)))
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.0))
            g_f = np.exp(-0.5 * ((freqs - fk) / 14.5) ** 2)
            patch += harm_w * g_f[:, None] * lp[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Lush Juno-style detuned synthwave chord pad (Dm9 - Bbmaj7 - Fmaj7 - Csus2/A7 - Dm9)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Chord schedule: (t0, t1, [midi notes])
    chords = [
        (0.00, 3.60, [50.0, 53.0, 57.0, 60.0, 64.0]),   # Dm9: D3, F3, A3, C4, E4
        (3.60, 6.00, [46.0, 50.0, 53.0, 57.0, 62.0]),   # Bbmaj7: Bb2, D3, F3, A3, D4
        (6.00, 8.40, [53.0, 57.0, 60.0, 64.0]),          # Fmaj7: F3, A3, C4, E4
        (8.40, 9.00, [48.0, 50.0, 55.0, 62.0]),          # Csus2: C3, D3, G3, D4
        (9.00, 9.60, [45.0, 49.0, 52.0, 55.0]),          # A7: A2, C#3, E3, G3
        (9.60, 12.00, [50.0, 53.0, 57.0, 60.0, 64.0]),  # Dm9 resolving outro
    ]

    # Slow vintage analog filter breathing + subtle warm boost in Intro/Breath/Outro
    fc_t = 1850.0 + 480.0 * np.sin(2.0 * math.pi * 0.42 * times)
    swell_breath = 0.28 * np.exp(-0.5 * ((times - 5.95) / 0.28) ** 2)
    swell_outro = 0.25 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.35) / 0.50, 0.0, 1.0)))
    fc_t = fc_t * (1.0 + swell_breath + swell_outro)

    fade = 0.095
    for t0, t1, notes in chords:
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 == 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(t_seg / 0.14, 0.0, 1.0))
        else:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        fc_seg = fc_t[idx]
        voice_norm = 0.185 / math.sqrt(len(notes) / 4.0)

        for n_i, midi_n in enumerate(notes):
            f0 = _midi_to_hz(midi_n)
            note_w = 1.0 if n_i < 3 else 0.78
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 7):
                fk = k * f0
                if fk > 6200.0:
                    break
                sigma_k = 17.5 + 1.4 * k
                # Analog Juno chorus: twin slightly detuned oscillators (±6 cents)
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9965 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0035 * fk) / sigma_k) ** 2)
                )
                saw_w = 1.0 / (k ** 1.05)
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.3))
                voice_mag += (saw_w * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * win)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow)


def _build_shimmer_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Dreamy DX7-style bell shimmer arpeggio in Intro, Mid-Breath (Bb->F), and Outro."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    shimmer = np.zeros((n_freqs, n_times), dtype=np.float64)

    # (onset_s, midi_note, decay_tau, amp)
    bell_events = [
        # Intro Dm9 dreamy arpeggio (0.0 - 1.35 s)
        (0.02, 69.0, 0.30, 0.22),   # A4
        (0.32, 72.0, 0.30, 0.21),   # C5
        (0.62, 76.0, 0.32, 0.23),   # E5
        (0.92, 74.0, 0.28, 0.20),   # D5
        # Brief tasteful sparkle in word pause between "Starlight" and "shines"
        (3.18, 76.0, 0.18, 0.11),   # E5 whisper
        # Mid-breath lush shimmer (5.6 - 6.2 s, Bbmaj7 -> Fmaj7 chord bloom)
        (5.62, 65.0, 0.26, 0.23),   # F4
        (5.76, 69.0, 0.26, 0.24),   # A4
        (5.90, 72.0, 0.28, 0.25),   # C5
        (6.03, 76.0, 0.25, 0.25),   # E5 (landing right on Fmaj7!)
        # Outro resolving Dm9 crystalline descent (10.45 - 12.0 s)
        (10.46, 76.0, 0.42, 0.23),  # E5
        (10.76, 72.0, 0.42, 0.21),  # C5
        (11.06, 69.0, 0.44, 0.19),  # A4
        (11.36, 65.0, 0.42, 0.16),  # F4
    ]

    harm_weights = (1.0, 0.42, 0.18, 0.08)
    for t_on, midi_n, tau, amp in bell_events:
        dur = min(1.35, 4.2 * tau)
        idx = np.where((times >= t_on) & (times <= min(12.0, t_on + dur)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_on
        atk = 1.0 - np.exp(-dt / 0.008)
        f0 = _midi_to_hz(midi_n)
        note_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for k_idx, hw in enumerate(harm_weights):
            k = k_idx + 1
            fk = k * f0
            if fk > 7600.0:
                break
            tau_k = tau / (1.0 + 0.55 * k_idx)
            env_k = atk * np.exp(-dt / tau_k)
            g_f = np.exp(-0.5 * ((freqs - fk) / (15.5 + 1.2 * k)) ** 2)
            note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]
        shimmer[:, idx] = np.hypot(shimmer[:, idx], note_mag)

    return shimmer


def _build_drums_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_drums: np.ndarray,
    v_act: np.ndarray,
    pad_duck: np.ndarray,
) -> np.ndarray:
    """100 BPM lo-fi synthwave percussion: punchy sub kick, soft gated snare, tucked hi-hats."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_body = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_noise = np.zeros((n_freqs, n_times), dtype=np.float64)
    hihat = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Beat = 0.60 s (100 BPM)
    # Kicks on beats 1 and 3: 0.0, 1.2, 2.4, ..., 10.8 s (soft fade on 10.8 s)
    kick_times = [0.00, 1.20, 2.40, 3.60, 4.80, 6.00, 7.20, 8.40, 9.60, 10.80]
    for t_k in kick_times:
        amp_k = 0.24 if t_k >= 10.5 else 0.44
        idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.28)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_k
        f_sweep = 52.0 + 108.0 * np.exp(-dt / 0.024)
        env_sub = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.072)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 22.0) ** 2) * env_sub[None, :]
        # Soft low-mid beater click (kept below 750 Hz so never confuses consonants)
        env_clk = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.012)
        clk_f = _bandpass_profile(freqs, 170.0, 720.0, slope_lo=45.0, slope_hi=120.0)
        clk_patch = (0.24 * amp_k) * clk_f[:, None] * env_clk[None, :] * noise_drums[:, idx]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, clk_patch))

    # Soft lo-fi gated snare on beats 2 and 4: 0.60, 1.80, ..., 10.20 s (serene Outro after 10.4 s)
    snare_times = [0.60, 1.80, 3.00, 4.20, 5.40, 6.60, 7.80, 9.00, 10.20]
    sn_body_f = np.exp(-0.5 * ((freqs - 205.0) / 28.0) ** 2) + 0.35 * np.exp(-0.5 * ((freqs - 365.0) / 36.0) ** 2)
    sn_noise_f = _bandpass_profile(freqs, 850.0, 4300.0, slope_lo=220.0, slope_hi=420.0)
    sn_noise_f *= 0.35 + 0.65 * np.exp(-0.5 * ((freqs - 2100.0) / 950.0) ** 2)

    for t_s in snare_times:
        is_intro = t_s < 1.2
        idx = np.where((times >= t_s) & (times <= min(12.0, t_s + 0.26)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_s
        atk = 1.0 - np.exp(-dt / 0.004)
        body_amp = 0.27 if is_intro else 0.22
        env_b = atk * np.exp(-dt / 0.055)
        snare_body[:, idx] = np.hypot(
            snare_body[:, idx], body_amp * sn_body_f[:, None] * env_b[None, :]
        )

        # Warm gated snare brush (longer in Intro, tighter + pocket-ducked during vocals)
        tau_n = 0.105 if is_intro else 0.072
        noise_amp = 0.185 if is_intro else 0.135
        env_n = atk * np.exp(-dt / tau_n)
        snare_noise[:, idx] = np.hypot(
            snare_noise[:, idx],
            noise_amp * sn_noise_f[:, None] * env_n[None, :] * noise_drums[:, idx],
        )

    # Apply vocal-pocket ducking to snare mid/high noise so backbeat grooves without masking lyrics
    snare_noise *= pad_duck

    # Soft lo-fi 8th-note hi-hat pulse (0.00 to 10.50 s), gently tucked behind vocals
    hh_f = _bandpass_profile(freqs, 5900.0, 7950.0, slope_lo=380.0, slope_hi=250.0)
    for n in range(36):
        t_h = n * 0.30
        if t_h > 10.55:
            break
        idx = np.where((times >= t_h) & (times <= min(12.0, t_h + 0.095)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_h
        accent = 1.0 if (n % 2 == 0) else 0.62
        env_h = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.024)
        tuck = 0.082 * (1.0 - 0.68 * v_act[idx])
        patch = (accent * env_h * tuck)[None, :] * hh_f[:, None] * noise_drums[:, idx]
        hihat[:, idx] = np.hypot(hihat[:, idx], patch)

    return np.sqrt(kick * kick + snare_body * snare_body + snare_noise * snare_noise + hihat * hihat)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint a 12.0-second lo-fi synthwave pop ballad ("Starlight, Stay Tonight")
    in D minor at 100 BPM directly onto the 2D STFT magnitude spectrogram canvas.

    Parameters
    ----------
    freqs_hz : np.ndarray
        Frequency bin centers in Hz, shape (513,), spanning 0..8000 Hz.
    times_s : np.ndarray
        Frame timestamps in seconds, shape (1501,), spanning 0..12.0 s.

    Returns
    -------
    np.ndarray
        Finite float64 magnitude spectrogram of shape (513, 1501) in [-80.0, 0.0] dB,
        peak-normalized to 0.0 dB.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]

    # Deterministic STFT-correlated stochastic textures for fricatives, aspiration, and percussion
    noise_vocal = _make_noise_texture(n_freqs, n_times, seed=101)
    noise_asp = _make_noise_texture(n_freqs, n_times, seed=202)
    noise_drums = _make_noise_texture(n_freqs, n_times, seed=303)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=404)

    # Vocal activity envelope & vocal-pocket spectral ducking (600 - 3500 Hz ducked ~13.5 dB)
    v_act = _build_vocal_activity(times)
    pocket_f = _bandpass_profile(freqs, 540.0, 3600.0, slope_lo=70.0, slope_hi=220.0)
    duck_db = -13.5 * pocket_f[:, None] * v_act[None, :] - 2.5 * v_act[None, :]
    pad_duck = np.power(10.0, duck_db / 20.0)

    # 1. Lead Singing Voice (0 to -3 dB peak, full source-filter formants + consonants)
    vocal_mag = _build_vocal_layers(freqs, times, noise_vocal, noise_asp)

    # 2. Warm Analog Synthwave Bass (60 - 380 Hz)
    bass_mag = _build_bass_layer(freqs, times, v_act)

    # 3. Lush Detuned Juno Synthwave Pad (vocal-pocket ducked during singing)
    pad_mag = _build_pad_layer(freqs, times) * pad_duck

    # 4. Dreamy DX7 Bell Shimmer Arpeggio (Intro, Mid-Breath Bb->F, Outro)
    shimmer_mag = _build_shimmer_layer(freqs, times) * pad_duck

    # 5. Soft Lo-Fi Synthwave Drums (100 BPM: kick, gated snare, tucked hi-hat)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, v_act, pad_duck)

    # 6. Warm Analog Tape / Room Floor (~ -69 dB)
    floor_tilt = 1.0 / (1.0 + (freqs / 1600.0))
    analog_floor = 0.00038 * floor_tilt[:, None] * noise_floor

    # Combine uncorrelated sources via power sum (RMS magnitude)
    total_mag = np.sqrt(
        vocal_mag * vocal_mag
        + bass_mag * bass_mag
        + pad_mag * pad_mag
        + shimmer_mag * shimmer_mag
        + drums_mag * drums_mag
        + analog_floor * analog_floor
    )

    # Gentle resolving fadeout over the final 0.85 s of the Outro (11.15 -> 12.00 s)
    fade_u = np.clip((12.00 - times) / 0.85, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.0004)[None, :]

    # Normalize peak to exactly 0.0 dB and convert to finite [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64, copy=False)
    return spec_db
