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
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.400, 1.540, 4300.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.020, release=0.015,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.585, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.095, 0.065, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.020,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.320, 3.525, 2150.0, 6100.0, 3150.0, 880.0, amp=0.28, attack=0.025, release=0.018, floor_mix=0.20,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.100, 4.220, 4300.0, 7800.0, 6200.0, 1200.0, amp=0.17, attack=0.016, release=0.020,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.280, 4.415, 4400.0, 7900.0, 6400.0, 1150.0, amp=0.28, attack=0.018, release=0.015,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.835, 0.030, 450.0, 2800.0, 1150.0, 680.0, amp=0.17, tau=0.013, floor_mix=0.35,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        5.545, 0.055, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.018,
    )

    # Phrase 2: "Stay with me tonight"
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.200, 6.340, 4400.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.020, release=0.015,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.385, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        7.460, 7.560, 1800.0, 7600.0, 5100.0, 1950.0, amp=0.115, attack=0.015, release=0.015, floor_mix=0.55,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        8.445, 0.060, 2300.0, 7600.0, 4500.0, 1500.0, amp=0.27, tau=0.024,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        8.460, 8.505, 1100.0, 3800.0, 1650.0, 750.0, amp=0.10, attack=0.008, release=0.012, floor_mix=0.35,
    )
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
    """Punchy 100 BPM quarter-note D-minor synthwave bass (55 - 460 Hz)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Pure D-minor harmonic progression: Dm - Bb - Dm - Gm - Dm - Bb - A7 - Dm
    # (t0, t1, root_midi, k1_w, k2_w, k3_w, k4_w)
    bass_prog = [
        (0.00, 3.60, 38.0, 1.00, 1.08, 0.40, 0.36),   # D2 (73.4 Hz) + strong D3/D4
        (3.60, 5.40, 34.0, 0.85, 1.25, 0.48, 0.44),   # Bb1 (58.3 Hz) + warm Bb2/F3/Bb3
        (5.40, 7.20, 38.0, 1.00, 1.08, 0.40, 0.36),   # D2 tonic return
        (7.20, 7.80, 43.0, 0.94, 0.90, 0.44, 0.24),   # G2 (98.0 Hz) subdominant iv
        (7.80, 8.40, 38.0, 1.00, 1.08, 0.40, 0.36),   # D2 tonic i
        (8.40, 9.00, 34.0, 0.85, 1.25, 0.48, 0.44),   # Bb1 submediant VI
        (9.00, 9.60, 33.0, 0.82, 1.22, 0.28, 0.46),   # A1 (55.0 Hz) dominant V7
        (9.60, 12.00, 38.0, 1.05, 1.12, 0.40, 0.38),  # D2 resolving tonic i
    ]

    # Exact 100 BPM quarter-note pulse (beat = 0.600 s = 75 frames) across all 20 beats
    beat = 0.60
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 190.0, dtype=np.float64)

    for n in range(20):  # 0.00 to 11.40 s
        ts = n * beat
        te = min(12.001, ts + beat)
        idx = np.where((times >= ts - 1e-6) & (times < te - 1e-6))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - ts, 0.0)
        # Sharp frame-aligned onset with deep decay & pre-beat dip for crisp 100 BPM lock
        dec = 0.14 + 0.86 * np.exp(-dt / 0.140)
        pre_dip = 1.0 - 0.60 * np.exp(-((beat - dt) / 0.022) ** 2)
        pulse_env[idx] = dec * pre_dip
        cutoff_t[idx] = 190.0 + 440.0 * np.exp(-dt / 0.055)

    # Handle final sample at t = 12.00 s cleanly
    last_idx = np.where(times >= 12.0 - 1e-6)[0]
    if last_idx.size > 0:
        pulse_env[last_idx] = 0.08
        cutoff_t[last_idx] = 190.0

    # Keep bass punchy while warming upper edge slightly under vocals
    cutoff_t = cutoff_t * (1.0 - 0.12 * v_act)
    level_t = (0.56 - 0.07 * v_act) * pulse_env

    for t0, t1, midi_root, w1, w2, w3, w4 in bass_prog:
        fade = 0.024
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
        # Restrict to k=1..4 (octaves + fifth only; zero major-3rd k=5 clash in minor)
        for k, harm_w in ((1, w1), (2, w2), (3, w3), (4, w4)):
            fk = k * f0
            if fk > 1000.0:
                break
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.8))
            g_f = np.exp(-0.5 * ((freqs - fk) / 14.5) ** 2)
            patch += harm_w * g_f[:, None] * lp[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_pad_layer(freqs: np.ndarray, times: np.ndarray, v_act: np.ndarray) -> np.ndarray:
    """Rhythmic 100 BPM sidechain-pumped Juno pad in pure D minor (Dm - Bb - Dm - Gm - Dm - Bb - A7 - Dm)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Pure D-minor chord schedule without A-minor-leaning C4/E4 extensions
    # Each chord: (t0, t1, [(midi_note, rel_weight), ...])
    chords = [
        # Dm tonic (0.00 - 3.60 s): Intro + "Starlight"
        (0.00, 3.60, [(50.0, 1.18), (53.0, 1.02), (57.0, 0.72), (62.0, 0.80), (65.0, 0.54)]),
        # Bb submediant (3.60 - 5.40 s): "shines so bright"
        (3.60, 5.40, [(46.0, 1.06), (50.0, 1.12), (53.0, 1.00), (58.0, 0.80), (62.0, 0.68)]),
        # Dm tonic return (5.40 - 7.20 s): "bright" resolution -> Breath -> "Stay"
        (5.40, 7.20, [(50.0, 1.18), (53.0, 1.02), (57.0, 0.72), (62.0, 0.80), (65.0, 0.54)]),
        # Gm subdominant iv (7.20 - 7.80 s): "with"
        (7.20, 7.80, [(43.0, 0.94), (46.0, 0.96), (50.0, 1.10), (55.0, 0.84), (58.0, 0.72)]),
        # Dm tonic i (7.80 - 8.40 s): "me"
        (7.80, 8.40, [(50.0, 1.18), (53.0, 1.02), (57.0, 0.70), (62.0, 0.76)]),
        # Bb submediant VI (8.40 - 9.00 s): "to-"
        (8.40, 9.00, [(46.0, 1.06), (50.0, 1.12), (53.0, 1.00), (58.0, 0.84)]),
        # A7(no5) dominant V7 with C# leading tone (9.00 - 9.60 s): "-night"
        (9.00, 9.60, [(45.0, 1.00), (49.0, 0.96), (55.0, 0.84), (57.0, 0.76), (61.0, 0.84)]),
        # Dm tonic resolution + Outro (9.60 - 12.00 s)
        (9.60, 12.00, [(50.0, 1.22), (53.0, 1.04), (57.0, 0.72), (62.0, 0.88), (65.0, 0.62)]),
    ]

    # Exact 100 BPM quarter-note chord pulse & filter pluck (beat = 0.600 s)
    beat = 0.60
    phase = np.mod(times + 1e-9, beat)
    pad_pulse = (0.44 + 0.68 * np.exp(-phase / 0.105)) * (
        1.0 - 0.58 * np.exp(-((beat - phase) / 0.024) ** 2)
    )
    swell_breath = 0.24 * np.exp(-0.5 * ((times - 5.85) / 0.28) ** 2)
    swell_outro = 0.24 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.35) / 0.45, 0.0, 1.0)))
    fc_t = (1050.0 + 1850.0 * np.exp(-phase / 0.060)) * (1.0 + swell_breath + swell_outro)

    # Pure harmonic series skipping k=5,7 to keep minor-key chroma pristine
    harm_spec = ((1, 1.00), (2, 0.58), (3, 0.24), (4, 0.28), (6, 0.13), (8, 0.10))

    fade = 0.036
    for t0, t1, notes in chords:
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 > 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        fc_seg = fc_t[idx]
        pulse_seg = pad_pulse[idx]
        v_seg = v_act[idx]
        voice_norm = 0.22 / math.sqrt(len(notes) / 4.0)

        for midi_n, note_w in notes:
            f0 = _midi_to_hz(midi_n)
            # Gently tuck upper chord notes (>= D4) during singing so vocal F0 stays dominant
            vocal_trim = (1.0 - 0.35 * v_seg) if midi_n >= 61.0 else np.ones_like(v_seg)
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k, hw in harm_spec:
                fk = k * f0
                if fk > 6200.0:
                    break
                sigma_k = 16.5 + 1.2 * k
                # Analog Juno chorus: twin slightly detuned oscillators (+/- 5 cents)
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9971 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0029 * fk) / sigma_k) ** 2)
                )
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.3))
                voice_mag += (hw * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * win * pulse_seg * vocal_trim)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow)


def _build_shimmer_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    v_act: np.ndarray,
) -> tuple:
    """
    Pure D-minor DX7 bell shimmer (aligned to exact 100 BPM grid) + high crystalline
    quarter-note sparkle (>3.5 kHz, above vocal formants) for tight 100 BPM beat lock.
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    shimmer_mid = np.zeros((n_freqs, n_times), dtype=np.float64)
    shimmer_hi = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Exposed D-minor bell motifs in Intro, Mid-Breath, and Outro (exact 100 BPM grid)
    # (onset_s, midi_note, decay_tau, amp)
    bell_events = [
        # Intro D-minor arpeggio (0.00 - 1.20 s)
        (0.00, 74.0, 0.25, 0.28),   # D5 (beat 1)
        (0.30, 77.0, 0.15, 0.11),   # F5 (soft 8th sparkle)
        (0.60, 77.0, 0.24, 0.26),   # F5 (beat 2)
        (0.90, 69.0, 0.15, 0.10),   # A4 (soft 8th sparkle)
        (1.20, 74.0, 0.22, 0.27),   # D5 (beat 3)
        # Mid-breath D-minor bloom (5.40 - 6.00 s)
        (5.40, 74.0, 0.22, 0.25),   # D5 (beat 10)
        (5.70, 70.0, 0.15, 0.12),   # Bb4 (soft 8th sparkle)
        (6.00, 77.0, 0.22, 0.27),   # F5 (beat 11)
        # Outro resolving D-minor descent (10.20 - 11.40 s)
        (10.20, 77.0, 0.26, 0.25),  # F5 (beat 18)
        (10.80, 74.0, 0.28, 0.27),  # D5 (beat 19)
        (11.40, 74.0, 0.34, 0.26),  # D5 (beat 20 tonic)
        (11.40, 62.0, 0.34, 0.18),  # D4 octave reinforcement
    ]

    # Pure octave harmonics (k=1, 2, 4) so bells reinforce exact D/F/Bb/A without C/E/F# spill
    harm_oct = ((1, 1.00), (2, 0.42), (4, 0.16))
    for t_on, midi_n, tau, amp in bell_events:
        dur = min(1.10, 4.2 * tau)
        idx = np.where((times >= t_on - 1e-6) & (times <= min(12.0, t_on + dur)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_on, 0.0)
        f0 = _midi_to_hz(midi_n)
        note_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for k_idx, (k, hw) in enumerate(harm_oct):
            fk = k * f0
            if fk > 7600.0:
                break
            tau_k = tau / (1.0 + 0.45 * k_idx)
            env_k = np.exp(-dt / tau_k)
            g_f = np.exp(-0.5 * ((freqs - fk) / (15.5 + 1.0 * k)) ** 2)
            note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]
        shimmer_mid[:, idx] = np.hypot(shimmer_mid[:, idx], note_mag)

    # High crystalline 100 BPM quarter-note pulse (> 3.5 kHz, above vocal F1-F3 formants)
    # Tracks D-minor harmony on all 20 beats for sharp upper-band beat autocorrelation
    beat = 0.60
    for n in range(20):
        t_on = n * beat
        if t_on < 3.59 or (5.39 <= t_on < 7.19) or (7.79 <= t_on < 8.39) or t_on >= 9.59:
            # Dm beats: D8 (4698.6 Hz) + F8 (5587.7 Hz)
            hi_notes = ((110.0, 1.00), (113.0, 0.70))
        elif t_on < 5.39 or (8.39 <= t_on < 8.99):
            # Bb beats: Bb7 (3729.3 Hz) + D8 (4698.6 Hz)
            hi_notes = ((106.0, 0.90), (110.0, 0.95))
        elif t_on < 7.79:
            # Gm beat: Bb7 (3729.3 Hz) + D8 (4698.6 Hz)
            hi_notes = ((106.0, 0.92), (110.0, 0.92))
        else:
            # A7 beat (9.00 s): A7 (3520.0 Hz) + C#8 (4434.9 Hz)
            hi_notes = ((105.0, 0.85), (109.0, 0.95))

        idx = np.where((times >= t_on - 1e-6) & (times <= min(12.0, t_on + 0.16)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_on, 0.0)
        env_hi = np.exp(-dt / 0.032)
        amp_hi = 0.12 * (1.0 - 0.25 * v_act[idx])
        patch = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for midi_h, w_h in hi_notes:
            fh = _midi_to_hz(midi_h)
            g_f = np.exp(-0.5 * ((freqs - fh) / 22.0) ** 2)
            patch += w_h * g_f[:, None] * (amp_hi * env_hi)[None, :]
        shimmer_hi[:, idx] = np.hypot(shimmer_hi[:, idx], patch)

    return shimmer_mid, shimmer_hi


def _build_drums_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_drums: np.ndarray,
    v_act: np.ndarray,
) -> np.ndarray:
    """
    Locked 100 BPM synthwave percussion:
    - 4-on-the-floor kick tuned to D2 (73.42 Hz) on every exact 0.600 s beat
    - Tuned D3/A3 gated snare on beats 2 & 4 (0.60, 1.80, ..., 11.40 s)
    - Tight quarter-note closed hi-hat on all 20 beats (0.00, 0.60, ..., 11.40 s)
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_body = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_noise = np.zeros((n_freqs, n_times), dtype=np.float64)
    hihat = np.zeros((n_freqs, n_times), dtype=np.float64)

    beat = 0.60  # Exact 100.0 BPM (75 frames)

    # 1. Four-on-the-floor D2-tuned sub kick on ALL 20 quarter-note beats
    clk_f = _bandpass_profile(freqs, 170.0, 1250.0, slope_lo=45.0, slope_hi=180.0)
    for n in range(20):
        t_k = n * beat
        amp_k = 0.78 if (n % 2 == 0) else 0.66
        idx = np.where((times >= t_k - 1e-6) & (times <= min(12.0, t_k + 0.24)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_k, 0.0)
        # Resting fundamental tuned to D2 (73.42 Hz) to reinforce D minor tonic
        f_sweep = 73.42 + 105.0 * np.exp(-dt / 0.018)
        env_sub = np.exp(-dt / 0.056)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 24.0) ** 2) * env_sub[None, :]

        # Tight low-mid beater click (kept short so vocal formants remain untouched)
        env_clk = np.exp(-dt / 0.011)
        clk_tuck = 1.0 - 0.28 * v_act[idx]
        clk_patch = (0.24 * amp_k) * clk_f[:, None] * (env_clk * clk_tuck)[None, :] * noise_drums[:, idx]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, clk_patch))

    # 2. Snare on beats 2 & 4 (0.60, 1.80, ..., 11.40 s) with D3/A3 tuned shell
    sn_body_f = (
        np.exp(-0.5 * ((freqs - 146.83) / 23.0) ** 2)
        + 0.45 * np.exp(-0.5 * ((freqs - 220.00) / 26.0) ** 2)
    )
    sn_noise_f = _bandpass_profile(freqs, 950.0, 4600.0, slope_lo=220.0, slope_hi=420.0)
    sn_noise_f *= 0.35 + 0.65 * np.exp(-0.5 * ((freqs - 2150.0) / 950.0) ** 2)

    for n in range(1, 20, 2):
        t_s = n * beat
        is_exposed = (t_s < 1.3) or (t_s > 10.5)
        idx = np.where((times >= t_s - 1e-6) & (times <= min(12.0, t_s + 0.20)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_s, 0.0)
        body_amp = 0.30 if is_exposed else 0.24
        env_b = np.exp(-dt / 0.038)
        snare_body[:, idx] = np.hypot(
            snare_body[:, idx], body_amp * sn_body_f[:, None] * env_b[None, :]
        )

        # Crisp short snare wire brush (gently tucked during vocals, never crushed)
        tau_n = 0.068 if is_exposed else 0.040
        noise_amp = 0.20 * (1.0 - 0.48 * v_act[idx])
        env_n = np.exp(-dt / tau_n)
        snare_noise[:, idx] = np.hypot(
            snare_noise[:, idx],
            sn_noise_f[:, None] * (noise_amp * env_n)[None, :] * noise_drums[:, idx],
        )

    # 3. Crisp quarter-note closed hi-hat on ALL 20 beats (5.1 - 7.95 kHz, above vocal formants)
    hh_f = _bandpass_profile(freqs, 5100.0, 7950.0, slope_lo=350.0, slope_hi=220.0)
    for n in range(20):
        t_h = n * beat
        idx = np.where((times >= t_h - 1e-6) & (times <= min(12.0, t_h + 0.095)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_h, 0.0)
        accent = 1.00 if (n % 2 == 0) else 0.92
        env_h = np.exp(-dt / 0.018)
        tuck = 0.18 * (1.0 - 0.30 * v_act[idx])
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

    # Vocal activity envelope & vocal-pocket spectral ducking (540 - 3600 Hz ducked ~13.5 dB)
    v_act = _build_vocal_activity(times)
    pocket_f = _bandpass_profile(freqs, 540.0, 3600.0, slope_lo=70.0, slope_hi=220.0)
    duck_db = -13.5 * pocket_f[:, None] * v_act[None, :] - 2.2 * v_act[None, :]
    pad_duck = np.power(10.0, duck_db / 20.0)

    # 1. Lead Singing Voice (preserved intact for 100% lyric recall & 0-cent pitch accuracy)
    vocal_mag = _build_vocal_layers(freqs, times, noise_vocal, noise_asp)

    # 2. Punchy 100 BPM D-Minor Synthwave Bass (quarter-note locked, k=1..4)
    bass_mag = _build_bass_layer(freqs, times, v_act)

    # 3. Sidechain-Pumped D-Minor Juno Pad (vocal-pocket ducked during singing)
    pad_mag = _build_pad_layer(freqs, times, v_act) * pad_duck

    # 4. Pure D-Minor Bell Shimmer & High Quarter-Note Sparkle (>3.5 kHz)
    shimmer_mid, shimmer_hi = _build_shimmer_layer(freqs, times, v_act)
    shimmer_mag = np.hypot(shimmer_mid * pad_duck, shimmer_hi)

    # 5. Locked 100 BPM D-Minor Tuned Synthwave Drums (4-on-floor D2 kick, D3 snare, quarter-note HH)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, v_act)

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

    # Smooth resolving fadeout over the final 0.52 s of the Outro (11.48 -> 12.00 s)
    fade_u = np.clip((12.00 - times) / 0.52, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.0004)[None, :]

    # Normalize peak to exactly 0.0 dB and convert to finite [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64, copy=False)
    return spec_db
