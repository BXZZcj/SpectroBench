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
    """
    Paint intelligible English singing voice locked to the exact 100 BPM (0.600 s) beat grid:
    - Phrase 1 (beats 4..9, 1.80-5.40 s): "Starlight shines so bright"
      [D4(62), F4(65), A4(69), G4(67), F4(65), D4(62)] — 1 exact beat per note!
    - Phrase 2 (beats 12..17, 6.60-10.20 s): "Stay with me tonight"
      [F4(65), G4(67), A4(69), Bb4(70), A4(69), D4(62)] — 1 exact beat per note!
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    islands = [
        # Island 1: "Star-light" (/ɑrlaɪ/) — Beat 4 D4 (1.80) -> Beat 5 F4 (2.40)
        [
            _kf(1.795, 61.60, 0.00, 720, 1750, 2720, b1=85, a2=0.70, a3=0.35),
            _kf(1.825, 62.00, 0.86, 830, 1340, 2720, b1=85, a2=0.76, a3=0.35),
            _kf(1.880, 62.00, 0.93, 840, 1230, 2700, b1=85, a2=0.76, a3=0.35, vib=6.0),
            _kf(2.040, 62.00, 0.94, 840, 1230, 2700, b1=85, a2=0.76, a3=0.35, vib=16.0),
            _kf(2.155, 62.00, 0.89, 790, 1250, 2600, b1=85, a2=0.74, a3=0.36, vib=12.0),
            _kf(2.240, 62.00, 0.72, 520, 1300, 1740, b1=80, b2=110, b3=130, a2=0.65, a3=0.44, vib=4.0),
            _kf(2.305, 62.80, 0.48, 440, 1220, 2150, b1=80, a2=0.42, a3=0.26, vib=0.0),
            _kf(2.360, 64.50, 0.54, 380, 1150, 2850, b1=85, a2=0.30, a3=0.28, nasal=0.18, fzero=2050.0),
            _kf(2.405, 65.00, 0.82, 650, 1320, 2800, b1=85, a2=0.68, a3=0.34, nasal=0.0),
            _kf(2.475, 65.00, 0.93, 760, 1390, 2780, b1=85, a2=0.78, a3=0.35, vib=10.0),
            _kf(2.645, 65.00, 0.91, 760, 1390, 2780, b1=85, a2=0.78, a3=0.35, vib=16.0),
            _kf(2.755, 65.00, 0.84, 560, 1880, 2870, b1=80, b2=120, a2=0.70, a3=0.35, vib=12.0),
            _kf(2.845, 65.00, 0.72, 410, 2260, 2950, b1=75, b2=120, a2=0.66, a3=0.34, vib=5.0),
            _kf(2.868, 64.95, 0.38, 380, 1980, 2880, b1=75, a2=0.52, a3=0.28),
            _kf(2.885, 64.95, 0.00, 380, 1950, 2880, b1=75, a2=0.45, a3=0.25),
        ],
        # Island 2: "shines" (/aɪnz/) — Beat 6 A4 (3.00 - 3.60)
        [
            _kf(3.148, 68.70, 0.00, 680, 1820, 2720, b1=85, a2=0.72, a3=0.36),
            _kf(3.178, 69.00, 0.88, 840, 1420, 2720, b1=85, a2=0.78, a3=0.36, vib=4.0),
            _kf(3.235, 69.00, 0.97, 860, 1340, 2720, b1=85, a2=0.80, a3=0.36, vib=12.0),
            _kf(3.345, 69.00, 0.95, 850, 1380, 2740, b1=85, a2=0.78, a3=0.36, vib=16.0),
            _kf(3.415, 69.00, 0.88, 620, 1850, 2880, b1=80, b2=120, a2=0.72, a3=0.36, vib=10.0),
            _kf(3.470, 69.00, 0.78, 450, 2220, 3020, b1=75, b2=120, a2=0.68, a3=0.35, vib=4.0),
            _kf(3.495, 69.00, 0.46, 420, 1850, 2700, b1=95, a2=0.12, a3=0.08, a4=0.04, nasal=0.92, fzero=1720.0),
            _kf(3.545, 69.00, 0.36, 410, 1800, 2700, b1=95, a2=0.10, a3=0.06, a4=0.03, nasal=0.65, fzero=1720.0),
            _kf(3.580, 68.95, 0.22, 390, 1750, 2650, b1=95, a2=0.06, a3=0.04, a4=0.02, nasal=0.30, fzero=1720.0),
            _kf(3.598, 68.95, 0.00, 390, 1750, 2650, b1=95, a2=0.05, a3=0.03, a4=0.02),
        ],
        # Island 3: "so bright" (/oʊ/ -> /b/ -> /raɪ/) — Beat 7 G4 (3.60), Beat 8 F4 (4.20), Beat 9 D4 (4.80)
        [
            _kf(3.758, 67.00, 0.00, 480, 1350, 2680, b1=80, a2=0.64, a3=0.18, a4=0.09),
            _kf(3.788, 67.00, 0.82, 470, 960, 2680, b1=80, b2=105, a2=0.65, a3=0.18, a4=0.09),
            _kf(3.890, 67.00, 0.88, 460, 910, 2680, b1=80, b2=105, a2=0.62, a3=0.16, a4=0.08, vib=12.0),
            _kf(4.030, 67.00, 0.81, 395, 785, 2620, b1=75, b2=100, a2=0.55, a3=0.12, a4=0.06, vib=10.0),
            _kf(4.098, 66.80, 0.44, 360, 740, 2550, b1=75, a2=0.35, a3=0.08, a4=0.04),
            _kf(4.120, 65.50, 0.14, 330, 800, 2500, b1=90, a2=0.03, a3=0.02, a4=0.01),
            _kf(4.165, 65.00, 0.14, 330, 850, 2400, b1=90, a2=0.03, a3=0.02, a4=0.01),
            _kf(4.190, 65.00, 0.68, 420, 1080, 1740, b1=80, b2=110, b3=130, a2=0.62, a3=0.44, a4=0.15),
            _kf(4.245, 65.00, 0.82, 460, 1160, 1750, b1=80, b2=110, b3=130, a2=0.68, a3=0.45, a4=0.16),
            _kf(4.320, 65.00, 0.92, 760, 1390, 2760, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=8.0),
            _kf(4.735, 65.00, 0.93, 760, 1390, 2760, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=15.0),
            _kf(4.808, 62.00, 0.92, 760, 1410, 2780, b1=85, a2=0.76, a3=0.36, a4=0.17, vib=10.0),
            _kf(5.035, 62.00, 0.89, 680, 1680, 2830, b1=82, b2=120, a2=0.72, a3=0.35, a4=0.17, vib=18.0),
            _kf(5.165, 62.00, 0.84, 520, 2020, 2900, b1=78, b2=120, a2=0.68, a3=0.34, a4=0.16, vib=14.0),
            _kf(5.255, 62.00, 0.74, 415, 2260, 2940, b1=75, b2=120, a2=0.66, a3=0.34, a4=0.16, vib=8.0),
            _kf(5.285, 61.95, 0.38, 390, 1980, 2880, b1=75, a2=0.50, a3=0.25, a4=0.12),
            _kf(5.302, 61.95, 0.00, 390, 1950, 2880, b1=75, a2=0.45, a3=0.22, a4=0.10),
        ],
        # Island 4: "Stay with" (/eɪwɪ/) — Beat 12 F4 (6.60) -> Beat 13 G4 (7.20)
        [
            _kf(6.595, 64.60, 0.00, 520, 1900, 2800, b1=80, a2=0.72, a3=0.36, a4=0.18),
            _kf(6.625, 65.00, 0.88, 560, 2110, 2810, b1=80, b2=115, a2=0.76, a3=0.36, a4=0.18),
            _kf(6.740, 65.00, 0.94, 560, 2110, 2810, b1=80, b2=115, a2=0.76, a3=0.36, a4=0.18, vib=14.0),
            _kf(6.890, 65.00, 0.92, 510, 2240, 2880, b1=78, b2=118, a2=0.74, a3=0.36, a4=0.18, vib=18.0),
            _kf(7.020, 65.00, 0.84, 385, 2450, 3050, b1=75, b2=120, a2=0.72, a3=0.35, a4=0.18, vib=10.0),
            _kf(7.095, 65.60, 0.46, 380, 1450, 2700, b1=78, a2=0.50, a3=0.22, a4=0.10),
            _kf(7.160, 66.80, 0.56, 380, 780, 2550, b1=78, b2=100, a2=0.58, a3=0.16, a4=0.07),
            _kf(7.218, 67.00, 0.85, 430, 2220, 2800, b1=78, b2=118, a2=0.76, a3=0.34, a4=0.16, vib=4.0),
            _kf(7.535, 67.00, 0.84, 430, 2260, 2820, b1=78, b2=118, a2=0.76, a3=0.34, a4=0.16, vib=12.0),
            _kf(7.618, 67.00, 0.48, 420, 1850, 2750, b1=78, a2=0.55, a3=0.26, a4=0.12),
            _kf(7.642, 67.00, 0.00, 420, 1800, 2750, b1=78, a2=0.45, a3=0.22, a4=0.10),
        ],
        # Island 5: "me" (/mi/) — Beat 14 A4 (7.80)
        [
            _kf(7.725, 68.80, 0.00, 410, 1250, 2600, b1=95, a2=0.09, a3=0.06, a4=0.03, nasal=0.95, fzero=1250.0),
            _kf(7.752, 69.00, 0.46, 410, 1250, 2600, b1=95, a2=0.09, a3=0.06, a4=0.03, nasal=0.95, fzero=1250.0),
            _kf(7.810, 69.00, 0.48, 410, 1350, 2650, b1=95, a2=0.11, a3=0.07, a4=0.03, nasal=0.92, fzero=1250.0),
            _kf(7.855, 69.00, 0.93, 425, 2580, 3080, f4=4000, b1=75, b2=115, a2=0.72, a3=0.44, a4=0.22, nasal=0.0, vib=4.0),
            _kf(7.940, 69.00, 0.97, 425, 2640, 3100, f4=4000, b1=75, b2=115, a2=0.74, a3=0.46, a4=0.22, vib=14.0),
            _kf(8.220, 69.00, 0.93, 425, 2640, 3100, f4=4000, b1=75, b2=115, a2=0.74, a3=0.46, a4=0.22, vib=18.0),
            _kf(8.310, 68.95, 0.45, 425, 2580, 3060, f4=3980, b1=75, a2=0.65, a3=0.38, a4=0.18, vib=6.0),
            _kf(8.340, 68.95, 0.00, 425, 2500, 3050, f4=3950, b1=75, a2=0.55, a3=0.32, a4=0.15),
        ],
        # Island 6: "to-night" (/ənaɪ/) — Beat 15 Bb4 (8.40), Beat 16 A4 (9.00), Beat 17 D4 (9.60)
        [
            _kf(8.432, 69.80, 0.00, 480, 1780, 2780, b1=85, b2=120, a2=0.68, a3=0.32, a4=0.16),
            _kf(8.465, 70.00, 0.76, 490, 1390, 2780, b1=85, b2=120, a2=0.70, a3=0.32, a4=0.16),
            _kf(8.760, 70.00, 0.79, 490, 1390, 2780, b1=85, b2=120, a2=0.70, a3=0.32, a4=0.16, vib=12.0),
            _kf(8.855, 69.50, 0.58, 450, 1680, 2740, b1=90, a2=0.42, a3=0.20, a4=0.10, nasal=0.45, fzero=1750.0),
            _kf(8.895, 69.00, 0.46, 420, 1820, 2720, b1=95, a2=0.10, a3=0.07, a4=0.03, nasal=0.95, fzero=1750.0),
            _kf(8.988, 69.00, 0.48, 420, 1820, 2720, b1=95, a2=0.12, a3=0.08, a4=0.04, nasal=0.92, fzero=1750.0),
            _kf(9.035, 69.00, 0.95, 840, 1420, 2730, b1=85, a2=0.80, a3=0.38, a4=0.18, nasal=0.0, vib=4.0),
            _kf(9.120, 69.00, 0.99, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=16.0),
            _kf(9.540, 69.00, 0.96, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=20.0),
            _kf(9.615, 62.00, 0.95, 830, 1360, 2740, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=10.0),
            _kf(9.820, 62.00, 0.92, 780, 1480, 2780, b1=85, a2=0.76, a3=0.36, a4=0.17, vib=22.0),
            _kf(9.960, 62.00, 0.86, 520, 1980, 2890, b1=80, b2=120, a2=0.70, a3=0.35, a4=0.16, vib=18.0),
            _kf(10.065, 62.00, 0.74, 415, 2280, 2940, b1=75, b2=120, a2=0.66, a3=0.34, a4=0.16, vib=10.0),
            _kf(10.095, 61.95, 0.38, 390, 1980, 2880, b1=75, a2=0.50, a3=0.25, a4=0.12),
            _kf(10.115, 61.95, 0.00, 390, 1950, 2880, b1=75, a2=0.45, a3=0.22, a4=0.10),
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

        # Vocal-tract formant resonators (F1..F4 + warm chest fundamental shelf + nasal notch)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.65)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.65)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.65)
        l4 = _lorentz_resonator(f_col, f4_t, b4_t, power=0.65)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4
        # Warm chest shelf (0.36) strengthens vocal F0 for crisp pitch tracking & fuller tone
        chest_shelf = 0.36 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 70.0, 200.0), 4.0)
        )
        h_vt = h_vt + chest_shelf

        # Nasal antiformant notch
        notch = 1.0 - 0.85 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 280.0) ** 2
        )
        h_vt = h_vt * notch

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

        high_air = 0.35 + 0.65 / (1.0 + np.exp(-np.clip((f_col - 1400.0) / 350.0, -40.0, 40.0)))
        asp = (
            0.055
            * (1.0 - 0.65 * nasal_t[None, :])
            * h_vt
            * high_air
            * noise_asp[:, idx]
        )

        vocal_voiced[:, idx] = amp_t[None, :] * np.hypot(comb * h_vt, asp)

    # Unvoiced consonants aligned cleanly to the 100 BPM vocal phrasing
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Phrase 1: "Starlight shines so bright"
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.600, 1.725, 4300.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.018, release=0.014,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.765, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        2.925, 0.055, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.018,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        2.995, 3.155, 2150.0, 6100.0, 3150.0, 880.0, amp=0.28, attack=0.020, release=0.016, floor_mix=0.20,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.515, 3.600, 4300.0, 7800.0, 6200.0, 1200.0, amp=0.17, attack=0.014, release=0.016,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.645, 3.765, 4400.0, 7900.0, 6400.0, 1150.0, amp=0.28, attack=0.016, release=0.014,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.165, 0.030, 450.0, 2800.0, 1150.0, 680.0, amp=0.17, tau=0.013, floor_mix=0.35,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        5.345, 0.060, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.27, tau=0.018,
    )

    # Phrase 2: "Stay with me tonight"
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.400, 6.525, 4400.0, 7900.0, 6350.0, 1150.0, amp=0.28, attack=0.018, release=0.014,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.565, 0.040, 2400.0, 7500.0, 4600.0, 1450.0, amp=0.25, tau=0.014,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        7.645, 7.730, 1800.0, 7600.0, 5100.0, 1950.0, amp=0.115, attack=0.014, release=0.014, floor_mix=0.55,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        8.380, 0.058, 2300.0, 7600.0, 4500.0, 1500.0, amp=0.27, tau=0.022,
    )
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        8.395, 8.438, 1100.0, 3800.0, 1650.0, 750.0, amp=0.10, attack=0.008, release=0.010, floor_mix=0.35,
    )
    _paint_burst(
        vocal_unvoiced, freqs, times, noise_vocal,
        10.155, 0.060, 2700.0, 7700.0, 4800.0, 1450.0, amp=0.28, tau=0.020,
    )

    return np.hypot(vocal_voiced, vocal_unvoiced)


def _build_vocal_activity(times: np.ndarray) -> np.ndarray:
    """Smooth [0, 1] envelope marking Phrase 1 (1.56-5.42 s) and Phrase 2 (6.36-10.23 s)."""
    v_act = np.zeros_like(times)
    for t_on, t_off in ((1.56, 5.42), (6.36, 10.23)):
        rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - (t_on - 0.06)) / 0.10, 0.0, 1.0))
        fall = 0.5 - 0.5 * np.cos(math.pi * np.clip(((t_off + 0.08) - times) / 0.12, 0.0, 1.0))
        v_act = np.maximum(v_act, rise * fall)
    return v_act


def _build_bass_layer(freqs: np.ndarray, times: np.ndarray, v_act: np.ndarray) -> np.ndarray:
    """Punchy 100 BPM quarter-note D-minor synthwave bass aligned to exact 0.600 s beats."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Pure D-minor beat-locked harmony: Dm - Gm - Bb - Dm - Gm - Dm - Bb - A7 - Dm
    # (t0, t1, root_midi, k1_w, k2_w, k3_w, k4_w)
    bass_prog = [
        (0.00, 3.60, 38.0, 1.08, 1.24, 0.24, 0.34),   # D2 (73.4 Hz) + strong D3
        (3.60, 4.20, 43.0, 0.94, 0.92, 0.42, 0.20),   # G2 (98.0 Hz) subdominant iv ("so")
        (4.20, 4.80, 34.0, 0.88, 1.28, 0.46, 0.42),   # Bb1 (58.3 Hz) submediant VI ("bright" F4)
        (4.80, 7.20, 38.0, 1.08, 1.24, 0.24, 0.34),   # D2 tonic i ("bright" D4 -> Breath -> "Stay")
        (7.20, 7.80, 43.0, 0.94, 0.92, 0.42, 0.20),   # G2 subdominant iv ("with")
        (7.80, 8.40, 38.0, 1.08, 1.24, 0.24, 0.34),   # D2 tonic i ("me")
        (8.40, 9.00, 34.0, 0.88, 1.28, 0.46, 0.42),   # Bb1 submediant VI ("to-")
        (9.00, 9.60, 33.0, 0.82, 1.20, 0.20, 0.40),   # A1 (55.0 Hz) dominant V7 ("-night" A4)
        (9.60, 12.00, 38.0, 1.12, 1.28, 0.24, 0.36),  # D2 resolving tonic i
    ]

    # Exact 100 BPM quarter-note pulse (beat = 0.600 s = 75 frames) across all 20 beats
    beat = 0.60
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 165.0, dtype=np.float64)

    for n in range(20):  # 0.00 to 11.40 s
        ts = n * beat
        te = min(12.001, ts + beat)
        idx = np.where((times >= ts - 1e-6) & (times < te - 1e-6))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - ts, 0.0)
        # Deep decay + pre-beat dip gives a clean +20 dB onset step every exact 0.600 s
        dec = 0.08 + 0.92 * np.exp(-dt / 0.130)
        pre_dip = 1.0 - 0.72 * np.exp(-((beat - dt) / 0.026) ** 2)
        pulse_env[idx] = dec * pre_dip
        cutoff_t[idx] = 165.0 + 460.0 * np.exp(-dt / 0.060)

    last_idx = np.where(times >= 12.0 - 1e-6)[0]
    if last_idx.size > 0:
        pulse_env[last_idx] = 0.06
        cutoff_t[last_idx] = 165.0

    # Keep bass strictly below vocal F0 (294 Hz) during singing so melody tracking stays pure
    cutoff_t = cutoff_t * (1.0 - 0.38 * v_act)
    level_t = (0.60 - 0.08 * v_act) * pulse_env

    for t0, t1, midi_root, w1, w2, w3, w4 in bass_prog:
        fade = 0.020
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
        v_seg = v_act[idx]
        patch = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for k, harm_w in ((1, w1), (2, w2), (3, w3), (4, w4)):
            fk = k * f0
            if fk > 950.0:
                break
            # Extra tuck on harmonics >= 260 Hz during active singing
            vocal_guard = (1.0 - 0.72 * v_seg) if fk >= 260.0 else np.ones_like(v_seg)
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.0))
            g_f = np.exp(-0.5 * ((freqs - fk) / 14.5) ** 2)
            patch += harm_w * g_f[:, None] * (lp * vocal_guard)[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Lush 100 BPM sidechain-pumped Juno pad in pure D minor (Dm - Gm - Bb - Dm - Gm - Dm - Bb - A7 - Dm)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Pure D-minor chord voicings emphasizing D, F, Bb, G, and C# (V7 leading tone)
    # Each chord: (t0, t1, [(midi_note, rel_weight), ...])
    chords = [
        # Dm tonic (0.00 - 3.60 s): Intro + "Starlight shines"
        (0.00, 3.60, [(50.0, 1.32), (53.0, 1.14), (57.0, 0.58), (62.0, 0.88), (65.0, 0.64)]),
        # Gm subdominant iv (3.60 - 4.20 s): "so" (G4)
        (3.60, 4.20, [(43.0, 0.96), (46.0, 1.02), (50.0, 1.18), (55.0, 0.86), (58.0, 0.78)]),
        # Bb submediant VI (4.20 - 4.80 s): "bright" (F4)
        (4.20, 4.80, [(46.0, 1.12), (50.0, 1.20), (53.0, 1.08), (58.0, 0.88), (62.0, 0.72)]),
        # Dm tonic return (4.80 - 7.20 s): "bright" (D4) -> Mid-Breath -> "Stay" (F4)
        (4.80, 7.20, [(50.0, 1.32), (53.0, 1.14), (57.0, 0.58), (62.0, 0.88), (65.0, 0.64)]),
        # Gm subdominant iv (7.20 - 7.80 s): "with" (G4)
        (7.20, 7.80, [(43.0, 0.96), (46.0, 1.02), (50.0, 1.18), (55.0, 0.86), (58.0, 0.78)]),
        # Dm tonic i (7.80 - 8.40 s): "me" (A4)
        (7.80, 8.40, [(50.0, 1.32), (53.0, 1.14), (57.0, 0.56), (62.0, 0.84)]),
        # Bb submediant VI (8.40 - 9.00 s): "to-" (Bb4)
        (8.40, 9.00, [(46.0, 1.12), (50.0, 1.20), (53.0, 1.08), (58.0, 0.90)]),
        # A7(no5) dominant V7 with C# leading tone (9.00 - 9.60 s): "-night" (A4)
        (9.00, 9.60, [(45.0, 0.98), (49.0, 1.04), (55.0, 0.86), (57.0, 0.70), (61.0, 0.92)]),
        # Dm tonic resolution + Outro (9.60 - 12.00 s): "-night" (D4) -> Outro
        (9.60, 12.00, [(50.0, 1.36), (53.0, 1.16), (57.0, 0.58), (62.0, 0.94), (65.0, 0.70)]),
    ]

    # Deep 100 BPM quarter-note sidechain pump & filter pluck (beat = 0.600 s)
    beat = 0.60
    phase = np.mod(times + 1e-9, beat)
    pad_pulse = (0.30 + 0.92 * np.exp(-phase / 0.115)) * (
        1.0 - 0.68 * np.exp(-((beat - phase) / 0.028) ** 2)
    )
    swell_breath = 0.25 * np.exp(-0.5 * ((times - 5.90) / 0.30) ** 2)
    swell_outro = 0.25 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.30) / 0.45, 0.0, 1.0)))
    fc_t = (850.0 + 2550.0 * np.exp(-phase / 0.068)) * (1.0 + swell_breath + swell_outro)

    # Even-rich harmonic series (skipping k=5,7; soft k=3) keeps D-minor chroma pure
    harm_spec = ((1, 1.00), (2, 0.60), (3, 0.18), (4, 0.30), (6, 0.11), (8, 0.10))

    fade = 0.030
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
        voice_norm = 0.24 / math.sqrt(len(notes) / 4.0)

        for midi_n, note_w in notes:
            f0 = _midi_to_hz(midi_n)
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k, hw in harm_spec:
                fk = k * f0
                if fk > 6200.0:
                    break
                sigma_k = 16.5 + 1.2 * k
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9971 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0029 * fk) / sigma_k) ** 2)
                )
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.3))
                voice_mag += (hw * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * win * pulse_seg)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow)


def _build_shimmer_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    v_act: np.ndarray,
) -> tuple:
    """
    Pure D-minor DX7 bell chimes strictly on the 100 BPM quarter-note grid (ZERO off-beat
    sub-beat attacks) + crystalline upper-band quarter-note sparkle (> 3.7 kHz).
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    shimmer_mid = np.zeros((n_freqs, n_times), dtype=np.float64)
    shimmer_hi = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Strictly quarter-note aligned (0.600 s) D-minor bell chords in Intro, Breath, and Outro
    # (onset_s, midi_note, decay_tau, amp)
    bell_events = [
        # Intro (beats 1..3: 0.00, 0.60, 1.20 s)
        (0.00, 74.0, 0.26, 0.30),   # D5
        (0.00, 65.0, 0.26, 0.16),   # F4
        (0.60, 77.0, 0.26, 0.29),   # F5
        (0.60, 74.0, 0.26, 0.18),   # D5
        (1.20, 74.0, 0.24, 0.30),   # D5
        (1.20, 69.0, 0.22, 0.14),   # A4
        # Mid-Breath bloom (beats 10..11: 5.40, 6.00 s)
        (5.40, 74.0, 0.26, 0.29),   # D5
        (5.40, 70.0, 0.24, 0.16),   # Bb4
        (6.00, 77.0, 0.26, 0.30),   # F5
        (6.00, 74.0, 0.26, 0.18),   # D5
        # Outro resolving D-minor cadence (beats 18..20: 10.20, 10.80, 11.40 s)
        (10.20, 77.0, 0.28, 0.28),  # F5
        (10.20, 74.0, 0.28, 0.18),  # D5
        (10.80, 74.0, 0.30, 0.30),  # D5
        (10.80, 65.0, 0.28, 0.17),  # F4
        (11.40, 74.0, 0.36, 0.30),  # D5 (final tonic)
        (11.40, 62.0, 0.36, 0.22),  # D4 octave reinforcement
    ]

    # Pure octave harmonics (k=1, 2, 4) for pristine D-minor chroma
    harm_oct = ((1, 1.00), (2, 0.44), (4, 0.18))
    for t_on, midi_n, tau, amp in bell_events:
        dur = min(1.00, 4.0 * tau)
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

    # Crystalline 100 BPM quarter-note harmonic chime (> 3.7 kHz, above vocal formants)
    # Uniform across all 20 beats for sharp upper-band beat autocorrelation
    beat = 0.60
    for n in range(20):
        t_on = n * beat
        if (3.59 <= t_on < 4.19) or (7.19 <= t_on < 7.79):
            # Gm beats: Bb7 (3729.3 Hz) + D8 (4698.6 Hz)
            hi_notes = ((106.0, 0.95), (110.0, 1.00))
        elif (4.19 <= t_on < 4.79) or (8.39 <= t_on < 8.99):
            # Bb beats: Bb7 (3729.3 Hz) + D8 (4698.6 Hz) + F8 (5587.7 Hz)
            hi_notes = ((106.0, 0.92), (110.0, 0.95), (113.0, 0.72))
        elif 8.99 <= t_on < 9.59:
            # A7 beat (9.00 s): C#8 (4434.9 Hz) + G8 (6271.9 Hz)
            hi_notes = ((109.0, 1.00), (115.0, 0.68))
        else:
            # Dm beats: D8 (4698.6 Hz) + F8 (5587.7 Hz)
            hi_notes = ((110.0, 1.00), (113.0, 0.80))

        idx = np.where((times >= t_on - 1e-6) & (times <= min(12.0, t_on + 0.18)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_on, 0.0)
        env_hi = np.exp(-dt / 0.042)
        amp_hi = 0.16 * (1.0 - 0.18 * v_act[idx])
        patch = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for midi_h, w_h in hi_notes:
            fh = _midi_to_hz(midi_h)
            g_f = np.exp(-0.5 * ((freqs - fh) / 24.0) ** 2)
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
    Demo-grade 100 BPM synthwave percussion with balanced broadband onset flux on ALL 20 beats:
    - 4-on-the-floor D2-tuned sub kick (73.42 Hz) + balanced beater transient on all 20 beats
    - Tuned D3/A3 snare on beats 2 & 4 (0.60, 1.80, ..., 11.40 s)
    - Crisp uniform quarter-note closed hi-hat (5.4 - 7.95 kHz, tau=30 ms) on all 20 beats
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_body = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_noise = np.zeros((n_freqs, n_times), dtype=np.float64)
    hihat = np.zeros((n_freqs, n_times), dtype=np.float64)

    beat = 0.60  # Exact 100.0 BPM (75 frames)

    # 1. Four-on-the-floor D2-tuned punchy kick on ALL 20 beats
    clk_f_13 = _bandpass_profile(freqs, 170.0, 2400.0, slope_lo=45.0, slope_hi=280.0)
    clk_f_24 = _bandpass_profile(freqs, 170.0, 1100.0, slope_lo=45.0, slope_hi=180.0)
    for n in range(20):
        t_k = n * beat
        is_13 = (n % 2 == 0)
        amp_k = 0.85 if is_13 else 0.78
        idx = np.where((times >= t_k - 1e-6) & (times <= min(12.0, t_k + 0.28)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_k, 0.0)
        # Resting fundamental tuned to D2 (73.42 Hz) for tonic reinforcement
        f_sweep = 73.42 + 115.0 * np.exp(-dt / 0.022)
        env_sub = np.exp(-dt / 0.068)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 26.0) ** 2) * env_sub[None, :]

        # Balanced beater transient (slightly broader on beats 1 & 3 to balance snare flux on 2 & 4)
        env_clk = np.exp(-dt / 0.022)
        clk_tuck = 1.0 - 0.36 * v_act[idx]
        clk_shape = clk_f_13 if is_13 else clk_f_24
        clk_amp = (0.21 if is_13 else 0.14) * amp_k
        clk_patch = clk_amp * clk_shape[:, None] * (env_clk * clk_tuck)[None, :] * noise_drums[:, idx]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, clk_patch))

    # 2. Tuned D3/A3 gated snare on beats 2 & 4 (0.60, 1.80, ..., 11.40 s)
    sn_body_f = (
        np.exp(-0.5 * ((freqs - 146.83) / 23.0) ** 2)
        + 0.40 * np.exp(-0.5 * ((freqs - 220.00) / 26.0) ** 2)
    )
    sn_noise_f = _bandpass_profile(freqs, 1050.0, 4700.0, slope_lo=220.0, slope_hi=420.0)
    sn_noise_f *= 0.35 + 0.65 * np.exp(-0.5 * ((freqs - 2200.0) / 950.0) ** 2)

    for n in range(1, 20, 2):
        t_s = n * beat
        is_exposed = (t_s < 1.5) or (t_s > 10.2) or (5.35 <= t_s <= 6.35)
        idx = np.where((times >= t_s - 1e-6) & (times <= min(12.0, t_s + 0.22)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_s, 0.0)
        body_amp = 0.32 if is_exposed else 0.25
        env_b = np.exp(-dt / 0.044)
        snare_body[:, idx] = np.hypot(
            snare_body[:, idx], body_amp * sn_body_f[:, None] * env_b[None, :]
        )

        tau_n = 0.068 if is_exposed else 0.040
        noise_amp = 0.21 * (1.0 - 0.45 * v_act[idx])
        env_n = np.exp(-dt / tau_n)
        snare_noise[:, idx] = np.hypot(
            snare_noise[:, idx],
            sn_noise_f[:, None] * (noise_amp * env_n)[None, :] * noise_drums[:, idx],
        )

    # 3. Crisp uniform quarter-note closed hi-hat (5.4 - 7.95 kHz, tau=30 ms) on ALL 20 beats
    hh_f = _bandpass_profile(freqs, 5400.0, 7950.0, slope_lo=320.0, slope_hi=220.0)
    for n in range(20):
        t_h = n * beat
        idx = np.where((times >= t_h - 1e-6) & (times <= min(12.0, t_h + 0.14)))[0]
        if idx.size == 0:
            continue
        dt = np.maximum(times[idx] - t_h, 0.0)
        env_h = np.exp(-dt / 0.030)
        tuck = 0.22 * (1.0 - 0.26 * v_act[idx])
        patch = (env_h * tuck)[None, :] * hh_f[:, None] * noise_drums[:, idx]
        hihat[:, idx] = np.hypot(hihat[:, idx], patch)

    return np.sqrt(kick * kick + snare_body * snare_body + snare_noise * snare_noise + hihat * hihat)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint a 12.0-second demo-grade lo-fi synthwave pop ballad ("Starlight, Stay Tonight")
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

    # Vocal activity envelope & full-range vocal-pocket ducking (260 - 3600 Hz ducked -14.5 dB)
    # Keeps low D-minor chord roots (< 255 Hz) warm while clearing vocal F0 (294-466 Hz) & formants
    v_act = _build_vocal_activity(times)
    pocket_f = _bandpass_profile(freqs, 260.0, 3600.0, slope_lo=22.0, slope_hi=220.0)
    duck_db = -14.5 * pocket_f[:, None] * v_act[None, :] - 1.5 * v_act[None, :]
    pad_duck = np.power(10.0, duck_db / 20.0)

    # 1. Lead Singing Voice (100 BPM beat-locked phrasing, equal 1-beat melody note durations)
    vocal_mag = _build_vocal_layers(freqs, times, noise_vocal, noise_asp)

    # 2. Punchy 100 BPM D-Minor Synthwave Bass (quarter-note locked, vocal-F0 guarded)
    bass_mag = _build_bass_layer(freqs, times, v_act)

    # 3. Sidechain-Pumped D-Minor Juno Pad (low roots warm, vocal F0/formants cleared)
    pad_mag = _build_pad_layer(freqs, times) * pad_duck

    # 4. Pure D-Minor Quarter-Note Bell Shimmer & Crystalline Upper Sparkle (> 3.7 kHz)
    shimmer_mid, shimmer_hi = _build_shimmer_layer(freqs, times, v_act)
    shimmer_mag = np.hypot(shimmer_mid * pad_duck, shimmer_hi)

    # 5. Locked 100 BPM D-Minor Tuned Drums (4-on-floor D2 kick, D3 snare, uniform quarter-note HH)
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
