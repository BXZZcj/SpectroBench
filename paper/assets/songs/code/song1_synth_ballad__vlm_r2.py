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
    f4: float = 3650.0,
    b1: float = 85.0,
    b2: float = 115.0,
    b3: float = 145.0,
    b4: float = 220.0,
    a2: float = 0.72,
    a3: float = 0.35,
    a4: float = 0.08,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1450.0,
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


def _make_noise_texture(
    n_freqs: int,
    n_times: int,
    seed: int,
    time_passes: int = 1,
) -> np.ndarray:
    """Create correlated Rayleigh magnitude speckle (RMS = 1)."""
    rng = np.random.default_rng(seed)
    sm = np.sqrt(rng.exponential(1.0, size=(n_freqs, n_times)))
    for _ in range(max(1, time_passes)):
        if n_times >= 3:
            nxt = sm.copy()
            nxt[:, 1:-1] = 0.25 * sm[:, :-2] + 0.50 * sm[:, 1:-1] + 0.25 * sm[:, 2:]
            sm = nxt
    sm2 = sm.copy()
    if n_freqs >= 3:
        sm2[1:-1, :] = 0.25 * sm[:-2, :] + 0.50 * sm[1:-1, :] + 0.25 * sm[2:, :]
    rms = float(np.sqrt(np.mean(sm2 * sm2)))
    return sm2 / max(rms, 1e-8)


def _bandpass_profile(
    freqs: np.ndarray,
    f_lo: float,
    f_hi: float,
    slope_lo: float = 240.0,
    slope_hi: float = 300.0,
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
    attack: float = 0.014,
    release: float = 0.014,
    floor_mix: float = 0.25,
    slope_lo: float = 220.0,
    slope_hi: float = 280.0,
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


def _paint_stop_release(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    noise_burst: np.ndarray,
    noise_asp: np.ndarray,
    t_burst: float,
    burst_dur: float,
    asp_dur: float,
    f_lo: float,
    f_hi: float,
    f_peak: float,
    peak_bw: float,
    burst_amp: float,
    asp_amp: float,
    asp_f_lo: float = 2950.0,
    asp_f_hi: float = 5400.0,
    asp_f_peak: float = 4000.0,
    asp_peak_bw: float = 1100.0,
    floor_mix: float = 0.40,
) -> None:
    """Paint a crisp, natural multi-frame stop burst (-12 dB, 18-22 ms) + trailing aspiration (~30 ms)."""
    t_b_end = t_burst + burst_dur
    idx_b = np.where((times >= t_burst) & (times <= t_b_end))[0]
    if idx_b.size > 0:
        t_seg = times[idx_b]
        atk = min(0.0055, 0.32 * burst_dur)
        rel = min(0.0095, 0.50 * burst_dur)
        u_a = np.clip((t_seg - t_burst) / max(atk, 1e-4), 0.0, 1.0)
        u_r = np.clip((t_b_end - t_seg) / max(rel, 1e-4), 0.0, 1.0)
        env_b = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp_b = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=220.0, slope_hi=280.0)
        pk_b = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp_b * (floor_mix + (1.0 - floor_mix) * pk_b)
        sp_max = float(np.max(spec_b))
        if sp_max > 1e-8:
            spec_b = spec_b / sp_max

        patch_b = burst_amp * spec_b[:, None] * env_b[None, :] * noise_burst[:, idx_b]
        canvas[:, idx_b] = np.hypot(canvas[:, idx_b], patch_b)

    if asp_dur > 1e-4 and asp_amp > 1e-5:
        t_a0 = t_burst + 0.65 * burst_dur
        t_a1 = t_a0 + asp_dur
        _paint_fricative(
            canvas,
            freqs,
            times,
            noise_asp,
            t_a0,
            t_a1,
            asp_f_lo,
            asp_f_hi,
            asp_f_peak,
            asp_peak_bw,
            amp=asp_amp,
            attack=min(0.007, 0.30 * asp_dur),
            release=min(0.014, 0.48 * asp_dur),
            floor_mix=0.45,
            slope_lo=220.0,
            slope_hi=280.0,
        )


def _paint_voice_bar(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    f_center: float,
    amp: float,
    f_hi: float = 380.0,
    bw: float = 42.0,
    attack: float = 0.010,
    release: float = 0.010,
) -> None:
    """Paint a clean low-frequency voicing bar (e.g. ~200 Hz for /z/, ~175-300 Hz for /b/)."""
    idx = np.where((times >= t0) & (times <= t1))[0]
    if idx.size == 0:
        return
    t_seg = times[idx]
    dur = max(t1 - t0, 1e-4)
    atk = min(attack, 0.40 * dur)
    rel = min(release, 0.40 * dur)

    u_a = np.clip((t_seg - t0) / max(atk, 1e-4), 0.0, 1.0)
    u_r = np.clip((t1 - t_seg) / max(rel, 1e-4), 0.0, 1.0)
    env_t = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))

    bp_vb = _bandpass_profile(freqs, 110.0, f_hi, slope_lo=22.0, slope_hi=36.0)
    bar_f = bp_vb * np.exp(-0.5 * ((freqs - f_center) / bw) ** 2)
    bm = float(np.max(bar_f))
    if bm > 1e-8:
        bar_f = bar_f / bm

    patch = amp * bar_f[:, None] * env_t[None, :]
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


def _apply_final_reverb_tail(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep singing crystal-clean (-8 dB quieter haze), blooming into a lush hall tail 10.5->11.55 s."""
    n_freqs, n_times = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_times > 1 else 0.008

    # Frequency-dependent RT60: warmer low/mid decay (~0.48 s), damped highs (~0.18 s)
    tau_f = 0.16 + 0.34 / (1.0 + np.power(freqs / 1600.0, 1.8))
    alpha_f = np.exp(-dt / tau_f)

    dry_pow = vocal_dry * vocal_dry
    rev_pow = np.zeros_like(dry_pow)
    state = np.zeros(n_freqs, dtype=np.float64)
    in_gain = 1.0 - alpha_f

    for ti in range(n_times):
        state = alpha_f * state + in_gain * dry_pow[:, ti]
        rev_pow[:, ti] = state

    if n_freqs >= 3:
        rev_diff = rev_pow.copy()
        rev_diff[1:-1, :] = (
            0.22 * rev_pow[:-2, :] + 0.56 * rev_pow[1:-1, :] + 0.22 * rev_pow[2:, :]
        )
        rev_pow = rev_diff

    # Ultra-clean during phrases (0.012 = -38 dB), lush hall tail after 10.45 -> 11.55 s
    bloom = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.42) / 0.22, 0.0, 1.0))
    tail_fade = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.62 - times) / 0.28, 0.0, 1.0))
    wet_t = 0.012 + 0.24 * bloom * tail_fade

    hp_rev = 1.0 / (1.0 + np.power(220.0 / np.maximum(freqs, 1.0), 3.0))
    rev_mag = np.sqrt(np.maximum(rev_pow, 0.0)) * (wet_t[None, :] * hp_rev[:, None])
    return np.hypot(vocal_dry, rev_mag)


def _build_vocal_layers(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_vocal: np.ndarray,
    noise_smooth: np.ndarray,
    noise_asp: np.ndarray,
) -> tuple:
    """Paint intelligible English singing voice with vowel-specific F3/F4, clear liquids, nasals, and stops."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    # Phrase 1 (1.40 - 5.61 s): "Starlight shines so bright"
    # Melody: [D4(62), F4(65), A4(69), G4(67), F4(65), D4(62)]
    # Phrase 2 (6.22 - 10.69 s + tail to 11.55 s): "Stay with me tonight"
    # Melody: [F4(65), G4(67), A4(69), Bb4(70), A4(69), D4(62)]
    islands = [
        # Island 1: "Star-light" (/ɑrlaɪ/)
        # Vowel-specific F3/F4 (/ɑ/ F3=2500, F4=3550), /r/ F3 dip -> 1680, distinct /l/ F2=1000 & F3 -8 dB
        [
            _kf(1.615, 61.55, 0.00, 720, 1650, 2500, f4=3560, b1=88, a2=0.70, a3=0.35, a4=0.07),
            _kf(1.648, 61.95, 0.88, 830, 1300, 2500, f4=3550, b1=88, b3=175, a2=0.76, a3=0.46, a4=0.08, vib=0.0),
            _kf(1.720, 62.00, 0.94, 840, 1220, 2500, f4=3550, b1=88, b3=175, a2=0.78, a3=0.48, a4=0.08, vib=0.0),
            _kf(1.790, 62.00, 0.95, 840, 1220, 2500, f4=3550, b1=88, b3=175, a2=0.78, a3=0.48, a4=0.08, vib=25.0),
            _kf(2.040, 62.00, 0.90, 800, 1240, 2450, f4=3520, b1=88, b3=175, a2=0.74, a3=0.46, a4=0.07, vib=24.0),
            # Post-vocalic /r/ in "Star" (clear F3 drop to 1680 Hz)
            _kf(2.135, 62.00, 0.78, 520, 1260, 1680, f4=3350, b1=82, b2=110, b3=120, a2=0.66, a3=0.52, a4=0.05, vib=4.0),
            # Medial /l/ in "Star-light" (2.20 - 2.32 s): sharp F2 drop to ~1000 Hz + F3 cut by -8 dB
            _kf(2.205, 62.80, 0.62, 390, 1010, 2680, f4=3580, b1=85, b2=105, a2=0.58, a3=0.12, a4=0.04, vib=0.0),
            _kf(2.315, 64.50, 0.64, 385, 995, 2720, f4=3600, b1=85, b2=105, a2=0.56, a3=0.12, a4=0.04, vib=0.0),
            # "-light" /aɪ/ (F2 climbs 1000 -> 1390 -> 2280 Hz, F3 climbs 2540 -> 2950 Hz)
            _kf(2.375, 65.00, 0.86, 690, 1340, 2540, f4=3620, b1=85, a2=0.74, a3=0.35, a4=0.08, vib=0.0),
            _kf(2.460, 65.00, 0.94, 760, 1390, 2540, f4=3620, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=0.0),
            _kf(2.540, 65.00, 0.94, 760, 1390, 2560, f4=3640, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=25.0),
            _kf(2.840, 65.00, 0.88, 560, 1900, 2780, f4=3820, b1=80, b2=120, a2=0.74, a3=0.36, a4=0.08, vib=25.0),
            _kf(2.965, 64.95, 0.76, 405, 2280, 2950, f4=3940, b1=75, b2=120, a2=0.68, a3=0.36, a4=0.08, vib=12.0),
            _kf(3.005, 64.90, 0.34, 385, 1980, 2860, f4=3880, b1=75, a2=0.52, a3=0.28, a4=0.06, vib=0.0),
            _kf(3.030, 64.90, 0.00, 385, 1950, 2850, f4=3860, b1=75, a2=0.45, a3=0.24, a4=0.05, vib=0.0),
        ],
        # Island 2: "shines" (/aɪ/ even ±25c vib -> /n/ bold 265 Hz murmur -> /z/ voiced)
        [
            _kf(3.505, 68.65, 0.00, 680, 1780, 2540, f4=3620, b1=85, a2=0.72, a3=0.36, a4=0.08),
            _kf(3.540, 69.00, 0.90, 845, 1380, 2520, f4=3600, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=0.0),
            _kf(3.615, 69.00, 0.98, 860, 1340, 2520, f4=3600, b1=85, a2=0.80, a3=0.36, a4=0.08, vib=25.0),
            _kf(3.790, 69.00, 0.96, 840, 1410, 2580, f4=3660, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=25.0),
            _kf(3.880, 69.00, 0.89, 595, 1910, 2840, f4=3840, b1=80, b2=120, a2=0.74, a3=0.36, a4=0.08, vib=24.0),
            _kf(3.935, 69.00, 0.82, 445, 2230, 2980, f4=3940, b1=78, b2=120, a2=0.68, a3=0.35, a4=0.08, vib=10.0),
            # Distinct /n/ nasal murmur (3.96 - 4.075 s): bold -6 dB 265 Hz band + -15 dB antiformant 800-2000 Hz
            _kf(3.965, 69.00, 0.78, 310, 1420, 2520, f4=3550, b1=130, b2=160, a2=0.22, a3=0.22, a4=0.04, vib=0.0, nasal=0.98, fzero=1420.0),
            _kf(4.070, 68.98, 0.76, 310, 1420, 2520, f4=3550, b1=130, b2=160, a2=0.20, a3=0.20, a4=0.04, vib=0.0, nasal=0.98, fzero=1420.0),
            # Voiced /z/ (4.080 - 4.165 s, shortened to 85 ms) over strong 200-220 Hz + F0 voicing
            _kf(4.085, 68.88, 0.36, 310, 1480, 2500, f4=3500, b1=125, a2=0.06, a3=0.03, a4=0.01, vib=0.0, nasal=0.10, fzero=1480.0),
            _kf(4.150, 68.85, 0.34, 310, 1480, 2500, f4=3500, b1=125, a2=0.05, a3=0.03, a4=0.01, vib=0.0, nasal=0.08, fzero=1480.0),
            _kf(4.172, 68.85, 0.00, 310, 1480, 2500, f4=3500, b1=125, a2=0.04, a3=0.02, a4=0.01),
        ],
        # Island 3: "so bright" (/oʊ/ F3=2400 -> /b/ voice bar + low burst -> /r/ F3=1690 -> /aɪ/)
        [
            _kf(4.380, 67.00, 0.00, 540, 1200, 2420, f4=3440, b1=110, b2=120, a2=0.86, a3=0.22, a4=0.05),
            _kf(4.415, 67.00, 0.96, 555, 1120, 2400, f4=3420, b1=115, b2=120, a2=0.92, a3=0.22, a4=0.05, vib=0.0),
            _kf(4.520, 67.00, 0.98, 545, 1020, 2390, f4=3410, b1=115, b2=120, a2=0.90, a3=0.22, a4=0.05, vib=20.0),
            _kf(4.685, 67.00, 0.95, 475, 860, 2350, f4=3380, b1=110, b2=115, a2=0.86, a3=0.20, a4=0.05, vib=22.0),
            _kf(4.765, 66.85, 0.68, 415, 825, 2320, f4=3360, b1=105, b2=110, a2=0.58, a3=0.14, a4=0.04, vib=8.0),
            # Voiced /b/ closure voice bar (4.790 - 4.842 s, 52 ms)
            _kf(4.792, 65.20, 0.34, 295, 850, 2280, f4=3320, b1=120, a2=0.04, a3=0.02, a4=0.01, vib=0.0),
            _kf(4.842, 64.95, 0.32, 295, 880, 2250, f4=3300, b1=120, a2=0.04, a3=0.02, a4=0.01, vib=0.0),
            # Pronounced /r/ in "bright" (4.875 - 5.000 s): bold F3 drop to ~1690 Hz
            _kf(4.872, 65.00, 0.84, 445, 1100, 1690, f4=3340, b1=85, b2=110, b3=115, a2=0.66, a3=0.62, a4=0.05, vib=0.0),
            _kf(4.990, 65.00, 0.90, 495, 1180, 1710, f4=3360, b1=85, b2=110, b3=115, a2=0.72, a3=0.60, a4=0.05, vib=0.0),
            # "-ight" /aɪ/ (F3 rises cleanly 1710 -> 2520 -> 2950 Hz)
            _kf(5.055, 65.00, 0.96, 760, 1390, 2520, f4=3600, b1=85, a2=0.80, a3=0.36, a4=0.08, vib=18.0),
            _kf(5.145, 65.00, 0.96, 760, 1410, 2540, f4=3620, b1=85, a2=0.80, a3=0.36, a4=0.08, vib=25.0),
            _kf(5.265, 62.00, 0.92, 635, 1760, 2760, f4=3800, b1=82, b2=120, a2=0.74, a3=0.36, a4=0.08, vib=22.0),
            _kf(5.425, 62.00, 0.86, 410, 2270, 2950, f4=3940, b1=75, b2=120, a2=0.68, a3=0.35, a4=0.08, vib=25.0),
            _kf(5.475, 61.90, 0.36, 390, 1980, 2860, f4=3880, b1=75, a2=0.50, a3=0.25, a4=0.06, vib=0.0),
            _kf(5.495, 61.90, 0.00, 390, 1950, 2850, f4=3860, b1=75, a2=0.44, a3=0.22, a4=0.05, vib=0.0),
        ],
        # Island 4: "Stay with" (/eɪ/ -> /w/ F2 dip -> /ɪ/)
        [
            _kf(6.418, 64.60, 0.00, 520, 1900, 2700, f4=3760, b1=82, a2=0.72, a3=0.36, a4=0.08),
            _kf(6.452, 65.00, 0.88, 560, 2110, 2740, f4=3780, b1=82, b2=115, a2=0.78, a3=0.36, a4=0.08, vib=0.0),
            _kf(6.545, 65.00, 0.96, 560, 2110, 2750, f4=3800, b1=82, b2=115, a2=0.78, a3=0.36, a4=0.08, vib=25.0),
            _kf(6.740, 65.00, 0.94, 510, 2250, 2880, f4=3880, b1=78, b2=118, a2=0.76, a3=0.36, a4=0.08, vib=25.0),
            _kf(6.935, 65.00, 0.86, 385, 2450, 3040, f4=4020, b1=75, b2=120, a2=0.74, a3=0.36, a4=0.09, vib=22.0),
            # Convincing /w/ glide (F2 -> 820 Hz, F3 -> 2320 Hz) -> "with" /ɪ/ (F1=415, F2=1980, F3=2760)
            _kf(7.030, 65.60, 0.52, 380, 1420, 2540, f4=3580, b1=80, a2=0.54, a3=0.22, a4=0.05, vib=0.0),
            _kf(7.105, 66.80, 0.60, 375, 810, 2320, f4=3400, b1=80, b2=105, a2=0.64, a3=0.16, a4=0.04, vib=0.0),
            _kf(7.195, 67.00, 0.90, 415, 1980, 2760, f4=3820, b1=85, b2=118, a2=0.86, a3=0.36, a4=0.08, vib=0.0),
            _kf(7.365, 67.00, 0.90, 415, 1990, 2770, f4=3820, b1=85, b2=118, a2=0.86, a3=0.36, a4=0.08, vib=18.0),
            _kf(7.428, 67.00, 0.44, 410, 1820, 2720, f4=3780, b1=82, a2=0.55, a3=0.26, a4=0.06, vib=0.0),
            _kf(7.452, 67.00, 0.00, 410, 1780, 2700, f4=3760, b1=82, a2=0.45, a3=0.22, a4=0.05, vib=0.0),
        ],
        # Island 5: "me" (/m/ bold 265 Hz murmur 7.54-7.70 s -> 30 ms fade-in -> /i/ F1=310, F2=2280, F3=3100, even ±25c vib)
        [
            _kf(7.535, 68.90, 0.00, 305, 1200, 2420, f4=3520, b1=130, b2=160, a2=0.20, a3=0.20, a4=0.04, nasal=0.98, fzero=1200.0),
            _kf(7.558, 69.00, 0.78, 305, 1200, 2420, f4=3520, b1=130, b2=160, a2=0.20, a3=0.20, a4=0.04, vib=0.0, nasal=0.98, fzero=1200.0),
            _kf(7.695, 69.00, 0.80, 305, 1240, 2450, f4=3540, b1=130, b2=160, a2=0.22, a3=0.21, a4=0.04, vib=0.0, nasal=0.96, fzero=1200.0),
            # 30 ms smooth formant opening into /i/ (7.695 -> 7.730 s)
            _kf(7.732, 69.00, 0.96, 310, 2280, 3100, f4=4120, b1=105, b2=120, b3=130, a2=0.98, a3=0.48, a4=0.10, nasal=0.0, vib=0.0),
            _kf(7.805, 69.00, 0.98, 310, 2280, 3100, f4=4120, b1=105, b2=120, b3=130, a2=0.98, a3=0.48, a4=0.10, vib=25.0),
            _kf(8.250, 69.00, 0.95, 310, 2280, 3100, f4=4120, b1=105, b2=120, b3=130, a2=0.98, a3=0.48, a4=0.10, vib=25.0),
            _kf(8.305, 68.95, 0.42, 315, 2240, 3060, f4=4080, b1=105, b2=120, b3=130, a2=0.76, a3=0.38, a4=0.08, vib=8.0),
            _kf(8.332, 68.95, 0.00, 320, 2200, 3020, f4=4040, b1=105, a2=0.58, a3=0.30, a4=0.06, vib=0.0),
        ],
        # Island 6: "to-night" (/u/ F1=355, F2=900, F3=2340 -> /n/ bold 265 Hz murmur -> /aɪ/ extended to 10.6 s)
        [
            _kf(8.445, 69.85, 0.00, 365, 1090, 2360, f4=3400, b1=110, b2=115, a2=0.60, a3=0.18, a4=0.05),
            _kf(8.485, 70.00, 0.90, 355, 905, 2340, f4=3380, b1=110, b2=115, a2=0.64, a3=0.18, a4=0.05, vib=0.0),
            _kf(8.565, 70.00, 0.92, 355, 900, 2340, f4=3380, b1=110, b2=115, a2=0.64, a3=0.18, a4=0.05, vib=22.0),
            _kf(8.855, 69.75, 0.88, 350, 920, 2360, f4=3400, b1=115, b2=120, a2=0.56, a3=0.18, a4=0.05, vib=18.0, nasal=0.20, fzero=1450.0),
            # Distinct /n/ nasal murmur (8.895 - 9.015 s): bold -6 dB 265 Hz band + -15 dB antiformant 800-2000 Hz
            _kf(8.898, 69.00, 0.79, 310, 1450, 2520, f4=3540, b1=130, b2=160, a2=0.22, a3=0.22, a4=0.04, vib=0.0, nasal=0.98, fzero=1450.0),
            _kf(9.012, 69.00, 0.80, 310, 1450, 2520, f4=3540, b1=130, b2=160, a2=0.22, a3=0.22, a4=0.04, vib=0.0, nasal=0.97, fzero=1450.0),
            # 30 ms smooth formant fade-in into "night" /aɪ/ (9.012 -> 9.045 s), F3 glides 2520 -> 2980 Hz
            _kf(9.045, 69.00, 0.96, 845, 1390, 2520, f4=3600, b1=85, a2=0.80, a3=0.38, a4=0.08, nasal=0.0, vib=0.0),
            _kf(9.130, 69.00, 1.00, 860, 1340, 2520, f4=3600, b1=85, a2=0.80, a3=0.38, a4=0.08, vib=25.0),
            _kf(9.530, 69.00, 0.98, 855, 1345, 2540, f4=3620, b1=85, a2=0.80, a3=0.38, a4=0.08, vib=25.0),
            _kf(9.655, 62.00, 0.96, 825, 1375, 2580, f4=3650, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=8.0),
            _kf(9.750, 62.00, 0.95, 790, 1450, 2620, f4=3680, b1=85, a2=0.78, a3=0.36, a4=0.08, vib=25.0),
            _kf(10.160, 62.00, 0.90, 520, 1980, 2860, f4=3860, b1=80, b2=120, a2=0.72, a3=0.36, a4=0.08, vib=25.0),
            _kf(10.460, 62.00, 0.82, 415, 2280, 2980, f4=3960, b1=76, b2=120, a2=0.68, a3=0.35, a4=0.08, vib=25.0),
            _kf(10.555, 61.95, 0.60, 400, 2140, 2920, f4=3900, b1=76, a2=0.58, a3=0.28, a4=0.06, vib=12.0),
            _kf(10.585, 61.90, 0.00, 390, 1980, 2860, f4=3860, b1=76, a2=0.44, a3=0.22, a4=0.05, vib=0.0),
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
    f0_track = np.zeros(n_times, dtype=np.float64)
    voiced_env = np.zeros(n_times, dtype=np.float64)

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

        # Even, natural 5.5 Hz singing vibrato (±25 cents on sustains)
        vib_phase = np.sin(2.0 * math.pi * 5.5 * t_act)
        vib_semi = (vib_t / 100.0) * vib_phase
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)
        f0_track[idx] = f0_act
        voiced_env[idx] = np.clip(amp_t / 0.65, 0.0, 1.0)

        amp_mod = 1.0 + 0.035 * (vib_t / 25.0) * vib_phase

        # Vowel-specific formant resonators F1..F4 (F4 lowered -6 dB across all vowels)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.65)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.65)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.65)
        l4 = _lorentz_resonator(f_col, f4_t, b4_t, power=0.65)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4
        chest_shelf = 0.28 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 75.0, 220.0), 4.0)
        )
        h_vt = h_vt + chest_shelf

        # Deep nasal antiformant notch (-15 dB across 800 - 2000 Hz)
        notch = 1.0 - 0.82 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 480.0) ** 2
        )
        h_vt = h_vt * notch

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f_max = float(freqs[-1]) + 100.0
        for k in range(1, 28):
            fk = k * f0_act
            if float(np.min(fk)) > f_max:
                break
            sigma_k = min(20.5, 14.2 + 0.28 * k)
            glottal_w = 1.0 / (1.0 + np.power(fk / 4250.0, 2.4))
            diff = (f_col - fk[None, :]) / sigma_k
            comb += glottal_w[None, :] * np.exp(-0.5 * diff * diff)

        voiced_core = comb * h_vt
        core_peak = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.32)
        voiced_core = voiced_core / core_peak

        # Bold, unmistakable 250-300 Hz nasal murmur band (~ -6 dB) during /n, m/
        murmur_gate = np.clip((nasal_t - 0.30) / 0.55, 0.0, 1.0)
        murmur_f = np.exp(-0.5 * ((f_col - 265.0) / 46.0) ** 2)
        nasal_murmur = (0.64 * murmur_gate * amp_t)[None, :] * murmur_f

        # Ultra-clean silky breathiness (-8 dB quieter than Round-1 -> zero grainy background behind harmonics!)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 1850.0) / 280.0, -40.0, 40.0)))
        h_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        asp = (
            0.017
            * (1.0 - 0.85 * nasal_t[None, :])
            * h_norm
            * high_air
            * noise_asp[:, idx]
        )

        voiced_mag = (amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(voiced_mag, nasal_murmur)

    # Clear low-frequency voice bars for voiced obstruents /z/ (~210 Hz, -7.5 dB) and /b/ (~200-300 Hz, -9 dB)
    _paint_voice_bar(
        vocal_voiced, freqs, times, 4.075, 4.165, f_center=215.0, amp=0.42, f_hi=360.0, bw=38.0, attack=0.010, release=0.010
    )
    _paint_voice_bar(
        vocal_voiced, freqs, times, 4.790, 4.842, f_center=225.0, amp=0.35, f_hi=340.0, bw=48.0, attack=0.010, release=0.008
    )

    # Unvoiced consonants (crisp -12 dB /t/ releases + 30 ms aspiration, refined /s, ʃ, z, θ, b/)
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Phrase 1: "Starlight shines so bright"
    # "Star": /s/ (1.40 - 1.505, 105 ms), 50 ms vocal closure (1.505 - 1.555), crisp -12 dB /t/ burst + 30 ms asp
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.400, 1.505, 4350.0, 7900.0, 6350.0, 1150.0, amp=0.185, attack=0.016, release=0.014,
    )
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=1.555, burst_dur=0.020, asp_dur=0.032,
        f_lo=3000.0, f_hi=6100.0, f_peak=4450.0, peak_bw=1150.0,
        burst_amp=0.175, asp_amp=0.072,
    )
    # "-light": 55 ms closure (3.030 - 3.085), crisp -12 dB /t/ burst (20 ms, 3-6 kHz) + 32 ms asp (3-5 kHz)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=3.085, burst_dur=0.021, asp_dur=0.034,
        f_lo=3000.0, f_hi=6100.0, f_peak=4550.0, peak_bw=1150.0,
        burst_amp=0.180, asp_amp=0.078,
    )
    # "shines": /ʃ/ (3.355 - 3.505, cleanly focused on 2.5 - 6.0 kHz peaking ~3.35 kHz)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.355, 3.505, 2550.0, 6000.0, 3350.0, 820.0,
        amp=0.185, attack=0.020, release=0.016, floor_mix=0.18, slope_lo=170.0, slope_hi=240.0,
    )
    # "shines" final /z/: shortened to 85 ms (4.080 - 4.165), -5 dB cleaner, paired with 215 Hz voice bar
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.080, 4.165, 3550.0, 7600.0, 5500.0, 1250.0, amp=0.095, attack=0.012, release=0.014, floor_mix=0.28,
    )
    # "so": /s/ shortened to 90 ms (4.290 - 4.380), -5 dB cleaner & clearly separated from /z/
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.290, 4.380, 4400.0, 7900.0, 6400.0, 1150.0, amp=0.150, attack=0.014, release=0.012,
    )
    # "bright": /b/ smooth low-frequency voiced bilabial burst (~300-1100 Hz, -15 dB, 14 ms)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=4.842, burst_dur=0.014, asp_dur=0.014,
        f_lo=260.0, f_hi=1250.0, f_peak=420.0, peak_bw=320.0,
        burst_amp=0.130, asp_amp=0.030,
        asp_f_lo=400.0, asp_f_hi=1800.0, asp_f_peak=900.0, asp_peak_bw=480.0,
        floor_mix=0.25,
    )
    # "bright": final /t/ closure (5.495 - 5.545, 50 ms), crisp -12 dB burst + 32 ms aspiration
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=5.545, burst_dur=0.021, asp_dur=0.034,
        f_lo=3000.0, f_hi=6100.0, f_peak=4550.0, peak_bw=1150.0,
        burst_amp=0.180, asp_amp=0.078,
    )

    # Phrase 2: "Stay with me tonight"
    # "Stay": /s/ (6.220 - 6.320, 100 ms), 50 ms closure (6.320 - 6.370), crisp -12 dB /t/ burst + 30 ms asp
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.220, 6.320, 4400.0, 7900.0, 6350.0, 1150.0, amp=0.185, attack=0.016, release=0.014,
    )
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=6.370, burst_dur=0.020, asp_dur=0.032,
        f_lo=3000.0, f_hi=6100.0, f_peak=4450.0, peak_bw=1150.0,
        burst_amp=0.175, asp_amp=0.072,
    )
    # "with": soft wide flat dental /θ/ (7.452 - 7.534 s, ~60 ms plateau, 4 - 8 kHz at -18 dB)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_smooth,
        7.452, 7.534, 3800.0, 7950.0, 6000.0, 2200.0,
        amp=0.118, attack=0.014, release=0.014, floor_mix=0.82, slope_lo=260.0, slope_hi=260.0,
    )
    # "to-": 55 ms closure (8.332 - 8.388), crisp -12 dB /t/ burst + 38 ms aspiration into /u/
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=8.388, burst_dur=0.021, asp_dur=0.038,
        f_lo=3000.0, f_hi=6100.0, f_peak=4450.0, peak_bw=1150.0,
        burst_amp=0.180, asp_amp=0.082,
    )
    # "-night": final /t/ after extended 10.585 s sustain (45 ms closure -> crisp -12 dB burst + 34 ms asp)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=10.630, burst_dur=0.021, asp_dur=0.036,
        f_lo=3000.0, f_hi=6100.0, f_peak=4550.0, peak_bw=1150.0,
        burst_amp=0.180, asp_amp=0.076,
    )

    vocal_dry = np.hypot(vocal_voiced, vocal_unvoiced)
    vocal_wet = _apply_final_reverb_tail(vocal_dry, freqs, times)
    return vocal_wet, f0_track, voiced_env


def _smooth_envelope(env: np.ndarray, radius_frames: int = 8) -> np.ndarray:
    """Zero-phase triangular smoothing of a 1D control envelope so pad ducking breathes smoothly."""
    n = env.shape[0]
    out = env.copy()
    for _ in range(2):
        # Boxcar moving average via cumsum
        w = max(1, radius_frames)
        pad = np.pad(out, (w, w), mode="edge")
        cs = np.cumsum(np.insert(pad, 0, 0.0))
        out = (cs[2 * w + 1 :] - cs[: -(2 * w + 1)]) / float(2 * w + 1)
    return np.clip(out[:n], 0.0, 1.0)


def _build_bass_layer(freqs: np.ndarray, times: np.ndarray, v_duck: np.ndarray) -> np.ndarray:
    """Punchy melodic synthwave bass following 2.4 s bar chords: Dm -> Bbmaj7 -> Gm7 -> A7 -> Dm."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Bar-by-bar 2.4 s chord roots:
    # Bar 1 (0.0-2.4): Dm (D2=73.4 Hz)
    # Bar 2 (2.4-4.8): Bbmaj7 (Bb2=116.5 Hz + Bb1 sub 58.3 Hz)
    # Bar 3 (4.8-7.2): Gm7 (G2=98.0 Hz)
    # Bar 4 (7.2-9.6): A7 (A2=110.0 Hz + A1 sub 55.0 Hz)
    # Bar 5 (9.6-12.0): Dm9 (D2=73.4 Hz)
    bass_prog = [
        (0.00, 2.40, 38.0, 1.08, 0.60),   # D2 (73.4 Hz)
        (2.40, 4.80, 34.0, 0.52, 1.18),   # Bb2 (116.5 Hz) over Bb1 sub (58.3 Hz)
        (4.80, 7.20, 43.0, 1.06, 0.52),   # G2 (98.0 Hz)
        (7.20, 9.60, 33.0, 0.54, 1.16),   # A2 (110.0 Hz) over A1 sub (55.0 Hz)
        (9.60, 12.00, 38.0, 1.08, 0.60),  # D2 (73.4 Hz) resolving home
    ]

    # Punchy 8th-note synthwave pulse at 100 BPM (step = 0.30 s) with crisp 6 ms pluck attacks
    step = 0.30
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 185.0, dtype=np.float64)

    for n in range(34):  # 0.00 to 9.90 s (ending at 10.20 s)
        ts = n * step
        te = ts + step
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.0 if (n % 2 == 0) else 0.74
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.006, 0.0, 1.0))
        dec = 0.36 + 0.64 * np.exp(-dt / 0.115)
        pulse_env[idx] = accent * atk * dec
        cutoff_t[idx] = 175.0 + 175.0 * np.exp(-dt / 0.045)

    # Sustained resolving pedal in Outro (10.20 - 12.00 s)
    out_idx = np.where(times >= 10.20)[0]
    if out_idx.size > 0:
        dt_o = times[out_idx] - 10.20
        atk_o = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt_o / 0.03, 0.0, 1.0))
        pulse_env[out_idx] = (0.55 + 0.45 * atk_o) * np.exp(-dt_o / 2.2)
        cutoff_t[out_idx] = 200.0 + 95.0 * np.exp(-dt_o / 0.55)

    # Clean kick sidechain ducking on beats 1 & 3 so the 65->46 Hz kick body punches clearly
    kick_times = [0.00, 1.20, 2.40, 3.60, 4.80, 6.00, 7.20, 8.40, 9.60, 10.80]
    sidechain = np.ones(n_times, dtype=np.float64)
    for t_k in kick_times:
        k_idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.13)))[0]
        if k_idx.size == 0:
            continue
        dt_k = times[k_idx] - t_k
        dip = 0.48 * np.exp(-dt_k / 0.042)
        sidechain[k_idx] = np.minimum(sidechain[k_idx], 1.0 - dip)

    cutoff_t = cutoff_t * (1.0 - 0.22 * v_duck)
    level_t = (0.54 - 0.07 * v_duck) * pulse_env * sidechain

    for t0, t1, midi_root, k1_w, k2_w in bass_prog:
        fade = 0.032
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
        for k in range(1, 5):
            fk = k * f0
            if fk > 520.0:
                break
            harm_w = k1_w if k == 1 else (k2_w if k == 2 else (0.45 / (k ** 1.6)))
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.8))
            sigma_b = 9.0 + 0.9 * (k - 1)
            g_f = np.exp(-0.5 * ((freqs - fk) / sigma_b) ** 2)
            patch += harm_w * g_f[:, None] * lp[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Continuous lush Juno chord pad changing cleanly every 2.4 s bar: Dm -> Bbmaj7 -> Gm7 -> A7 -> Dm9."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Bar-by-bar 2.4 s harmonic progression voiced cleanly above 200 Hz (no low mud, continuous warmth)
    chords = [
        (0.00, 2.40, [50.0, 53.0, 57.0, 62.0, 64.0]),   # Bar 1: Dm9 (D3, F3, A3, D4, E4)
        (2.40, 4.80, [50.0, 53.0, 57.0, 58.0, 62.0]),   # Bar 2: Bbmaj7 (D3, F3, A3, Bb3, D4)
        (4.80, 7.20, [50.0, 53.0, 55.0, 58.0, 62.0]),   # Bar 3: Gm7 (D3, F3, G3, Bb3, D4)
        (7.20, 8.40, [52.0, 55.0, 57.0, 62.0]),          # Bar 4a: A7sus4 (E3, G3, A3, D4)
        (8.40, 9.60, [52.0, 55.0, 57.0, 61.0, 64.0]),   # Bar 4b: A7 (E3, G3, A3, C#4, E4)
        (9.60, 12.00, [50.0, 53.0, 57.0, 60.0, 64.0]),  # Bar 5: Dm9 resolving outro
    ]

    fc_t = 1750.0 + 380.0 * np.sin(2.0 * math.pi * 0.42 * times)
    swell_breath = 0.25 * np.exp(-0.5 * ((times - 5.90) / 0.30) ** 2)
    swell_outro = 0.28 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.62) / 0.45, 0.0, 1.0)))
    fc_t = fc_t * (1.0 + swell_breath + swell_outro)

    # Clean high-pass at 205 Hz so 0-200 Hz belongs solely to bass & kick
    hp_205 = 1.0 / (1.0 + np.power(205.0 / np.maximum(freqs, 1.0), 3.4))

    fade = 0.090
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
        # Warm ~ -18 dB sustained pad bed during Intro, consonant gaps, Mid-Breath, and Outro
        voice_norm = 0.145 / math.sqrt(len(notes) / 4.0)

        for n_i, midi_n in enumerate(notes):
            f0 = _midi_to_hz(midi_n)
            note_w = 1.0 if n_i < 3 else 0.76
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 7):
                fk = k * f0
                if fk > 5600.0:
                    break
                sigma_k = 14.0 + 1.15 * k
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9968 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0032 * fk) / sigma_k) ** 2)
                )
                saw_w = 1.0 / (k ** 1.15)
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.4))
                voice_mag += (saw_w * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * win)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow) * hp_205[:, None]


def _build_pad_vocal_carve(
    freqs: np.ndarray,
    times: np.ndarray,
    v_duck: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """
    Voiced-only vocal-pocket ducking:
    - Keeps pad smoothly sustaining at ~ -18 dB through consonant/word gaps (1.35-1.6, 3.0-3.4, 5.6-6.2 s).
    - While voiced vocals are singing, ducks 280-1150 Hz (F1 zone) by -12 dB and 1200-3600 Hz by -14 dB,
      plus dynamic -8 dB harmonic-collision notching within 30 Hz of active vocal harmonics.
    """
    f_col = freqs[:, None]

    f1_zone = _bandpass_profile(freqs, 270.0, 1150.0, slope_lo=40.0, slope_hi=90.0)
    upper_zone = _bandpass_profile(freqs, 1200.0, 3600.0, slope_lo=110.0, slope_hi=220.0)

    duck_db = (
        -12.0 * f1_zone[:, None] * v_duck[None, :]
        - 14.0 * upper_zone[:, None] * v_duck[None, :]
        - 2.0 * v_duck[None, :]
    )

    # Dynamic harmonic-collision notch: -8 dB within ~30 Hz of active vocal harmonics k * F0(t)
    collision = np.zeros((freqs.shape[0], times.shape[0]), dtype=np.float64)
    v_idx = np.where(voiced_env > 0.02)[0]
    if v_idx.size > 0:
        f0_v = f0_track[v_idx]
        env_v = voiced_env[v_idx]
        prox_max = np.zeros((freqs.shape[0], v_idx.size), dtype=np.float64)
        f_lim = float(freqs[-1]) + 60.0
        for k in range(1, 14):
            fk = k * f0_v
            if float(np.min(fk)) > f_lim:
                break
            prox_k = np.exp(-0.5 * ((f_col - fk[None, :]) / 25.0) ** 2)
            prox_max = np.maximum(prox_max, prox_k)
        notch_band = _bandpass_profile(freqs, 380.0, 4200.0, slope_lo=60.0, slope_hi=220.0)
        collision[:, v_idx] = prox_max * (env_v[None, :] * notch_band[:, None])

    total_db = duck_db - 8.0 * collision
    return np.power(10.0, total_db / 20.0)


def _build_shimmer_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Dreamy DX7-style bell shimmer arpeggio in Intro (Dm9), Gap, Mid-Breath (Gm7), and Outro (Dm9)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    shimmer = np.zeros((n_freqs, n_times), dtype=np.float64)

    bell_events = [
        # Intro Dm9 dreamy arpeggio (0.0 - 1.35 s)
        (0.02, 69.0, 0.30, 0.22),   # A4
        (0.32, 72.0, 0.30, 0.21),   # C5
        (0.62, 76.0, 0.32, 0.23),   # E5
        (0.92, 74.0, 0.28, 0.20),   # D5
        # Brief warm Bbmaj7 sparkle in the pause between "Starlight" and "shines" (3.16 s)
        (3.16, 74.0, 0.16, 0.12),   # D5 whisper
        # Mid-breath lush Gm7 shimmer bloom (5.63 - 6.20 s)
        (5.63, 65.0, 0.26, 0.22),   # F4
        (5.77, 67.0, 0.26, 0.23),   # G4
        (5.91, 70.0, 0.28, 0.24),   # Bb4
        (6.04, 74.0, 0.24, 0.24),   # D5
        # Outro resolving Dm9 crystalline descent (10.72 - 12.0 s, floating over vocal reverb tail)
        (10.72, 76.0, 0.42, 0.23),  # E5
        (10.98, 72.0, 0.42, 0.21),  # C5
        (11.24, 69.0, 0.42, 0.19),  # A4
        (11.48, 65.0, 0.38, 0.16),  # F4
    ]

    harm_weights = (1.0, 0.40, 0.16, 0.07)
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
            g_f = np.exp(-0.5 * ((freqs - fk) / (15.0 + 1.2 * k)) ** 2)
            note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]
        shimmer[:, idx] = np.hypot(shimmer[:, idx], note_mag)

    return shimmer


def _build_drums_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_drums: np.ndarray,
    v_duck: np.ndarray,
) -> np.ndarray:
    """
    Clean 100 BPM synthwave drums with ZERO vertical mid-band click lines and ZERO 150-300 Hz mud blocks:
    - Tight punchy 65 -> 46 Hz kick body over 80 ms (+3 dB) on beats 1 & 3.
    - Clean narrow 195 Hz snare body + subtle airy high snap on beats 2 & 4 (no 600-4500 Hz vertical streak).
    - Crisp 6 - 8 kHz hi-hat on the 0.30 s eighth-note grid.
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_body = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_air = np.zeros((n_freqs, n_times), dtype=np.float64)
    hihat = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Tight punchy 65 -> 46 Hz pitch-drop kick over 80 ms (+3 dB) on beats 1 & 3
    kick_times = [0.00, 1.20, 2.40, 3.60, 4.80, 6.00, 7.20, 8.40, 9.60, 10.80]
    for t_k in kick_times:
        amp_k = 0.42 if t_k >= 10.5 else 0.78
        idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.22)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_k
        f_sweep = 46.0 + 24.0 * np.exp(-dt / 0.032)
        env_sub = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.074)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 11.5) ** 2) * env_sub[None, :]
        kick[:, idx] = np.hypot(kick[:, idx], sub_patch)

    # Tight snare on beats 2 & 4: clean narrow 195 Hz punch + airy top brush (mid-band cut -10 dB during vocals!)
    snare_times = [0.60, 1.80, 3.00, 4.20, 5.40, 6.60, 7.80, 9.00, 10.20]
    sn_body_f = np.exp(-0.5 * ((freqs - 195.0) / 15.0) ** 2)
    sn_mid_f = _bandpass_profile(freqs, 1800.0, 4800.0, slope_lo=260.0, slope_hi=340.0)
    sn_top_f = _bandpass_profile(freqs, 5600.0, 7800.0, slope_lo=260.0, slope_hi=220.0)

    for t_s in snare_times:
        is_intro = t_s < 1.2
        idx = np.where((times >= t_s) & (times <= min(12.0, t_s + 0.18)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_s
        atk = 1.0 - np.exp(-dt / 0.005)

        body_amp = 0.34 if is_intro else 0.25
        env_b = atk * np.exp(-dt / 0.044)
        snare_body[:, idx] = np.hypot(
            snare_body[:, idx], body_amp * sn_body_f[:, None] * env_b[None, :]
        )

        # Cut 600-5000 Hz snare wire transient by -10 dB during singing so NO vertical clicks cut through vowels
        mid_amp = 0.125 if is_intro else 0.028
        top_amp = 0.085 if is_intro else 0.052
        tau_n = 0.082 if is_intro else 0.058
        env_n = atk * np.exp(-dt / tau_n)
        sn_spec = mid_amp * sn_mid_f + top_amp * sn_top_f
        snare_air[:, idx] = np.hypot(
            snare_air[:, idx],
            sn_spec[:, None] * env_n[None, :] * noise_drums[:, idx],
        )

    # Crisp 6 - 8 kHz hi-hat strictly above 6 kHz on the 0.30 s eighth-note grid
    hh_f = _bandpass_profile(freqs, 6050.0, 7950.0, slope_lo=220.0, slope_hi=220.0)
    for n in range(36):
        t_h = n * 0.30
        if t_h > 10.55:
            break
        idx = np.where((times >= t_h) & (times <= min(12.0, t_h + 0.085)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_h
        accent = 1.0 if (n % 2 == 0) else 0.65
        env_h = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.022)
        tuck = 0.088 * (1.0 - 0.45 * v_duck[idx])
        patch = (accent * env_h * tuck)[None, :] * hh_f[:, None] * noise_drums[:, idx]
        hihat[:, idx] = np.hypot(hihat[:, idx], patch)

    return np.sqrt(kick * kick + snare_body * snare_body + snare_air * snare_air + hihat * hihat)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint a 12.0-second lo-fi synthwave pop ballad ("Starlight, Stay Tonight")
    in D minor at 100 BPM directly onto the 2D magnitude spectrogram canvas.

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

    # Deterministic correlated stochastic textures
    noise_vocal = _make_noise_texture(n_freqs, n_times, seed=101, time_passes=1)
    noise_smooth = _make_noise_texture(n_freqs, n_times, seed=151, time_passes=3)
    noise_asp = _make_noise_texture(n_freqs, n_times, seed=202, time_passes=2)
    noise_drums = _make_noise_texture(n_freqs, n_times, seed=303, time_passes=1)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=404, time_passes=2)

    # 1. Lead Singing Voice (vowel-specific F3/F4, lowered F4, clear /l, r/, bold nasals, -12 dB /t/ releases)
    vocal_mag, f0_track, voiced_env = _build_vocal_layers(
        freqs, times, noise_vocal, noise_smooth, noise_asp
    )

    # Smooth voiced-only ducking envelope: ducks pad cleanly under vowels, sustains warmly through gaps!
    v_duck = _smooth_envelope(voiced_env, radius_frames=8)

    # Dynamic vocal-pocket carve (300-1150 Hz + 1200-3600 Hz + harmonic-collision notching)
    pad_carve = _build_pad_vocal_carve(freqs, times, v_duck, f0_track, voiced_env)

    # 2. Punchy Melodic Synthwave Bass (2.4 s bar chords: Dm -> Bbmaj7 -> Gm7 -> A7 -> Dm)
    bass_mag = _build_bass_layer(freqs, times, v_duck)

    # 3. Continuous Lush Juno Synthwave Pad (never gated to silence in gaps; clean pocket under vocals)
    pad_mag = _build_pad_layer(freqs, times) * pad_carve

    # 4. Dreamy DX7 Bell Shimmer Arpeggio (Intro Dm9, Gap, Mid-Breath Gm7, Outro Dm9)
    shimmer_mag = _build_shimmer_layer(freqs, times) * pad_carve

    # 5. Clean Synthwave Drums (tight 65->46 Hz kick +3 dB, crisp 195 Hz snare, clean 6-8 kHz 8th-note hats)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, v_duck)

    # 6. Ultra-clean analog floor (~ -80 dB, -8 dB cleaner noise floor behind narrowband harmonics)
    floor_tilt = 1.0 / (1.0 + (freqs / 2800.0))
    analog_floor = 0.000095 * floor_tilt[:, None] * noise_floor

    total_mag = np.sqrt(
        vocal_mag * vocal_mag
        + bass_mag * bass_mag
        + pad_mag * pad_mag
        + shimmer_mag * shimmer_mag
        + drums_mag * drums_mag
        + analog_floor * analog_floor
    )

    # Gentle resolving fadeout over the final 0.55 s of the Outro (11.45 -> 12.00 s)
    fade_u = np.clip((12.00 - times) / 0.55, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.0002)[None, :]

    # Normalize peak to exactly 0.0 dB and convert to finite [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64, copy=False)
    return spec_db
