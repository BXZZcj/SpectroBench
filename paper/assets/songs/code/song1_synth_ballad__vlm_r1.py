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
    b1: float = 85.0,
    b2: float = 115.0,
    b3: float = 148.0,
    b4: float = 210.0,
    a2: float = 0.72,
    a3: float = 0.35,
    a4: float = 0.17,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1480.0,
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
    """Create STFT-realistic correlated Rayleigh magnitude speckle (RMS = 1)."""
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
    asp_f_lo: float = 2000.0,
    asp_f_hi: float = 7800.0,
    asp_f_peak: float = 4200.0,
    asp_peak_bw: float = 1800.0,
    floor_mix: float = 0.35,
) -> None:
    """Paint a realistic soft stop burst (15-20 ms) followed by smooth aspiration (~40 ms)."""
    # Stage 1: Smooth multi-frame release burst (no 1-frame impulse click)
    t_b_end = t_burst + burst_dur
    idx_b = np.where((times >= t_burst) & (times <= t_b_end))[0]
    if idx_b.size > 0:
        t_seg = times[idx_b]
        atk = min(0.006, 0.35 * burst_dur)
        rel = min(0.010, 0.55 * burst_dur)
        u_a = np.clip((t_seg - t_burst) / max(atk, 1e-4), 0.0, 1.0)
        u_r = np.clip((t_b_end - t_seg) / max(rel, 1e-4), 0.0, 1.0)
        env_b = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp_b = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=260.0, slope_hi=360.0)
        pk_b = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp_b * (floor_mix + (1.0 - floor_mix) * pk_b)
        sp_max = float(np.max(spec_b))
        if sp_max > 1e-8:
            spec_b = spec_b / sp_max

        patch_b = burst_amp * spec_b[:, None] * env_b[None, :] * noise_burst[:, idx_b]
        canvas[:, idx_b] = np.hypot(canvas[:, idx_b], patch_b)

    # Stage 2: Smooth aspiration tail (~40 ms at -20 to -25 dB relative to vowel)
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
            attack=min(0.009, 0.30 * asp_dur),
            release=min(0.018, 0.45 * asp_dur),
            floor_mix=0.45,
            slope_lo=260.0,
            slope_hi=380.0,
        )


def _paint_voice_bar(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    f0_hz: float,
    amp: float,
    f_hi: float = 390.0,
    attack: float = 0.012,
    release: float = 0.012,
) -> None:
    """Paint a realistic low-frequency glottal voice bar (100-400 Hz) for voiced /b, z/."""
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

    # Harmonically aligned glottal closure resonance (F0 + warm sub-octave chest wall radiation)
    bp_vb = _bandpass_profile(freqs, 105.0, f_hi, slope_lo=24.0, slope_hi=42.0)
    sub_f = 0.5 * f0_hz
    bar_f = (
        0.55 * bp_vb * np.exp(-0.5 * ((freqs - sub_f) / 42.0) ** 2)
        + 0.38 * bp_vb * np.exp(-0.5 * ((freqs - min(f0_hz, f_hi)) / 36.0) ** 2)
        + 0.28 * bp_vb * np.exp(-0.5 * ((freqs - 240.0) / 72.0) ** 2)
    )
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
    """Add a subtle hall glow during singing and a lush vocal reverb tail out to 11.5 s."""
    n_freqs, n_times = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_times > 1 else 0.008

    # Frequency-dependent RT60: warmer low/mid decay (~0.48 s), gentler damped highs (~0.18 s)
    tau_f = 0.16 + 0.34 / (1.0 + np.power(freqs / 1650.0, 1.8))
    alpha_f = np.exp(-dt / tau_f)

    # Causal 2D exponential reverb state (in power domain for realistic diffuse decay)
    dry_pow = vocal_dry * vocal_dry
    rev_pow = np.zeros_like(dry_pow)
    state = np.zeros(n_freqs, dtype=np.float64)
    in_gain = 1.0 - alpha_f

    for ti in range(n_times):
        state = alpha_f * state + in_gain * dry_pow[:, ti]
        rev_pow[:, ti] = state

    # Gentle frequency diffusion so the hall tail sounds lush and atmospheric
    if n_freqs >= 3:
        rev_diff = rev_pow.copy()
        rev_diff[1:-1, :] = (
            0.22 * rev_pow[:-2, :] + 0.56 * rev_pow[1:-1, :] + 0.22 * rev_pow[2:, :]
        )
        rev_pow = rev_diff

    # Keep reverb ultra-clean/dry during lyrics, then bloom into a lush tail after 10.35 -> 11.55 s
    bloom = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.30) / 0.25, 0.0, 1.0))
    tail_fade = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.62 - times) / 0.28, 0.0, 1.0))
    wet_t = 0.045 + 0.24 * bloom * tail_fade

    # Keep reverb out of 0-220 Hz sub-mud so low end stays clean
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
    """Paint intelligible English singing voice: glottal harmonics + formants + consonants."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    # Keyframe tracks for voiced segments (16 parameters excluding timestamp)
    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    # Phrase 1 (1.40 - 5.61 s): "Starlight shines so bright"
    # Melody: [D4(62), F4(65), A4(69), G4(67), F4(65), D4(62)]
    # Phrase 2 (6.20 - 10.69 s + tail to 11.5 s): "Stay with me tonight"
    # Melody: [F4(65), G4(67), A4(69), Bb4(70), A4(69), D4(62)]
    islands = [
        # Island 1: "Star-light" voiced core (/ɑrlaɪ/)
        [
            _kf(1.615, 61.50, 0.00, 720, 1750, 2720, b1=88, a2=0.70, a3=0.35),
            _kf(1.645, 61.95, 0.86, 830, 1340, 2720, b1=88, a2=0.76, a3=0.35, vib=0.0),
            _kf(1.785, 62.00, 0.94, 840, 1230, 2700, b1=88, a2=0.78, a3=0.36, vib=0.0),
            _kf(1.910, 62.00, 0.95, 840, 1230, 2700, b1=88, a2=0.78, a3=0.36, vib=26.0),
            _kf(2.040, 62.00, 0.90, 800, 1250, 2600, b1=88, a2=0.74, a3=0.36, vib=24.0),
            _kf(2.145, 62.00, 0.74, 520, 1300, 1730, b1=82, b2=110, b3=130, a2=0.66, a3=0.45, vib=6.0),
            _kf(2.225, 62.60, 0.50, 440, 1220, 2150, b1=82, a2=0.44, a3=0.26, vib=0.0),
            _kf(2.295, 64.40, 0.56, 380, 1140, 2850, b1=85, a2=0.34, a3=0.28, nasal=0.15, fzero=2050.0),
            _kf(2.365, 65.00, 0.82, 640, 1310, 2800, b1=85, a2=0.70, a3=0.35, nasal=0.0, vib=0.0),
            _kf(2.515, 65.00, 0.94, 760, 1390, 2780, b1=85, a2=0.78, a3=0.36, vib=0.0),
            _kf(2.650, 65.00, 0.94, 760, 1390, 2780, b1=85, a2=0.78, a3=0.36, vib=28.0),
            _kf(2.855, 65.00, 0.86, 560, 1890, 2870, b1=80, b2=120, a2=0.72, a3=0.36, vib=26.0),
            _kf(2.990, 64.95, 0.74, 405, 2270, 2950, b1=75, b2=120, a2=0.68, a3=0.35, vib=10.0),
            _kf(3.020, 64.90, 0.36, 380, 1980, 2880, b1=75, a2=0.52, a3=0.28, vib=0.0),
            _kf(3.040, 64.90, 0.00, 380, 1950, 2880, b1=75, a2=0.45, a3=0.25, vib=0.0),
        ],
        # Island 2: "shines" voiced core (/aɪ/ -> /n/ nasal murmur -> /z/ voice bar)
        [
            _kf(3.510, 68.60, 0.00, 680, 1820, 2720, b1=85, a2=0.72, a3=0.36),
            _kf(3.545, 69.00, 0.88, 845, 1410, 2720, b1=85, a2=0.78, a3=0.36, vib=0.0),
            _kf(3.675, 69.00, 0.98, 860, 1340, 2720, b1=85, a2=0.80, a3=0.36, vib=0.0),
            _kf(3.790, 69.00, 0.96, 850, 1380, 2740, b1=85, a2=0.78, a3=0.36, vib=28.0),
            _kf(3.875, 69.00, 0.89, 610, 1880, 2890, b1=80, b2=120, a2=0.74, a3=0.36, vib=22.0),
            _kf(3.930, 69.00, 0.82, 445, 2220, 3020, b1=78, b2=120, a2=0.68, a3=0.35, vib=8.0),
            # Distinct /n/ nasal murmur (3.95 - 4.07 s): strong continuous F0 + 250 Hz murmur + -12 dB antiformant
            _kf(3.955, 69.00, 0.82, 330, 1450, 2550, b1=130, b2=165, a2=0.38, a3=0.27, a4=0.10, vib=0.0, nasal=0.95, fzero=1450.0),
            _kf(4.060, 68.98, 0.80, 330, 1450, 2550, b1=130, b2=165, a2=0.36, a3=0.26, a4=0.09, vib=0.0, nasal=0.95, fzero=1450.0),
            # Voiced /z/ sustained voicing (4.075 - 4.230 s) beneath 3.5-7.8 kHz frication
            _kf(4.085, 68.85, 0.40, 320, 1500, 2550, b1=125, a2=0.07, a3=0.04, a4=0.02, vib=0.0, nasal=0.15, fzero=1500.0),
            _kf(4.210, 68.80, 0.36, 320, 1500, 2550, b1=125, a2=0.06, a3=0.03, a4=0.01, vib=0.0, nasal=0.10, fzero=1500.0),
            _kf(4.238, 68.80, 0.00, 320, 1500, 2550, b1=125, a2=0.05, a3=0.03, a4=0.01),
        ],
        # Island 3: "so bright" voiced core (/oʊ/ -> /b/ voice bar -> /raɪ/)
        [
            # Strengthened "so" (4.41 - 4.78 s): F1 ~ 550 Hz, F2 gliding 1120 -> 840 Hz, +5 dB
            _kf(4.405, 67.00, 0.00, 540, 1220, 2680, b1=110, b2=120, a2=0.86, a3=0.24, a4=0.10),
            _kf(4.435, 67.00, 0.96, 555, 1120, 2680, b1=115, b2=120, a2=0.92, a3=0.24, a4=0.10, vib=0.0),
            _kf(4.565, 67.00, 0.98, 545, 1020, 2660, b1=115, b2=120, a2=0.90, a3=0.24, a4=0.10, vib=0.0),
            _kf(4.685, 67.00, 0.95, 480, 865, 2620, b1=110, b2=115, a2=0.86, a3=0.20, a4=0.08, vib=22.0),
            _kf(4.765, 66.85, 0.72, 420, 830, 2560, b1=105, b2=110, a2=0.62, a3=0.14, a4=0.06, vib=10.0),
            # Voiced /b/ closure voice bar (4.790 - 4.840 s, 50 ms)
            _kf(4.792, 65.20, 0.36, 300, 850, 2450, b1=120, a2=0.04, a3=0.02, a4=0.01, vib=0.0),
            _kf(4.840, 64.90, 0.34, 300, 880, 2400, b1=120, a2=0.04, a3=0.02, a4=0.01, vib=0.0),
            # "bright" /r/ -> /aɪ/
            _kf(4.865, 65.00, 0.74, 430, 1090, 1730, b1=82, b2=110, b3=130, a2=0.64, a3=0.46, a4=0.15, vib=0.0),
            _kf(4.925, 65.00, 0.84, 470, 1170, 1740, b1=82, b2=110, b3=130, a2=0.70, a3=0.46, a4=0.16, vib=0.0),
            _kf(4.995, 65.00, 0.95, 760, 1390, 2760, b1=85, a2=0.80, a3=0.36, a4=0.17, vib=0.0),
            _kf(5.125, 65.00, 0.96, 760, 1390, 2760, b1=85, a2=0.80, a3=0.36, a4=0.17, vib=24.0),
            _kf(5.265, 62.00, 0.90, 640, 1750, 2840, b1=82, b2=120, a2=0.74, a3=0.36, a4=0.17, vib=14.0),
            _kf(5.420, 62.00, 0.86, 410, 2265, 2945, b1=75, b2=120, a2=0.68, a3=0.35, a4=0.16, vib=28.0),
            _kf(5.480, 61.90, 0.38, 390, 1980, 2880, b1=75, a2=0.50, a3=0.25, a4=0.12, vib=0.0),
            _kf(5.500, 61.90, 0.00, 390, 1950, 2880, b1=75, a2=0.45, a3=0.22, a4=0.10, vib=0.0),
        ],
        # Island 4: "Stay with" voiced core (/eɪwɪ/)
        [
            _kf(6.415, 64.55, 0.00, 520, 1900, 2800, b1=82, a2=0.72, a3=0.36, a4=0.18),
            _kf(6.450, 65.00, 0.88, 560, 2110, 2810, b1=82, b2=115, a2=0.78, a3=0.36, a4=0.18, vib=0.0),
            _kf(6.590, 65.00, 0.96, 560, 2110, 2810, b1=82, b2=115, a2=0.78, a3=0.36, a4=0.18, vib=0.0),
            _kf(6.730, 65.00, 0.94, 515, 2240, 2880, b1=78, b2=118, a2=0.76, a3=0.36, a4=0.18, vib=28.0),
            _kf(6.935, 65.00, 0.86, 385, 2450, 3050, b1=75, b2=120, a2=0.74, a3=0.35, a4=0.18, vib=22.0),
            # Convincing /w/ glide + strengthened lax /ɪ/ in "with" (F1=415, F2=1980)
            _kf(7.030, 65.60, 0.50, 380, 1440, 2700, b1=80, a2=0.54, a3=0.22, a4=0.10, vib=0.0),
            _kf(7.105, 66.80, 0.58, 375, 780, 2550, b1=80, b2=105, a2=0.62, a3=0.16, a4=0.07, vib=0.0),
            _kf(7.195, 67.00, 0.90, 415, 1980, 2750, b1=85, b2=118, a2=0.86, a3=0.36, a4=0.16, vib=0.0),
            _kf(7.370, 67.00, 0.90, 415, 1990, 2760, b1=85, b2=118, a2=0.86, a3=0.36, a4=0.16, vib=16.0),
            _kf(7.435, 67.00, 0.46, 410, 1820, 2740, b1=82, a2=0.55, a3=0.26, a4=0.12, vib=0.0),
            _kf(7.460, 67.00, 0.00, 410, 1780, 2740, b1=82, a2=0.45, a3=0.22, a4=0.10, vib=0.0),
        ],
        # Island 5: "me" (/m/ nasal murmur -> /i/ with F1=310, F2=2280 +4 dB, F3=3020, 5.5 Hz ±30c delayed vib)
        [
            _kf(7.550, 68.85, 0.00, 315, 1220, 2450, b1=130, b2=165, a2=0.36, a3=0.25, a4=0.09, nasal=0.96, fzero=1220.0),
            _kf(7.580, 69.00, 0.82, 315, 1220, 2450, b1=130, b2=165, a2=0.36, a3=0.25, a4=0.09, vib=0.0, nasal=0.96, fzero=1220.0),
            _kf(7.705, 69.00, 0.84, 315, 1280, 2480, b1=130, b2=165, a2=0.38, a3=0.26, a4=0.09, vib=0.0, nasal=0.94, fzero=1220.0),
            _kf(7.745, 69.00, 0.96, 310, 2280, 3020, f4=3960, b1=105, b2=120, b3=130, a2=0.98, a3=0.46, a4=0.20, nasal=0.0, vib=0.0),
            _kf(7.890, 69.00, 0.98, 310, 2280, 3020, f4=3960, b1=105, b2=120, b3=130, a2=0.98, a3=0.46, a4=0.20, vib=0.0),
            _kf(7.995, 69.00, 0.98, 310, 2280, 3020, f4=3960, b1=105, b2=120, b3=130, a2=0.98, a3=0.46, a4=0.20, vib=30.0),
            _kf(8.245, 69.00, 0.95, 310, 2280, 3020, f4=3960, b1=105, b2=120, b3=130, a2=0.98, a3=0.46, a4=0.20, vib=30.0),
            _kf(8.305, 68.95, 0.44, 315, 2240, 3000, f4=3940, b1=105, b2=120, b3=130, a2=0.78, a3=0.38, a4=0.16, vib=8.0),
            _kf(8.335, 68.95, 0.00, 320, 2200, 2980, f4=3920, b1=105, a2=0.60, a3=0.30, a4=0.12, vib=0.0),
        ],
        # Island 6: "to-night" (/u/ lengthened +90 ms, F1=355, F2=905 -> /n/ murmur -> extended /aɪ/ to 10.6 s)
        [
            _kf(8.445, 69.85, 0.00, 365, 1120, 2520, b1=110, b2=115, a2=0.60, a3=0.18, a4=0.08),
            _kf(8.485, 70.00, 0.90, 355, 910, 2500, b1=110, b2=115, a2=0.64, a3=0.18, a4=0.08, vib=0.0),
            _kf(8.625, 70.00, 0.92, 355, 900, 2500, b1=110, b2=115, a2=0.64, a3=0.18, a4=0.08, vib=0.0),
            _kf(8.735, 70.00, 0.92, 355, 900, 2500, b1=110, b2=115, a2=0.64, a3=0.18, a4=0.08, vib=24.0),
            _kf(8.865, 69.70, 0.86, 350, 940, 2520, b1=115, b2=125, a2=0.52, a3=0.20, a4=0.08, vib=14.0, nasal=0.25, fzero=1480.0),
            # Distinct /n/ nasal murmur (8.895 - 9.015 s): continuous F0 + 250 Hz murmur + -13 dB antiformant (NO gap!)
            _kf(8.900, 69.00, 0.83, 330, 1480, 2550, b1=130, b2=165, a2=0.38, a3=0.27, a4=0.10, vib=0.0, nasal=0.96, fzero=1480.0),
            _kf(9.010, 69.00, 0.85, 330, 1480, 2550, b1=130, b2=165, a2=0.38, a3=0.27, a4=0.10, vib=0.0, nasal=0.95, fzero=1480.0),
            # "night" /aɪ/ on A4 -> resolving D4 sustain extended to 10.6 s with 5.5 Hz ±30c delayed vibrato
            _kf(9.045, 69.00, 0.96, 845, 1400, 2730, b1=85, a2=0.80, a3=0.38, a4=0.18, nasal=0.0, vib=0.0),
            _kf(9.185, 69.00, 1.00, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=0.0),
            _kf(9.300, 69.00, 1.00, 860, 1340, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=30.0),
            _kf(9.535, 69.00, 0.98, 855, 1345, 2720, b1=85, a2=0.80, a3=0.38, a4=0.18, vib=28.0),
            _kf(9.655, 62.00, 0.96, 825, 1370, 2740, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=0.0),
            _kf(9.805, 62.00, 0.95, 795, 1440, 2765, b1=85, a2=0.78, a3=0.36, a4=0.17, vib=0.0),
            _kf(9.920, 62.00, 0.94, 720, 1580, 2810, b1=84, b2=120, a2=0.76, a3=0.36, a4=0.17, vib=30.0),
            _kf(10.180, 62.00, 0.90, 520, 1980, 2895, b1=80, b2=120, a2=0.72, a3=0.35, a4=0.16, vib=30.0),
            _kf(10.460, 62.00, 0.82, 415, 2270, 2945, b1=76, b2=120, a2=0.68, a3=0.34, a4=0.16, vib=30.0),
            _kf(10.555, 61.95, 0.62, 400, 2140, 2915, b1=76, a2=0.58, a3=0.28, a4=0.14, vib=14.0),
            _kf(10.585, 61.90, 0.00, 390, 1980, 2880, b1=76, a2=0.45, a3=0.22, a4=0.10, vib=0.0),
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

        # Expressive singing vibrato at 5.5 Hz (up to ±30 cents with 150 ms delayed onset)
        vib_phase = np.sin(2.0 * math.pi * 5.5 * t_act)
        vib_semi = (vib_t / 100.0) * vib_phase
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)
        f0_track[idx] = f0_act
        voiced_env[idx] = np.clip(amp_t / 0.65, 0.0, 1.0)

        # Subtle natural singing amplitude vibrato (~4% tremolo linked to pitch vibrato)
        amp_mod = 1.0 + 0.045 * (vib_t / 30.0) * vib_phase

        # Vocal-tract formant resonators (F1..F4 + sub-F1 chest passband + nasal antiformant)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.65)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.65)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.65)
        l4 = _lorentz_resonator(f_col, f4_t, b4_t, power=0.65)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4
        chest_shelf = 0.30 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 75.0, 220.0), 4.0)
        )
        h_vt = h_vt + chest_shelf

        # Broad nasal antiformant notch (~ -12 to -14 dB across 800 - 2000 Hz)
        notch = 1.0 - 0.72 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 460.0) ** 2
        )
        h_vt = h_vt * notch

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f_max = float(freqs[-1]) + 100.0
        for k in range(1, 28):
            fk = k * f0_act
            if float(np.min(fk)) > f_max:
                break
            sigma_k = min(21.0, 14.5 + 0.30 * k)
            glottal_w = 1.0 / (1.0 + np.power(fk / 4350.0, 2.35))
            diff = (f_col - fk[None, :]) / sigma_k
            comb += glottal_w[None, :] * np.exp(-0.5 * diff * diff)

        # Harmonic-aware normalization so vowels whose F1 sits between harmonics ("so", "to", "me")
        # stay full-bodied instead of losing 6-8 dB!
        voiced_core = comb * h_vt
        core_peak = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.32)
        voiced_core = voiced_core / core_peak

        # Dedicated 250 Hz low-F1 nasal murmur resonance band during /m, n/
        # Anchored harmonically near sub-octave A3 (~220-260 Hz) so it reads clearly & stays in tune
        murmur_gate = np.clip((nasal_t - 0.35) / 0.55, 0.0, 1.0)
        murmur_f = np.exp(-0.5 * ((f_col - 245.0) / 38.0) ** 2)
        nasal_murmur = (0.42 * murmur_gate * amp_t)[None, :] * murmur_f

        # Clean airy pop breathiness strictly high-passed above 950 Hz (zero 150-700 Hz speckle wash!)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 1550.0) / 260.0, -40.0, 40.0)))
        h_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        asp = (
            0.048
            * (1.0 - 0.72 * nasal_t[None, :])
            * h_norm
            * high_air
            * noise_asp[:, idx]
        )

        voiced_mag = (amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(voiced_mag, nasal_murmur)

    # Dedicated low-frequency voice bars (100 - 400 Hz at ~ -10 dB) for voiced obstruents /z/ and /b/
    # "shines" /z/ (4.075 - 4.235 s, A4 = 440 Hz -> sub/closure 220-400 Hz)
    _paint_voice_bar(
        vocal_voiced, freqs, times, 4.075, 4.235, f0_hz=438.0, amp=0.31, f_hi=400.0, attack=0.014, release=0.016
    )
    # "bright" /b/ closure voice bar (4.790 - 4.842 s, F4 = 349 Hz -> 100-340 Hz)
    _paint_voice_bar(
        vocal_voiced, freqs, times, 4.790, 4.842, f0_hz=346.0, amp=0.32, f_hi=345.0, attack=0.010, release=0.008
    )

    # Unvoiced consonants (sibilants, soft fricatives, multi-frame soft stop bursts + aspiration)
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Phrase 1: "Starlight shines so bright"
    # "Star": /s/ (1.40 - 1.54), /t/ closure (1.54 - 1.585), soft /t/ release + brief aspiration
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        1.400, 1.540, 4300.0, 7900.0, 6350.0, 1150.0, amp=0.24, attack=0.020, release=0.015,
    )
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=1.585, burst_dur=0.018, asp_dur=0.026,
        f_lo=3000.0, f_hi=6300.0, f_peak=4500.0, peak_bw=1250.0,
        burst_amp=0.085, asp_amp=0.038,
    )
    # "-light": /t/ closure (3.040 - 3.095), soft 18 ms burst (3-6 kHz) + 42 ms aspiration (2-8 kHz, -20 dB)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=3.095, burst_dur=0.019, asp_dur=0.044,
        f_lo=3000.0, f_hi=6300.0, f_peak=4600.0, peak_bw=1250.0,
        burst_amp=0.092, asp_amp=0.042,
    )
    # "shines": /ʃ/ (3.320 - 3.515, concentrated 2.1-6.1 kHz peaking ~3.15 kHz)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        3.320, 3.515, 2100.0, 6100.0, 3150.0, 880.0, amp=0.24, attack=0.025, release=0.018, floor_mix=0.20,
    )
    # "shines" final /z/ frication (4.075 - 4.235, edge lowered to 3.5 kHz over 100-400 Hz voice bar)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.075, 4.235, 3500.0, 7800.0, 5600.0, 1300.0, amp=0.145, attack=0.016, release=0.020, floor_mix=0.28,
    )
    # "so": /s/ (4.275 - 4.415)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        4.275, 4.415, 4400.0, 7900.0, 6400.0, 1150.0, amp=0.24, attack=0.018, release=0.015,
    )
    # "bright": soft bilabial /b/ release (4.840 s, preceded by 50 ms 100-340 Hz voice bar)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=4.840, burst_dur=0.017, asp_dur=0.024,
        f_lo=450.0, f_hi=2600.0, f_peak=1100.0, peak_bw=650.0,
        burst_amp=0.068, asp_amp=0.032,
        asp_f_lo=900.0, asp_f_hi=3600.0, asp_f_peak=1800.0, asp_peak_bw=900.0,
    )
    # "bright": final /t/ closure (5.500 - 5.545), soft 19 ms burst + 42 ms aspiration
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=5.545, burst_dur=0.019, asp_dur=0.044,
        f_lo=3000.0, f_hi=6300.0, f_peak=4600.0, peak_bw=1250.0,
        burst_amp=0.092, asp_amp=0.042,
    )

    # Phrase 2: "Stay with me tonight"
    # "Stay": /s/ (6.200 - 6.340), /t/ closure (6.340 - 6.385), soft /t/ burst + brief aspiration
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_vocal,
        6.200, 6.340, 4400.0, 7900.0, 6350.0, 1150.0, amp=0.24, attack=0.020, release=0.015,
    )
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=6.385, burst_dur=0.018, asp_dur=0.028,
        f_lo=3000.0, f_hi=6200.0, f_peak=4450.0, peak_bw=1250.0,
        burst_amp=0.085, asp_amp=0.038,
    )
    # "with": soft smooth broadband dental /θ/ (7.460 - 7.545 s, 85 ms, 1.5 - 8 kHz at -22 dB)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_smooth,
        7.460, 7.545, 1500.0, 7950.0, 4800.0, 2600.0,
        amp=0.075, attack=0.022, release=0.022, floor_mix=0.78, slope_lo=260.0, slope_hi=300.0,
    )
    # "to-": aspirated /t/ closure (8.335 - 8.395), soft 19 ms burst + 45 ms aspiration into lengthened /u/
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=8.395, burst_dur=0.019, asp_dur=0.046,
        f_lo=3000.0, f_hi=6200.0, f_peak=4450.0, peak_bw=1250.0,
        burst_amp=0.092, asp_amp=0.046,
        asp_f_lo=1900.0, asp_f_hi=7800.0, asp_f_peak=3800.0, asp_peak_bw=1900.0,
    )
    # "-night": final /t/ after extended 10.6 s sustain (closure 10.585 - 10.630, soft burst + aspiration)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_smooth, noise_asp,
        t_burst=10.630, burst_dur=0.019, asp_dur=0.044,
        f_lo=3000.0, f_hi=6300.0, f_peak=4600.0, peak_bw=1250.0,
        burst_amp=0.092, asp_amp=0.042,
    )

    vocal_dry = np.hypot(vocal_voiced, vocal_unvoiced)
    vocal_wet = _apply_final_reverb_tail(vocal_dry, freqs, times)
    return vocal_wet, f0_track, voiced_env


def _build_vocal_activity(times: np.ndarray) -> np.ndarray:
    """Smooth [0, 1] envelope marking Phrase 1 (1.4-5.6 s) and Phrase 2 (6.2-10.65 s)."""
    v_act = np.zeros_like(times)
    for t_on, t_off in ((1.38, 5.60), (6.18, 10.65)):
        rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - (t_on - 0.06)) / 0.10, 0.0, 1.0))
        fall = 0.5 - 0.5 * np.cos(math.pi * np.clip(((t_off + 0.08) - times) / 0.14, 0.0, 1.0))
        v_act = np.maximum(v_act, rise * fall)
    return v_act


def _build_bass_layer(freqs: np.ndarray, times: np.ndarray, v_act: np.ndarray) -> np.ndarray:
    """Clear melodic pulsing synthwave bass following chord roots (+2 dB, crisp pitch movement)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # (t0, t1, root_midi, k1_w, k2_w)
    # Distinct visible bass contour across 65-135 Hz:
    # Dm (D2=73.4 Hz) -> Bb (Bb2=116.5 Hz + sub 58.3) -> F (F2=87.3 Hz) -> C (C3=130.8 + sub 65.4)
    # -> A7 (A2=110.0 + sub 55.0) -> Dm (D2=73.4 Hz)
    bass_prog = [
        (0.00, 3.60, 38.0, 1.08, 0.62),   # Dm9: D2 (73.4 Hz)
        (3.60, 6.00, 34.0, 0.56, 1.18),   # Bbmaj7: Bb2 (116.5 Hz) prominent over Bb1 sub (58.3 Hz)
        (6.00, 8.40, 41.0, 1.08, 0.56),   # Fmaj7: F2 (87.3 Hz)
        (8.40, 9.00, 36.0, 0.72, 1.12),   # Csus2: C3 (130.8 Hz) + C2 sub (65.4 Hz)
        (9.00, 9.60, 33.0, 0.60, 1.14),   # A7: A2 (110.0 Hz) + A1 sub (55.0 Hz)
        (9.60, 12.00, 38.0, 1.08, 0.62),  # Dm9: D2 (73.4 Hz) resolving home
    ]

    # 8th-note synthwave pulse at 100 BPM (step = 0.30 s) through 10.20 s, then sustained pedal
    step = 0.30
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 195.0, dtype=np.float64)

    for n in range(34):  # 0.00 to 9.90 s (ending at 10.20 s)
        ts = n * step
        te = ts + step
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.0 if (n % 2 == 0) else 0.78
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.014, 0.0, 1.0))
        dec = 0.44 + 0.56 * np.exp(-dt / 0.14)
        pulse_env[idx] = accent * atk * dec
        cutoff_t[idx] = 190.0 + 165.0 * np.exp(-dt / 0.070)

    # Sustained resolving pedal in Outro (10.20 - 12.00 s)
    out_idx = np.where(times >= 10.20)[0]
    if out_idx.size > 0:
        dt_o = times[out_idx] - 10.20
        atk_o = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt_o / 0.04, 0.0, 1.0))
        pulse_env[out_idx] = (0.55 + 0.45 * atk_o) * np.exp(-dt_o / 2.2)
        cutoff_t[out_idx] = 210.0 + 95.0 * np.exp(-dt_o / 0.6)

    # Subtle sidechain ducking on beats 1 & 3 so the 55-80 Hz kick body punches clearly through
    kick_times = [0.00, 1.20, 2.40, 3.60, 4.80, 6.00, 7.20, 8.40, 9.60, 10.80]
    sidechain = np.ones(n_times, dtype=np.float64)
    for t_k in kick_times:
        k_idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.14)))[0]
        if k_idx.size == 0:
            continue
        dt_k = times[k_idx] - t_k
        dip = 0.42 * np.exp(-dt_k / 0.045)
        sidechain[k_idx] = np.minimum(sidechain[k_idx], 1.0 - dip)

    # Keep bass upper harmonics cleanly below 260 Hz during vocals to eliminate 250-700 Hz mud,
    # while boosting bass fundamental presence by +2 dB!
    cutoff_t = cutoff_t * (1.0 - 0.24 * v_act)
    level_t = (0.53 - 0.08 * v_act) * pulse_env * sidechain

    for t0, t1, midi_root, k1_w, k2_w in bass_prog:
        fade = 0.038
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
        for k in range(1, 6):
            fk = k * f0
            if fk > 620.0:
                break
            harm_w = k1_w if k == 1 else (k2_w if k == 2 else (0.55 / (k ** 1.45)))
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.6))
            sigma_b = 9.5 + 1.0 * (k - 1)
            g_f = np.exp(-0.5 * ((freqs - fk) / sigma_b) ** 2)
            patch += harm_w * g_f[:, None] * lp[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Lush Juno-style detuned synthwave chord pad high-passed at 200 Hz to clear low-mid mud."""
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
    fc_t = 1780.0 + 440.0 * np.sin(2.0 * math.pi * 0.42 * times)
    swell_breath = 0.28 * np.exp(-0.5 * ((times - 5.95) / 0.28) ** 2)
    swell_outro = 0.28 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.60) / 0.45, 0.0, 1.0)))
    fc_t = fc_t * (1.0 + swell_breath + swell_outro)

    # High-pass pad cleanly at 200 Hz and gently trim 200-500 Hz warmth so 150-500 Hz stays clean
    hp_200 = 1.0 / (1.0 + np.power(205.0 / np.maximum(freqs, 1.0), 3.4))
    lowmid_trim = np.power(
        10.0,
        (-4.0 * _bandpass_profile(freqs, 165.0, 510.0, slope_lo=35.0, slope_hi=65.0)) / 20.0,
    )
    pad_eq = hp_200 * lowmid_trim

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
        voice_norm = 0.175 / math.sqrt(len(notes) / 4.0)

        for n_i, midi_n in enumerate(notes):
            f0 = _midi_to_hz(midi_n)
            note_w = 1.0 if n_i < 3 else 0.76
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 7):
                fk = k * f0
                if fk > 6000.0:
                    break
                sigma_k = 14.5 + 1.2 * k
                # Analog Juno chorus: twin slightly detuned oscillators (±5.5 cents)
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9968 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0032 * fk) / sigma_k) ** 2)
                )
                saw_w = 1.0 / (k ** 1.12)
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.4))
                voice_mag += (saw_w * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * win)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow) * pad_eq[:, None]


def _build_pad_vocal_carve(
    freqs: np.ndarray,
    times: np.ndarray,
    v_act: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """
    Clear the vocal pocket (600-3500 Hz), trim 150-500 Hz pad mud during singing,
    and dynamically notch pad partials by -8 dB within 30 Hz of any vocal harmonic
    (plus explicit suppression of overlapping 1300/1650/1750/2000 Hz chord partials).
    """
    f_col = freqs[:, None]

    # Broad vocal pocket ducking (-19.5 dB across 600-3500 Hz, i.e., 6 dB deeper than Round-0)
    pocket_f = _bandpass_profile(freqs, 560.0, 3550.0, slope_lo=65.0, slope_hi=210.0)
    lowmid_f = _bandpass_profile(freqs, 145.0, 520.0, slope_lo=30.0, slope_hi=65.0)
    duck_db = (
        -19.5 * pocket_f[:, None] * v_act[None, :]
        - 3.5 * lowmid_f[:, None] * v_act[None, :]
        - 3.0 * v_act[None, :]
    )

    # Dynamic harmonic-collision notch: -8.5 dB wherever pad frequency comes within ~30 Hz of k * F0(t)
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
            prox_k = np.exp(-0.5 * ((f_col - fk[None, :]) / 26.0) ** 2)
            prox_max = np.maximum(prox_max, prox_k)
        notch_band = _bandpass_profile(freqs, 420.0, 4200.0, slope_lo=60.0, slope_hi=220.0)
        collision[:, v_idx] = prox_max * (env_v[None, :] * notch_band[:, None])

    # Explicit extra -8 dB notch on the 1300, 1650, 1750, 2000 Hz chord partials during sung phrases
    chord_clash = np.zeros_like(freqs)
    for fc_clash in (1310.0, 1650.0, 1750.0, 1985.0):
        chord_clash = np.maximum(chord_clash, np.exp(-0.5 * ((freqs - fc_clash) / 42.0) ** 2))

    total_db = duck_db - 8.5 * collision - 8.0 * chord_clash[:, None] * v_act[None, :]
    return np.power(10.0, total_db / 20.0)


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
        (3.18, 76.0, 0.16, 0.10),   # E5 whisper
        # Mid-breath lush shimmer (5.6 - 6.2 s, Bbmaj7 -> Fmaj7 chord bloom)
        (5.63, 65.0, 0.26, 0.23),   # F4
        (5.77, 69.0, 0.26, 0.24),   # A4
        (5.91, 72.0, 0.28, 0.25),   # C5
        (6.04, 76.0, 0.24, 0.25),   # E5 (landing right on Fmaj7)
        # Outro resolving Dm9 crystalline descent (10.72 - 12.0 s, floating over vocal reverb tail)
        (10.72, 76.0, 0.42, 0.23),  # E5
        (10.98, 72.0, 0.42, 0.21),  # C5
        (11.24, 69.0, 0.42, 0.19),  # A4
        (11.48, 65.0, 0.38, 0.16),  # F4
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
            g_f = np.exp(-0.5 * ((freqs - fk) / (15.0 + 1.2 * k)) ** 2)
            note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]
        shimmer[:, idx] = np.hypot(shimmer[:, idx], note_mag)

    return shimmer


def _build_drums_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_drums: np.ndarray,
    v_act: np.ndarray,
) -> np.ndarray:
    """100 BPM synthwave percussion: punchy 55-80 Hz kick, clear 200 Hz + 2-5 kHz snare, crisp hats."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_body = np.zeros((n_freqs, n_times), dtype=np.float64)
    snare_noise = np.zeros((n_freqs, n_times), dtype=np.float64)
    hihat = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Beat = 0.60 s (100 BPM)
    # Punchy kick body at 55-80 Hz on beats 1 and 3: 0.0, 1.2, ..., 10.8 s
    kick_times = [0.00, 1.20, 2.40, 3.60, 4.80, 6.00, 7.20, 8.40, 9.60, 10.80]
    for t_k in kick_times:
        amp_k = 0.34 if t_k >= 10.5 else 0.62
        idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.28)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_k
        f_sweep = 57.0 + 76.0 * np.exp(-dt / 0.022)
        env_sub = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.088)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 14.5) ** 2) * env_sub[None, :]
        # Tight low beater thump (kept crisp & quiet below 420 Hz so zero mud)
        env_clk = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.010)
        clk_f = _bandpass_profile(freqs, 140.0, 420.0, slope_lo=35.0, slope_hi=80.0)
        clk_patch = (0.12 * amp_k) * clk_f[:, None] * env_clk[None, :] * noise_drums[:, idx]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, clk_patch))

    # Clear gated snare on beats 2 and 4: 200 Hz punchy body + crisp 2-5 kHz noise
    snare_times = [0.60, 1.80, 3.00, 4.20, 5.40, 6.60, 7.80, 9.00, 10.20]
    sn_body_f = (
        np.exp(-0.5 * ((freqs - 200.0) / 21.0) ** 2)
        + 0.24 * np.exp(-0.5 * ((freqs - 350.0) / 28.0) ** 2)
    )
    sn_noise_f = _bandpass_profile(freqs, 2000.0, 5100.0, slope_lo=260.0, slope_hi=380.0)
    sn_noise_f *= 0.45 + 0.55 * np.exp(-0.5 * ((freqs - 3250.0) / 1050.0) ** 2)

    for t_s in snare_times:
        is_intro = t_s < 1.2
        is_consonant_edge = (abs(t_s - 4.20) < 0.05) or (abs(t_s - 9.00) < 0.05)
        idx = np.where((times >= t_s) & (times <= min(12.0, t_s + 0.24)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_s
        atk = 1.0 - np.exp(-dt / 0.004)

        body_amp = 0.44 if is_intro else 0.37
        env_b = atk * np.exp(-dt / 0.058)
        snare_body[:, idx] = np.hypot(
            snare_body[:, idx], body_amp * sn_body_f[:, None] * env_b[None, :]
        )

        # Crisp 2-5 kHz snare wire burst (kept clearly visible on beats 2 & 4, gently tucked on /z, n/)
        tau_n = 0.095 if is_intro else (0.055 if is_consonant_edge else 0.072)
        noise_amp = 0.165 if is_intro else (0.068 if is_consonant_edge else 0.096)
        env_n = atk * np.exp(-dt / tau_n)
        snare_noise[:, idx] = np.hypot(
            snare_noise[:, idx],
            noise_amp * sn_noise_f[:, None] * env_n[None, :] * noise_drums[:, idx],
        )

    # Crisp 8th-note hi-hat pulse (0.00 to 10.50 s), gently tucked behind vocals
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
        tuck = 0.082 * (1.0 - 0.66 * v_act[idx])
        patch = (accent * env_h * tuck)[None, :] * hh_f[:, None] * noise_drums[:, idx]
        hihat[:, idx] = np.hypot(hihat[:, idx], patch)

    return np.sqrt(kick * kick + snare_body * snare_body + snare_noise * snare_noise + hihat * hihat)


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

    # Deterministic correlated stochastic textures for fricatives, soft bursts, aspiration, and percussion
    noise_vocal = _make_noise_texture(n_freqs, n_times, seed=101, time_passes=1)
    noise_smooth = _make_noise_texture(n_freqs, n_times, seed=151, time_passes=3)
    noise_asp = _make_noise_texture(n_freqs, n_times, seed=202, time_passes=2)
    noise_drums = _make_noise_texture(n_freqs, n_times, seed=303, time_passes=1)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=404, time_passes=2)

    # Vocal activity envelope for Phrase 1 (1.4-5.6 s) and Phrase 2 (6.2-10.65 s)
    v_act = _build_vocal_activity(times)

    # 1. Lead Singing Voice (full source-filter formants, nasal murmurs, voice bars, soft releases, reverb tail)
    vocal_mag, f0_track, voiced_env = _build_vocal_layers(
        freqs, times, noise_vocal, noise_smooth, noise_asp
    )

    # Dynamic vocal-pocket carve + harmonic-collision notching + low-mid wash cleanup for pad & shimmer
    pad_carve = _build_pad_vocal_carve(freqs, times, v_act, f0_track, voiced_env)

    # 2. Clear Melodic Synthwave Bass (+2 dB, distinct chord root contour, kick-sidechained)
    bass_mag = _build_bass_layer(freqs, times, v_act)

    # 3. Lush Detuned Juno Synthwave Pad (high-passed at 200 Hz, vocal-pocket carved & collision-notched)
    pad_mag = _build_pad_layer(freqs, times) * pad_carve

    # 4. Dreamy DX7 Bell Shimmer Arpeggio (Intro, Mid-Breath Bb->F, Outro over vocal reverb tail)
    shimmer_mag = _build_shimmer_layer(freqs, times) * pad_carve

    # 5. Punchy Synthwave Drums (55-80 Hz kick body, 200 Hz + 2-5 kHz snare, crisp 8th-note hats)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, v_act)

    # 6. Clean Ultra-Quiet Analog Tape Floor (~ -75 dB, no 150-700 Hz grey wash)
    floor_tilt = 1.0 / (1.0 + (freqs / 2400.0))
    analog_floor = 0.00018 * floor_tilt[:, None] * noise_floor

    # Combine uncorrelated sources via power sum (RMS magnitude)
    total_mag = np.sqrt(
        vocal_mag * vocal_mag
        + bass_mag * bass_mag
        + pad_mag * pad_mag
        + shimmer_mag * shimmer_mag
        + drums_mag * drums_mag
        + analog_floor * analog_floor
    )

    # Gentle resolving fadeout over the final 0.60 s of the Outro (11.40 -> 12.00 s, preserving reverb tail to 11.5 s)
    fade_u = np.clip((12.00 - times) / 0.60, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.0004)[None, :]

    # Normalize peak to exactly 0.0 dB and convert to finite [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    spec_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64, copy=False)
    return spec_db
