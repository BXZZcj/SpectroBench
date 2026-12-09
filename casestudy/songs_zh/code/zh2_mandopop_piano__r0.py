import math
import numpy as np


BEAT = 60.0 / 88.0  # Exact 88 BPM beat period = 0.68181818... s
HALF_BEAT = 0.5 * BEAT  # 8th-note grid = 0.34090909... s
QUARTER_BEAT = 0.25 * BEAT  # 16th-note arpeggio grid = 0.17045454... s


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _kf(
    t: float,
    midi: float,
    amp: float,
    f1: float,
    f2: float,
    f3: float,
    f4: float = 3850.0,
    b1: float = 82.0,
    b2: float = 102.0,
    b3: float = 128.0,
    b4: float = 210.0,
    a2: float = 0.84,
    a3: float = 0.42,
    a4: float = 0.11,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1650.0,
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
    """Create deterministic correlated Rayleigh magnitude speckle (unit RMS)."""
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
    slope_lo: float = 200.0,
    slope_hi: float = 260.0,
) -> np.ndarray:
    lo = 1.0 / (1.0 + np.exp(-np.clip((freqs - f_lo) / slope_lo, -40.0, 40.0)))
    hi = 1.0 / (1.0 + np.exp(np.clip((freqs - f_hi) / slope_hi, -40.0, 40.0)))
    return lo * hi


def _lorentz_resonator(
    f_col: np.ndarray,
    fc: np.ndarray,
    bw: np.ndarray,
    power: float = 0.72,
) -> np.ndarray:
    half_bw = np.maximum(0.5 * bw, 16.0)
    d = (f_col - fc[None, :]) / half_bw[None, :]
    return np.power(1.0 + d * d, -power)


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
    floor_mix: float = 0.20,
    slope_lo: float = 190.0,
    slope_hi: float = 240.0,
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
    asp_f_lo: float = 1800.0,
    asp_f_hi: float = 4600.0,
    asp_f_peak: float = 2800.0,
    asp_peak_bw: float = 950.0,
    floor_mix: float = 0.25,
) -> None:
    """Paint a crisp Mandarin unaspirated stop/affricate burst + brief release transition."""
    t_b_end = t_burst + burst_dur
    idx_b = np.where((times >= t_burst) & (times <= t_b_end))[0]
    if idx_b.size > 0:
        t_seg = times[idx_b]
        atk = min(0.0045, 0.28 * burst_dur)
        rel = min(0.0095, 0.50 * burst_dur)
        u_a = np.clip((t_seg - t_burst) / max(atk, 1e-4), 0.0, 1.0)
        u_r = np.clip((t_b_end - t_seg) / max(rel, 1e-4), 0.0, 1.0)
        env_b = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp_b = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=160.0, slope_hi=220.0)
        pk_b = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp_b * (floor_mix + (1.0 - floor_mix) * pk_b)
        sp_max = float(np.max(spec_b))
        if sp_max > 1e-8:
            spec_b = spec_b / sp_max

        patch_b = burst_amp * spec_b[:, None] * env_b[None, :] * noise_burst[:, idx_b]
        canvas[:, idx_b] = np.hypot(canvas[:, idx_b], patch_b)

    if asp_dur > 1e-4 and asp_amp > 1e-5:
        t_a0 = t_burst + 0.60 * burst_dur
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
            attack=min(0.005, 0.30 * asp_dur),
            release=min(0.010, 0.50 * asp_dur),
            floor_mix=0.35,
            slope_lo=200.0,
            slope_hi=260.0,
        )


def _apply_vocal_reverb(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Subtle ballad plate reverb: ultra-clean during lyrics, blooming softly at phrase endings."""
    n_freqs, n_times = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_times > 1 else 0.008

    # Warm ballad hall decay: ~0.46 s in low/mid, ~0.16 s in high air
    tau_f = 0.14 + 0.34 / (1.0 + np.power(freqs / 1700.0, 1.8))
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

    # Minimal haze during active singing (0.014 = -37 dB), warm bloom at mid-breath & finale
    mid_bloom = 0.085 * np.exp(-0.5 * ((times - 5.72) / 0.18) ** 2)
    end_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.35) / 0.22, 0.0, 1.0))
    end_fade = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.68 - times) / 0.34, 0.0, 1.0))
    wet_t = 0.014 + mid_bloom + 0.22 * end_rise * end_fade

    hp_rev = 1.0 / (1.0 + np.power(210.0 / np.maximum(freqs, 1.0), 3.0))
    rev_mag = np.sqrt(np.maximum(rev_pow, 0.0)) * (wet_t[None, :] * hp_rev[:, None])
    return np.hypot(vocal_dry, rev_mag)


def _build_vocal_layers(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_fric: np.ndarray,
    noise_burst: np.ndarray,
    noise_asp: np.ndarray,
) -> tuple:
    """
    Paint expressive Mandarin Chinese Mandopop vocal performance:
    Phrase 1 (1.40 - 5.60 s): "星光照亮黑夜" (xīng guāng zhào liàng hēi yè)
      Notes: [E4(64), G4(67), A4(69), G4(67), E4(64), D4(62)]
    Phrase 2 (6.20 - 10.40 s): "我在等你回来" (wǒ zài děng nǐ huí lái)
      Notes: [C4(60), D4(62), E4(64), G4(67), E4(64), C4(60)]
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    islands = [
        # -----------------------------------------------------------------
        # PHRASE 1 (1.40 - 5.60 s): 星 光 照 亮 黑 夜
        # -----------------------------------------------------------------
        # 1. 星 (xīng, Tone 1, 1.40-2.10 s, MIDI 64 = E4)
        #    /x/ fricative (1.400-1.490 s) -> /i/ (290/2280/3000) -> /ŋ/ coda -> 30 ms closure (2.070-2.100)
        [
            _kf(1.482, 64.00, 0.00, 290, 2280, 3000, f4=3980, b1=74, b2=98, b3=120, a2=0.90, a3=0.50, a4=0.12),
            _kf(1.512, 64.00, 0.94, 290, 2280, 3000, f4=3980, b1=74, b2=98, b3=120, a2=0.94, a3=0.52, a4=0.12, vib=0.0),
            _kf(1.620, 64.00, 0.98, 290, 2280, 3000, f4=3980, b1=74, b2=98, b3=120, a2=0.94, a3=0.52, a4=0.12, vib=16.0),
            _kf(1.855, 64.00, 0.94, 295, 2220, 2940, f4=3940, b1=78, b2=102, b3=125, a2=0.88, a3=0.46, a4=0.10, vib=15.0, nasal=0.15, fzero=1750.0),
            # Velar nasal coda /ŋ/ (1.895 - 2.040 s)
            _kf(1.905, 64.00, 0.78, 300, 1560, 2560, f4=3680, b1=115, b2=145, a2=0.22, a3=0.20, a4=0.04, vib=0.0, nasal=0.94, fzero=1750.0),
            _kf(2.035, 64.00, 0.72, 300, 1500, 2540, f4=3650, b1=115, b2=145, a2=0.20, a3=0.18, a4=0.04, vib=0.0, nasal=0.95, fzero=1750.0),
            _kf(2.068, 64.00, 0.00, 300, 1480, 2520, f4=3620, b1=115, b2=145, a2=0.15, a3=0.14, a4=0.03, nasal=0.90, fzero=1750.0),
        ],
        # 2. 光 (guāng, Tone 1, 2.10-2.80 s, MIDI 67 = G4)
        #    30 ms closure (2.070-2.100) + /g/ burst (2.100-2.122) -> /u/ (340/760) -> /a/ (780/1220) -> /ŋ/ coda -> 30 ms closure (2.770-2.800)
        [
            _kf(2.120, 67.00, 0.00, 340, 780, 2360, f4=3480, b1=80, b2=95, b3=130, a2=0.72, a3=0.24, a4=0.07),
            _kf(2.148, 67.00, 0.88, 340, 760, 2360, f4=3480, b1=80, b2=95, b3=130, a2=0.76, a3=0.25, a4=0.07, vib=0.0),
            _kf(2.245, 67.00, 0.94, 420, 860, 2400, f4=3520, b1=82, b2=98, b3=130, a2=0.80, a3=0.30, a4=0.08, vib=0.0),
            # Open /a/ nucleus (2.30 - 2.57 s)
            _kf(2.310, 67.00, 1.00, 780, 1220, 2520, f4=3640, b1=82, b2=102, b3=132, a2=0.86, a3=0.40, a4=0.10, vib=14.0),
            _kf(2.555, 67.00, 0.96, 770, 1225, 2520, f4=3640, b1=84, b2=105, b3=132, a2=0.84, a3=0.38, a4=0.09, vib=15.0, nasal=0.15, fzero=1700.0),
            # Velar nasal coda /ŋ/ (2.600 - 2.740 s)
            _kf(2.605, 67.00, 0.78, 330, 1140, 2480, f4=3580, b1=115, b2=145, a2=0.22, a3=0.20, a4=0.04, vib=0.0, nasal=0.94, fzero=1700.0),
            _kf(2.738, 67.00, 0.70, 330, 1120, 2460, f4=3560, b1=115, b2=145, a2=0.20, a3=0.18, a4=0.04, vib=0.0, nasal=0.95, fzero=1700.0),
            _kf(2.768, 67.00, 0.00, 330, 1100, 2450, f4=3550, b1=115, b2=145, a2=0.14, a3=0.12, a4=0.03, nasal=0.90, fzero=1700.0),
        ],
        # 3. 照 (zhào, Tone 4, 2.80-3.50 s, MIDI 69 = A4)
        #    30 ms closure + /zh/ retroflex affricate (2.800-2.852) -> retroflex F3 dip -> /a/ (780/1220) -> /u/ (360/780) + subtle Tone-4 fall
        [
            _kf(2.848, 69.25, 0.00, 620, 1420, 1960, f4=3460, b1=84, b2=102, b3=125, a2=0.80, a3=0.45, a4=0.08),
            _kf(2.878, 69.18, 0.92, 740, 1280, 2120, f4=3520, b1=84, b2=102, b3=128, a2=0.84, a3=0.42, a4=0.09, vib=0.0),
            _kf(2.940, 69.00, 0.99, 780, 1220, 2500, f4=3620, b1=84, b2=102, b3=132, a2=0.86, a3=0.40, a4=0.10, vib=14.0),
            _kf(3.145, 69.00, 0.98, 775, 1210, 2490, f4=3600, b1=84, b2=102, b3=132, a2=0.84, a3=0.38, a4=0.10, vib=15.0),
            # Diphthong glide /a/ -> /u/ (3.15 - 3.45 s), core locked on 69.0 then Tone-4 fall at tail
            _kf(3.260, 69.00, 0.90, 520, 960, 2420, f4=3520, b1=84, b2=98, b3=130, a2=0.78, a3=0.30, a4=0.08, vib=8.0),
            _kf(3.375, 68.35, 0.80, 360, 780, 2360, f4=3460, b1=84, b2=96, b3=128, a2=0.72, a3=0.24, a4=0.06, vib=0.0),
            _kf(3.450, 67.85, 0.58, 360, 790, 2380, f4=3460, b1=84, b2=96, b3=128, a2=0.64, a3=0.20, a4=0.05, vib=0.0),
            _kf(3.485, 67.60, 0.08, 350, 960, 2520, f4=3520, b1=84, b2=100, b3=130, a2=0.45, a3=0.15, a4=0.04, vib=0.0),
        ],
        # 4. 亮 (liàng, Tone 4, 3.50-4.20 s, MIDI 67 = G4)
        #    clear /l/ (330/1160/2680, 60 ms) -> /i/ glide (300/2200) -> /a/ (770/1260) -> /ŋ/ coda + Tone-4 tail
        [
            _kf(3.495, 67.15, 0.12, 330, 1160, 2680, f4=3620, b1=85, b2=104, b3=135, a2=0.56, a3=0.14, a4=0.04),
            _kf(3.512, 67.20, 0.62, 330, 1160, 2680, f4=3620, b1=85, b2=104, b3=135, a2=0.58, a3=0.14, a4=0.04, vib=0.0),
            _kf(3.562, 67.12, 0.64, 330, 1170, 2680, f4=3620, b1=85, b2=104, b3=135, a2=0.58, a3=0.14, a4=0.04, vib=0.0),
            # Palatal /i/ glide (3.58 - 3.68 s)
            _kf(3.595, 67.00, 0.92, 300, 2200, 2940, f4=3940, b1=78, b2=100, b3=124, a2=0.92, a3=0.48, a4=0.11, vib=0.0),
            _kf(3.670, 67.00, 0.94, 320, 2150, 2900, f4=3900, b1=78, b2=102, b3=126, a2=0.90, a3=0.46, a4=0.10, vib=0.0),
            # Open /a/ nucleus (3.72 - 3.96 s)
            _kf(3.730, 67.00, 1.00, 770, 1260, 2520, f4=3640, b1=82, b2=104, b3=132, a2=0.86, a3=0.40, a4=0.10, vib=14.0),
            _kf(3.945, 67.00, 0.94, 760, 1255, 2520, f4=3640, b1=84, b2=106, b3=132, a2=0.82, a3=0.38, a4=0.09, vib=10.0, nasal=0.16, fzero=1720.0),
            # Velar nasal coda /ŋ/ + subtle Tone-4 fall (3.99 - 4.17 s)
            _kf(3.995, 66.70, 0.78, 330, 1180, 2480, f4=3580, b1=115, b2=145, a2=0.22, a3=0.20, a4=0.04, vib=0.0, nasal=0.94, fzero=1720.0),
            _kf(4.125, 65.95, 0.68, 330, 1140, 2460, f4=3560, b1=115, b2=145, a2=0.20, a3=0.18, a4=0.04, vib=0.0, nasal=0.94, fzero=1720.0),
            _kf(4.185, 65.70, 0.00, 330, 1120, 2450, f4=3550, b1=115, b2=145, a2=0.14, a3=0.12, a4=0.03, nasal=0.88, fzero=1720.0),
        ],
        # 5. 黑 (hēi, Tone 1, 4.20-4.90 s, MIDI 64 = E4)
        #    breathy velar /h/ (4.200-4.285 s) -> /e/ (470/1850) -> /i/ (300/2260/2950), steady Tone 1
        [
            _kf(4.280, 64.00, 0.00, 470, 1840, 2660, f4=3780, b1=78, b2=102, b3=126, a2=0.84, a3=0.40, a4=0.10),
            _kf(4.312, 64.00, 0.94, 470, 1850, 2680, f4=3800, b1=78, b2=102, b3=126, a2=0.88, a3=0.42, a4=0.10, vib=0.0),
            _kf(4.495, 64.00, 0.98, 465, 1880, 2700, f4=3820, b1=78, b2=102, b3=126, a2=0.90, a3=0.44, a4=0.11, vib=16.0),
            # Smooth glide to /i/ (4.58 - 4.86 s)
            _kf(4.620, 64.00, 0.95, 340, 2160, 2880, f4=3920, b1=75, b2=100, b3=124, a2=0.92, a3=0.48, a4=0.11, vib=16.0),
            _kf(4.780, 64.00, 0.90, 300, 2260, 2950, f4=3960, b1=74, b2=98, b3=122, a2=0.94, a3=0.50, a4=0.12, vib=14.0),
            _kf(4.862, 64.00, 0.56, 300, 2260, 2950, f4=3960, b1=74, b2=98, b3=122, a2=0.86, a3=0.44, a4=0.10, vib=0.0),
            _kf(4.892, 63.60, 0.08, 295, 2240, 2940, f4=3950, b1=74, b2=98, b3=122, a2=0.72, a3=0.38, a4=0.08, vib=0.0),
        ],
        # 6. 夜 (yè, Tone 4, 4.90-5.60 s, MIDI 62 = D4)
        #    palatal glide /i/ (295/2240/2950) -> open mid /ɛ/ (560/1860/2580), core on 62.0 + Tone-4 tail
        [
            _kf(4.900, 62.22, 0.10, 295, 2240, 2950, f4=3950, b1=74, b2=98, b3=122, a2=0.88, a3=0.46, a4=0.11),
            _kf(4.930, 62.20, 0.90, 295, 2240, 2950, f4=3950, b1=74, b2=98, b3=122, a2=0.92, a3=0.48, a4=0.11, vib=0.0),
            _kf(5.035, 62.05, 0.94, 315, 2210, 2920, f4=3920, b1=76, b2=100, b3=124, a2=0.90, a3=0.46, a4=0.11, vib=0.0),
            # Open-mid /ɛ/ nucleus (5.09 - 5.54 s)
            _kf(5.100, 62.00, 0.99, 560, 1860, 2580, f4=3720, b1=80, b2=104, b3=128, a2=0.90, a3=0.44, a4=0.10, vib=14.0),
            _kf(5.335, 62.00, 0.94, 560, 1855, 2580, f4=3720, b1=80, b2=104, b3=128, a2=0.88, a3=0.42, a4=0.10, vib=16.0),
            # Subtle Tone-4 falling tail
            _kf(5.470, 61.15, 0.72, 550, 1820, 2560, f4=3700, b1=80, b2=104, b3=128, a2=0.80, a3=0.38, a4=0.08, vib=0.0),
            _kf(5.555, 60.70, 0.34, 540, 1780, 2540, f4=3680, b1=80, b2=104, b3=128, a2=0.68, a3=0.30, a4=0.06, vib=0.0),
            _kf(5.595, 60.60, 0.00, 530, 1750, 2520, f4=3660, b1=80, b2=104, b3=128, a2=0.55, a3=0.24, a4=0.05, vib=0.0),
        ],
        # -----------------------------------------------------------------
        # PHRASE 2 (6.20 - 10.40 s): 我 在 等 你 回 来
        # -----------------------------------------------------------------
        # 7. 我 (wǒ, Tone 3, 6.20-6.90 s, MIDI 60 = C4)
        #    labiovelar /u/ (330/700/2350) -> warm /o/ (520/900/2450), Tone-3 -0.4 st scoop in first 25% -> firm 60.0
        [
            _kf(6.200, 59.82, 0.00, 330, 700, 2350, f4=3440, b1=80, b2=95, b3=128, a2=0.70, a3=0.22, a4=0.06),
            _kf(6.232, 59.72, 0.86, 330, 700, 2350, f4=3440, b1=80, b2=95, b3=128, a2=0.74, a3=0.24, a4=0.06, vib=0.0),
            _kf(6.320, 59.58, 0.90, 345, 725, 2360, f4=3450, b1=80, b2=96, b3=128, a2=0.76, a3=0.25, a4=0.06, vib=0.0),
            # Opening into warm /o/ locked firmly on 60.0 (6.40 - 6.84 s)
            _kf(6.415, 60.00, 0.98, 520, 900, 2450, f4=3540, b1=82, b2=100, b3=130, a2=0.84, a3=0.30, a4=0.08, vib=12.0),
            _kf(6.720, 60.00, 0.96, 520, 905, 2450, f4=3540, b1=82, b2=100, b3=130, a2=0.84, a3=0.30, a4=0.08, vib=16.0),
            _kf(6.825, 60.00, 0.72, 505, 910, 2440, f4=3520, b1=82, b2=100, b3=130, a2=0.74, a3=0.26, a4=0.06, vib=0.0),
            _kf(6.865, 60.00, 0.00, 480, 930, 2430, f4=3500, b1=82, b2=100, b3=130, a2=0.58, a3=0.20, a4=0.05, vib=0.0),
        ],
        # 8. 在 (zài, Tone 4, 6.90-7.60 s, MIDI 62 = D4)
        #    35 ms closure (6.865-6.900) + /z/ affricate (6.900-6.955 s) -> /a/ (780/1300) -> /i/ (320/2200) + Tone-4 fall -> 32 ms closure (7.568-7.600)
        [
            _kf(6.952, 62.25, 0.00, 680, 1460, 2560, f4=3660, b1=82, b2=104, b3=130, a2=0.82, a3=0.38, a4=0.09),
            _kf(6.982, 62.18, 0.94, 780, 1300, 2540, f4=3640, b1=82, b2=104, b3=130, a2=0.86, a3=0.40, a4=0.10, vib=0.0),
            _kf(7.040, 62.00, 0.99, 780, 1300, 2540, f4=3640, b1=82, b2=104, b3=130, a2=0.86, a3=0.40, a4=0.10, vib=14.0),
            _kf(7.240, 62.00, 0.97, 760, 1360, 2580, f4=3680, b1=82, b2=104, b3=130, a2=0.86, a3=0.40, a4=0.10, vib=14.0),
            # Diphthong glide to /i/ (7.28 - 7.54 s) + subtle Tone-4 fall
            _kf(7.350, 62.00, 0.90, 480, 1920, 2820, f4=3860, b1=78, b2=102, b3=126, a2=0.88, a3=0.44, a4=0.11, vib=6.0),
            _kf(7.460, 61.25, 0.80, 320, 2200, 2940, f4=3940, b1=76, b2=100, b3=124, a2=0.90, a3=0.46, a4=0.11, vib=0.0),
            _kf(7.538, 60.80, 0.56, 320, 2180, 2920, f4=3920, b1=76, b2=100, b3=124, a2=0.78, a3=0.38, a4=0.09, vib=0.0),
            _kf(7.568, 60.70, 0.00, 320, 2050, 2860, f4=3880, b1=76, b2=100, b3=124, a2=0.60, a3=0.30, a4=0.07, vib=0.0),
        ],
        # 9. 等 (děng, Tone 3, 7.60-8.30 s, MIDI 64 = E4)
        #    32 ms closure + /d/ burst (7.600-7.622) -> /ɤ/ (480/1180/2550) -> /ŋ/ coda, Tone-3 dip then steady 64.0
        [
            _kf(7.620, 63.75, 0.00, 460, 1480, 2580, f4=3660, b1=88, b2=104, b3=130, a2=0.78, a3=0.36, a4=0.09),
            _kf(7.648, 63.65, 0.90, 480, 1260, 2560, f4=3650, b1=88, b2=104, b3=130, a2=0.82, a3=0.38, a4=0.09, vib=0.0),
            _kf(7.725, 63.56, 0.94, 480, 1180, 2550, f4=3640, b1=90, b2=104, b3=130, a2=0.84, a3=0.38, a4=0.09, vib=0.0),
            _kf(7.805, 64.00, 0.98, 480, 1180, 2550, f4=3640, b1=90, b2=104, b3=130, a2=0.84, a3=0.38, a4=0.09, vib=14.0),
            _kf(7.985, 64.00, 0.95, 475, 1180, 2540, f4=3640, b1=90, b2=106, b3=130, a2=0.82, a3=0.36, a4=0.09, vib=12.0, nasal=0.18, fzero=1720.0),
            # Velar nasal coda /ŋ/ (8.03 - 8.26 s)
            _kf(8.035, 64.00, 0.78, 320, 1160, 2480, f4=3580, b1=115, b2=145, a2=0.22, a3=0.20, a4=0.04, vib=0.0, nasal=0.94, fzero=1720.0),
            _kf(8.250, 64.00, 0.70, 315, 1180, 2480, f4=3580, b1=115, b2=145, a2=0.20, a3=0.18, a4=0.04, vib=0.0, nasal=0.94, fzero=1720.0),
            _kf(8.290, 64.60, 0.14, 305, 1340, 2500, f4=3580, b1=115, b2=145, a2=0.18, a3=0.16, a4=0.04, nasal=0.92, fzero=1550.0),
        ],
        # 10. 你 (nǐ, Tone 3, 8.30-9.00 s, MIDI 67 = G4)
        #     alveolar nasal /n/ murmur (250 Hz + antiformant ~1500 Hz, 65 ms) -> crisp /i/ (290/2280/3020), Tone-3 dip then bright 67.0
        [
            _kf(8.298, 66.68, 0.22, 295, 1500, 2520, f4=3600, b1=120, b2=150, a2=0.20, a3=0.20, a4=0.04, nasal=0.96, fzero=1500.0),
            _kf(8.316, 66.62, 0.78, 295, 1500, 2520, f4=3600, b1=120, b2=150, a2=0.20, a3=0.20, a4=0.04, vib=0.0, nasal=0.96, fzero=1500.0),
            _kf(8.368, 66.56, 0.78, 295, 1520, 2540, f4=3620, b1=120, b2=150, a2=0.20, a3=0.20, a4=0.04, vib=0.0, nasal=0.95, fzero=1500.0),
            # Crisp opening into high front /i/ (8.395 - 8.96 s)
            _kf(8.398, 66.58, 0.94, 290, 2280, 3020, f4=4020, b1=84, b2=100, b3=122, a2=0.96, a3=0.52, a4=0.12, nasal=0.0, vib=0.0),
            _kf(8.485, 67.00, 0.98, 290, 2280, 3020, f4=4020, b1=84, b2=100, b3=122, a2=0.96, a3=0.52, a4=0.12, vib=14.0),
            _kf(8.880, 67.00, 0.95, 290, 2280, 3020, f4=4020, b1=84, b2=100, b3=122, a2=0.96, a3=0.52, a4=0.12, vib=18.0),
            _kf(8.955, 67.00, 0.56, 295, 2240, 2980, f4=3980, b1=84, b2=100, b3=122, a2=0.84, a3=0.44, a4=0.10, vib=0.0),
            _kf(8.992, 66.95, 0.00, 300, 2180, 2940, f4=3940, b1=84, b2=100, b3=122, a2=0.68, a3=0.36, a4=0.08, vib=0.0),
        ],
        # 11. 回 (huí, Tone 2, 9.00-9.70 s, MIDI 64 = E4)
        #     breathy /h/ (9.000-9.075 s) -> /u/ (340/750) -> /e/ (460/1750) -> /i/ (300/2240), Tone-2 rising approach to 64.0
        [
            _kf(9.070, 63.20, 0.00, 340, 750, 2360, f4=3480, b1=80, b2=96, b3=128, a2=0.72, a3=0.24, a4=0.07),
            _kf(9.098, 63.30, 0.88, 340, 750, 2360, f4=3480, b1=80, b2=96, b3=128, a2=0.74, a3=0.25, a4=0.07, vib=0.0),
            _kf(9.185, 63.68, 0.92, 360, 840, 2400, f4=3520, b1=80, b2=98, b3=128, a2=0.78, a3=0.28, a4=0.08, vib=0.0),
            # Mid /e/ bridge -> high front /i/ locked solidly on 64.0
            _kf(9.265, 64.00, 0.98, 460, 1750, 2660, f4=3780, b1=80, b2=104, b3=126, a2=0.88, a3=0.42, a4=0.10, vib=8.0),
            _kf(9.355, 64.00, 0.98, 445, 1840, 2700, f4=3800, b1=78, b2=102, b3=126, a2=0.90, a3=0.44, a4=0.10, vib=14.0),
            _kf(9.455, 64.00, 0.95, 305, 2240, 2950, f4=3960, b1=74, b2=98, b3=122, a2=0.94, a3=0.50, a4=0.12, vib=16.0),
            _kf(9.625, 64.00, 0.88, 300, 2240, 2950, f4=3960, b1=74, b2=98, b3=122, a2=0.92, a3=0.48, a4=0.11, vib=12.0),
            _kf(9.670, 63.85, 0.42, 305, 2120, 2880, f4=3900, b1=74, b2=100, b3=124, a2=0.74, a3=0.38, a4=0.08, vib=0.0),
            _kf(9.695, 62.60, 0.10, 325, 1480, 2720, f4=3720, b1=80, b2=104, b3=130, a2=0.58, a3=0.20, a4=0.05, vib=0.0),
        ],
        # 12. 来 (lái, Tone 2, 9.70-10.40 s, MIDI 60 = C4)
        #     warm voiced lateral /l/ (340/1150/2680, 60 ms) -> /a/ (780/1320) -> /i/ (320/2200), Tone-2 rise to warm sustained C4 w/ 5.2 Hz vibrato
        [
            _kf(9.700, 59.25, 0.18, 340, 1150, 2680, f4=3620, b1=84, b2=104, b3=135, a2=0.56, a3=0.14, a4=0.04),
            _kf(9.718, 59.32, 0.62, 340, 1150, 2680, f4=3620, b1=84, b2=104, b3=135, a2=0.58, a3=0.14, a4=0.04, vib=0.0),
            _kf(9.762, 59.52, 0.65, 340, 1160, 2680, f4=3620, b1=84, b2=104, b3=135, a2=0.60, a3=0.15, a4=0.04, vib=0.0),
            # Opening into wide diphthong /a/ -> /i/ rising into warm sustained 60.0 (C4 tonic)
            _kf(9.805, 59.78, 0.94, 760, 1310, 2540, f4=3640, b1=82, b2=104, b3=130, a2=0.86, a3=0.40, a4=0.10, vib=0.0),
            _kf(9.875, 60.00, 1.00, 780, 1320, 2540, f4=3640, b1=82, b2=104, b3=130, a2=0.88, a3=0.42, a4=0.10, vib=18.0),
            _kf(10.055, 60.00, 0.98, 770, 1360, 2560, f4=3660, b1=82, b2=104, b3=130, a2=0.88, a3=0.42, a4=0.10, vib=24.0),
            _kf(10.175, 60.00, 0.94, 460, 1940, 2820, f4=3860, b1=78, b2=102, b3=126, a2=0.90, a3=0.44, a4=0.11, vib=24.0),
            _kf(10.305, 60.00, 0.88, 320, 2200, 2940, f4=3940, b1=75, b2=100, b3=124, a2=0.92, a3=0.46, a4=0.11, vib=24.0),
            _kf(10.395, 60.00, 0.56, 320, 2180, 2920, f4=3920, b1=75, b2=100, b3=124, a2=0.82, a3=0.40, a4=0.09, vib=14.0),
            _kf(10.445, 60.00, 0.00, 320, 2120, 2880, f4=3880, b1=75, b2=100, b3=124, a2=0.62, a3=0.30, a4=0.07, vib=0.0),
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

        # Expressive 5.2 Hz Mandopop ballad singing vibrato
        vib_phase = np.sin(2.0 * math.pi * 5.2 * t_act)
        vib_semi = (vib_t / 100.0) * vib_phase
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)
        f0_track[idx] = f0_act
        voiced_env[idx] = np.clip(amp_t / 0.60, 0.0, 1.0)

        amp_mod = 1.0 + 0.032 * (vib_t / 24.0) * vib_phase

        # Sharp, high-contrast Lorentzian formant tract (F1..F4)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.72)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.72)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.72)
        l4 = _lorentz_resonator(f_col, f4_t, b4_t, power=0.72)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4

        # Warm chest resonance shelf below F1 so low harmonics stay full and natural
        chest_shelf = 0.34 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 70.0, 260.0), 4.0)
        )
        h_vt = h_vt + chest_shelf

        # Deep nasal antiformant notch during /n/ and /-ng/ (~ -15 dB around fzero)
        notch = 1.0 - 0.82 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 460.0) ** 2
        )
        h_vt = h_vt * notch

        # Discrete glottal harmonic comb at k * F0(t) with reinforced F0, 2*F0, 3*F0 for rock-solid pYIN tracking
        comb = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f0_reinforce = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f_max = float(freqs[-1]) + 100.0
        for k in range(1, 28):
            fk = k * f0_act
            if float(np.min(fk)) > f_max:
                break
            sigma_k = min(20.0, 13.8 + 0.26 * k)
            glottal_w = 1.0 / (1.0 + np.power(fk / 4500.0, 2.2))
            diff = (f_col - fk[None, :]) / sigma_k
            hk = np.exp(-0.5 * diff * diff)
            comb += glottal_w[None, :] * hk
            if k == 1:
                f0_reinforce += 0.48 * hk
            elif k == 2:
                f0_reinforce += 0.22 * hk
            elif k == 3:
                f0_reinforce += 0.11 * hk

        voiced_core = comb * h_vt + f0_reinforce
        core_peak = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.35)
        voiced_core = voiced_core / core_peak

        # Bold 250-275 Hz nasal murmur band during /n/ and /-ng/
        murmur_gate = np.clip((nasal_t - 0.32) / 0.55, 0.0, 1.0)
        murmur_f = np.exp(-0.5 * ((f_col - 255.0) / 48.0) ** 2)
        nasal_murmur = (0.62 * murmur_gate * amp_t)[None, :] * murmur_f

        # Subtle silky breathy air in upper vocal register (clean Mandopop intimacy)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 2200.0) / 320.0, -40.0, 40.0)))
        h_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        asp = (
            0.022
            * (1.0 - 0.85 * nasal_t[None, :])
            * h_norm
            * high_air
            * noise_asp[:, idx]
        )

        voiced_mag = (amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(vocal_voiced[:, idx], np.hypot(voiced_mag, nasal_murmur))

    # -----------------------------------------------------------------
    # Mandarin Initial Consonants (Fricatives, Affricates, Unaspirated Stops)
    # -----------------------------------------------------------------
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 1. 星 /x/ (alveolo-palatal fricative [ɕ], 3.2-6.0 kHz, peak 4.4 kHz, 90 ms: 1.400-1.490 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_fric,
        1.400, 1.490, 3200.0, 6050.0, 4400.0, 720.0,
        amp=0.255, attack=0.016, release=0.014, floor_mix=0.18, slope_lo=170.0, slope_hi=220.0,
    )

    # 2. 光 /g/ (unaspirated velar stop burst, 1.7-2.6 kHz, 22 ms: 2.100-2.122 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_asp,
        t_burst=2.100, burst_dur=0.022, asp_dur=0.012,
        f_lo=1650.0, f_hi=2650.0, f_peak=2120.0, peak_bw=360.0,
        burst_amp=0.235, asp_amp=0.042,
        asp_f_lo=1400.0, asp_f_hi=3200.0, asp_f_peak=2100.0, asp_peak_bw=650.0,
        floor_mix=0.22,
    )

    # 3. 照 /zh/ (unaspirated retroflex affricate [tʂ], 2.3-4.1 kHz, 50 ms: 2.800-2.852 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_fric,
        t_burst=2.800, burst_dur=0.016, asp_dur=0.042,
        f_lo=2250.0, f_hi=4150.0, f_peak=3050.0, peak_bw=560.0,
        burst_amp=0.230, asp_amp=0.245,
        asp_f_lo=2300.0, asp_f_hi=4150.0, asp_f_peak=3150.0, asp_peak_bw=580.0,
        floor_mix=0.18,
    )

    # 5. 黑 /h/ (breathy velar fricative [x], 1.3-3.6 kHz, peak 2.2 kHz, 85 ms: 4.200-4.285 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        4.200, 4.288, 1280.0, 3650.0, 2200.0, 620.0,
        amp=0.225, attack=0.018, release=0.016, floor_mix=0.22, slope_lo=160.0, slope_hi=220.0,
    )

    # 8. 在 /z/ (unaspirated alveolar affricate [ts], 4.6-7.5 kHz, 55 ms: 6.900-6.955 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_fric,
        t_burst=6.900, burst_dur=0.015, asp_dur=0.046,
        f_lo=4500.0, f_hi=7550.0, f_peak=6000.0, peak_bw=850.0,
        burst_amp=0.235, asp_amp=0.265,
        asp_f_lo=4600.0, asp_f_hi=7600.0, asp_f_peak=6100.0, asp_peak_bw=900.0,
        floor_mix=0.20,
    )

    # 9. 等 /d/ (unaspirated alveolar stop burst [t], 2.8-4.6 kHz, 22 ms: 7.600-7.622 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_asp,
        t_burst=7.600, burst_dur=0.022, asp_dur=0.010,
        f_lo=2750.0, f_hi=4650.0, f_peak=3680.0, peak_bw=540.0,
        burst_amp=0.240, asp_amp=0.038,
        asp_f_lo=2400.0, asp_f_hi=4800.0, asp_f_peak=3500.0, asp_peak_bw=800.0,
        floor_mix=0.22,
    )

    # 11. 回 /h/ (breathy velar fricative [x], 1.3-3.6 kHz, peak 2.15 kHz, 75 ms: 9.000-9.075 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        9.000, 9.076, 1280.0, 3650.0, 2150.0, 620.0,
        amp=0.220, attack=0.016, release=0.014, floor_mix=0.22, slope_lo=160.0, slope_hi=220.0,
    )

    vocal_dry = np.hypot(vocal_voiced, vocal_unvoiced)
    vocal_wet = _apply_vocal_reverb(vocal_dry, freqs, times)
    return vocal_wet, f0_track, voiced_env


def _smooth_envelope(env: np.ndarray, radius_frames: int = 8) -> np.ndarray:
    """Zero-phase triangular smoothing for silky vocal-pocket ducking."""
    n = env.shape[0]
    out = env.copy()
    for _ in range(2):
        w = max(1, radius_frames)
        pad = np.pad(out, (w, w), mode="edge")
        cs = np.cumsum(np.insert(pad, 0, 0.0))
        out = (cs[2 * w + 1 :] - cs[: -(2 * w + 1)]) / float(2 * w + 1)
    return np.clip(out[:n], 0.0, 1.0)


def _build_vocal_pocket_carve(
    freqs: np.ndarray,
    times: np.ndarray,
    v_duck: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """
    Mandopop vocal-pocket ducking:
    - Ducks piano upper harmonics & strings across 600-3500 Hz by ~13.5 dB during vocal phrases
      (1.40-5.60 s and 6.20-10.40 s) plus soft phrase-window shielding for consonants.
    - Adds dynamic -7 dB harmonic-collision notching within ~28 Hz of active vocal partials.
    """
    f_col = freqs[:, None]

    # Smooth phrase-level gate so initial fricatives/stops also sit in a crystal-clear pocket
    ph1 = (
        (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 1.34) / 0.07, 0.0, 1.0)))
        * (0.5 - 0.5 * np.cos(math.pi * np.clip((5.64 - times) / 0.08, 0.0, 1.0)))
    )
    ph2 = (
        (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 6.14) / 0.07, 0.0, 1.0)))
        * (0.5 - 0.5 * np.cos(math.pi * np.clip((10.46 - times) / 0.08, 0.0, 1.0)))
    )
    phrase_gate = np.clip(np.maximum(ph1, ph2), 0.0, 1.0)
    pocket_t = np.maximum(v_duck, 0.72 * phrase_gate)

    low_mid_zone = _bandpass_profile(freqs, 200.0, 620.0, slope_lo=26.0, slope_hi=80.0)
    formant_zone = _bandpass_profile(freqs, 580.0, 3550.0, slope_lo=85.0, slope_hi=220.0)
    cons_zone = _bandpass_profile(freqs, 3550.0, 7400.0, slope_lo=220.0, slope_hi=300.0)

    duck_db = (
        -10.5 * low_mid_zone[:, None] * v_duck[None, :]
        - 13.5 * formant_zone[:, None] * pocket_t[None, :]
        - 9.0 * cons_zone[:, None] * phrase_gate[None, :]
    )

    # Dynamic harmonic-collision notch around active vocal harmonics k * F0(t)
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
            prox_k = np.exp(-0.5 * ((f_col - fk[None, :]) / 24.0) ** 2)
            prox_max = np.maximum(prox_max, prox_k)
        notch_band = _bandpass_profile(freqs, 380.0, 4200.0, slope_lo=65.0, slope_hi=220.0)
        collision[:, v_idx] = prox_max * (env_v[None, :] * notch_band[:, None])

    total_db = duck_db - 7.5 * collision
    return np.power(10.0, total_db / 20.0)


def _paint_piano_note(
    canvas: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    noise_hammer: np.ndarray,
    t_on: float,
    midi_note: float,
    amp: float,
    tau_base: float,
    hammer_amp: float = 0.045,
) -> None:
    """
    Paint a single acoustic grand piano note onto the 2D spectrogram canvas:
    - Subtle 15 ms felt-hammer attack transient
    - Realistic frequency-dependent harmonic decay (upper partials decay faster than low partials)
    """
    dur = min(12.0 - t_on, max(0.35, 3.8 * tau_base))
    if dur <= 0.01:
        return
    idx = np.where((times >= t_on) & (times <= min(12.0, t_on + dur)))[0]
    if idx.size == 0:
        return

    dt = times[idx] - t_on
    atk = 1.0 - np.exp(-dt / 0.006)
    f0 = _midi_to_hz(midi_note)

    # Realistic warm acoustic grand piano harmonic profile
    harm_weights = (1.00, 0.68, 0.38, 0.21, 0.115, 0.062, 0.032, 0.016)
    note_mag = np.zeros((freqs.shape[0], idx.size), dtype=np.float64)
    for k_idx, hw in enumerate(harm_weights):
        k = k_idx + 1
        # Slight piano string stiffness inharmonicity
        fk = k * f0 * math.sqrt(1.0 + 0.00018 * k * k)
        if fk > 6200.0:
            break
        # Frequency-dependent piano decay: high partials die away much faster than low partials
        tau_k = tau_base / (1.0 + 0.48 * k_idx + 0.00065 * fk)
        env_k = atk * (0.14 * np.exp(-dt / (1.55 * tau_k)) + 0.86 * np.exp(-dt / tau_k))
        sigma_k = 12.2 + 0.95 * k
        g_f = np.exp(-0.5 * ((freqs - fk) / sigma_k) ** 2)
        note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]

    # Subtle 15 ms soft felt-hammer attack transient (warm woody thump)
    if hammer_amp > 1e-5:
        h_mask = dt <= 0.032
        if np.any(h_mask):
            dt_h = dt[h_mask]
            env_h = (1.0 - np.exp(-dt_h / 0.003)) * np.exp(-dt_h / 0.010)
            bp_h = _bandpass_profile(freqs, 140.0, 2100.0, slope_lo=50.0, slope_hi=360.0)
            h_spec = bp_h * np.exp(-0.5 * ((freqs - min(1400.0, 2.2 * f0 + 260.0)) / 520.0) ** 2)
            hm = float(np.max(h_spec))
            if hm > 1e-8:
                h_spec = h_spec / hm
            h_idx = idx[h_mask]
            h_patch = (amp * hammer_amp) * h_spec[:, None] * env_h[None, :] * noise_hammer[:, h_idx]
            note_mag[:, h_mask] = np.hypot(note_mag[:, h_mask], h_patch)

    canvas[:, idx] = np.hypot(canvas[:, idx], note_mag)


def _build_piano_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_hammer: np.ndarray,
) -> np.ndarray:
    """
    Expressive 88 BPM Mandopop Acoustic Piano in C major:
    - Intro (0.0-1.36 s): broken chords & arpeggios in C -> G
    - Verses (1.36-10.23 s): warm 88 BPM broken-chord accompaniment in C - G - Am - C/G - F - G - C - G - Am - C - F - C
    - Mid-breath (5.45-6.14 s): lyrical G major piano turnaround arpeggio
    - Outro (10.23-12.00 s): warm resolving F -> G -> C ballad cadence
    """
    piano = np.zeros((freqs.shape[0], times.shape[0]), dtype=np.float64)

    # (t_on, midi_note, amp, tau_base, hammer_amp)
    events = []

    # ---- INTRO (0.000 - 1.364 s, Beats 0-1): Expressive C -> G -> Am -> F broken arpeggios ----
    # Half-beat 0 (0.000 s): C major (rich warm tonic foundation)
    events.extend([
        (0.000, 48.0, 0.44, 0.96, 0.072),             # C3
        (0.000, 55.0, 0.28, 0.86, 0.052),             # G3
        (0.000, 60.0, 0.36, 0.90, 0.058),             # C4
        (QUARTER_BEAT, 64.0, 0.24, 0.72, 0.046),      # E4
    ])
    # Half-beat 1 (0.341 s): G major
    events.extend([
        (HALF_BEAT, 43.0, 0.25, 0.66, 0.052),         # G2
        (HALF_BEAT, 50.0, 0.20, 0.62, 0.044),         # D3
        (HALF_BEAT, 59.0, 0.19, 0.58, 0.042),         # B3
        (3.0 * QUARTER_BEAT, 62.0, 0.18, 0.54, 0.038),# D4
    ])
    # Half-beat 2 (0.682 s): Am
    events.extend([
        (BEAT, 45.0, 0.27, 0.70, 0.055),              # A2
        (BEAT, 52.0, 0.22, 0.66, 0.046),              # E3
        (BEAT, 60.0, 0.28, 0.70, 0.050),              # C4
        (BEAT + QUARTER_BEAT, 64.0, 0.20, 0.58, 0.042),# E4
    ])
    # Half-beat 3 (1.023 s): F major setting up C tonic entry at Phrase 1!
    events.extend([
        (BEAT + HALF_BEAT, 41.0, 0.40, 0.82, 0.068),  # F2
        (BEAT + HALF_BEAT, 48.0, 0.36, 0.80, 0.058),  # C3
        (BEAT + HALF_BEAT, 53.0, 0.38, 0.80, 0.058),  # F3
        (BEAT + 3.0 * QUARTER_BEAT, 57.0, 0.26, 0.68, 0.046),  # A3
        (BEAT + 3.0 * QUARTER_BEAT, 65.0, 0.24, 0.66, 0.046),  # F4 warm lift
    ])

    # ---- VERSE / VOCAL PHRASES (Beats 2-14, tightly on 88 BPM beat + 8th-note grid) ----
    # Progression: C - G - Am - C - F - G - (mid-breath F->G) - C - G - Am - C - F - C
    beat_chords = [
        # Beat 2 (1.364 s): C (under 星 E4)
        (2, [48.0, 52.0, 60.0], [55.0, 60.0], 1.32),
        # Beat 3 (2.045 s): G (under 光 G4)
        (3, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),
        # Beat 4 (2.727 s): Am (under 照 A4)
        (4, [45.0, 52.0, 60.0], [57.0, 60.0], 0.90),
        # Beat 5 (3.409 s): C (under 亮 G4)
        (5, [48.0, 55.0, 60.0], [64.0, 60.0], 1.32),
        # Beat 6 (4.091 s): F (under 黑 E4)
        (6, [41.0, 53.0, 48.0], [57.0, 65.0], 1.40),
        # Beat 7 (4.773 s): G (under 夜 D4, half-cadence)
        (7, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),
        # Beat 9 (6.136 s): C (under 我 C4)
        (9, [48.0, 52.0, 60.0], [55.0, 60.0], 1.34),
        # Beat 10 (6.818 s): G (under 在 D4)
        (10, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),
        # Beat 11 (7.500 s): Am (under 等 E4)
        (11, [45.0, 52.0, 60.0], [57.0, 60.0], 0.90),
        # Beat 12 (8.182 s): C (under 你 G4)
        (12, [48.0, 55.0, 60.0], [64.0, 60.0], 1.34),
        # Beat 13 (8.864 s): F (under 回 E4)
        (13, [41.0, 53.0, 48.0], [57.0, 65.0], 1.42),
        # Beat 14 (9.545 s): C (under 来 C4 home resolution)
        (14, [48.0, 52.0, 60.0], [55.0, 60.0], 1.36),
    ]

    for b_idx, lh_notes, rh_arp, scale_w in beat_chords:
        t_b = b_idx * BEAT
        for n_i, mn in enumerate(lh_notes):
            a_lh = (0.37 if n_i == 0 else (0.31 if n_i == 1 else 0.28)) * scale_w
            events.append((t_b, mn, a_lh, 0.76, 0.072))
        # Flowing 8th-note inner arpeggio strictly on the 88 BPM beat subdivision
        events.append((t_b + HALF_BEAT, rh_arp[0], 0.20 * scale_w, 0.50, 0.044))
        events.append((t_b + 3.0 * QUARTER_BEAT, rh_arp[1], 0.15 * scale_w, 0.42, 0.032))

    # ---- MID-BREATH TURNAROUND (Beat 8 = 5.455 - 6.136 s): Tender F -> G piano fill ----
    t8 = 8.0 * BEAT
    events.extend([
        (t8, 41.0, 0.42, 0.78, 0.068),                     # F2
        (t8, 48.0, 0.34, 0.74, 0.056),                     # C3
        (t8, 53.0, 0.38, 0.76, 0.058),                     # F3
        (t8 + QUARTER_BEAT, 65.0, 0.25, 0.64, 0.046),      # F4 tender peak
        (t8 + HALF_BEAT, 43.0, 0.25, 0.62, 0.050),         # G2
        (t8 + HALF_BEAT, 55.0, 0.21, 0.60, 0.042),         # G3
        (t8 + HALF_BEAT, 59.0, 0.19, 0.58, 0.040),         # B3
        (t8 + 3.0 * QUARTER_BEAT, 62.0, 0.18, 0.52, 0.038),# D4 leading cleanly into C
    ])

    # ---- OUTRO CADENCE (Beats 15-17, 10.227 - 12.000 s): Warm resolving F -> G -> C ----
    # Beat 15 (10.227 s): F major (half-beat plagal setup)
    t15 = 15.0 * BEAT
    events.extend([
        (t15, 41.0, 0.46, 0.84, 0.070),          # F2
        (t15, 48.0, 0.36, 0.80, 0.056),          # C3
        (t15 + 0.02, 53.0, 0.42, 0.80, 0.056),   # F3
        (t15 + 0.10, 57.0, 0.28, 0.72, 0.046),   # A3
        (t15 + 0.18, 65.0, 0.26, 0.68, 0.046),   # F4
    ])
    # Beat 15.5 (10.568 s): G major dominant resolution setup
    t15h = 15.5 * BEAT
    events.extend([
        (t15h, 43.0, 0.28, 0.68, 0.054),         # G2
        (t15h, 50.0, 0.23, 0.66, 0.046),         # D3
        (t15h + 0.03, 55.0, 0.22, 0.64, 0.044),  # G3
        (t15h + 0.11, 59.0, 0.20, 0.60, 0.040),  # B3
        (t15h + 0.20, 62.0, 0.19, 0.58, 0.040),  # D4
    ])
    # Beat 16 (10.909 s): Warm grand resolving C major rolled chord ringing to 12.00 s
    t16 = 16.0 * BEAT
    events.extend([
        (t16, 48.0, 0.50, 1.45, 0.076),          # C3
        (t16 + 0.02, 52.0, 0.34, 1.36, 0.054),   # E3
        (t16 + 0.04, 55.0, 0.32, 1.36, 0.052),   # G3
        (t16 + 0.08, 60.0, 0.42, 1.32, 0.056),   # C4
        (t16 + 0.16, 64.0, 0.28, 1.24, 0.046),   # E4
        (t16 + 0.24, 67.0, 0.24, 1.20, 0.044),   # G4
        (t16 + 0.34, 72.0, 0.24, 1.12, 0.040),   # C5 warm resolving top tonic
    ])

    for t_on, mn, amp, tau_b, h_amp in events:
        _paint_piano_note(piano, freqs, times, noise_hammer, t_on, mn, amp, tau_b, h_amp)

    return piano


def _build_strings_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Lush slow-swell Mandopop string ensemble pad in C - G - Am - F - C - G - C."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    chords = [
        (0.000, HALF_BEAT, [48.0, 55.0, 60.0, 64.0]),             # C
        (HALF_BEAT, BEAT, [50.0, 55.0, 59.0, 62.0]),              # G
        (BEAT, 1.5 * BEAT, [48.0, 52.0, 57.0, 60.0]),             # Am
        (1.5 * BEAT, 2.0 * BEAT, [48.0, 53.0, 57.0, 60.0]),       # F
        (2.0 * BEAT, 3.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),       # C
        (3.0 * BEAT, 4.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),       # G
        (4.0 * BEAT, 5.0 * BEAT, [48.0, 52.0, 57.0, 60.0]),       # Am
        (5.0 * BEAT, 6.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),       # C
        (6.0 * BEAT, 7.0 * BEAT, [48.0, 53.0, 57.0, 60.0]),       # F
        (7.0 * BEAT, 8.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),       # G (half-cadence)
        (8.0 * BEAT, 8.5 * BEAT, [48.0, 53.0, 57.0, 60.0]),       # F (mid-breath fill)
        (8.5 * BEAT, 9.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),       # G (turnaround)
        (9.0 * BEAT, 10.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),      # C
        (10.0 * BEAT, 11.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),     # G
        (11.0 * BEAT, 12.0 * BEAT, [48.0, 52.0, 57.0, 60.0]),     # Am
        (12.0 * BEAT, 13.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),     # C
        (13.0 * BEAT, 14.0 * BEAT, [48.0, 53.0, 57.0, 60.0]),     # F
        (14.0 * BEAT, 15.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),     # C
        (15.0 * BEAT, 15.5 * BEAT, [48.0, 53.0, 57.0, 60.0]),     # F (outro cadence)
        (15.5 * BEAT, 16.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),     # G (outro cadence)
        (16.0 * BEAT, 12.000, [48.0, 52.0, 55.0, 60.0, 64.0]),    # C (warm final tonic swell)
    ]

    # Gentle organic string bowing swell across mid-breath and final cadence
    fc_t = 1380.0 + 260.0 * np.sin(2.0 * math.pi * 0.25 * times)
    mid_swell = 0.28 * np.exp(-0.5 * ((times - 5.88) / 0.28) ** 2)
    outro_swell = 0.34 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.45) / 0.50, 0.0, 1.0)))
    fc_t = fc_t * (1.0 + mid_swell + outro_swell)
    amp_swell = 1.0 + 0.18 * mid_swell + 0.24 * outro_swell

    # High-pass gently at 190 Hz so sub/bass remains spotless
    hp_190 = 1.0 / (1.0 + np.power(190.0 / np.maximum(freqs, 1.0), 3.4))

    fade = 0.11
    for t0, t1, notes in chords:
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 == 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(t_seg / 0.22, 0.0, 1.0))
        else:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        fc_seg = fc_t[idx]
        sw_seg = amp_swell[idx]
        voice_norm = 0.118 / math.sqrt(len(notes) / 4.0)

        for n_i, midi_n in enumerate(notes):
            f0 = _midi_to_hz(midi_n)
            note_w = 1.0 if n_i < 3 else 0.72
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 7):
                fk = k * f0
                if fk > 4600.0:
                    break
                sigma_k = 13.5 + 1.05 * k
                # Lush string-section ensemble chorus detuning (±0.28%)
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9972 * fk) / sigma_k) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0028 * fk) / sigma_k) ** 2)
                )
                str_w = 1.0 / (k ** 1.25)
                lp = 1.0 / (1.0 + np.power(fk / fc_seg, 2.5))
                voice_mag += (str_w * note_w) * g_det[:, None] * lp[None, :]

            voice_mag *= (voice_norm * sw_seg * win)[None, :]
            pad_pow[:, idx] += voice_mag * voice_mag

    return np.sqrt(pad_pow) * hp_190[:, None]


def _build_bass_layer(freqs: np.ndarray, times: np.ndarray, v_duck: np.ndarray) -> np.ndarray:
    """
    Deep resonant Mandopop ballad bass roots (C2-G1-A1-F1, 44-131 Hz + warm 2nd harmonic)
    locked strictly to the 88 BPM beat grid.
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    # (t0, t1, midi_root, k1_w, k2_w): C2=36(65.4Hz), G1=31(49Hz), A1=33(55Hz), F1=29(43.7Hz)
    # Give strong warm C2+C3 (65.4 & 130.8 Hz) and F2+F3 (87.3 & 174.6 Hz) roots so C major locks unambiguously!
    bass_prog = [
        (0.000, HALF_BEAT, 36.0, 1.25, 1.42),             # C2 (65.4 Hz) + strong C3 (130.8 Hz)
        (HALF_BEAT, BEAT, 31.0, 0.70, 0.68),              # G1/G2
        (BEAT, 1.5 * BEAT, 33.0, 0.70, 0.76),             # A1/A2
        (1.5 * BEAT, 2.0 * BEAT, 29.0, 0.76, 1.55),       # F1 (43.7 Hz) + rich F2 (87.3 Hz)
        (2.0 * BEAT, 3.0 * BEAT, 36.0, 1.28, 1.44),       # C2/C3
        (3.0 * BEAT, 4.0 * BEAT, 31.0, 0.70, 0.70),       # G1/G2
        (4.0 * BEAT, 5.0 * BEAT, 33.0, 0.70, 0.78),       # A1/A2
        (5.0 * BEAT, 6.0 * BEAT, 36.0, 1.28, 1.44),       # C2/C3
        (6.0 * BEAT, 7.0 * BEAT, 29.0, 0.76, 1.58),       # F1/F2
        (7.0 * BEAT, 8.0 * BEAT, 31.0, 0.70, 0.72),       # G1/G2
        (8.0 * BEAT, 8.5 * BEAT, 29.0, 0.76, 1.56),       # F1/F2 (mid-breath)
        (8.5 * BEAT, 9.0 * BEAT, 31.0, 0.70, 0.70),       # G1/G2
        (9.0 * BEAT, 10.0 * BEAT, 36.0, 1.30, 1.46),      # C2/C3
        (10.0 * BEAT, 11.0 * BEAT, 31.0, 0.70, 0.70),     # G1/G2
        (11.0 * BEAT, 12.0 * BEAT, 33.0, 0.70, 0.78),     # A1/A2
        (12.0 * BEAT, 13.0 * BEAT, 36.0, 1.30, 1.46),     # C2/C3
        (13.0 * BEAT, 14.0 * BEAT, 29.0, 0.76, 1.58),     # F1/F2
        (14.0 * BEAT, 15.0 * BEAT, 36.0, 1.32, 1.48),     # C2/C3
        (15.0 * BEAT, 15.5 * BEAT, 29.0, 0.76, 1.58),     # F1/F2 (outro F)
        (15.5 * BEAT, 16.0 * BEAT, 31.0, 0.70, 0.72),     # G1/G2 (outro G)
        (16.0 * BEAT, 12.000, 36.0, 1.36, 1.50),          # C2/C3 final tonic pedal
    ]

    # Exact 88 BPM fingered ballad bass envelope (crisp warm pluck on every beat)
    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 255.0, dtype=np.float64)
    for b_idx in range(16):
        ts = b_idx * BEAT
        te = (b_idx + 1) * BEAT
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.00 if (b_idx % 2 == 0) else 0.85
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.007, 0.0, 1.0))
        dec = 0.34 + 0.66 * np.exp(-dt / 0.18)
        pulse_env[idx] = accent * atk * dec
        cutoff_t[idx] = 240.0 + 190.0 * np.exp(-dt / 0.075)

    # Final sustaining C2 bass pedal from Beat 16 (10.909 s) to 12.00 s
    out_idx = np.where(times >= 16.0 * BEAT)[0]
    if out_idx.size > 0:
        dt_o = times[out_idx] - 16.0 * BEAT
        atk_o = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt_o / 0.018, 0.0, 1.0))
        pulse_env[out_idx] = (0.35 + 0.65 * atk_o) * np.exp(-dt_o / 1.95)
        cutoff_t[out_idx] = 250.0 + 125.0 * np.exp(-dt_o / 0.35)

    # Gentle kick sidechain on beats 1 & 3 so heartbeat kick punches cleanly
    sidechain = np.ones(n_times, dtype=np.float64)
    for b_idx in range(0, 17, 2):
        t_k = b_idx * BEAT
        k_idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.13)))[0]
        if k_idx.size == 0:
            continue
        dt_k = times[k_idx] - t_k
        dip = 0.36 * np.exp(-dt_k / 0.040)
        sidechain[k_idx] = np.minimum(sidechain[k_idx], 1.0 - dip)

    cutoff_t = cutoff_t * (1.0 - 0.12 * v_duck)
    level_t = (0.76 - 0.04 * v_duck) * pulse_env * sidechain

    for t0, t1, midi_root, k1_w, k2_w in bass_prog:
        fade = 0.028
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
            if fk > 420.0:
                break
            harm_w = k1_w if k == 1 else (k2_w if k == 2 else (0.38 / (k ** 1.7)))
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.6))
            sigma_b = 9.0 + 0.9 * (k - 1)
            g_f = np.exp(-0.5 * ((freqs - fk) / sigma_b) ** 2)
            patch += harm_w * g_f[:, None] * lp[None, :]

        patch *= (level_t[idx] * win)[None, :]
        bass[:, idx] = np.hypot(bass[:, idx], patch)

    return bass


def _build_drums_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_drums: np.ndarray,
    v_duck: np.ndarray,
) -> np.ndarray:
    """
    Gentle Mandopop ballad heartbeat drums locked tightly to exact 88 BPM:
    - Warm heartbeat kick on beats 1 & 3 (70 -> 48 Hz pitch sweep)
    - Soft woody cross-stick rimshot on beats 2 & 4 (clean woody partials + delicate brush air)
    - Whisper-soft 8th-note ballad brush pulse (5.8-7.8 kHz)
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    rim_wood = np.zeros((n_freqs, n_times), dtype=np.float64)
    rim_air = np.zeros((n_freqs, n_times), dtype=np.float64)
    brush = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 1. Heartbeat ballad kick on beats 1 & 3 (even beat indices 0, 2, 4, ..., 16)
    for b_idx in range(0, 17, 2):
        t_k = b_idx * BEAT
        amp_k = 0.44 if b_idx == 16 else 0.68
        idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.24)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_k
        f_sweep = 48.0 + 24.0 * np.exp(-dt / 0.034)
        env_sub = (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.082)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 11.5) ** 2) * env_sub[None, :]
        # Soft warm felt beater thump at 115 Hz (gives crisp onset flux without mid-band clutter)
        env_thump = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.022)
        thump_patch = (0.18 * amp_k) * np.exp(-0.5 * ((freqs - 115.0) / 28.0) ** 2)[:, None] * env_thump[None, :]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, thump_patch))

    # 2. Soft woody ballad rimshot / cross-stick on beats 2 & 4 (odd beat indices 1, 3, ..., 15)
    rim_low_f = np.exp(-0.5 * ((freqs - 410.0) / 24.0) ** 2)
    rim_hi_f = np.exp(-0.5 * ((freqs - 1680.0) / 68.0) ** 2)
    rim_air_f = _bandpass_profile(freqs, 4800.0, 7400.0, slope_lo=260.0, slope_hi=260.0)

    for b_idx in range(1, 16, 2):
        t_r = b_idx * BEAT
        idx = np.where((times >= t_r) & (times <= min(12.0, t_r + 0.14)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_r
        atk = 1.0 - np.exp(-dt / 0.0035)
        is_vocal_t = 1.0 if (1.35 <= t_r <= 5.60 or 6.15 <= t_r <= 10.42) else 0.0

        # Woody rimshot partials (cleanly tucked during singing so vowels stay pristine)
        env_w = atk * np.exp(-dt / 0.026)
        w_lo_amp = 0.14 if is_vocal_t < 0.5 else 0.095
        w_hi_amp = 0.10 if is_vocal_t < 0.5 else 0.042
        wood_spec = w_lo_amp * rim_low_f + w_hi_amp * rim_hi_f
        rim_wood[:, idx] = np.hypot(rim_wood[:, idx], wood_spec[:, None] * env_w[None, :])

        # Subtle airy snare-wire brush tail above 4.8 kHz
        env_a = atk * np.exp(-dt / 0.052)
        air_amp = 0.055 if is_vocal_t < 0.5 else 0.036
        rim_air[:, idx] = np.hypot(
            rim_air[:, idx],
            (air_amp * rim_air_f)[:, None] * env_a[None, :] * noise_drums[:, idx],
        )

    # 3. Delicate 8th-note ballad brush shimmer strictly above 5.8 kHz
    br_f = _bandpass_profile(freqs, 5850.0, 7900.0, slope_lo=240.0, slope_hi=220.0)
    for n in range(32):
        t_h = n * HALF_BEAT
        if t_h > 10.85:
            break
        idx = np.where((times >= t_h) & (times <= min(12.0, t_h + 0.090)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_h
        accent = 1.00 if (n % 2 == 0) else 0.62
        env_h = (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.026)
        tuck = 0.042 * (1.0 - 0.42 * v_duck[idx])
        patch = (accent * env_h * tuck)[None, :] * br_f[:, None] * noise_drums[:, idx]
        brush[:, idx] = np.hypot(brush[:, idx], patch)

    return np.sqrt(
        kick * kick + rim_wood * rim_wood + rim_air * rim_air + brush * brush
    )


def paint_spectrogram(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    Paint 《星光照亮黑夜》 (Starlight Lights the Night) — a 12.0-second original
    Mandopop Piano Ballad in C major at 88 BPM directly onto the 2D STFT magnitude canvas.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency bin centers in Hz, shape (513,), spanning 0..8000 Hz.
    times : np.ndarray
        Frame timestamps in seconds, shape (1501,), spanning 0..12.0 s.

    Returns
    -------
    np.ndarray
        Finite float64 magnitude spectrogram of shape (513, 1501) in [-80.0, 0.0] dB,
        peak-normalized to 0.0 dB.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]

    # Deterministic correlated Rayleigh stochastic textures
    noise_fric = _make_noise_texture(n_freqs, n_times, seed=201, time_passes=1)
    noise_burst = _make_noise_texture(n_freqs, n_times, seed=211, time_passes=2)
    noise_asp = _make_noise_texture(n_freqs, n_times, seed=223, time_passes=2)
    noise_hammer = _make_noise_texture(n_freqs, n_times, seed=233, time_passes=2)
    noise_drums = _make_noise_texture(n_freqs, n_times, seed=241, time_passes=1)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=251, time_passes=2)

    # 1. Lead Mandarin Singing Voice ("星光照亮黑夜，我在等你回来")
    vocal_mag, f0_track, voiced_env = _build_vocal_layers(
        freqs, times, noise_fric, noise_burst, noise_asp
    )

    # Smooth vocal-pocket ducking control & spectral carve (~13.5 dB ducking in 600-3500 Hz)
    v_duck = _smooth_envelope(voiced_env, radius_frames=8)
    pocket_carve = _build_vocal_pocket_carve(freqs, times, v_duck, f0_track, voiced_env)

    # 2. Expressive Acoustic Grand Piano (C - G - Am - F - C - G - C, soft felt hammer + freq-dependent decay)
    piano_mag = _build_piano_layer(freqs, times, noise_hammer) * pocket_carve

    # 3. Lush Slow-Swell String Ensemble Pad
    strings_mag = _build_strings_layer(freqs, times) * pocket_carve

    # 4. Warm Deep Ballad Bass Roots (C2-G1-A1-F1, locked to 88 BPM)
    bass_mag = _build_bass_layer(freqs, times, v_duck)

    # 5. Gentle Heartbeat Ballad Kick & Soft Woody Rimshot (exact 88 BPM)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, v_duck)

    # 6. Clean quiet room/studio floor (~ -80 dB)
    floor_tilt = 1.0 / (1.0 + (freqs / 2600.0))
    room_floor = 0.00009 * floor_tilt[:, None] * noise_floor

    # Incoherent 2D magnitude summation
    total_mag = np.sqrt(
        vocal_mag * vocal_mag
        + piano_mag * piano_mag
        + strings_mag * strings_mag
        + bass_mag * bass_mag
        + drums_mag * drums_mag
        + room_floor * room_floor
    )

    # Suppress DC bin cleanly
    if n_freqs > 0:
        total_mag[0, :] *= 0.02

    # Gentle resolving fadeout over the final 0.55 s of the Outro (11.45 -> 12.00 s)
    fade_u = np.clip((12.00 - times) / 0.55, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.00015)[None, :]

    # Peak-normalize to 0.0 dB and convert to finite float64 in [-80.0, 0.0] dB
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    S_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    S_db = np.clip(S_db, -80.0, 0.0).astype(np.float64, copy=False)
    return S_db
