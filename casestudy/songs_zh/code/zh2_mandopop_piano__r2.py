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
    f4: float = 3650.0,
    b1: float = 76.0,
    b2: float = 98.0,
    b3: float = 122.0,
    a2: float = 0.84,
    a3: float = 0.38,
    a4: float = 0.06,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1650.0,
    murmur_f: float = 265.0,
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
        a2,
        a3,
        a4,
        vib,
        nasal,
        fzero,
        murmur_f,
    )


def _make_noise_texture(
    n_freqs: int,
    n_times: int,
    seed: int,
    time_passes: int = 2,
    floor_lift: float = 0.24,
) -> np.ndarray:
    """Create smooth 2D STFT-correlated Rayleigh magnitude speckle (unit RMS, spike-free)."""
    rng = np.random.default_rng(seed)
    re = rng.standard_normal((n_freqs, n_times))
    im = rng.standard_normal((n_freqs, n_times))

    # 3-bin Hann main-lobe frequency correlation
    if n_freqs >= 3:
        re_p = np.pad(re, ((1, 1), (0, 0)), mode="edge")
        im_p = np.pad(im, ((1, 1), (0, 0)), mode="edge")
        re = 0.25 * re_p[:-2, :] + 0.50 * re_p[1:-1, :] + 0.25 * re_p[2:, :]
        im = 0.25 * im_p[:-2, :] + 0.50 * im_p[1:-1, :] + 0.25 * im_p[2:, :]

    # Time-frame overlap correlation
    for _ in range(max(1, time_passes)):
        if n_times >= 3:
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


def _bandpass_profile(
    freqs: np.ndarray,
    f_lo: float,
    f_hi: float,
    slope_lo: float = 190.0,
    slope_hi: float = 240.0,
) -> np.ndarray:
    lo = 1.0 / (1.0 + np.exp(-np.clip((freqs - f_lo) / slope_lo, -40.0, 40.0)))
    hi = 1.0 / (1.0 + np.exp(np.clip((freqs - f_hi) / slope_hi, -40.0, 40.0)))
    return lo * hi


def _lorentz_resonator(
    f_col: np.ndarray,
    fc: np.ndarray,
    bw: np.ndarray,
    power: float = 0.74,
) -> np.ndarray:
    half_bw = np.maximum(0.5 * bw, 16.0)
    d = (f_col - fc[None, :]) / half_bw[None, :]
    return np.power(1.0 + d * d, -power)


def _singing_gate(times: np.ndarray) -> np.ndarray:
    """Smooth [0, 1] gate active strictly during vocal phrases (1.36-5.63 s & 6.16-10.45 s)."""
    ph1 = (
        (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 1.33) / 0.055, 0.0, 1.0)))
        * (0.5 - 0.5 * np.cos(math.pi * np.clip((5.65 - times) / 0.060, 0.0, 1.0)))
    )
    ph2 = (
        (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 6.13) / 0.055, 0.0, 1.0)))
        * (0.5 - 0.5 * np.cos(math.pi * np.clip((10.47 - times) / 0.060, 0.0, 1.0)))
    )
    return np.clip(np.maximum(ph1, ph2), 0.0, 1.0)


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
    attack: float = 0.016,
    release: float = 0.014,
    floor_mix: float = 0.20,
    slope_lo: float = 180.0,
    slope_hi: float = 230.0,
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
    noise_fric: np.ndarray,
    t_burst: float,
    burst_dur: float,
    fric_dur: float,
    f_lo: float,
    f_hi: float,
    f_peak: float,
    peak_bw: float,
    burst_amp: float,
    fric_amp: float,
    fric_f_lo: float = 1800.0,
    fric_f_hi: float = 4600.0,
    fric_f_peak: float = 2800.0,
    fric_peak_bw: float = 850.0,
    floor_mix: float = 0.22,
) -> None:
    """Paint a balanced, spike-free Mandarin unaspirated stop/affricate burst + frication."""
    t_b_end = t_burst + burst_dur
    idx_b = np.where((times >= t_burst) & (times <= t_b_end))[0]
    if idx_b.size > 0:
        t_seg = times[idx_b]
        atk = min(0.005, 0.30 * burst_dur)
        rel = min(0.010, 0.50 * burst_dur)
        u_a = np.clip((t_seg - t_burst) / max(atk, 1e-4), 0.0, 1.0)
        u_r = np.clip((t_b_end - t_seg) / max(rel, 1e-4), 0.0, 1.0)
        env_b = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp_b = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=170.0, slope_hi=220.0)
        pk_b = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp_b * (floor_mix + (1.0 - floor_mix) * pk_b)
        sp_max = float(np.max(spec_b))
        if sp_max > 1e-8:
            spec_b = spec_b / sp_max

        patch_b = burst_amp * spec_b[:, None] * env_b[None, :] * noise_burst[:, idx_b]
        canvas[:, idx_b] = np.hypot(canvas[:, idx_b], patch_b)

    if fric_dur > 1e-4 and fric_amp > 1e-5:
        t_f0 = t_burst + 0.55 * burst_dur
        t_f1 = t_f0 + fric_dur
        _paint_fricative(
            canvas,
            freqs,
            times,
            noise_fric,
            t_f0,
            t_f1,
            fric_f_lo,
            fric_f_hi,
            fric_f_peak,
            fric_peak_bw,
            amp=fric_amp,
            attack=min(0.008, 0.28 * fric_dur),
            release=min(0.014, 0.40 * fric_dur),
            floor_mix=0.24,
            slope_lo=180.0,
            slope_hi=230.0,
        )


def _apply_vocal_reverb(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep Mandarin lyrics crisp & dry during singing; bloom softly in mid-breath & outro."""
    n_freqs, n_times = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_times > 1 else 0.008

    tau_f = 0.14 + 0.34 / (1.0 + np.power(freqs / 1550.0, 1.8))
    alpha_f = np.exp(-dt / tau_f)
    in_gain = 1.0 - alpha_f

    dry_pow = vocal_dry * vocal_dry
    rev_pow = np.zeros_like(dry_pow)
    state = np.zeros(n_freqs, dtype=np.float64)
    for ti in range(n_times):
        state = alpha_f * state + in_gain * dry_pow[:, ti]
        rev_pow[:, ti] = state

    if n_freqs >= 3:
        rev_diff = rev_pow.copy()
        rev_diff[1:-1, :] = (
            0.20 * rev_pow[:-2, :] + 0.60 * rev_pow[1:-1, :] + 0.20 * rev_pow[2:, :]
        )
        rev_pow = rev_diff

    # Minimal room sheen during singing (0.012 = -38 dB), lyrical tail at bridge & finale
    mid_bloom = 0.075 * np.exp(-0.5 * ((times - 5.74) / 0.16) ** 2)
    end_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.38) / 0.20, 0.0, 1.0))
    end_fade = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.68 - times) / 0.34, 0.0, 1.0))
    wet_t = 0.012 + mid_bloom + 0.20 * end_rise * end_fade

    hp_rev = 1.0 / (1.0 + np.power(220.0 / np.maximum(freqs, 1.0), 3.0))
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
    Paint crystal-clear Mandopop Mandarin Chinese vocals:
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
        #    /x/ (1.400-1.488 s) -> crisp /i/ (290/2320/3000) -> Mandarin velar [iə̯ŋ] offglide
        #    (F2 glides down 2320->1220 Hz, F3 pinches 3000->2320 Hz) -> deep velar /ŋ/ murmur (290 Hz, fzero 1700 Hz)
        #    -> 32 ms velar closure (2.068-2.100) into 光 /g/
        [
            _kf(1.484, 64.00, 0.00, 290, 2320, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.96, a3=0.48, a4=0.07),
            _kf(1.514, 64.00, 0.96, 290, 2320, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=0.0),
            _kf(1.625, 64.00, 1.00, 290, 2320, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=14.0),
            _kf(1.780, 64.00, 0.98, 292, 2310, 2990, f4=3930, b1=70, b2=92, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=12.0),
            # Classic Mandarin -ing ([iə̯ŋ]) velar backing & downward F2/F3 pinch (2320 -> 1240 Hz, F3 -> 2340 Hz)
            _kf(1.838, 64.00, 0.94, 360, 1780, 2660, f4=3760, b1=76, b2=98, b3=122, a2=0.86, a3=0.38, a4=0.05, vib=0.0, nasal=0.16, fzero=1720.0),
            _kf(1.896, 64.00, 0.88, 415, 1240, 2340, f4=3600, b1=82, b2=106, b3=124, a2=0.72, a3=0.28, a4=0.04, vib=0.0, nasal=0.44, fzero=1700.0, murmur_f=290.0),
            # Strong low velar nasal /ŋ/ coda (1.928 - 2.042 s): deep 290 Hz murmur + 1700 Hz antiformant notch
            _kf(1.930, 64.00, 0.78, 310, 1180, 2300, f4=3540, b1=88, b2=130, a2=0.26, a3=0.12, a4=0.02, vib=0.0, nasal=0.95, fzero=1700.0, murmur_f=290.0),
            _kf(2.038, 64.00, 0.68, 305, 1160, 2290, f4=3520, b1=88, b2=130, a2=0.22, a3=0.10, a4=0.02, vib=0.0, nasal=0.96, fzero=1700.0, murmur_f=290.0),
            _kf(2.068, 64.00, 0.00, 305, 1150, 2280, f4=3500, b1=90, b2=132, a2=0.18, a3=0.08, a4=0.02, nasal=0.95, fzero=1700.0, murmur_f=290.0),
        ],
        # 2. 光 (guāng, Tone 1, 2.10-2.80 s, MIDI 67 = G4)
        #    34 ms closure (2.066-2.100) + /g/ burst (2.100-2.122) -> /u/ (340/760) -> /a/ (780/1220) -> /ŋ/ -> 32 ms closure (2.768-2.800)
        [
            _kf(2.120, 67.00, 0.00, 340, 770, 2350, f4=3480, b1=74, b2=96, b3=128, a2=0.80, a3=0.14, a4=0.03),
            _kf(2.148, 67.00, 0.92, 340, 760, 2350, f4=3480, b1=74, b2=96, b3=128, a2=0.84, a3=0.15, a4=0.03, vib=0.0),
            _kf(2.240, 67.00, 0.95, 420, 860, 2400, f4=3520, b1=78, b2=98, b3=128, a2=0.84, a3=0.24, a4=0.04, vib=0.0),
            # Open /a/ nucleus (2.30 - 2.56 s)
            _kf(2.305, 67.00, 1.00, 780, 1220, 2540, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=14.0),
            _kf(2.555, 67.00, 0.96, 770, 1225, 2530, f4=3650, b1=84, b2=102, b3=124, a2=0.86, a3=0.36, a4=0.06, vib=14.0, nasal=0.14, fzero=1750.0),
            # Velar nasal coda /ŋ/ (2.605 - 2.740 s)
            _kf(2.608, 67.00, 0.70, 310, 1080, 2460, f4=3560, b1=90, b2=132, a2=0.25, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1780.0, murmur_f=275.0),
            _kf(2.736, 67.00, 0.58, 305, 1050, 2440, f4=3540, b1=90, b2=132, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1780.0, murmur_f=275.0),
            _kf(2.766, 67.00, 0.00, 305, 1040, 2430, f4=3530, b1=92, b2=132, a2=0.18, a3=0.08, a4=0.02, nasal=0.95, fzero=1780.0, murmur_f=275.0),
        ],
        # 3. 照 (zhào, Tone 4, 2.80-3.50 s, MIDI 69 = A4)
        #    34 ms closure + /zh/ (2.800-2.852) -> /a/ (780/1220) -> /u/ (360/780) + Tone-4 fall -> 30 ms dip (3.470-3.500)
        [
            _kf(2.850, 69.18, 0.00, 640, 1360, 2060, f4=3520, b1=84, b2=102, b3=124, a2=0.82, a3=0.38, a4=0.05),
            _kf(2.880, 69.10, 0.94, 775, 1230, 2500, f4=3640, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(2.945, 69.00, 1.00, 780, 1220, 2540, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=14.0),
            _kf(3.145, 69.00, 0.99, 775, 1215, 2530, f4=3650, b1=84, b2=100, b3=124, a2=0.86, a3=0.36, a4=0.06, vib=15.0),
            # Diphthong /a/ -> /u/ locked on 69.0 then Tone-4 fall at tail
            _kf(3.255, 69.00, 0.92, 520, 950, 2440, f4=3540, b1=80, b2=100, b3=128, a2=0.82, a3=0.20, a4=0.04, vib=8.0),
            _kf(3.365, 68.55, 0.82, 360, 780, 2380, f4=3480, b1=76, b2=102, b3=132, a2=0.76, a3=0.11, a4=0.02, vib=0.0),
            _kf(3.438, 68.20, 0.52, 355, 775, 2370, f4=3460, b1=76, b2=104, b3=132, a2=0.66, a3=0.09, a4=0.02, vib=0.0),
            _kf(3.468, 68.05, 0.00, 350, 770, 2360, f4=3450, b1=78, b2=104, b3=132, a2=0.55, a3=0.08, a4=0.02, vib=0.0),
        ],
        # 4. 亮 (liàng, Tone 4, 3.50-4.20 s, MIDI 67 = G4)
        #    32 ms gap -> /l/ (330/1160/2680, 60 ms) -> /i/ (300/2200) -> /a/ (770/1260) -> /ŋ/ + Tone-4 fall
        [
            _kf(3.500, 67.12, 0.00, 330, 1160, 2680, f4=3620, b1=76, b2=102, b3=130, a2=0.68, a3=0.14, a4=0.03),
            _kf(3.522, 67.12, 0.72, 330, 1160, 2680, f4=3620, b1=76, b2=102, b3=130, a2=0.70, a3=0.14, a4=0.03, vib=0.0),
            _kf(3.562, 67.08, 0.74, 330, 1170, 2680, f4=3620, b1=76, b2=102, b3=130, a2=0.72, a3=0.15, a4=0.03, vib=0.0),
            # Palatal /i/ glide (3.59 - 3.67 s)
            _kf(3.598, 67.00, 0.94, 300, 2220, 2940, f4=3900, b1=72, b2=95, b3=120, a2=0.94, a3=0.46, a4=0.07, vib=0.0),
            _kf(3.670, 67.00, 0.95, 325, 2150, 2900, f4=3880, b1=74, b2=98, b3=122, a2=0.92, a3=0.44, a4=0.07, vib=0.0),
            # Open /a/ nucleus (3.73 - 3.95 s)
            _kf(3.730, 67.00, 1.00, 770, 1260, 2540, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=14.0),
            _kf(3.945, 67.00, 0.95, 760, 1255, 2530, f4=3650, b1=84, b2=102, b3=124, a2=0.84, a3=0.36, a4=0.06, vib=10.0, nasal=0.14, fzero=1750.0),
            # Velar nasal /ŋ/ coda + Tone-4 fall
            _kf(3.998, 66.78, 0.70, 310, 1100, 2460, f4=3560, b1=90, b2=132, a2=0.25, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1780.0, murmur_f=275.0),
            _kf(4.128, 66.35, 0.56, 305, 1060, 2440, f4=3540, b1=90, b2=132, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1780.0, murmur_f=275.0),
            _kf(4.180, 66.20, 0.00, 305, 1040, 2430, f4=3530, b1=92, b2=132, a2=0.18, a3=0.08, a4=0.02, nasal=0.95, fzero=1780.0, murmur_f=275.0),
        ],
        # 5. 黑 (hēi, Tone 1, 4.20-4.90 s, MIDI 64 = E4)
        #    soft /h/ (4.200-4.284 s) -> /e/ (470/1850) -> /i/ (300/2260/2950), steady Tone 1 -> 28 ms dip (4.872-4.900)
        [
            _kf(4.282, 64.00, 0.00, 470, 1840, 2660, f4=3760, b1=76, b2=98, b3=122, a2=0.88, a3=0.40, a4=0.06),
            _kf(4.314, 64.00, 0.96, 470, 1850, 2680, f4=3780, b1=76, b2=98, b3=122, a2=0.90, a3=0.42, a4=0.06, vib=0.0),
            _kf(4.500, 64.00, 1.00, 465, 1880, 2700, f4=3800, b1=76, b2=98, b3=122, a2=0.90, a3=0.42, a4=0.06, vib=15.0),
            # Smooth diphthong glide /e/ -> /i/
            _kf(4.615, 64.00, 0.96, 335, 2170, 2890, f4=3880, b1=72, b2=96, b3=120, a2=0.94, a3=0.46, a4=0.07, vib=15.0),
            _kf(4.765, 64.00, 0.90, 300, 2260, 2950, f4=3920, b1=70, b2=94, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=12.0),
            _kf(4.842, 64.00, 0.56, 300, 2255, 2945, f4=3910, b1=72, b2=96, b3=120, a2=0.86, a3=0.42, a4=0.06, vib=0.0),
            _kf(4.872, 64.00, 0.00, 300, 2240, 2930, f4=3900, b1=74, b2=98, b3=122, a2=0.72, a3=0.34, a4=0.05, vib=0.0),
        ],
        # 6. 夜 (yè, Tone 4, 4.90-5.60 s, MIDI 62 = D4)
        #    28 ms dip -> palatal glide /i/ (295/2240/2950) -> open mid /ɛ/ (560/1860/2580), Tone-4 fall at tail
        [
            _kf(4.900, 62.14, 0.00, 295, 2240, 2950, f4=3900, b1=72, b2=94, b3=118, a2=0.92, a3=0.46, a4=0.07),
            _kf(4.930, 62.12, 0.92, 295, 2240, 2950, f4=3900, b1=72, b2=94, b3=118, a2=0.94, a3=0.48, a4=0.07, vib=0.0),
            _kf(5.035, 62.02, 0.95, 315, 2200, 2910, f4=3880, b1=74, b2=96, b3=120, a2=0.92, a3=0.46, a4=0.07, vib=0.0),
            # Open-mid /ɛ/ nucleus (5.10 - 5.54 s)
            _kf(5.100, 62.00, 1.00, 560, 1860, 2580, f4=3720, b1=80, b2=98, b3=122, a2=0.90, a3=0.40, a4=0.06, vib=14.0),
            _kf(5.335, 62.00, 0.95, 560, 1855, 2580, f4=3720, b1=80, b2=98, b3=122, a2=0.88, a3=0.38, a4=0.06, vib=15.0),
            # Crisp Tone-4 falling tail
            _kf(5.468, 61.55, 0.68, 545, 1815, 2550, f4=3690, b1=82, b2=102, b3=124, a2=0.78, a3=0.32, a4=0.05, vib=0.0),
            _kf(5.552, 61.22, 0.34, 530, 1780, 2530, f4=3670, b1=84, b2=104, b3=124, a2=0.66, a3=0.26, a4=0.04, vib=0.0),
            _kf(5.595, 61.10, 0.00, 520, 1750, 2510, f4=3650, b1=84, b2=104, b3=124, a2=0.55, a3=0.20, a4=0.04, vib=0.0),
        ],
        # -----------------------------------------------------------------
        # PHRASE 2 (6.20 - 10.40 s): 我 在 等 你 回 来
        # -----------------------------------------------------------------
        # 7. 我 (wǒ, Tone 3, 6.20-6.90 s, MIDI 60 = C4)
        #    labiovelar /u/ (330/700/2350) -> warm /o/ (520/900/2450), Tone-3 -0.4 st scoop -> firm 60.0 -> 34 ms closure (6.866-6.900)
        [
            _kf(6.200, 59.82, 0.00, 330, 700, 2350, f4=3440, b1=74, b2=96, b3=130, a2=0.78, a3=0.14, a4=0.03),
            _kf(6.232, 59.72, 0.90, 330, 700, 2350, f4=3440, b1=74, b2=96, b3=130, a2=0.80, a3=0.15, a4=0.03, vib=0.0),
            _kf(6.320, 59.58, 0.93, 345, 725, 2360, f4=3450, b1=76, b2=96, b3=130, a2=0.82, a3=0.16, a4=0.03, vib=0.0),
            # Opening into warm /o/ locked firmly on 60.0 (6.41 - 6.83 s)
            _kf(6.415, 60.00, 1.00, 520, 900, 2450, f4=3540, b1=80, b2=98, b3=128, a2=0.86, a3=0.22, a4=0.04, vib=12.0),
            _kf(6.720, 60.00, 0.97, 520, 905, 2450, f4=3540, b1=80, b2=98, b3=128, a2=0.86, a3=0.22, a4=0.04, vib=15.0),
            _kf(6.828, 60.00, 0.68, 505, 910, 2440, f4=3520, b1=80, b2=100, b3=128, a2=0.76, a3=0.18, a4=0.04, vib=0.0),
            _kf(6.866, 60.00, 0.00, 480, 925, 2430, f4=3500, b1=82, b2=100, b3=128, a2=0.60, a3=0.14, a4=0.03, vib=0.0),
        ],
        # 8. 在 (zài, Tone 4, 6.90-7.60 s, MIDI 62 = D4)
        #    34 ms closure + /z/ (6.900-6.955 s) -> /a/ (780/1300) -> /i/ (320/2200) + Tone-4 fall -> 32 ms closure (7.568-7.600)
        [
            _kf(6.952, 62.18, 0.00, 680, 1440, 2560, f4=3660, b1=82, b2=102, b3=124, a2=0.84, a3=0.38, a4=0.06),
            _kf(6.982, 62.12, 0.96, 780, 1300, 2550, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(7.040, 62.00, 1.00, 780, 1300, 2550, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=14.0),
            _kf(7.240, 62.00, 0.98, 760, 1360, 2590, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=14.0),
            # Diphthong /a/ -> /i/ + Tone-4 fall
            _kf(7.350, 62.00, 0.92, 480, 1920, 2820, f4=3840, b1=76, b2=98, b3=122, a2=0.90, a3=0.42, a4=0.07, vib=6.0),
            _kf(7.458, 61.55, 0.80, 320, 2200, 2930, f4=3900, b1=72, b2=96, b3=120, a2=0.92, a3=0.44, a4=0.07, vib=0.0),
            _kf(7.536, 61.22, 0.50, 320, 2180, 2910, f4=3880, b1=74, b2=98, b3=122, a2=0.80, a3=0.36, a4=0.06, vib=0.0),
            _kf(7.568, 61.10, 0.00, 320, 2060, 2860, f4=3860, b1=76, b2=100, b3=122, a2=0.62, a3=0.28, a4=0.05, vib=0.0),
        ],
        # 9. 等 (děng, Tone 3, 7.60-8.30 s, MIDI 64 = E4)
        #    32 ms closure + /d/ burst (7.600-7.622) -> /ɤ/ (480/1180/2550) -> /ŋ/ -> 28 ms dip (8.272-8.300)
        [
            _kf(7.620, 63.78, 0.00, 465, 1460, 2560, f4=3640, b1=78, b2=100, b3=126, a2=0.84, a3=0.28, a4=0.04),
            _kf(7.648, 63.68, 0.94, 480, 1250, 2550, f4=3640, b1=78, b2=100, b3=126, a2=0.86, a3=0.28, a4=0.04, vib=0.0),
            _kf(7.700, 63.64, 0.96, 480, 1180, 2550, f4=3640, b1=78, b2=100, b3=126, a2=0.88, a3=0.28, a4=0.04, vib=0.0),
            _kf(7.765, 64.00, 1.00, 480, 1180, 2550, f4=3640, b1=78, b2=100, b3=126, a2=0.88, a3=0.28, a4=0.04, vib=14.0),
            _kf(7.985, 64.00, 0.96, 475, 1160, 2530, f4=3620, b1=80, b2=102, b3=126, a2=0.84, a3=0.26, a4=0.04, vib=12.0, nasal=0.14, fzero=1750.0),
            # Velar nasal /ŋ/ coda (8.035 - 8.245 s) -> crisp 28 ms dip to 0.0 before 你
            _kf(8.038, 64.00, 0.70, 305, 1080, 2450, f4=3550, b1=90, b2=132, a2=0.25, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1780.0, murmur_f=275.0),
            _kf(8.238, 64.00, 0.56, 300, 1060, 2440, f4=3540, b1=90, b2=132, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1780.0, murmur_f=275.0),
            _kf(8.272, 64.00, 0.00, 300, 1050, 2430, f4=3530, b1=92, b2=132, a2=0.18, a3=0.08, a4=0.02, nasal=0.95, fzero=1780.0, murmur_f=275.0),
        ],
        # 10. 你 (nǐ, Tone 3, 8.30-9.00 s, MIDI 67 = G4)
        #     28 ms dip -> /n/ murmur (250 Hz + antiformant 1500 Hz, 68 ms) -> crisp /i/ (290/2280/3020) -> 28 ms dip (8.972-9.000)
        [
            _kf(8.300, 66.68, 0.00, 280, 1500, 2500, f4=3580, b1=90, b2=135, a2=0.20, a3=0.10, a4=0.02, nasal=0.97, fzero=1500.0, murmur_f=250.0),
            _kf(8.320, 66.62, 0.76, 280, 1500, 2500, f4=3580, b1=90, b2=135, a2=0.20, a3=0.10, a4=0.02, vib=0.0, nasal=0.97, fzero=1500.0, murmur_f=250.0),
            _kf(8.368, 66.58, 0.78, 285, 1520, 2520, f4=3600, b1=90, b2=135, a2=0.22, a3=0.11, a4=0.02, vib=0.0, nasal=0.95, fzero=1500.0, murmur_f=250.0),
            # Crisp release into bright high front /i/
            _kf(8.398, 66.62, 0.96, 290, 2280, 3020, f4=3940, b1=72, b2=94, b3=118, a2=0.98, a3=0.50, a4=0.07, nasal=0.0, vib=0.0),
            _kf(8.485, 67.00, 1.00, 290, 2280, 3020, f4=3940, b1=72, b2=94, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=14.0),
            _kf(8.865, 67.00, 0.96, 290, 2280, 3020, f4=3940, b1=72, b2=94, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=16.0),
            _kf(8.940, 67.00, 0.56, 295, 2240, 2980, f4=3910, b1=74, b2=96, b3=120, a2=0.86, a3=0.42, a4=0.06, vib=0.0),
            _kf(8.972, 67.00, 0.00, 300, 2190, 2940, f4=3880, b1=76, b2=98, b3=122, a2=0.70, a3=0.34, a4=0.05, vib=0.0),
        ],
        # 11. 回 (huí, Tone 2, 9.00-9.70 s, MIDI 64 = E4)
        #     soft /h/ (9.000-9.075 s) -> /u/ (340/750) -> /e/ (460/1750) -> /i/ (300/2240), Tone-2 rise -> 28 ms dip (9.672-9.700)
        [
            _kf(9.072, 63.35, 0.00, 340, 750, 2360, f4=3480, b1=74, b2=96, b3=128, a2=0.80, a3=0.14, a4=0.03),
            _kf(9.100, 63.42, 0.92, 340, 750, 2360, f4=3480, b1=74, b2=96, b3=128, a2=0.82, a3=0.15, a4=0.03, vib=0.0),
            _kf(9.185, 63.72, 0.95, 360, 850, 2400, f4=3520, b1=76, b2=98, b3=128, a2=0.84, a3=0.22, a4=0.04, vib=0.0),
            # Mid /e/ bridge -> luminous /i/ locked on 64.0
            _kf(9.265, 64.00, 1.00, 460, 1750, 2660, f4=3760, b1=76, b2=98, b3=122, a2=0.90, a3=0.40, a4=0.06, vib=8.0),
            _kf(9.355, 64.00, 1.00, 445, 1840, 2700, f4=3780, b1=76, b2=98, b3=122, a2=0.92, a3=0.42, a4=0.06, vib=14.0),
            _kf(9.455, 64.00, 0.96, 305, 2240, 2950, f4=3920, b1=72, b2=94, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=15.0),
            _kf(9.615, 64.00, 0.88, 300, 2240, 2950, f4=3920, b1=72, b2=94, b3=118, a2=0.94, a3=0.46, a4=0.07, vib=10.0),
            _kf(9.648, 64.00, 0.44, 305, 2150, 2890, f4=3880, b1=74, b2=96, b3=120, a2=0.78, a3=0.36, a4=0.05, vib=0.0),
            _kf(9.672, 64.00, 0.00, 310, 2040, 2840, f4=3840, b1=76, b2=98, b3=122, a2=0.64, a3=0.28, a4=0.04, vib=0.0),
        ],
        # 12. 来 (lái, Tone 2, 9.70-10.40 s, MIDI 60 = C4)
        #     28 ms dip -> warm /l/ (340/1150/2680, 60 ms) -> wide /a/ (780/1320) -> luminous /i/ (320/2200), Tone-2 rise -> sustained C4 w/ 5.2 Hz vibrato
        [
            _kf(9.700, 59.45, 0.00, 340, 1150, 2680, f4=3640, b1=76, b2=102, b3=130, a2=0.70, a3=0.14, a4=0.03),
            _kf(9.720, 59.52, 0.74, 340, 1150, 2680, f4=3640, b1=76, b2=102, b3=130, a2=0.72, a3=0.14, a4=0.03, vib=0.0),
            _kf(9.762, 59.68, 0.76, 345, 1160, 2680, f4=3640, b1=76, b2=102, b3=130, a2=0.74, a3=0.15, a4=0.03, vib=0.0),
            # Wide diphthong /a/ -> /i/ rising into warm sustained 60.0 (C4 tonic)
            _kf(9.808, 59.86, 0.96, 770, 1315, 2550, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(9.878, 60.00, 1.00, 780, 1320, 2560, f4=3660, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=16.0),
            _kf(10.055, 60.00, 0.98, 770, 1360, 2580, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=22.0),
            _kf(10.175, 60.00, 0.94, 460, 1940, 2820, f4=3840, b1=76, b2=98, b3=122, a2=0.90, a3=0.42, a4=0.07, vib=22.0),
            _kf(10.300, 60.00, 0.86, 320, 2200, 2930, f4=3900, b1=72, b2=95, b3=120, a2=0.92, a3=0.44, a4=0.07, vib=22.0),
            _kf(10.388, 60.00, 0.54, 320, 2180, 2910, f4=3880, b1=74, b2=98, b3=122, a2=0.82, a3=0.38, a4=0.06, vib=12.0),
            _kf(10.435, 60.00, 0.00, 320, 2130, 2880, f4=3860, b1=76, b2=100, b3=124, a2=0.66, a3=0.30, a4=0.05, vib=0.0),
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

    # Steep glottal lowpass above 3.65 kHz so vowels focus cleanly into dark F1/F2/F3 bands
    glottal_lp = (
        1.0
        / np.sqrt(1.0 + np.power(f_col / 3650.0, 4.0))
        / np.sqrt(1.0 + np.power(f_col / 5000.0, 6.0))
    )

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
        a2_t = tracks[9, idx]
        a3_t = tracks[10, idx]
        a4_t = tracks[11, idx]
        vib_t = tracks[12, idx]
        nasal_t = tracks[13, idx]
        fzero_t = tracks[14, idx]
        murmur_f_t = tracks[15, idx]

        # Expressive 5.2 Hz Mandopop ballad vibrato
        vib_phase = np.sin(2.0 * math.pi * 5.2 * t_act)
        vib_semi = (vib_t / 100.0) * vib_phase
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)
        f0_track[idx] = f0_act
        voiced_env[idx] = np.clip(amp_t / 0.62, 0.0, 1.0)

        amp_mod = 1.0 + 0.030 * (vib_t / 22.0) * vib_phase

        # High-contrast Lorentzian formant tract (F1..F4)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.74)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.74)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.74)
        l4 = _lorentz_resonator(f_col, f4_t, np.full_like(b3_t, 200.0), power=0.68)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4

        # Warm sub-F1 glottal support without filling F1-F2 valley
        chest_shelf = 0.34 / (
            1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 50.0, 260.0), 4.2)
        )
        h_vt = (h_vt + chest_shelf) * glottal_lp

        # Deep nasal antiformant notch + upper damping during /n/ and /-ng/
        notch = 1.0 - 0.86 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 460.0) ** 2
        )
        nasal_lp = 1.0 - 0.68 * nasal_t[None, :] * (
            1.0 / (1.0 + np.exp(-np.clip((f_col - 1100.0) / 220.0, -40.0, 40.0)))
        )
        h_vt = h_vt * notch * nasal_lp

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freqs, idx.size), dtype=np.float64)
        f_max = float(freqs[-1]) + 80.0
        for k in range(1, 26):
            fk = k * f0_act
            if float(np.min(fk)) > f_max:
                break
            sigma_k = min(19.0, 13.6 + 0.24 * k)
            diff = (f_col - fk[None, :]) / sigma_k
            comb += np.exp(-0.5 * diff * diff)

        voiced_core = comb * h_vt

        # Clean F0 + 2*F0 + 3*F0 anchor (never over-normalizes F2/F3!)
        h1_boost = np.exp(-0.5 * ((f_col - f0_act[None, :]) / 14.0) ** 2)
        h2_boost = np.exp(-0.5 * ((f_col - 2.0 * f0_act[None, :]) / 14.5) ** 2)
        h3_boost = np.exp(-0.5 * ((f_col - 3.0 * f0_act[None, :]) / 15.0) ** 2)
        h_anchor = (
            0.34 * h1_boost
            + 0.14 * (1.0 - 0.85 * nasal_t[None, :]) * h2_boost * (0.35 + 0.65 * h_vt)
            + 0.08 * (1.0 - 0.90 * nasal_t[None, :]) * h3_boost * (0.30 + 0.70 * h_vt)
        )
        voiced_core = voiced_core + h_anchor

        core_peak = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.30)
        voiced_core = voiced_core / core_peak

        # Warm nasal murmur band (250-275 Hz) + F0 murmur during /n/ and /-ng/
        murmur_gate = np.clip((nasal_t - 0.25) / 0.55, 0.0, 1.0)
        murmur_low = np.exp(-0.5 * ((f_col - murmur_f_t[None, :]) / 46.0) ** 2)
        murmur_f0 = np.exp(-0.5 * ((f_col - f0_act[None, :]) / 16.0) ** 2)
        low_w = np.where(f0_act > 390.0, 0.34, 0.52)
        nasal_murmur = (murmur_gate * amp_t)[None, :] * (
            low_w[None, :] * murmur_low + 0.68 * murmur_f0
        )

        # Ultra-clean silky breath air inside upper oral formants (-36 dB)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 1750.0) / 280.0, -40.0, 40.0)))
        h_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        asp = (
            0.014
            * (1.0 - 0.88 * nasal_t[None, :])
            * h_norm
            * high_air
            * noise_asp[:, idx]
        )

        # Lift lush sung vowel body (+4 dB over accompaniment -> ±0.52-0.66 waveform body!)
        vowel_gain = 1.52
        voiced_mag = (vowel_gain * amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(
            vocal_voiced[:, idx], np.hypot(voiced_mag, vowel_gain * nasal_murmur)
        )

    # -----------------------------------------------------------------
    # Mandarin Initial Consonants (Crisp, Balanced, ZERO Waveform Spikes!)
    # Capped cleanly so consonant waveform peaks stay ~0.38-0.55 (below ±0.55-0.68 vowel body)
    # -----------------------------------------------------------------
    vocal_unvoiced = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 1. 星 /x/ (alveolo-palatal fricative [ɕ], 3.2-5.8 kHz, peak 4.4 kHz, 88 ms: 1.400-1.488 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_fric,
        1.400, 1.488, 3200.0, 5850.0, 4400.0, 680.0,
        amp=0.165, attack=0.018, release=0.014, floor_mix=0.18, slope_lo=170.0, slope_hi=220.0,
    )

    # 2. 光 /g/ (unaspirated velar stop burst, 1.7-2.6 kHz, 22 ms: 2.100-2.122 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_asp,
        t_burst=2.100, burst_dur=0.022, fric_dur=0.012,
        f_lo=1650.0, f_hi=2650.0, f_peak=2120.0, peak_bw=360.0,
        burst_amp=0.205, fric_amp=0.038,
        fric_f_lo=1400.0, fric_f_hi=3100.0, fric_f_peak=2100.0, fric_peak_bw=620.0,
        floor_mix=0.22,
    )

    # 3. 照 /zh/ (unaspirated retroflex affricate [tʂ], 2.3-4.0 kHz, 50 ms: 2.800-2.852 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_fric,
        t_burst=2.800, burst_dur=0.018, fric_dur=0.042,
        f_lo=2280.0, f_hi=4050.0, f_peak=3050.0, peak_bw=520.0,
        burst_amp=0.195, fric_amp=0.180,
        fric_f_lo=2300.0, fric_f_hi=4050.0, fric_f_peak=3100.0, fric_peak_bw=540.0,
        floor_mix=0.18,
    )

    # 5. 黑 /h/ (soft breathy velar fricative [x], 1.4-3.2 kHz, peak 2.15 kHz, 85 ms: 4.200-4.285 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        4.200, 4.286, 1380.0, 3250.0, 2150.0, 560.0,
        amp=0.155, attack=0.020, release=0.016, floor_mix=0.22, slope_lo=160.0, slope_hi=210.0,
    )

    # 8. 在 /z/ (unaspirated alveolar affricate [ts], 4.6-7.2 kHz, 55 ms: 6.900-6.955 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_fric,
        t_burst=6.900, burst_dur=0.016, fric_dur=0.045,
        f_lo=4550.0, f_hi=7250.0, f_peak=5850.0, peak_bw=760.0,
        burst_amp=0.175, fric_amp=0.175,
        fric_f_lo=4600.0, fric_f_hi=7250.0, fric_f_peak=5900.0, fric_peak_bw=780.0,
        floor_mix=0.18,
    )

    # 9. 等 /d/ (unaspirated alveolar stop burst [t], 2.8-4.6 kHz, 22 ms: 7.600-7.622 s)
    _paint_stop_release(
        vocal_unvoiced, freqs, times, noise_burst, noise_asp,
        t_burst=7.600, burst_dur=0.022, fric_dur=0.010,
        f_lo=2750.0, f_hi=4650.0, f_peak=3680.0, peak_bw=520.0,
        burst_amp=0.205, fric_amp=0.034,
        fric_f_lo=2400.0, fric_f_hi=4700.0, fric_f_peak=3500.0, fric_peak_bw=760.0,
        floor_mix=0.22,
    )

    # 11. 回 /h/ (soft breathy velar fricative [x], 1.4-3.2 kHz, peak 2.10 kHz, 75 ms: 9.000-9.075 s)
    _paint_fricative(
        vocal_unvoiced, freqs, times, noise_asp,
        9.000, 9.076, 1380.0, 3250.0, 2100.0, 560.0,
        amp=0.150, attack=0.018, release=0.014, floor_mix=0.22, slope_lo=160.0, slope_hi=210.0,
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
    sing_gate: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """
    Mandopop vocal-pocket ducking:
    - Keeps bright piano/strings full in Intro (0-1.35 s), Bridge (5.65-6.15 s), Outro (10.45-12.0 s).
    - During singing (1.40-5.60 s & 6.20-10.40 s):
      * Ducks 200-580 Hz by -11 dB (spotless pYIN melody tracking)
      * Ducks 580-2500 Hz by -14.5 dB (lush commanding vocal formants)
      * Ducks ALL piano/string energy >2.5 kHz by -22 dB (zero high-freq stripes!)
      * Dynamic -7.5 dB harmonic-collision notch around active vocal partials.
    """
    f_col = freqs[:, None]
    pocket_t = np.maximum(v_duck, 0.85 * sing_gate)

    low_mid_zone = _bandpass_profile(freqs, 200.0, 580.0, slope_lo=26.0, slope_hi=75.0)
    formant_zone = _bandpass_profile(freqs, 560.0, 2550.0, slope_lo=80.0, slope_hi=180.0)
    hi_clear_zone = 1.0 / (1.0 + np.exp(-np.clip((freqs - 2450.0) / 180.0, -40.0, 40.0)))

    duck_db = (
        -11.0 * low_mid_zone[:, None] * v_duck[None, :]
        - 14.5 * formant_zone[:, None] * pocket_t[None, :]
        - 22.0 * hi_clear_zone[:, None] * sing_gate[None, :]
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
        notch_band = _bandpass_profile(freqs, 360.0, 3800.0, slope_lo=60.0, slope_hi=200.0)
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
    - Subtle 15 ms felt-hammer attack transient (clean in intro/bridge/outro; muted >1.5 kHz in vocals)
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
        fk = k * f0 * math.sqrt(1.0 + 0.00018 * k * k)
        if fk > 5600.0:
            break
        tau_k = tau_base / (1.0 + 0.48 * k_idx + 0.00065 * fk)
        env_k = atk * (0.14 * np.exp(-dt / (1.55 * tau_k)) + 0.86 * np.exp(-dt / tau_k))
        sigma_k = 12.2 + 0.95 * k
        g_f = np.exp(-0.5 * ((freqs - fk) / sigma_k) ** 2)
        note_mag += (amp * hw) * g_f[:, None] * env_k[None, :]

    # Subtle 15 ms soft felt-hammer attack transient (strictly capped to prevent waveform spikes)
    if hammer_amp > 1e-5:
        h_mask = dt <= 0.030
        if np.any(h_mask):
            dt_h = dt[h_mask]
            env_h = (1.0 - np.exp(-dt_h / 0.004)) * np.exp(-dt_h / 0.010)
            bp_h = _bandpass_profile(freqs, 140.0, 1850.0, slope_lo=50.0, slope_hi=300.0)
            h_spec = bp_h * np.exp(-0.5 * ((freqs - min(1250.0, 2.0 * f0 + 240.0)) / 460.0) ** 2)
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
    - Intro (0.0-1.36 s): broken chords & arpeggios in C -> G -> Am -> F
    - Verses (1.36-10.23 s): warm 88 BPM broken-chord accompaniment (C - G - Am - C - F - G - C)
      with hammer noise muted during singing so vocals remain spotless
    - Mid-breath (5.45-6.14 s): tender F -> G piano turnaround arpeggio
    - Outro (10.23-12.00 s): warm resolving F -> G -> C ballad cadence
    """
    piano = np.zeros((freqs.shape[0], times.shape[0]), dtype=np.float64)
    events = []

    # ---- INTRO (0.000 - 1.364 s, Beats 0-1): Expressive C -> G -> Am -> F broken arpeggios ----
    events.extend([
        (0.000, 48.0, 0.56, 0.96, 0.048),             # C3
        (0.000, 55.0, 0.36, 0.86, 0.036),             # G3
        (0.000, 60.0, 0.46, 0.90, 0.040),             # C4
        (QUARTER_BEAT, 64.0, 0.30, 0.72, 0.032),      # E4
        (HALF_BEAT, 43.0, 0.32, 0.66, 0.038),         # G2
        (HALF_BEAT, 50.0, 0.25, 0.62, 0.032),         # D3
        (HALF_BEAT, 59.0, 0.24, 0.58, 0.030),         # B3
        (3.0 * QUARTER_BEAT, 62.0, 0.22, 0.54, 0.028),# D4
        (BEAT, 45.0, 0.34, 0.70, 0.038),              # A2
        (BEAT, 52.0, 0.28, 0.66, 0.032),              # E3
        (BEAT, 60.0, 0.36, 0.70, 0.036),              # C4
        (BEAT + QUARTER_BEAT, 64.0, 0.25, 0.58, 0.030),# E4
        (BEAT + HALF_BEAT, 41.0, 0.50, 0.82, 0.046),  # F2
        (BEAT + HALF_BEAT, 48.0, 0.46, 0.80, 0.040),  # C3
        (BEAT + HALF_BEAT, 53.0, 0.48, 0.80, 0.040),  # F3
        (BEAT + 3.0 * QUARTER_BEAT, 57.0, 0.32, 0.68, 0.032),  # A3
        (BEAT + 3.0 * QUARTER_BEAT, 65.0, 0.30, 0.66, 0.032),  # F4
    ])

    # ---- VERSE / VOCAL PHRASES (Beats 2-14, tightly on 88 BPM beat grid; hammer=0 during singing!) ----
    beat_chords = [
        (2, [48.0, 52.0, 60.0], [55.0, 60.0], 1.38),   # C (星 E4)
        (3, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),   # G (光 G4)
        (4, [45.0, 52.0, 60.0], [57.0, 60.0], 0.90),   # Am (照 A4)
        (5, [48.0, 55.0, 60.0], [64.0, 60.0], 1.38),   # C (亮 G4)
        (6, [41.0, 53.0, 48.0], [57.0, 65.0], 1.48),   # F (黑 E4)
        (7, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),   # G (夜 D4)
        (9, [48.0, 52.0, 60.0], [55.0, 60.0], 1.40),   # C (我 C4)
        (10, [43.0, 50.0, 59.0], [55.0, 62.0], 0.84),  # G (在 D4)
        (11, [45.0, 52.0, 60.0], [57.0, 60.0], 0.90),  # Am (等 E4)
        (12, [48.0, 55.0, 60.0], [64.0, 60.0], 1.40),  # C (你 G4)
        (13, [41.0, 53.0, 48.0], [57.0, 65.0], 1.50),  # F (回 E4)
        (14, [48.0, 52.0, 60.0], [55.0, 60.0], 1.42),  # C (来 C4)
    ]

    for b_idx, lh_notes, rh_arp, scale_w in beat_chords:
        t_b = b_idx * BEAT
        for n_i, mn in enumerate(lh_notes):
            a_lh = (0.46 if n_i == 0 else (0.38 if n_i == 1 else 0.34)) * scale_w
            events.append((t_b, mn, a_lh, 0.76, 0.0))
        events.append((t_b + HALF_BEAT, rh_arp[0], 0.24 * scale_w, 0.50, 0.0))
        events.append((t_b + 3.0 * QUARTER_BEAT, rh_arp[1], 0.18 * scale_w, 0.42, 0.0))

    # ---- MID-BREATH BRIDGE (Beat 8 = 5.455 - 6.136 s): Tender F -> G piano fill ----
    t8 = 8.0 * BEAT
    events.extend([
        (t8, 41.0, 0.52, 0.78, 0.044),                     # F2
        (t8, 48.0, 0.44, 0.74, 0.038),                     # C3
        (t8, 53.0, 0.48, 0.76, 0.038),                     # F3
        (t8 + QUARTER_BEAT, 65.0, 0.32, 0.64, 0.034),      # F4
        (t8 + HALF_BEAT, 43.0, 0.32, 0.62, 0.036),         # G2
        (t8 + HALF_BEAT, 55.0, 0.27, 0.60, 0.030),         # G3
        (t8 + HALF_BEAT, 59.0, 0.25, 0.58, 0.030),         # B3
        (t8 + 3.0 * QUARTER_BEAT, 62.0, 0.24, 0.52, 0.028),# D4
    ])

    # ---- OUTRO CADENCE (Beats 15-17, 10.227 - 12.000 s): Warm resolving F -> G -> C ----
    t15 = 15.0 * BEAT
    events.extend([
        (t15, 41.0, 0.58, 0.84, 0.042),          # F2
        (t15, 48.0, 0.46, 0.80, 0.036),          # C3
        (t15 + 0.02, 53.0, 0.52, 0.80, 0.036),   # F3
        (t15 + 0.10, 57.0, 0.36, 0.72, 0.032),   # A3
        (t15 + 0.18, 65.0, 0.34, 0.68, 0.032),   # F4
    ])
    t15h = 15.5 * BEAT
    events.extend([
        (t15h, 43.0, 0.36, 0.68, 0.038),         # G2
        (t15h, 50.0, 0.30, 0.66, 0.032),         # D3
        (t15h + 0.03, 55.0, 0.28, 0.64, 0.032),  # G3
        (t15h + 0.11, 59.0, 0.26, 0.60, 0.030),  # B3
        (t15h + 0.20, 62.0, 0.24, 0.58, 0.030),  # D4
    ])
    t16 = 16.0 * BEAT
    events.extend([
        (t16, 48.0, 0.64, 1.45, 0.050),          # C3
        (t16 + 0.02, 52.0, 0.44, 1.36, 0.038),   # E3
        (t16 + 0.04, 55.0, 0.40, 1.36, 0.036),   # G3
        (t16 + 0.08, 60.0, 0.54, 1.32, 0.040),   # C4
        (t16 + 0.16, 64.0, 0.36, 1.24, 0.034),   # E4
        (t16 + 0.24, 67.0, 0.30, 1.20, 0.032),   # G4
        (t16 + 0.34, 72.0, 0.30, 1.12, 0.030),   # C5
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
        (7.0 * BEAT, 8.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),       # G
        (8.0 * BEAT, 8.5 * BEAT, [48.0, 53.0, 57.0, 60.0]),       # F (bridge)
        (8.5 * BEAT, 9.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),       # G (bridge)
        (9.0 * BEAT, 10.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),      # C
        (10.0 * BEAT, 11.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),     # G
        (11.0 * BEAT, 12.0 * BEAT, [48.0, 52.0, 57.0, 60.0]),     # Am
        (12.0 * BEAT, 13.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),     # C
        (13.0 * BEAT, 14.0 * BEAT, [48.0, 53.0, 57.0, 60.0]),     # F
        (14.0 * BEAT, 15.0 * BEAT, [48.0, 55.0, 60.0, 64.0]),     # C
        (15.0 * BEAT, 15.5 * BEAT, [48.0, 53.0, 57.0, 60.0]),     # F (outro)
        (15.5 * BEAT, 16.0 * BEAT, [50.0, 55.0, 59.0, 62.0]),     # G (outro)
        (16.0 * BEAT, 12.000, [48.0, 52.0, 55.0, 60.0, 64.0]),    # C (outro)
    ]

    fc_t = 1360.0 + 240.0 * np.sin(2.0 * math.pi * 0.25 * times)
    mid_swell = 0.28 * np.exp(-0.5 * ((times - 5.88) / 0.28) ** 2)
    outro_swell = 0.34 * (0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.45) / 0.50, 0.0, 1.0)))
    fc_t = fc_t * (1.0 + mid_swell + outro_swell)
    amp_swell = 1.0 + 0.18 * mid_swell + 0.24 * outro_swell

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
        voice_norm = 0.148 / math.sqrt(len(notes) / 4.0)

        for n_i, midi_n in enumerate(notes):
            f0 = _midi_to_hz(midi_n)
            note_w = 1.0 if n_i < 3 else 0.72
            voice_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 7):
                fk = k * f0
                if fk > 4400.0:
                    break
                sigma_k = 13.5 + 1.05 * k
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
    Deep resonant Mandopop ballad bass roots (C2-G1-A1-F1, 44-195 Hz) locked strictly to 88 BPM.
    Reinforces C major tonic & F subdominant cleanly below vocal range without masking formants.
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    bass = np.zeros((n_freqs, n_times), dtype=np.float64)

    bass_prog = [
        (0.000, HALF_BEAT, 36.0, 1.42, 1.72),             # C2 (65.4 Hz) + C3 (130.8 Hz)
        (HALF_BEAT, BEAT, 31.0, 0.68, 0.64),              # G1/G2
        (BEAT, 1.5 * BEAT, 33.0, 0.68, 0.74),             # A1/A2
        (1.5 * BEAT, 2.0 * BEAT, 29.0, 0.80, 1.88),       # F1 (43.7 Hz) + F2 (87.3 Hz)
        (2.0 * BEAT, 3.0 * BEAT, 36.0, 1.46, 1.76),       # C2/C3
        (3.0 * BEAT, 4.0 * BEAT, 31.0, 0.68, 0.66),       # G1/G2
        (4.0 * BEAT, 5.0 * BEAT, 33.0, 0.68, 0.76),       # A1/A2
        (5.0 * BEAT, 6.0 * BEAT, 36.0, 1.46, 1.76),       # C2/C3
        (6.0 * BEAT, 7.0 * BEAT, 29.0, 0.80, 1.92),       # F1/F2
        (7.0 * BEAT, 8.0 * BEAT, 31.0, 0.68, 0.68),       # G1/G2
        (8.0 * BEAT, 8.5 * BEAT, 29.0, 0.80, 1.88),       # F1/F2 (bridge)
        (8.5 * BEAT, 9.0 * BEAT, 31.0, 0.68, 0.66),       # G1/G2
        (9.0 * BEAT, 10.0 * BEAT, 36.0, 1.48, 1.78),      # C2/C3
        (10.0 * BEAT, 11.0 * BEAT, 31.0, 0.68, 0.66),     # G1/G2
        (11.0 * BEAT, 12.0 * BEAT, 33.0, 0.68, 0.76),     # A1/A2
        (12.0 * BEAT, 13.0 * BEAT, 36.0, 1.48, 1.78),     # C2/C3
        (13.0 * BEAT, 14.0 * BEAT, 29.0, 0.80, 1.92),     # F1/F2
        (14.0 * BEAT, 15.0 * BEAT, 36.0, 1.50, 1.80),     # C2/C3
        (15.0 * BEAT, 15.5 * BEAT, 29.0, 0.80, 1.92),     # F1/F2 (outro F)
        (15.5 * BEAT, 16.0 * BEAT, 31.0, 0.68, 0.68),     # G1/G2 (outro G)
        (16.0 * BEAT, 12.000, 36.0, 1.54, 1.82),          # C2/C3 final tonic pedal
    ]

    pulse_env = np.zeros(n_times, dtype=np.float64)
    cutoff_t = np.full(n_times, 235.0, dtype=np.float64)
    for b_idx in range(16):
        ts = b_idx * BEAT
        te = (b_idx + 1) * BEAT
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.00 if (b_idx % 2 == 0) else 0.88
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.005, 0.0, 1.0))
        dec = 0.24 + 0.76 * np.exp(-dt / 0.145)
        pulse_env[idx] = accent * atk * dec
        cutoff_t[idx] = 215.0 + 175.0 * np.exp(-dt / 0.055)

    out_idx = np.where(times >= 16.0 * BEAT)[0]
    if out_idx.size > 0:
        dt_o = times[out_idx] - 16.0 * BEAT
        atk_o = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt_o / 0.018, 0.0, 1.0))
        pulse_env[out_idx] = (0.35 + 0.65 * atk_o) * np.exp(-dt_o / 1.95)
        cutoff_t[out_idx] = 235.0 + 115.0 * np.exp(-dt_o / 0.35)

    sidechain = np.ones(n_times, dtype=np.float64)
    for b_idx in range(0, 17, 2):
        t_k = b_idx * BEAT
        k_idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.12)))[0]
        if k_idx.size == 0:
            continue
        dt_k = times[k_idx] - t_k
        dip = 0.34 * np.exp(-dt_k / 0.036)
        sidechain[k_idx] = np.minimum(sidechain[k_idx], 1.0 - dip)

    cutoff_t = cutoff_t * (1.0 - 0.14 * v_duck)
    level_t = (1.36 - 0.06 * v_duck) * pulse_env * sidechain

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
            if fk > 340.0:
                break
            harm_w = k1_w if k == 1 else (k2_w if k == 2 else (0.32 / (k ** 1.8)))
            lp = 1.0 / (1.0 + np.power(fk / fc_seg, 3.8))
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
    sing_gate: np.ndarray,
) -> np.ndarray:
    """
    Gentle Mandopop ballad heartbeat drums locked strictly to exact 88 BPM:
    - Warm low heartbeat kick (48-135 Hz) on beats 1 & 3 throughout
    - Soft woody rimshot & delicate brush full-strength in Intro (0-1.35 s), Bridge (5.65-6.15 s), Outro (10.45-12.0 s)
    - During singing (1.40-5.60 s & 6.20-10.40 s): ALL percussion energy >2.5 kHz ducked by -24 dB
      (ZERO 4.5-8.0 kHz vertical stripes colliding with Mandarin speech!)
    """
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    kick = np.zeros((n_freqs, n_times), dtype=np.float64)
    rim_wood = np.zeros((n_freqs, n_times), dtype=np.float64)
    rim_air = np.zeros((n_freqs, n_times), dtype=np.float64)
    brush = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 1. Warm heartbeat kick on beats 1 & 3 (strictly < 180 Hz -> spotless vocal pocket!)
    for b_idx in range(0, 17, 2):
        t_k = b_idx * BEAT
        amp_k = 0.64 if b_idx == 16 else 0.98
        idx = np.where((times >= t_k) & (times <= min(12.0, t_k + 0.24)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_k
        f_sweep = 48.0 + 28.0 * np.exp(-dt / 0.032)
        env_sub = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.078)
        sub_patch = amp_k * np.exp(-0.5 * ((f_col - f_sweep[None, :]) / 11.5) ** 2) * env_sub[None, :]
        env_thump = (1.0 - np.exp(-dt / 0.0035)) * np.exp(-dt / 0.020)
        thump_patch = (0.24 * amp_k) * np.exp(-0.5 * ((freqs - 118.0) / 28.0) ** 2)[:, None] * env_thump[None, :]
        kick[:, idx] = np.hypot(kick[:, idx], np.hypot(sub_patch, thump_patch))

    # 2. Soft woody rimshot on beats 2 & 4
    #    Intro/Bridge/Outro: full warm woody cross-stick + delicate high brush
    #    During singing: warm low-wood body pulse (155 Hz + 385 Hz, strictly <500 Hz) locks 88 BPM cleanly;
    #                    ALL energy >2.5 kHz ducked -24 dB!
    rim_sub_f = np.exp(-0.5 * ((freqs - 155.0) / 22.0) ** 2)
    rim_low_f = np.exp(-0.5 * ((freqs - 385.0) / 24.0) ** 2)
    rim_hi_f = np.exp(-0.5 * ((freqs - 1650.0) / 65.0) ** 2)
    rim_air_f = _bandpass_profile(freqs, 4600.0, 7200.0, slope_lo=260.0, slope_hi=260.0)

    for b_idx in range(1, 16, 2):
        t_r = b_idx * BEAT
        idx = np.where((times >= t_r) & (times <= min(12.0, t_r + 0.14)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_r
        atk = 1.0 - np.exp(-dt / 0.0035)
        sg = sing_gate[idx]

        # Clean low woody body locks exact 88 BPM quarter-note pulse with zero vocal formant collision
        env_w = atk * np.exp(-dt / 0.024)
        w_sub = (0.28 * (1.0 - 0.15 * sg))[None, :] * rim_sub_f[:, None]
        w_lo = (0.18 * (1.0 - 0.50 * sg))[None, :] * rim_low_f[:, None]
        w_hi = (0.11 * np.power(10.0, (-20.0 * sg) / 20.0))[None, :] * rim_hi_f[:, None]
        rim_wood[:, idx] = np.hypot(rim_wood[:, idx], (w_sub + w_lo + w_hi) * env_w[None, :])

        # High rimshot brush (>4.6 kHz): ONLY in Intro / Bridge / Outro (completely silent during singing!)
        if not ((1.22 <= t_r <= 5.68) or (6.05 <= t_r <= 10.48)):
            env_a = atk * np.exp(-dt / 0.050)
            air_gain = 0.048 * np.power(10.0, (-28.0 * sg) / 20.0)
            rim_air[:, idx] = np.hypot(
                rim_air[:, idx],
                (air_gain * env_a)[None, :] * rim_air_f[:, None] * noise_drums[:, idx],
            )

    # 3. Delicate 8th-note ballad brush strictly in Intro / Bridge / Outro (completely skipped during singing!)
    br_f = _bandpass_profile(freqs, 5600.0, 7700.0, slope_lo=240.0, slope_hi=220.0)
    for n in range(34):
        t_h = n * HALF_BEAT
        if t_h > 11.45:
            break
        if (1.22 <= t_h <= 5.68) or (6.05 <= t_h <= 10.48):
            continue
        idx = np.where((times >= t_h) & (times <= min(12.0, t_h + 0.085)))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - t_h
        sg = sing_gate[idx]
        accent = 1.00 if (n % 2 == 0) else 0.65
        env_h = (1.0 - np.exp(-dt / 0.005)) * np.exp(-dt / 0.024)
        tuck = 0.036 * np.power(10.0, (-26.0 * sg) / 20.0)
        patch = (accent * env_h * tuck)[None, :] * br_f[:, None] * noise_drums[:, idx]
        brush[:, idx] = np.hypot(brush[:, idx], patch)

    return np.sqrt(
        kick * kick + rim_wood * rim_wood + rim_air * rim_air + brush * brush
    )


def paint_spectrogram(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    Paint 《星光照亮黑夜》 (Starlight Lights the Night) — Round 2
    12.0-second original Mandopop Piano Ballad in C major at 88 BPM directly onto the 2D STFT canvas.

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

    # Deterministic STFT-correlated Rayleigh noise textures (smooth, zero spike artifacts)
    noise_fric = _make_noise_texture(n_freqs, n_times, seed=201, time_passes=1, floor_lift=0.22)
    noise_burst = _make_noise_texture(n_freqs, n_times, seed=211, time_passes=2, floor_lift=0.26)
    noise_asp = _make_noise_texture(n_freqs, n_times, seed=223, time_passes=3, floor_lift=0.30)
    noise_hammer = _make_noise_texture(n_freqs, n_times, seed=233, time_passes=2, floor_lift=0.26)
    noise_drums = _make_noise_texture(n_freqs, n_times, seed=241, time_passes=2, floor_lift=0.26)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=251, time_passes=2, floor_lift=0.30)

    # Smooth vocal phrase window gate (0 in Intro/Bridge/Outro; 1 during singing phrases)
    sing_gate = _singing_gate(times)

    # 1. Lead Mandarin Singing Voice ("星光照亮黑夜，我在等你回来")
    vocal_mag, f0_track, voiced_env = _build_vocal_layers(
        freqs, times, noise_fric, noise_burst, noise_asp
    )

    # Smooth vocal-pocket ducking + full >2.5 kHz clearance during singing
    v_duck = _smooth_envelope(voiced_env, radius_frames=8)
    pocket_carve = _build_vocal_pocket_carve(
        freqs, times, v_duck, sing_gate, f0_track, voiced_env
    )

    # 2. Expressive Acoustic Grand Piano (C - G - Am - F - C - G - C)
    piano_mag = _build_piano_layer(freqs, times, noise_hammer) * pocket_carve

    # 3. Lush Slow-Swell String Ensemble Pad
    strings_mag = _build_strings_layer(freqs, times) * pocket_carve

    # 4. Warm Deep Ballad Bass Roots (C2-G1-A1-F1, locked to 88 BPM)
    bass_mag = _build_bass_layer(freqs, times, v_duck)

    # 5. Heartbeat Kick & Clean Rimshot/Brush (cleared >2.5 kHz during singing!)
    drums_mag = _build_drums_layer(freqs, times, noise_drums, sing_gate)

    # 6. Clean quiet studio room floor (~ -80 dB)
    floor_tilt = 1.0 / (1.0 + (freqs / 2600.0))
    room_floor = 0.00010 * floor_tilt[:, None] * noise_floor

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
