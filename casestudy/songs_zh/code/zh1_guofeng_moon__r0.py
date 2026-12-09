"""Exp 6-ZH Song 1 (Round 0): 《月照山川》 (Moon Over Rivers and Mountains).

12.0-second original Chinese Guofeng Pentatonic Ballad (国风古韵五声抒情)
in D major (D-E-F#-A-B) at 84 BPM (4/4), painted purely onto a 2D STFT
magnitude spectrogram canvas (freqs: 513 bins 0..8 kHz, times: 1501 frames 0..12 s).

Lyrics (10 Mandarin characters):
  Phrase 1 (1.40 - 5.60 s): 明月照山川 (míng yuè zhào shān chuān) -> E4, F#4, A4, B4, F#4
  Phrase 2 (6.20 - 10.40 s): 清风入梦来 (qīng fēng rù mèng lái)   -> A4, B4, A4, F#4, D4
"""
import math
import numpy as np


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _make_noise_texture(
    n_freqs: int,
    n_times: int,
    seed: int,
    time_passes: int = 2,
    floor_lift: float = 0.22,
) -> np.ndarray:
    """Create 2D STFT-correlated Rayleigh magnitude speckle normalized to RMS = 1."""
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
    slope_lo: float = 200.0,
    slope_hi: float = 240.0,
) -> np.ndarray:
    lo = 1.0 / (1.0 + np.exp(-np.clip((freqs - f_lo) / slope_lo, -40.0, 40.0)))
    hi = 1.0 / (1.0 + np.exp(np.clip((freqs - f_hi) / slope_hi, -40.0, 40.0)))
    return lo * hi


def _smooth_gate(
    times: np.ndarray,
    t0: float,
    t1: float,
    attack: float,
    release: float,
) -> np.ndarray:
    env = np.zeros_like(times, dtype=np.float64)
    if t1 <= t0:
        return env
    atk = max(attack, 1e-4)
    rel = max(release, 1e-4)
    u_a = np.clip((times - t0) / atk, 0.0, 1.0)
    u_r = np.clip((t1 - times) / rel, 0.0, 1.0)
    env = (0.5 - 0.5 * np.cos(math.pi * u_a)) * (0.5 - 0.5 * np.cos(math.pi * u_r))
    env[(times < t0) | (times > t1)] = 0.0
    return env


def _smooth_1d(env: np.ndarray, radius_frames: int = 8) -> np.ndarray:
    """Zero-phase boxcar-twice triangular smoothing for 1D control curves."""
    n = env.shape[0]
    out = env.copy()
    w = max(1, radius_frames)
    for _ in range(2):
        pad = np.pad(out, (w, w), mode="edge")
        cs = np.cumsum(np.insert(pad, 0, 0.0))
        out = (cs[2 * w + 1 :] - cs[: -(2 * w + 1)]) / float(2 * w + 1)
    return np.clip(out[:n], 0.0, 1.0)


def _lorentz_resonator(
    f_col: np.ndarray,
    fc: np.ndarray,
    bw: np.ndarray,
    power: float = 0.72,
) -> np.ndarray:
    half_bw = np.maximum(0.5 * bw, 18.0)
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
    attack: float = 0.016,
    release: float = 0.014,
    floor_mix: float = 0.22,
    slope_lo: float = 190.0,
    slope_hi: float = 250.0,
) -> None:
    idx = np.where((times >= t0) & (times <= t1))[0]
    if idx.size == 0:
        return
    t_seg = times[idx]
    dur = max(t1 - t0, 1e-4)
    env_t = _smooth_gate(
        t_seg,
        t0,
        t1,
        min(attack, 0.45 * dur),
        min(release, 0.45 * dur),
    )

    bp = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=slope_lo, slope_hi=slope_hi)
    pk = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
    spec_f = bp * (floor_mix + (1.0 - floor_mix) * pk)
    sp_max = float(np.max(spec_f))
    if sp_max > 1e-8:
        spec_f = spec_f / sp_max

    patch = amp * spec_f[:, None] * env_t[None, :] * noise_tex[:, idx]
    canvas[:, idx] = np.hypot(canvas[:, idx], patch)


def _paint_affricate(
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
    floor_mix: float = 0.20,
) -> None:
    """Paint a Mandarin affricate: crisp stop release burst + sustained frication/aspiration."""
    t_b_end = t_burst + burst_dur
    idx_b = np.where((times >= t_burst) & (times <= t_b_end))[0]
    if idx_b.size > 0:
        t_seg = times[idx_b]
        env_b = _smooth_gate(
            t_seg,
            t_burst,
            t_b_end,
            min(0.005, 0.30 * burst_dur),
            min(0.010, 0.50 * burst_dur),
        )
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=190.0, slope_hi=250.0)
        pk = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp * (0.32 + 0.68 * pk)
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
            f_lo,
            f_hi,
            f_peak,
            peak_bw,
            amp=fric_amp,
            attack=min(0.009, 0.25 * fric_dur),
            release=min(0.016, 0.35 * fric_dur),
            floor_mix=floor_mix,
            slope_lo=190.0,
            slope_hi=250.0,
        )


def _kf(
    t: float,
    midi: float,
    amp: float,
    f1: float,
    f2: float,
    f3: float,
    f4: float = 3650.0,
    b1: float = 75.0,
    b2: float = 100.0,
    b3: float = 125.0,
    a2: float = 0.78,
    a3: float = 0.34,
    a4: float = 0.06,
    vib: float = 0.0,
    nasal: float = 0.0,
    fzero: float = 1350.0,
    murmur_f: float = 260.0,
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


def _apply_vocal_reverb(
    vocal_dry: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Keep Mandarin diction ultra-clean during singing; bloom softly into hall tail after 10.35 s."""
    n_freqs, n_times = vocal_dry.shape
    dt = float(times[1] - times[0]) if n_times > 1 else 0.008

    tau_f = 0.14 + 0.38 / (1.0 + np.power(freqs / 1500.0, 1.8))
    alpha_f = np.exp(-dt / tau_f)
    in_gain = 1.0 - alpha_f

    dry_pow = vocal_dry * vocal_dry
    rev_pow = np.zeros_like(dry_pow)
    state = np.zeros(n_freqs, dtype=np.float64)
    for ti in range(n_times):
        state = alpha_f * state + in_gain * dry_pow[:, ti]
        rev_pow[:, ti] = state

    if n_freqs >= 3:
        diff_p = rev_pow.copy()
        diff_p[1:-1, :] = 0.20 * rev_pow[:-2, :] + 0.60 * rev_pow[1:-1, :] + 0.20 * rev_pow[2:, :]
        rev_pow = diff_p

    # Subtle room sheen during phrases (-37 dB), lyrical tail blooming after final "来" (10.35 -> 11.55 s)
    bloom = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.34) / 0.20, 0.0, 1.0))
    fade_out = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.65 - times) / 0.32, 0.0, 1.0))
    wet_t = 0.014 + 0.22 * bloom * fade_out
    hp_rev = 1.0 / (1.0 + np.power(220.0 / np.maximum(freqs, 1.0), 3.0))

    rev_mag = np.sqrt(np.maximum(rev_pow, 0.0)) * (wet_t[None, :] * hp_rev[:, None])
    return np.hypot(vocal_dry, rev_mag)


def _build_mandarin_vocal(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_fric: np.ndarray,
    noise_burst: np.ndarray,
    noise_breath: np.ndarray,
) -> tuple:
    """Paint expressive, intelligible Mandarin Guofeng vocals: '明月照山川，清风入梦来'."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    tracks = np.zeros((16, n_times), dtype=np.float64)
    active = np.zeros(n_times, dtype=bool)

    # 10 Mandarin syllables across 2 phrases (0.84 s per syllable):
    # Phrase 1 (1.40 - 5.60 s): 明(E4=64) 月(F#4=66) 照(A4=69) 山(B4=71) 川(F#4=66)
    # Phrase 2 (6.20 - 10.40 s): 清(A4=69) 风(B4=71) 入(A4=69) 梦(F#4=66) 来(D4=62)
    islands = [
        # --- PHRASE 1 ---
        # 1. 明 (míng, Tone 2, 1.40-2.24 s, MIDI 64 = E4 = 329.63 Hz)
        # /m/ nasal murmur (250 Hz + antiformant) -> bright /i/ (300, 2250, 2950) -> /ŋ/ coda (280, 1800 atten)
        [
            _kf(1.400, 63.55, 0.00, 265, 1180, 2400, f4=3500, b1=90, b2=130, a2=0.18, a3=0.10, a4=0.02, vib=0.0, nasal=0.98, fzero=1200.0, murmur_f=250.0),
            _kf(1.425, 63.58, 0.72, 265, 1180, 2400, f4=3500, b1=90, b2=130, a2=0.18, a3=0.10, a4=0.02, vib=0.0, nasal=0.98, fzero=1200.0, murmur_f=250.0),
            _kf(1.520, 63.75, 0.74, 270, 1250, 2450, f4=3520, b1=90, b2=130, a2=0.20, a3=0.12, a4=0.02, vib=0.0, nasal=0.96, fzero=1200.0, murmur_f=250.0),
            # Rapid bilabial release into bright /i/; Tone-2 rising smoothly to exact 64.00
            _kf(1.560, 63.88, 0.94, 300, 2240, 2940, f4=3880, b1=72, b2=95, b3=120, a2=0.94, a3=0.46, a4=0.07, vib=0.0, nasal=0.0),
            _kf(1.640, 64.00, 0.98, 300, 2255, 2955, f4=3900, b1=70, b2=92, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=0.0, nasal=0.0),
            _kf(1.780, 64.00, 0.98, 300, 2255, 2955, f4=3900, b1=70, b2=92, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=17.0, nasal=0.0),
            _kf(1.960, 64.00, 0.93, 295, 2180, 2900, f4=3860, b1=72, b2=98, b3=122, a2=0.86, a3=0.42, a4=0.06, vib=16.0, nasal=0.15, fzero=2050.0),
            # Velar nasal /ŋ/ coda (F1=280, F2=1800 attenuated)
            _kf(2.015, 64.00, 0.72, 280, 1800, 2650, f4=3650, b1=88, b2=135, a2=0.26, a3=0.10, a4=0.02, vib=4.0, nasal=0.94, fzero=2150.0, murmur_f=275.0),
            _kf(2.175, 64.00, 0.62, 280, 1790, 2640, f4=3640, b1=88, b2=135, a2=0.24, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=275.0),
            _kf(2.222, 64.00, 0.00, 280, 1780, 2620, f4=3620, b1=90, b2=135, a2=0.20, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=275.0),
        ],
        # 2. 月 (yuè, Tone 4, 2.24-3.08 s, MIDI 66 = F#4 = 369.99 Hz)
        # Rounded palatal glide /y/ (290, 2050, 2420) -> open mid /ɛ/ (560, 1820, 2550) + subtle Tone-4 falling tail
        [
            _kf(2.240, 66.12, 0.00, 290, 2055, 2420, f4=3560, b1=72, b2=95, b3=115, a2=0.88, a3=0.40, a4=0.05, vib=0.0),
            _kf(2.275, 66.08, 0.88, 290, 2055, 2420, f4=3560, b1=72, b2=95, b3=115, a2=0.90, a3=0.42, a4=0.05, vib=0.0),
            _kf(2.395, 66.00, 0.92, 295, 2040, 2425, f4=3580, b1=72, b2=95, b3=115, a2=0.90, a3=0.42, a4=0.05, vib=0.0),
            # Smooth glide /y/ -> /ɛ/ (F1 climbs 290 -> 565, F2 settles 2050 -> 1820, F3 opens 2420 -> 2550)
            _kf(2.500, 66.00, 0.98, 560, 1825, 2550, f4=3720, b1=82, b2=98, b3=122, a2=0.86, a3=0.38, a4=0.06, vib=0.0),
            _kf(2.650, 66.00, 0.98, 565, 1820, 2555, f4=3720, b1=82, b2=98, b3=122, a2=0.86, a3=0.38, a4=0.06, vib=17.0),
            _kf(2.860, 66.00, 0.90, 565, 1820, 2550, f4=3720, b1=82, b2=98, b3=122, a2=0.84, a3=0.36, a4=0.06, vib=14.0),
            # Subtle Tone-4 falling tail (-0.50 semitone in final 20%) cleanly before /zh/ closure
            _kf(2.975, 65.65, 0.64, 540, 1790, 2520, f4=3680, b1=84, b2=102, b3=125, a2=0.74, a3=0.30, a4=0.05, vib=0.0),
            _kf(3.040, 65.50, 0.00, 510, 1760, 2500, f4=3650, b1=85, b2=105, b3=125, a2=0.60, a3=0.22, a4=0.04, vib=0.0),
        ],
        # 3. 照 (zhào, Tone 4, 3.08-3.92 s, MIDI 69 = A4 = 440.00 Hz)
        # 30 ms closure (3.04-3.08) + crisp retroflex /zh/ (3.08-3.145) -> /a/ (780,1220,2550) -> /u/ (360,780,2400) + Tone-4 tail
        [
            _kf(3.142, 69.12, 0.00, 640, 1340, 2120, f4=3560, b1=88, b2=105, b3=125, a2=0.80, a3=0.36, a4=0.05, vib=0.0),
            _kf(3.175, 69.05, 0.94, 780, 1230, 2520, f4=3650, b1=86, b2=102, b3=125, a2=0.86, a3=0.36, a4=0.06, vib=0.0),
            _kf(3.260, 69.00, 1.00, 785, 1220, 2555, f4=3660, b1=86, b2=100, b3=125, a2=0.88, a3=0.36, a4=0.06, vib=0.0),
            _kf(3.480, 69.00, 1.00, 780, 1220, 2550, f4=3660, b1=86, b2=100, b3=125, a2=0.88, a3=0.36, a4=0.06, vib=16.0),
            # Smooth diphthong glide /a/ -> /o/ -> /u/
            _kf(3.620, 69.00, 0.94, 540, 960, 2450, f4=3560, b1=82, b2=102, b3=130, a2=0.82, a3=0.22, a4=0.04, vib=14.0),
            _kf(3.740, 69.00, 0.86, 365, 785, 2400, f4=3480, b1=76, b2=104, b3=135, a2=0.76, a3=0.11, a4=0.02, vib=6.0),
            # Subtle Tone-4 falling tail cleanly ending before /sh/ at 3.91 s
            _kf(3.845, 68.62, 0.56, 355, 770, 2380, f4=3450, b1=76, b2=105, b3=135, a2=0.66, a3=0.09, a4=0.02, vib=0.0),
            _kf(3.895, 68.48, 0.00, 350, 765, 2370, f4=3440, b1=78, b2=105, b3=135, a2=0.55, a3=0.08, a4=0.02, vib=0.0),
        ],
        # 4. 山 (shān, Tone 1, 3.92-4.76 s, MIDI 71 = B4 = 493.88 Hz)
        # Retroflex /sh/ (3.915-4.015, 95 ms) -> steady open /a/ (780, 1280, 2580) -> soft /n/ (290, 1600)
        [
            _kf(4.012, 71.00, 0.00, 680, 1340, 2150, f4=3600, b1=88, b2=105, b3=125, a2=0.82, a3=0.36, a4=0.05, vib=0.0),
            _kf(4.048, 71.00, 0.96, 780, 1285, 2560, f4=3680, b1=86, b2=102, b3=125, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(4.180, 71.00, 1.00, 785, 1285, 2580, f4=3700, b1=86, b2=102, b3=125, a2=0.90, a3=0.38, a4=0.06, vib=0.0),
            _kf(4.320, 71.00, 1.00, 780, 1285, 2580, f4=3700, b1=86, b2=102, b3=125, a2=0.90, a3=0.38, a4=0.06, vib=18.0),
            _kf(4.475, 71.00, 0.92, 740, 1340, 2560, f4=3680, b1=86, b2=104, b3=125, a2=0.84, a3=0.34, a4=0.05, vib=14.0, nasal=0.14, fzero=1450.0),
            # Alveolar nasal /n/ coda (F1=290, F2=1600 soft) -> clean silence before /ch/ closure
            _kf(4.530, 71.00, 0.68, 290, 1600, 2520, f4=3600, b1=90, b2=135, a2=0.28, a3=0.14, a4=0.02, vib=0.0, nasal=0.94, fzero=1450.0, murmur_f=290.0),
            _kf(4.680, 71.00, 0.56, 290, 1600, 2520, f4=3600, b1=90, b2=135, a2=0.26, a3=0.12, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=290.0),
            _kf(4.715, 71.00, 0.00, 290, 1590, 2500, f4=3580, b1=92, b2=135, a2=0.22, a3=0.10, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=290.0),
        ],
        # 5. 川 (chuān, Tone 1, 4.76-5.60 s, MIDI 66 = F#4 = 369.99 Hz)
        # Closure (4.715-4.760) + aspirated /ch/ (4.760-4.875) -> triphthong /u/ (340,780) -> /a/ (760,1280) -> /n/ coda
        [
            _kf(4.870, 66.00, 0.00, 340, 780, 2320, f4=3460, b1=74, b2=98, b3=130, a2=0.80, a3=0.12, a4=0.02, vib=0.0),
            _kf(4.900, 66.00, 0.90, 340, 780, 2320, f4=3460, b1=74, b2=98, b3=130, a2=0.84, a3=0.12, a4=0.02, vib=0.0),
            _kf(5.020, 66.00, 0.94, 345, 790, 2340, f4=3480, b1=74, b2=98, b3=130, a2=0.84, a3=0.14, a4=0.02, vib=0.0),
            # Smooth triphthong opening /u/ -> /a/
            _kf(5.135, 66.00, 0.98, 760, 1280, 2560, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(5.260, 66.00, 0.98, 765, 1285, 2575, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=17.0),
            _kf(5.365, 66.00, 0.90, 730, 1340, 2560, f4=3660, b1=84, b2=104, b3=125, a2=0.82, a3=0.34, a4=0.05, vib=14.0, nasal=0.15, fzero=1450.0),
            # Alveolar /n/ coda resolving Phrase 1 cleanly at 5.60 s
            _kf(5.420, 66.00, 0.68, 295, 1600, 2520, f4=3600, b1=88, b2=135, a2=0.28, a3=0.14, a4=0.02, vib=0.0, nasal=0.94, fzero=1450.0, murmur_f=285.0),
            _kf(5.555, 66.00, 0.44, 295, 1590, 2510, f4=3580, b1=90, b2=135, a2=0.25, a3=0.12, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=285.0),
            _kf(5.600, 66.00, 0.00, 295, 1580, 2500, f4=3560, b1=90, b2=135, a2=0.20, a3=0.10, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=285.0),
        ],

        # --- PHRASE 2 ---
        # 6. 清 (qīng, Tone 1, 6.20-7.04 s, MIDI 69 = A4 = 440.00 Hz)
        # Aspirated palatal affricate /q/ (6.20-6.315, 3.4-6.2 kHz pk 4.5k) -> crisp /i/ (290, 2280, 3000) -> /ŋ/ coda
        [
            _kf(6.310, 69.00, 0.00, 290, 2280, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.96, a3=0.48, a4=0.07, vib=0.0),
            _kf(6.345, 69.00, 0.96, 290, 2280, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=0.0),
            _kf(6.510, 69.00, 1.00, 290, 2280, 3000, f4=3940, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=17.0),
            _kf(6.730, 69.00, 0.94, 290, 2220, 2950, f4=3900, b1=72, b2=96, b3=122, a2=0.88, a3=0.44, a4=0.06, vib=15.0, nasal=0.14, fzero=2100.0),
            # Velar nasal /ŋ/ coda
            _kf(6.790, 69.00, 0.70, 280, 1800, 2650, f4=3650, b1=88, b2=135, a2=0.25, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=2150.0, murmur_f=280.0),
            _kf(6.985, 69.00, 0.56, 280, 1790, 2640, f4=3640, b1=88, b2=135, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=280.0),
            _kf(7.028, 69.00, 0.00, 280, 1780, 2620, f4=3620, b1=90, b2=135, a2=0.18, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=280.0),
        ],
        # 7. 风 (fēng, Tone 1, 7.04-7.88 s, MIDI 71 = B4 = 493.88 Hz)
        # Labiodental /f/ (7.035-7.140, diffuse 1.6-7.2 kHz) -> mid-back /ɤ/ (480, 1150, 2550) -> /ŋ/ coda
        [
            _kf(7.135, 71.00, 0.00, 480, 1150, 2550, f4=3640, b1=76, b2=98, b3=126, a2=0.86, a3=0.26, a4=0.04, vib=0.0),
            _kf(7.170, 71.00, 0.96, 480, 1150, 2550, f4=3640, b1=76, b2=98, b3=126, a2=0.88, a3=0.26, a4=0.04, vib=0.0),
            _kf(7.320, 71.00, 1.00, 480, 1145, 2550, f4=3640, b1=76, b2=98, b3=126, a2=0.88, a3=0.26, a4=0.04, vib=17.0),
            _kf(7.570, 71.00, 0.93, 470, 1120, 2530, f4=3620, b1=78, b2=102, b3=128, a2=0.82, a3=0.24, a4=0.04, vib=14.0, nasal=0.14, fzero=1750.0),
            # Velar nasal /ŋ/ coda
            _kf(7.625, 71.00, 0.68, 310, 1040, 2450, f4=3560, b1=90, b2=130, a2=0.26, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1800.0, murmur_f=280.0),
            _kf(7.825, 71.00, 0.56, 305, 1020, 2440, f4=3550, b1=90, b2=130, a2=0.24, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=280.0),
            _kf(7.865, 71.00, 0.00, 305, 1010, 2430, f4=3540, b1=92, b2=130, a2=0.20, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=280.0),
        ],
        # 8. 入 (rù, Tone 4, 7.88-8.72 s, MIDI 69 = A4 = 440.00 Hz)
        # Voiced retroflex /r/ (F1=360, F2=1350, low F3=1680 + soft 2.2-3.8 kHz fric) -> tight /u/ (320, 720, 2350) + Tone-4 release
        [
            _kf(7.880, 69.12, 0.00, 360, 1350, 1680, f4=3420, b1=76, b2=98, b3=105, a2=0.78, a3=0.62, a4=0.04, vib=0.0),
            _kf(7.912, 69.08, 0.84, 360, 1350, 1680, f4=3420, b1=76, b2=98, b3=105, a2=0.80, a3=0.64, a4=0.04, vib=0.0),
            _kf(8.010, 69.00, 0.86, 355, 1340, 1690, f4=3420, b1=76, b2=98, b3=105, a2=0.78, a3=0.62, a4=0.04, vib=0.0),
            # Dramatic retroflex -> high rounded /u/ glide (F2 drops 1350 -> 720, F3 rises 1680 -> 2350 and attenuates strongly!)
            _kf(8.105, 69.00, 0.96, 320, 725, 2350, f4=3450, b1=74, b2=102, b3=140, a2=0.82, a3=0.08, a4=0.02, vib=0.0),
            _kf(8.260, 69.00, 0.96, 320, 720, 2350, f4=3450, b1=74, b2=102, b3=140, a2=0.82, a3=0.08, a4=0.02, vib=16.0),
            _kf(8.510, 69.00, 0.90, 320, 720, 2350, f4=3450, b1=74, b2=102, b3=140, a2=0.80, a3=0.08, a4=0.02, vib=12.0),
            # Subtle Tone-4 falling release into 梦
            _kf(8.645, 68.58, 0.58, 315, 730, 2340, f4=3440, b1=76, b2=104, b3=140, a2=0.68, a3=0.07, a4=0.02, vib=0.0),
            _kf(8.705, 68.48, 0.00, 310, 740, 2330, f4=3430, b1=78, b2=105, b3=140, a2=0.55, a3=0.06, a4=0.02, vib=0.0),
        ],
        # 9. 梦 (mèng, Tone 4, 8.72-9.56 s, MIDI 66 = F#4 = 369.99 Hz)
        # Warm /m/ murmur (250 Hz, 75 ms) -> /ɤ/ (470, 1140, 2550) -> /ŋ/ coda + subtle Tone-4 fall at tail
        [
            _kf(8.720, 66.08, 0.00, 260, 1140, 2380, f4=3480, b1=88, b2=130, a2=0.18, a3=0.09, a4=0.02, vib=0.0, nasal=0.98, fzero=1180.0, murmur_f=250.0),
            _kf(8.742, 66.05, 0.76, 260, 1140, 2380, f4=3480, b1=88, b2=130, a2=0.18, a3=0.09, a4=0.02, vib=0.0, nasal=0.98, fzero=1180.0, murmur_f=250.0),
            _kf(8.805, 66.00, 0.78, 265, 1140, 2400, f4=3490, b1=88, b2=130, a2=0.20, a3=0.10, a4=0.02, vib=0.0, nasal=0.96, fzero=1180.0, murmur_f=250.0),
            # Bilabial release into /ɤ/ (470, 1140, 2550)
            _kf(8.842, 66.00, 0.96, 470, 1140, 2550, f4=3620, b1=76, b2=98, b3=126, a2=0.88, a3=0.25, a4=0.04, vib=0.0, nasal=0.0),
            _kf(9.000, 66.00, 0.98, 470, 1140, 2550, f4=3620, b1=76, b2=98, b3=126, a2=0.88, a3=0.25, a4=0.04, vib=16.0, nasal=0.0),
            _kf(9.235, 66.00, 0.92, 460, 1110, 2520, f4=3600, b1=78, b2=102, b3=128, a2=0.82, a3=0.22, a4=0.04, vib=12.0, nasal=0.15, fzero=1750.0),
            # Velar nasal /ŋ/ coda + subtle Tone-4 fall at tail
            _kf(9.295, 66.00, 0.70, 295, 1040, 2450, f4=3550, b1=88, b2=130, a2=0.25, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1800.0, murmur_f=270.0),
            _kf(9.455, 65.65, 0.56, 290, 1020, 2430, f4=3540, b1=90, b2=132, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=270.0),
            _kf(9.540, 65.50, 0.00, 290, 1010, 2420, f4=3520, b1=90, b2=132, a2=0.18, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=270.0),
        ],
        # 10. 来 (lái, Tone 2, 9.56-10.40 s, MIDI 62 = D4 = 293.66 Hz)
        # Clean voiced lateral /l/ (340, 1150, 2680, 70 ms) -> wide /a/ (780, 1320) -> luminous /i/ (330, 2180, 2900)
        # Gentle Tone-2 rising approach reaching tonic 62.00 with warm lyrical vibrato cadence!
        [
            _kf(9.560, 61.55, 0.00, 340, 1150, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.72, a3=0.14, a4=0.03, vib=0.0),
            _kf(9.585, 61.60, 0.78, 340, 1150, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.74, a3=0.14, a4=0.03, vib=0.0),
            _kf(9.635, 61.72, 0.80, 345, 1160, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.74, a3=0.15, a4=0.03, vib=0.0),
            # Lateral release into wide luminous /a/ -> Tone 2 rises smoothly to tonic D4 (62.00)
            _kf(9.685, 61.88, 0.96, 780, 1320, 2560, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(9.780, 62.00, 1.00, 785, 1325, 2580, f4=3680, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=0.0),
            _kf(9.950, 62.00, 0.98, 775, 1345, 2590, f4=3700, b1=84, b2=100, b3=124, a2=0.88, a3=0.38, a4=0.06, vib=20.0),
            # Clear upward diphthong glide /a/ -> /i/ (F1: 780->330, F2: 1320->2180, F3: 2580->2900)
            _kf(10.115, 62.00, 0.92, 520, 1820, 2760, f4=3820, b1=78, b2=98, b3=122, a2=0.86, a3=0.42, a4=0.07, vib=22.0),
            _kf(10.250, 62.00, 0.84, 330, 2180, 2900, f4=3900, b1=72, b2=95, b3=120, a2=0.88, a3=0.44, a4=0.07, vib=22.0),
            _kf(10.355, 62.00, 0.52, 330, 2170, 2890, f4=3890, b1=74, b2=98, b3=122, a2=0.78, a3=0.38, a4=0.06, vib=14.0),
            _kf(10.410, 62.00, 0.00, 330, 2140, 2870, f4=3870, b1=76, b2=100, b3=124, a2=0.65, a3=0.30, a4=0.05, vib=0.0),
        ],
    ]

    for island in islands:
        for i in range(len(island) - 1):
            kf0 = island[i]
            kf1 = island[i + 1]
            t0, t1 = kf0[0], kf1[0]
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

    # Silky vocal spectral rolloff (>3.7 kHz) so vowels never buzz in high frequencies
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

        # Lyrical 5.2 Hz Guofeng vibrato
        vib_phase = np.sin(2.0 * math.pi * 5.2 * t_act)
        vib_semi = (vib_t / 100.0) * vib_phase
        f0_act = 440.0 * np.power(2.0, (midi_t - 69.0 + vib_semi) / 12.0)
        f0_track[idx] = f0_act
        voiced_env[idx] = np.clip(amp_t / 0.65, 0.0, 1.0)

        amp_mod = 1.0 + 0.030 * (vib_t / 20.0) * vib_phase

        # Sharp Lorentzian vocal-tract formants (60-125 Hz bandwidths for high peak-to-valley contrast)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.74)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.74)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.74)
        l4 = _lorentz_resonator(f_col, f4_t, np.full_like(b3_t, 200.0), power=0.68)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4

        # Warm sub-F1 glottal fundamental support (keeps F0 clear on open /a/ without filling F1-F2 valley)
        chest_shelf = 0.34 / (1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 50.0, 260.0), 4.2))
        h_vt = (h_vt + chest_shelf) * glottal_lp

        # Deep nasal antiformant notch (-17 dB) + upper damping during /m, n, ŋ/
        notch = 1.0 - 0.86 * nasal_t[None, :] * np.exp(
            -0.5 * ((f_col - fzero_t[None, :]) / 460.0) ** 2
        )
        nasal_lp = 1.0 - 0.68 * nasal_t[None, :] * (
            1.0 / (1.0 + np.exp(-np.clip((f_col - 1100.0) / 220.0, -40.0, 40.0)))
        )
        h_vt = h_vt * notch * nasal_lp

        # Discrete glottal harmonic comb at k * F0(t) with clean F0, 2*F0, 3*F0 reinforcement for pYIN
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

        # Clean F0 + 2*F0 + 3*F0 reinforcement so pYIN tracks every Mandarin note accurately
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

        # Warm nasal murmur band (~250-290 Hz) + strong F0 murmur during /m, n, ŋ/
        murmur_gate = np.clip((nasal_t - 0.25) / 0.55, 0.0, 1.0)
        murmur_low = np.exp(-0.5 * ((f_col - murmur_f_t[None, :]) / 46.0) ** 2)
        murmur_f0 = np.exp(-0.5 * ((f_col - f0_act[None, :]) / 16.0) ** 2)
        # Keep F0 dominant over 250 Hz when F0 > 380 Hz so pYIN stays strictly on target melody note
        low_w = np.where(f0_act > 390.0, 0.34, 0.52)
        nasal_murmur = (murmur_gate * amp_t)[None, :] * (
            low_w[None, :] * murmur_low + 0.68 * murmur_f0
        )

        # Ultra-clean silky breath air inside upper oral formants (-36 dB)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 1750.0) / 280.0, -40.0, 40.0)))
        h_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        asp = (
            0.015
            * (1.0 - 0.88 * nasal_t[None, :])
            * h_norm
            * high_air
            * noise_breath[:, idx]
        )

        voiced_mag = (amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(voiced_mag, nasal_murmur)

    # Unvoiced / voiced-fricative Mandarin initial consonants
    vocal_cons = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 3. 照 /zh/ (3.080 - 3.148 s): brief 35 ms closure before 3.08 -> crisp retroflex burst + 45 ms frication
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=3.082,
        burst_dur=0.018,
        fric_dur=0.048,
        f_lo=2280.0,
        f_hi=4120.0,
        f_peak=3100.0,
        peak_bw=560.0,
        burst_amp=0.225,
        fric_amp=0.195,
        floor_mix=0.22,
    )

    # 4. 山 /sh/ (3.916 - 4.016 s, 95-100 ms): crisp retroflex fricative (2.2-4.2 kHz, peak 3.0 kHz)
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_fric,
        3.916,
        4.016,
        f_lo=2180.0,
        f_hi=4250.0,
        f_peak=3000.0,
        peak_bw=560.0,
        amp=0.235,
        attack=0.020,
        release=0.014,
        floor_mix=0.20,
        slope_lo=180.0,
        slope_hi=230.0,
    )

    # 5. 川 /ch/ (4.760 - 4.876 s): 45 ms closure (4.715-4.760) + strongly aspirated retroflex affricate (95 ms)
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=4.760,
        burst_dur=0.022,
        fric_dur=0.098,
        f_lo=2180.0,
        f_hi=4450.0,
        f_peak=3050.0,
        peak_bw=640.0,
        burst_amp=0.260,
        fric_amp=0.235,
        floor_mix=0.24,
    )
    # Rounded aspiration shadow transitioning from /ch/ into /u/
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_breath,
        4.815,
        4.880,
        f_lo=900.0,
        f_hi=2400.0,
        f_peak=1450.0,
        peak_bw=620.0,
        amp=0.068,
        attack=0.014,
        release=0.014,
        floor_mix=0.35,
    )

    # 6. 清 /q/ (6.200 - 6.316 s): brief closure + crisp aspirated alveolo-palatal affricate (3.4-6.2 kHz, peak 4.5 kHz)
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=6.200,
        burst_dur=0.020,
        fric_dur=0.098,
        f_lo=3380.0,
        f_hi=6250.0,
        f_peak=4500.0,
        peak_bw=820.0,
        burst_amp=0.255,
        fric_amp=0.230,
        floor_mix=0.22,
    )
    # Palatal aspiration bridge into /i/
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_breath,
        6.250,
        6.318,
        f_lo=2150.0,
        f_hi=3600.0,
        f_peak=2650.0,
        peak_bw=550.0,
        amp=0.065,
        attack=0.012,
        release=0.012,
        floor_mix=0.30,
    )

    # 7. 风 /f/ (7.038 - 7.138 s, 95-100 ms): clear diffuse broadband labiodental fricative (1.6-7.2 kHz)
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_fric,
        7.038,
        7.138,
        f_lo=1580.0,
        f_hi=7250.0,
        f_peak=4150.0,
        peak_bw=1950.0,
        amp=0.148,
        attack=0.018,
        release=0.014,
        floor_mix=0.64,
        slope_lo=240.0,
        slope_hi=300.0,
    )

    # 8. 入 /r/ (7.888 - 8.015 s): soft voiced retroflex frication (2.2-3.8 kHz) layered over F3=1680 Hz voicing
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_fric,
        7.888,
        8.015,
        f_lo=2180.0,
        f_hi=3820.0,
        f_peak=2920.0,
        peak_bw=560.0,
        amp=0.118,
        attack=0.018,
        release=0.020,
        floor_mix=0.24,
        slope_lo=180.0,
        slope_hi=220.0,
    )

    vocal_dry = np.hypot(vocal_voiced, vocal_cons)
    vocal_wet = _apply_vocal_reverb(vocal_dry, freqs, times)
    return vocal_wet, f0_track, voiced_env


def _paint_guzheng_note(
    canvas_pow: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    noise_pluck: np.ndarray,
    t_on: float,
    midi_n: float,
    amp: float,
    tau0: float,
    pluck_beta: float = 0.165,
    transient_scale: float = 1.0,
    is_harmonic: bool = False,
) -> None:
    """Paint one authentic Guzheng pluck with 18 ms nail transient and decaying string harmonics."""
    t_end = min(float(times[-1]), t_on + 5.2 * tau0 + 0.04)
    t0_i = int(np.searchsorted(times, t_on - 0.024, side="left"))
    t1_i = int(np.searchsorted(times, t_end, side="right"))
    if t0_i >= t1_i:
        return

    f0 = _midi_to_hz(midi_n)
    t_sub = times[t0_i:t1_i]
    dt = t_sub - t_on
    dt_pos = np.maximum(dt, 0.0)

    rise = 0.007 if not is_harmonic else 0.011
    attack = 0.5 * (1.0 + np.tanh(dt / rise))

    if is_harmonic:
        f0_t = np.full(t_sub.shape, f0, dtype=np.float64)
        n_harm = 3
        weights = [1.0, 0.24, 0.06]
    else:
        # Subtle initial string tension deflection (+10 cents settling over 38 ms)
        f0_t = f0 * np.power(2.0, (10.0 * np.exp(-dt_pos / 0.038)) / 1200.0)
        n_harm = 11
        raw = [
            (0.25 + 0.75 * abs(math.sin(math.pi * k * pluck_beta))) / (k ** 1.22)
            for k in range(1, n_harm + 1)
        ]
        w_max = max(raw)
        weights = [w / w_max for w in raw]

    max_freq = min(float(freqs[-1]) - 120.0, 6800.0)
    for idx_h in range(n_harm):
        k = idx_h + 1
        inharm = math.sqrt(1.0 + 0.00011 * k * k)
        fk = k * f0_t * inharm
        fk_min = float(np.min(fk))
        if fk_min > max_freq:
            break

        f_ref = k * f0
        body_eq = (
            1.0
            + 0.22 * math.exp(-0.5 * ((f_ref - 360.0) / 170.0) ** 2)
            + 0.24 * math.exp(-0.5 * ((f_ref - 1400.0) / 560.0) ** 2)
        ) / (1.0 + (f_ref / 4800.0) ** 3)

        tau_k = tau0 / (1.0 + 0.36 * (k - 1) + 0.065 * (k - 1) ** 2)
        env_k = amp * weights[idx_h] * body_eq * attack * np.exp(-dt_pos / tau_k)

        sigma_k = min(17.5, 13.0 + 0.34 * (k - 1))
        margin = 4.8 * sigma_k
        f_lo = int(np.searchsorted(freqs, fk_min - margin, side="left"))
        f_hi = int(np.searchsorted(freqs, float(np.max(fk)) + margin, side="right"))
        if f_lo >= f_hi:
            continue

        f_sub = freqs[f_lo:f_hi, None]
        ridge = env_k[None, :] * np.exp(-0.5 * ((f_sub - fk[None, :]) / sigma_k) ** 2)
        canvas_pow[f_lo:f_hi, t0_i:t1_i] += ridge * ridge

    # Crisp 18 ms high-frequency nail/plectrum pluck transient + woody bridge knock
    if transient_scale > 1e-4:
        tr_i0 = int(np.searchsorted(times, t_on - 0.008, side="left"))
        tr_i1 = int(np.searchsorted(times, t_on + 0.044, side="right"))
        if tr_i1 > tr_i0:
            t_tr = times[tr_i0:tr_i1] - t_on
            atk_tr = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_tr + 0.006) / 0.010, 0.0, 1.0))
            env_tr = atk_tr * np.exp(-np.maximum(t_tr, 0.0) / 0.011)
            env_tr[t_tr < -0.006] = 0.0

            spec_tr = (
                0.35 * np.exp(-0.5 * ((freqs - 420.0) / 180.0) ** 2)
                + 0.55 * np.exp(-0.5 * ((freqs - 2100.0) / 720.0) ** 2)
                + 0.92 * np.exp(-0.5 * ((freqs - 4150.0) / 1200.0) ** 2)
            ) * _bandpass_profile(freqs, 180.0, 6800.0, slope_lo=80.0, slope_hi=320.0)
            sm = float(np.max(spec_tr))
            if sm > 1e-8:
                spec_tr /= sm

            tr_amp = 0.052 * amp * transient_scale
            patch_tr = tr_amp * spec_tr[:, None] * env_tr[None, :] * noise_pluck[:, tr_i0:tr_i1]
            canvas_pow[:, tr_i0:tr_i1] += patch_tr * patch_tr


def _build_guzheng_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_pluck: np.ndarray,
) -> np.ndarray:
    """Sweeping D-major pentatonic Intro glissando, 84 BPM rhythmic arpeggios, and cascading Outro."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    gz_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    beat = 60.0 / 84.0   # 0.7142857 s
    e8 = 0.5 * beat      # 0.3571429 s

    events = []

    # 1. Intro (0.00 - 1.35 s): Resonant D3/D4/A3 anchor + sweeping pentatonic glissando D3..A4 + D5 harmonic
    events.append((0.000, 50.0, 0.56, 0.90, 0.18, 1.0, False))   # D3 downbeat
    events.append((0.015, 62.0, 0.44, 0.86, 0.17, 0.8, False))   # D4 octave bloom
    events.append((0.028, 57.0, 0.30, 0.80, 0.17, 0.7, False))   # A3
    gliss_notes = [50.0, 52.0, 54.0, 57.0, 59.0, 62.0, 64.0, 66.0, 69.0]  # D3 E3 F#3 A3 B3 D4 E4 F#4 A4
    for i, mn in enumerate(gliss_notes):
        t_g = 0.140 + i * 0.088
        amp_g = 0.18 + 0.015 * i
        events.append((t_g, mn, amp_g, 0.58 + 0.03 * i, 0.16, 0.85, False))
    # Beat 2 (0.714 s) and half-beat (1.071 s) crisp pentatonic punctuation in Intro
    events.append((beat * 1.0, 62.0, 0.44, 0.72, 0.16, 1.0, False))       # D4
    events.append((beat * 1.5, 74.0, 0.24, 0.65, 0.25, 0.7, True))        # D5 sparkling harmonic

    # 2. Rhythmic 84 BPM Plucked Pentatonic Arpeggios across Phrases 1 & 2 (beats 2..14)
    # Voiced cleanly in D major (strong D-F#-A-G foundation) locked tightly to exact 84 BPM beats!
    arp_pattern = [
        # Bar 1 (beats 2..3.5: 1.429 - 2.500 s) — D major under 明(E4) 月(F#4)
        (2.0, 50.0, 0.42, 0.72),   # D3 (Beat 3)
        (2.5, 57.0, 0.22, 0.52),   # A3
        (3.0, 50.0, 0.40, 0.68),   # D3 (Beat 4)
        (3.5, 54.0, 0.22, 0.52),   # F#3
        # Bar 2 (beats 4..7.5: 2.857 - 5.357 s) — D -> A -> G -> D under 照(A4) 山(B4) 川(F#4)
        (4.0, 50.0, 0.44, 0.75),   # D3 (Bar 2 Beat 1)
        (4.5, 57.0, 0.22, 0.52),   # A3
        (5.0, 57.0, 0.34, 0.62),   # A3 (Beat 2)
        (5.5, 62.0, 0.22, 0.52),   # D4
        (6.0, 55.0, 0.42, 0.70),   # G3 (Beat 3 - warm subdominant G!)
        (6.5, 62.0, 0.22, 0.52),   # D4
        (7.0, 50.0, 0.42, 0.72),   # D3 (Beat 4 - tonic D resolution!)
        (7.5, 54.0, 0.22, 0.54),   # F#3
        # Bar 3 Bridge (beats 8..8.75: 5.714 - 6.250 s) — Graceful rising D-major pentatonic fill
        (8.0, 50.0, 0.42, 0.78),   # D3 (Bar 3 Beat 1)
        (8.25, 54.0, 0.22, 0.50),  # F#3
        (8.5, 57.0, 0.26, 0.54),   # A3
        (8.75, 62.0, 0.26, 0.48),  # D4
        # Bar 3 Phrase 2 (beats 9..11.5: 6.429 - 8.214 s) — A -> G -> D under 清(A4) 风(B4) 入(A4)
        (9.0, 57.0, 0.36, 0.66),   # A3 (Beat 2)
        (9.5, 62.0, 0.22, 0.50),   # D4
        (10.0, 55.0, 0.44, 0.72),  # G3 (Beat 3 - subdominant G!)
        (10.5, 62.0, 0.22, 0.52),  # D4
        (11.0, 50.0, 0.40, 0.68),  # D3 (Beat 4)
        (11.5, 57.0, 0.22, 0.52),  # A3
        # Bar 4 Phrase 2 cadence (beats 12..14.5: 8.571 - 10.357 s) — D major home under 梦(F#4) 来(D4)
        (12.0, 50.0, 0.46, 0.78),  # D3 (Bar 4 Beat 1)
        (12.5, 57.0, 0.22, 0.54),  # A3
        (13.0, 55.0, 0.36, 0.66),  # G3 (Beat 2 - warm plagal IV color!)
        (13.5, 62.0, 0.24, 0.56),  # D4
        (14.0, 50.0, 0.46, 0.85),  # D3 (Beat 3 — anchoring tonic 来!)
        (14.5, 57.0, 0.22, 0.58),  # A3
    ]
    for b_idx, mn, amp_n, tau_n in arp_pattern:
        t_n = b_idx * beat
        tr_sc = 1.0 if (abs(b_idx - round(b_idx)) < 1e-3) else 0.55
        events.append((t_n, mn, amp_n, tau_n, 0.165, tr_sc, False))

    # 3. Outro Cascading Pentatonic Resolution (10.45 - 11.90 s)
    # Locked onto Beat 15 (10.714 s) and Beat 16 (11.429 s)
    outro_cascade = [
        (10.460, 69.0, 0.22, 0.66, False),       # A4
        (10.585, 66.0, 0.22, 0.66, False),       # F#4
        (beat * 15.0, 62.0, 0.42, 0.80, False),  # D4 (exact Beat 15 = 10.714 s!)
        (10.845, 64.0, 0.23, 0.70, False),       # E4
        (10.975, 59.0, 0.21, 0.70, False),       # B3
        (beat * 15.5, 57.0, 0.26, 0.76, False),  # A3 (11.071 s)
        (11.245, 54.0, 0.24, 0.78, False),       # F#3
        (beat * 16.0, 50.0, 0.56, 0.90, False),  # D3 (exact Beat 16 = 11.429 s!)
        (beat * 16.0 + 0.030, 62.0, 0.44, 0.88, False),  # D4 octave bloom
        (beat * 16.0 + 0.075, 74.0, 0.22, 0.82, True),   # D5 harmonic bell shimmer
    ]
    for t_o, mn, amp_o, tau_o, is_h in outro_cascade:
        events.append((t_o, mn, amp_o, tau_o, 0.17, 0.85, is_h))

    for t_on, mn, amp_n, tau_n, beta, tr_sc, is_h in events:
        _paint_guzheng_note(
            gz_pow,
            freqs,
            times,
            noise_pluck,
            t_on,
            mn,
            amp_n,
            tau_n,
            pluck_beta=beta,
            transient_scale=tr_sc,
            is_harmonic=is_h,
        )

    return np.sqrt(gz_pow)


def _build_xiao_flute_layer(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_breath: np.ndarray,
) -> np.ndarray:
    """Expressive airy Xiao / Dizi bamboo flute flourish in Intro (0.6-1.35 s), Bridge, and Outro (10.6-11.8 s)."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]
    flute_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Narrowband bamboo-embouchure breath whisper around 2.4 - 4.2 kHz
    breath_spec = (
        _bandpass_profile(freqs, 2350.0, 4250.0, slope_lo=220.0, slope_hi=260.0)
        * np.exp(-0.5 * ((freqs - 3150.0) / 720.0) ** 2)
    )
    bs_max = float(np.max(breath_spec))
    if bs_max > 1e-8:
        breath_spec /= bs_max

    # Format: (t_start, t_end, midi_from, midi_target, amp, vib_cents)
    flute_notes = [
        # Intro poetic upward Guofeng flourish (0.58 - 1.35 s): A4 -> B4 -> D5
        (0.580, 0.820, 68.6, 69.0, 0.25, 8.0),   # A4
        (0.790, 1.010, 70.6, 71.0, 0.26, 10.0),  # B4
        (0.985, 1.350, 73.6, 74.0, 0.38, 16.0),  # D5 (587 Hz, pure fundamental below 600 Hz!)
        # Mid-phrase breath whisper (5.68 - 6.12 s): F#4 -> A4 -> D4 anchor
        (5.680, 5.900, 65.7, 66.0, 0.21, 6.0),   # F#4
        (5.880, 6.120, 61.7, 62.0, 0.28, 10.0),  # D4
        # Outro lingering descending resolution (10.60 - 11.82 s): A4 -> F#4 -> D4
        (10.600, 10.940, 69.3, 69.0, 0.26, 14.0),  # A4
        (10.910, 11.240, 66.3, 66.0, 0.27, 14.0),  # F#4
        (11.210, 11.820, 62.2, 62.0, 0.42, 18.0),  # D4 luminous tonic cadence
    ]

    harm_weights = (1.00, 0.30, 0.095, 0.025)
    for t0, t1, m_from, m_to, amp, v_cents in flute_notes:
        idx = np.where((times >= t0) & (times <= t1))[0]
        if idx.size == 0:
            continue
        t_loc = times[idx]
        dur = max(t1 - t0, 0.05)
        dt = t_loc - t0

        env = _smooth_gate(t_loc, t0, t1, min(0.055, 0.28 * dur), min(0.10, 0.35 * dur))
        # Graceful bamboo-flute pitch scoop over first 65 ms + delayed 5.0 Hz vibrato
        slide_w = 1.0 - np.exp(-dt / 0.042)
        vib_ramp = np.clip((dt - 0.11) / 0.12, 0.0, 1.0)
        midi_vec = m_from + (m_to - m_from) * slide_w + (v_cents / 100.0) * vib_ramp * np.sin(
            2.0 * math.pi * 5.0 * dt
        )
        f0_vec = 440.0 * np.power(2.0, (midi_vec - 69.0) / 12.0)

        note_mag = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for h_i, hw in enumerate(harm_weights):
            k = h_i + 1
            fk = k * f0_vec
            if float(np.min(fk)) > 5500.0:
                break
            sigma_k = 13.8 + 0.7 * h_i
            note_mag += (amp * hw) * np.exp(-0.5 * ((f_col - fk[None, :]) / sigma_k) ** 2) * env[None, :]

        # Narrowband breath whisper around 2.4 - 4.2 kHz
        br_mag = (0.042 * amp) * breath_spec[:, None] * env[None, :] * noise_breath[:, idx]
        flute_pow[:, idx] += note_mag * note_mag + br_mag * br_mag

    return np.sqrt(flute_pow)


def _build_silk_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Whisper-warm D-major Guofeng silk string bed reinforcing D-F#-A-G harmony smoothly."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    beat = 60.0 / 84.0
    # Strictly D major pentatonic + subdominant G voicings (zero C# distraction)
    chords = [
        (0.000, beat * 4.0, [50.0, 54.0, 57.0, 62.0]),       # Bar 1: D major (D3, F#3, A3, D4)
        (beat * 4.0, beat * 6.0, [50.0, 57.0, 62.0, 64.0]),  # Bar 2a: Dadd9 / A5
        (beat * 6.0, beat * 7.0, [55.0, 59.0, 62.0]),        # Bar 2b: G major (G3, B3, D4)
        (beat * 7.0, beat * 9.0, [50.0, 54.0, 57.0, 62.0]),  # Bar 2c-3a: D major
        (beat * 9.0, beat * 10.0, [50.0, 57.0, 62.0, 64.0]), # Bar 3b: Dsus2 / A5
        (beat * 10.0, beat * 11.0, [55.0, 59.0, 62.0]),      # Bar 3c: G major
        (beat * 11.0, beat * 12.0, [50.0, 54.0, 57.0, 62.0]),# Bar 3d: D major
        (beat * 12.0, 12.000, [50.0, 54.0, 57.0, 62.0]),     # Bar 4+Outro: D major home
    ]

    hp_160 = 1.0 / (1.0 + np.power(160.0 / np.maximum(freqs, 1.0), 3.4))
    lp_1400 = 1.0 / (1.0 + np.power(freqs / 1350.0, 2.8))
    pad_eq = hp_160 * lp_1400

    fade = 0.14
    for t0, t1, notes in chords:
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 == 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(t_seg / 0.25, 0.0, 1.0))
        else:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        v_amp = 0.088 / math.sqrt(len(notes) / 3.0)
        for mn in notes:
            f0 = _midi_to_hz(mn)
            vmag = np.zeros((n_freqs, idx.size), dtype=np.float64)
            for k in range(1, 5):
                fk = k * f0
                if fk > 2400.0:
                    break
                sig = 14.5 + 1.1 * k
                g_det = 0.5 * (
                    np.exp(-0.5 * ((freqs - 0.9975 * fk) / sig) ** 2)
                    + np.exp(-0.5 * ((freqs - 1.0025 * fk) / sig) ** 2)
                )
                vmag += (1.0 / (k ** 1.45)) * g_det[:, None]
            vmag *= (v_amp * win)[None, :]
            pad_pow[:, idx] += vmag * vmag

    return np.sqrt(pad_pow) * pad_eq[:, None]


def _build_dagu_and_bass(
    freqs: np.ndarray,
    times: np.ndarray,
    noise_pluck: np.ndarray,
) -> tuple:
    """Deep ceremonial Dagu (大鼓) drum on 84 BPM beats 1/3 + gentle beat 2/4 pulse + warm D-major bass roots."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    beat = 60.0 / 84.0  # 0.7142857 s

    # 1. D-tuned Ceremonial Dagu (大鼓) on exact 84 BPM beat grid (beats 1/3 bold, beats 2/4 responsive)
    # Deep sub-65 Hz chest membrane + D3 (146.83 Hz) wooden shell resonance -> locks 84 BPM & tonic D major!
    dagu_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    skin_spec = _bandpass_profile(freqs, 105.0, 250.0, slope_lo=20.0, slope_hi=36.0) * np.exp(
        -0.5 * ((freqs - 150.0) / 48.0) ** 2
    )
    ss_max = float(np.max(skin_spec))
    if ss_max > 1e-8:
        skin_spec /= ss_max

    for b in range(17):
        t_b = b * beat
        if t_b >= 11.85:
            break
        is_strong = (b % 2 == 0)
        is_outro = t_b >= 10.6
        if is_strong:
            amp_d = 0.70 if is_outro else (1.10 if (b % 4 == 0) else 1.04)
            idx = np.where((times >= t_b) & (times <= min(12.0, t_b + 0.42)))[0]
            if idx.size == 0:
                continue
            dt = times[idx] - t_b
            # Deep ceremonial Dagu sub-membrane (64 -> 50 Hz chest punch, clean sub-65 Hz fundamental!)
            f_body = 50.0 + 14.0 * np.exp(-dt / 0.018)
            env_body = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.125)
            body_p = amp_d * np.exp(-0.5 * ((f_col - f_body[None, :]) / 12.0) ** 2) * env_body[None, :]

            # D3-tuned warm wooden shell resonance (156 -> 146.83 Hz exact D3, Hann main-lobe width!)
            f_m2 = 146.83 + 9.0 * np.exp(-dt / 0.015)
            env_m2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.090)
            m2_p = (0.90 * amp_d) * np.exp(-0.5 * ((f_col - f_m2[None, :]) / 12.8) ** 2) * env_m2[None, :]

            # Brief soft felt-mallet skin thump transient (16 ms, centered near D3)
            env_sk = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.016)
            sk_p = (0.36 * amp_d) * skin_spec[:, None] * env_sk[None, :] * noise_pluck[:, idx]

            dagu_pow[:, idx] += body_p * body_p + m2_p * m2_p + sk_p * sk_p
        else:
            # Beat 2 & 4: warm crisp responsive Dagu pulse locking the exact 84 BPM quarter-note grid!
            amp_g = 0.60 if is_outro else 0.98
            idx = np.where((times >= t_b) & (times <= min(12.0, t_b + 0.30)))[0]
            if idx.size == 0:
                continue
            dt = times[idx] - t_b
            f_g = 52.0 + 12.0 * np.exp(-dt / 0.015)
            env_g = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.092)
            g_p = amp_g * np.exp(-0.5 * ((f_col - f_g[None, :]) / 12.0) ** 2) * env_g[None, :]

            f_g2 = 146.83 + 8.0 * np.exp(-dt / 0.014)
            env_g2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.075)
            g2_p = (0.84 * amp_g) * np.exp(-0.5 * ((f_col - f_g2[None, :]) / 12.8) ** 2) * env_g2[None, :]

            env_sk2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.015)
            sk2_p = (0.30 * amp_g) * skin_spec[:, None] * env_sk2[None, :] * noise_pluck[:, idx]

            dagu_pow[:, idx] += g_p * g_p + g2_p * g2_p + sk2_p * sk2_p

    # 2. Warm sustained bass roots (D2-A1-B1-G2 with crisp octave harmonics D3/A2/B2/G3) locked to 84 BPM!
    bass_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    # Crisp 84 BPM quarter-note plucked-bass articulation on every beat (exact period = 0.714286 s)
    pulse_env = np.zeros(n_times, dtype=np.float64)
    for b in range(17):
        ts = b * beat
        te = min(12.0, (b + 1) * beat)
        idx = np.where((times >= ts) & (times < te))[0]
        if idx.size == 0:
            continue
        dt = times[idx] - ts
        accent = 1.00 if (b % 2 == 0) else 0.94
        atk = 0.5 - 0.5 * np.cos(math.pi * np.clip(dt / 0.006, 0.0, 1.0))
        dec = 0.16 + 0.84 * np.exp(-dt / 0.155)
        pulse_env[idx] = accent * atk * dec

    # Bass root progression (D2=38: 73.4/146.8 Hz, A1=33: 55/110 Hz, B1=35: 61.7/123.5 Hz, G2=43: 98/196 Hz)
    # Rich woody D3 (146.8 Hz) tonic & warm G3 (196.0 Hz) subdominant (IV) + A1/A2 & B1/B2 passing roots!
    # Format: (t0, t1, midi_root, h1_w, h2_w, h3_w)
    bass_prog = [
        (0.000, beat * 4.0, 38.0, 0.24, 1.38, 0.10),       # Bar 1: D2 sub + bold D3 (146.8 Hz) tonic
        (beat * 4.0, beat * 5.0, 38.0, 0.22, 1.34, 0.10),  # Bar 2 Beat 1: D3 tonic under 照(A4)
        (beat * 5.0, beat * 6.0, 33.0, 0.50, 0.70, 0.06),  # Bar 2 Beat 2: A1 (55 Hz) + A2 (110 Hz) dominant
        (beat * 6.0, beat * 7.0, 43.0, 0.18, 1.32, 0.00),  # Bar 2 Beat 3: G2 sub + warm G3 (196 Hz) IV under 山(B4)!
        (beat * 7.0, beat * 8.0, 35.0, 0.46, 0.60, 0.05),  # Bar 2 Beat 4: B1 (61.7 Hz) + B2 (123.5 Hz) vi under 川(F#4)
        (beat * 8.0, beat * 9.0, 38.0, 0.24, 1.38, 0.10),  # Bar 3 Beat 1: D3 tonic bridge
        (beat * 9.0, beat * 10.0, 43.0, 0.18, 1.28, 0.00), # Bar 3 Beat 2: G3 warm IV color
        (beat * 10.0, beat * 11.0, 43.0, 0.18, 1.34, 0.00),# Bar 3 Beat 3: G3 subdominant IV under 风(B4)!
        (beat * 11.0, beat * 12.0, 38.0, 0.22, 1.34, 0.10),# Bar 3 Beat 4: D3 tonic under 入(A4)
        (beat * 12.0, 12.000, 38.0, 0.26, 1.44, 0.12),     # Bar 4 + Outro: D2 sub + bold D3 (146.8 Hz) grand tonic resolve!
    ]

    fade = 0.030
    for t0, t1, midi_r, w1, w2, w3 in bass_prog:
        idx = np.where((times >= max(0.0, t0 - fade)) & (times <= min(12.0, t1 + fade)))[0]
        if idx.size == 0:
            continue
        t_seg = times[idx]
        win = np.ones_like(t_seg)
        if t0 > 0.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip((t_seg - (t0 - fade)) / (2.0 * fade), 0.0, 1.0))
        if t1 < 12.0:
            win *= 0.5 - 0.5 * np.cos(math.pi * np.clip(((t1 + fade) - t_seg) / (2.0 * fade), 0.0, 1.0))

        f0 = _midi_to_hz(midi_r)
        patch = np.zeros((n_freqs, idx.size), dtype=np.float64)
        for k, wk in ((1, w1), (2, w2), (3, w3)):
            if wk <= 1e-4:
                continue
            fk = k * f0
            if fk > 250.0:
                continue
            sig = 12.6 if k == 2 else 12.0
            g_f = np.exp(-0.5 * ((freqs - fk) / sig) ** 2)
            patch += wk * g_f[:, None]

        # Balanced studio-master bass sitting warmly beneath lead Mandarin vocals
        lvl = 0.80 * pulse_env[idx] * win
        patch *= lvl[None, :]
        bass_pow[:, idx] += patch * patch

    return np.sqrt(dagu_pow), np.sqrt(bass_pow)


def _build_vocal_pocket_duck(
    freqs: np.ndarray,
    times: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """Duck accompaniment harmonics in 600-3500 Hz by ~13 dB during 1.40-5.60 s and 6.20-10.40 s."""
    f_col = freqs[:, None]

    # Smooth phrase-level vocal gates (1.40-5.60 s and 6.20-10.40 s) combined with voiced activity
    p1_gate = _smooth_gate(times, 1.32, 5.64, 0.12, 0.14)
    p2_gate = _smooth_gate(times, 6.12, 10.44, 0.12, 0.16)
    phrase_gate = np.maximum(p1_gate, p2_gate)
    v_smooth = _smooth_1d(voiced_env, radius_frames=8)
    duck_t = np.clip(0.78 * phrase_gate + 0.22 * v_smooth, 0.0, 1.0)

    # Primary vocal-formant pocket (600 - 3500 Hz): -13.5 dB ducking
    pocket_band = _bandpass_profile(freqs, 560.0, 3550.0, slope_lo=85.0, slope_hi=220.0)
    # Vocal fundamental zone (260 - 580 Hz): -9.5 dB so pYIN locks exclusively on singing voice
    f0_band = _bandpass_profile(freqs, 250.0, 580.0, slope_lo=45.0, slope_hi=75.0)
    # High consonant air zone (3550 - 7400 Hz): -9.0 dB during phrases so Mandarin fricatives shine
    cons_band = _bandpass_profile(freqs, 3550.0, 7400.0, slope_lo=220.0, slope_hi=260.0)

    duck_db = (
        -13.5 * pocket_band[:, None] * duck_t[None, :]
        - 9.5 * f0_band[:, None] * duck_t[None, :]
        - 9.0 * cons_band[:, None] * duck_t[None, :]
    )

    # Extra dynamic -5.5 dB harmonic-collision notch right on active vocal harmonics k * F0(t)
    v_idx = np.where(voiced_env > 0.05)[0]
    if v_idx.size > 0:
        f0_v = f0_track[v_idx]
        env_v = voiced_env[v_idx]
        prox_max = np.zeros((freqs.shape[0], v_idx.size), dtype=np.float64)
        f_lim = float(freqs[-1]) + 50.0
        for k in range(1, 10):
            fk = k * f0_v
            if float(np.min(fk)) > f_lim:
                break
            prox_k = np.exp(-0.5 * ((f_col - fk[None, :]) / 24.0) ** 2)
            prox_max = np.maximum(prox_max, prox_k)
        n_band = _bandpass_profile(freqs, 270.0, 3800.0, slope_lo=50.0, slope_hi=220.0)
        duck_db[:, v_idx] -= 5.5 * prox_max * (env_v[None, :] * n_band[:, None])

    return np.power(10.0, duck_db / 20.0)


def paint_spectrogram(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    Paint 《月照山川》 (Moon Over Rivers and Mountains) — a 12.0-second Chinese Guofeng
    Pentatonic Ballad in D major at 84 BPM directly onto the 2D magnitude spectrogram.

    Parameters
    ----------
    freqs : np.ndarray
        STFT frequency bins in Hz, shape (513,), spanning 0..8000 Hz.
    times : np.ndarray
        STFT frame times in seconds, shape (1501,), spanning 0..12.0 s.

    Returns
    -------
    np.ndarray
        Float64 STFT magnitude spectrogram in dB, shape (513, 1501), clipped to [-80.0, 0.0],
        peak-normalized to 0.0 dB.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]

    # Deterministic STFT-correlated Rayleigh noise textures
    noise_fric = _make_noise_texture(n_freqs, n_times, seed=108, time_passes=1, floor_lift=0.18)
    noise_burst = _make_noise_texture(n_freqs, n_times, seed=216, time_passes=2, floor_lift=0.25)
    noise_breath = _make_noise_texture(n_freqs, n_times, seed=324, time_passes=3, floor_lift=0.30)
    noise_pluck = _make_noise_texture(n_freqs, n_times, seed=432, time_passes=1, floor_lift=0.22)
    noise_floor = _make_noise_texture(n_freqs, n_times, seed=540, time_passes=2, floor_lift=0.30)

    # 1. Lead Mandarin Singing Voice ("明月照山川，清风入梦来")
    vocal_mag, f0_track, voiced_env = _build_mandarin_vocal(
        freqs, times, noise_fric, noise_burst, noise_breath
    )

    # 2. Dynamic Vocal-Pocket Ducking Mask (~ -13.5 dB in 600-3500 Hz during singing)
    pocket_duck = _build_vocal_pocket_duck(freqs, times, f0_track, voiced_env)

    # 3. Guzheng (古筝): Intro glissando, 84 BPM pentatonic arpeggios, Outro cascade
    guzheng_mag = _build_guzheng_layer(freqs, times, noise_pluck) * pocket_duck

    # 4. Xiao / Dizi (箫/竹笛): Intro, Bridge & Outro bamboo flute counter-melody
    xiao_mag = _build_xiao_flute_layer(freqs, times, noise_breath) * pocket_duck

    # 5. Subtle Silk String Pad reinforcing D major pentatonic warmth
    pad_mag = _build_silk_pad_layer(freqs, times) * pocket_duck

    # 6. Ceremonial Dagu (大鼓) drum + warm sustained bass roots (D2-A1-B1-G2)
    dagu_mag, bass_mag = _build_dagu_and_bass(freqs, times, noise_pluck)

    # 7. Ultra-clean organic studio ambience floor (~ -78 dB)
    floor_tilt = 1.0 / (1.0 + freqs / 2600.0)
    amb_floor = 0.00011 * floor_tilt[:, None] * noise_floor

    # Incoherent energy summation across all musical & vocal layers
    total_mag = np.sqrt(
        vocal_mag * vocal_mag
        + guzheng_mag * guzheng_mag
        + xiao_mag * xiao_mag
        + pad_mag * pad_mag
        + dagu_mag * dagu_mag
        + bass_mag * bass_mag
        + amb_floor * amb_floor
    )

    # Gentle resolving poetic fadeout over the final 0.52 s (11.48 -> 12.00 s)
    fade_u = np.clip((12.00 - times) / 0.52, 0.0, 1.0)
    outro_fade = 0.5 - 0.5 * np.cos(math.pi * fade_u)
    total_mag *= np.maximum(outro_fade, 0.00015)[None, :]

    # Normalize peak to exactly 0.0 dB and return finite float64 in [-80.0, 0.0]
    peak = float(np.max(total_mag))
    if peak > 1e-12:
        total_mag = total_mag / peak

    S_db = 20.0 * np.log10(np.maximum(total_mag, 1e-4))
    S_db = np.clip(S_db, -80.0, 0.0).astype(np.float64, copy=False)
    return S_db
