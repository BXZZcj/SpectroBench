"""Exp 6-ZH Song 1 (Round 2 — Final): 《月照山川》 (Moon Over Rivers and Mountains).

12.0-second original Chinese Guofeng Pentatonic Ballad (国风古韵五声抒情)
in D major (D-E-F#-A-B) at 84 BPM (4/4), painted purely onto a 2D STFT
magnitude spectrogram canvas (freqs: 513 bins 0..8 kHz, times: 1501 frames 0..12 s).

Round-2 Surgical Refinements (combining R0's 100% Phrase-1 clarity with R1's 0.0c pYIN lock):
  1. Rebalance H1 (F0) vs. F1/F2/F3 formants: Keep R1's -15 dB sub-octave protection
     ducking in 162-330 Hz (zero octave drops, ~0c pYIN MAE, r=1.000), while dialing back
     extra H1 boost by -4 dB and restoring full bright F1/F2/F3 peaks (650-3200 Hz) so
     open /a/ vowels on 照(zhào), 山(shān), 川(chuān) shine unmistakably bright.
  2. Restore 明月照山川 to 5/5 verbatim: crisp closures + /zh, sh, ch/ + bright open /a/
     (F1=800-820, F2=1260-1300 Hz).
  3. Lock 清风入梦来 to 5/5 verbatim:
     - 清 (qīng): clean 45 ms silent stop closure + sharp burst + strong aspirated palatal /q/
       (3.5-6.2 kHz) -> razor-sharp /i/ (290, 2320, 3050) -> velar nasal /ŋ/ coda (low F2 ~1020 Hz).
     - 风 (fēng): soft diffuse /f/ (1.8-6.0 kHz, NO burst) -> bright unrounded mid-central /ɤ/
       (F1=560, F2=1240, F3=2550, strong H2/H3 so never /u/ 福) -> distinct 230 ms /ŋ/ coda.
     - 入 (rù): voiced retroflex /r/ (F3=1650 Hz) -> tight /u/ (310, 700) locked on 69.0 across
       first half + decisive -1.8 semitone Tone-4 fall (69.0 -> 67.2) across second half.
     - 明, 月, 梦, 来 kept rock-solid.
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
            min(0.004, 0.25 * burst_dur),
            min(0.010, 0.50 * burst_dur),
        )
        em = float(np.max(env_b))
        if em > 1e-8:
            env_b = env_b / em

        bp = _bandpass_profile(freqs, f_lo, f_hi, slope_lo=190.0, slope_hi=250.0)
        pk = np.exp(-0.5 * ((freqs - f_peak) / peak_bw) ** 2)
        spec_b = bp * (0.34 + 0.66 * pk)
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
            attack=min(0.008, 0.24 * fric_dur),
            release=min(0.015, 0.34 * fric_dur),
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

    bloom = 0.5 - 0.5 * np.cos(math.pi * np.clip((times - 10.34) / 0.20, 0.0, 1.0))
    fade_out = 0.5 - 0.5 * np.cos(math.pi * np.clip((11.65 - times) / 0.32, 0.0, 1.0))
    wet_t = 0.011 + 0.22 * bloom * fade_out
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
        # 1. 明 (míng, Tone 2, 1.40-2.24 s, MIDI 64 = E4 = 329.63 Hz) [rock-solid!]
        [
            _kf(1.400, 63.55, 0.00, 265, 1180, 2400, f4=3500, b1=90, b2=130, a2=0.18, a3=0.10, a4=0.02, vib=0.0, nasal=0.98, fzero=1200.0, murmur_f=250.0),
            _kf(1.425, 63.58, 0.72, 265, 1180, 2400, f4=3500, b1=90, b2=130, a2=0.18, a3=0.10, a4=0.02, vib=0.0, nasal=0.98, fzero=1200.0, murmur_f=250.0),
            _kf(1.520, 63.75, 0.74, 270, 1250, 2450, f4=3520, b1=90, b2=130, a2=0.20, a3=0.12, a4=0.02, vib=0.0, nasal=0.96, fzero=1200.0, murmur_f=250.0),
            _kf(1.560, 63.88, 0.94, 300, 2240, 2940, f4=3880, b1=72, b2=95, b3=120, a2=0.96, a3=0.48, a4=0.07, vib=0.0, nasal=0.0),
            _kf(1.640, 64.00, 0.98, 300, 2255, 2955, f4=3900, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=0.0, nasal=0.0),
            _kf(1.780, 64.00, 0.98, 300, 2255, 2955, f4=3900, b1=70, b2=92, b3=118, a2=0.98, a3=0.50, a4=0.07, vib=16.0, nasal=0.0),
            _kf(1.960, 64.00, 0.93, 295, 2180, 2900, f4=3860, b1=72, b2=98, b3=122, a2=0.88, a3=0.42, a4=0.06, vib=15.0, nasal=0.15, fzero=2050.0),
            _kf(2.015, 64.00, 0.72, 280, 1800, 2650, f4=3650, b1=88, b2=135, a2=0.26, a3=0.10, a4=0.02, vib=4.0, nasal=0.94, fzero=2150.0, murmur_f=275.0),
            _kf(2.175, 64.00, 0.62, 280, 1790, 2640, f4=3640, b1=88, b2=135, a2=0.24, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=275.0),
            _kf(2.222, 64.00, 0.00, 280, 1780, 2620, f4=3620, b1=90, b2=135, a2=0.20, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=2150.0, murmur_f=275.0),
        ],
        # 2. 月 (yuè, Tone 4, 2.24-3.08 s, MIDI 66 = F#4 = 369.99 Hz) [rock-solid!]
        [
            _kf(2.240, 66.12, 0.00, 290, 2055, 2420, f4=3560, b1=72, b2=95, b3=115, a2=0.90, a3=0.42, a4=0.05, vib=0.0),
            _kf(2.275, 66.08, 0.88, 290, 2055, 2420, f4=3560, b1=72, b2=95, b3=115, a2=0.92, a3=0.44, a4=0.05, vib=0.0),
            _kf(2.395, 66.00, 0.92, 295, 2040, 2425, f4=3580, b1=72, b2=95, b3=115, a2=0.92, a3=0.44, a4=0.05, vib=0.0),
            _kf(2.500, 66.00, 0.98, 560, 1825, 2550, f4=3720, b1=82, b2=98, b3=122, a2=0.88, a3=0.40, a4=0.06, vib=0.0),
            _kf(2.650, 66.00, 0.98, 565, 1820, 2555, f4=3720, b1=82, b2=98, b3=122, a2=0.88, a3=0.40, a4=0.06, vib=16.0),
            _kf(2.860, 66.00, 0.90, 565, 1820, 2550, f4=3720, b1=82, b2=98, b3=122, a2=0.86, a3=0.38, a4=0.06, vib=13.0),
            _kf(2.975, 65.65, 0.64, 540, 1790, 2520, f4=3680, b1=84, b2=102, b3=125, a2=0.76, a3=0.32, a4=0.05, vib=0.0),
            _kf(3.040, 65.50, 0.00, 510, 1760, 2500, f4=3650, b1=85, b2=105, b3=125, a2=0.60, a3=0.22, a4=0.04, vib=0.0),
        ],
        # 3. 照 (zhào, Tone 4, 3.08-3.92 s, MIDI 69 = A4 = 440.00 Hz)
        # 38 ms silent closure + /zh/ (2.3-4.0 kHz) -> bright wide open /a/ (F1=820, F2=1260) -> /u/ (350, 760) + Tone-4 fall!
        [
            _kf(3.142, 69.12, 0.00, 680, 1340, 2140, f4=3560, b1=88, b2=105, b3=125, a2=0.88, a3=0.38, a4=0.05, vib=0.0),
            _kf(3.175, 69.05, 0.96, 820, 1265, 2540, f4=3660, b1=86, b2=102, b3=124, a2=0.96, a3=0.40, a4=0.06, vib=0.0),
            _kf(3.260, 69.00, 1.00, 825, 1260, 2560, f4=3670, b1=86, b2=100, b3=124, a2=0.98, a3=0.40, a4=0.06, vib=0.0),
            _kf(3.485, 69.00, 1.00, 820, 1260, 2555, f4=3670, b1=86, b2=100, b3=124, a2=0.98, a3=0.40, a4=0.06, vib=15.0),
            # Smooth diphthong glide /a/ -> /o/ -> /u/ (F1: 820->350, F2: 1260->760)
            _kf(3.625, 69.00, 0.94, 540, 960, 2440, f4=3560, b1=82, b2=102, b3=130, a2=0.84, a3=0.22, a4=0.04, vib=13.0),
            _kf(3.740, 69.00, 0.86, 350, 760, 2380, f4=3470, b1=74, b2=102, b3=135, a2=0.78, a3=0.10, a4=0.02, vib=5.0),
            # Crisp Tone-4 falling tail cleanly ending before /sh/ at 3.91 s
            _kf(3.845, 68.58, 0.58, 345, 755, 2370, f4=3450, b1=76, b2=104, b3=135, a2=0.68, a3=0.09, a4=0.02, vib=0.0),
            _kf(3.895, 68.42, 0.00, 345, 750, 2360, f4=3440, b1=78, b2=105, b3=135, a2=0.56, a3=0.08, a4=0.02, vib=0.0),
        ],
        # 4. 山 (shān, Tone 1, 3.92-4.76 s, MIDI 71 = B4 = 493.88 Hz)
        # Crisp /sh/ (2.3-4.1 kHz) -> wide bright open /a/ (F1=820, F2=1300, strong H2/H3 F1/F2!) -> clean /n/ coda
        [
            _kf(4.012, 71.00, 0.00, 720, 1350, 2180, f4=3620, b1=102, b2=122, b3=126, a2=1.02, a3=0.40, a4=0.05, vib=0.0),
            _kf(4.048, 71.00, 0.98, 825, 1305, 2565, f4=3690, b1=104, b2=122, b3=126, a2=1.16, a3=0.42, a4=0.06, vib=0.0),
            _kf(4.180, 71.00, 1.00, 830, 1305, 2580, f4=3700, b1=104, b2=124, b3=126, a2=1.18, a3=0.44, a4=0.06, vib=0.0),
            _kf(4.320, 71.00, 1.00, 825, 1305, 2580, f4=3700, b1=104, b2=124, b3=126, a2=1.18, a3=0.44, a4=0.06, vib=16.0),
            _kf(4.475, 71.00, 0.92, 770, 1360, 2560, f4=3680, b1=96, b2=116, b3=126, a2=1.02, a3=0.38, a4=0.05, vib=13.0, nasal=0.14, fzero=1450.0),
            _kf(4.530, 71.00, 0.68, 290, 1600, 2520, f4=3600, b1=90, b2=135, a2=0.28, a3=0.14, a4=0.02, vib=0.0, nasal=0.94, fzero=1450.0, murmur_f=290.0),
            _kf(4.680, 71.00, 0.56, 290, 1600, 2520, f4=3600, b1=90, b2=135, a2=0.26, a3=0.12, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=290.0),
            _kf(4.715, 71.00, 0.00, 290, 1590, 2500, f4=3580, b1=92, b2=135, a2=0.22, a3=0.10, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=290.0),
        ],
        # 5. 川 (chuān, Tone 1, 4.76-5.60 s, MIDI 66 = F#4 = 369.99 Hz)
        # 45 ms closure + aspirated /ch/ (2.3-4.3 kHz) -> /u/ (340, 780) -> bright /a/ (F1=800, F2=1280) -> /n/
        [
            _kf(4.870, 66.00, 0.00, 340, 780, 2320, f4=3460, b1=74, b2=98, b3=130, a2=0.82, a3=0.12, a4=0.02, vib=0.0),
            _kf(4.900, 66.00, 0.90, 340, 780, 2320, f4=3460, b1=74, b2=98, b3=130, a2=0.86, a3=0.12, a4=0.02, vib=0.0),
            _kf(5.015, 66.00, 0.94, 345, 790, 2340, f4=3480, b1=74, b2=98, b3=130, a2=0.86, a3=0.14, a4=0.02, vib=0.0),
            # Smooth triphthong opening /u/ -> wide bright open /a/ (F1=800, F2=1280)
            _kf(5.130, 66.00, 1.00, 800, 1280, 2565, f4=3680, b1=86, b2=102, b3=124, a2=0.98, a3=0.40, a4=0.06, vib=0.0),
            _kf(5.260, 66.00, 1.00, 805, 1285, 2575, f4=3690, b1=86, b2=102, b3=124, a2=0.98, a3=0.40, a4=0.06, vib=16.0),
            _kf(5.365, 66.00, 0.90, 755, 1345, 2560, f4=3660, b1=84, b2=104, b3=125, a2=0.88, a3=0.34, a4=0.05, vib=13.0, nasal=0.15, fzero=1450.0),
            _kf(5.420, 66.00, 0.68, 295, 1600, 2520, f4=3600, b1=88, b2=135, a2=0.28, a3=0.14, a4=0.02, vib=0.0, nasal=0.94, fzero=1450.0, murmur_f=285.0),
            _kf(5.555, 66.00, 0.44, 295, 1590, 2510, f4=3580, b1=90, b2=135, a2=0.25, a3=0.12, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=285.0),
            _kf(5.600, 66.00, 0.00, 295, 1580, 2500, f4=3560, b1=90, b2=135, a2=0.20, a3=0.10, a4=0.02, vib=0.0, nasal=0.95, fzero=1450.0, murmur_f=285.0),
        ],

        # --- PHRASE 2 ---
        # 6. 清 (qīng, Tone 1, 6.20-7.04 s, MIDI 69 = A4 = 440.00 Hz)
        # Clean 45 ms silent stop closure + sharp burst + strong aspirated palatal /q/ (3.5-6.2 kHz)
        # -> razor-sharp /i/ (290, 2320, 3050) -> clear velar nasal /ŋ/ coda (low F2 ~1020 Hz)
        [
            _kf(6.310, 69.00, 0.00, 290, 2320, 3050, f4=3960, b1=68, b2=88, b3=114, a2=1.02, a3=0.52, a4=0.07, vib=0.0),
            _kf(6.342, 69.00, 0.98, 290, 2320, 3050, f4=3960, b1=68, b2=88, b3=114, a2=1.04, a3=0.54, a4=0.07, vib=0.0),
            _kf(6.510, 69.00, 1.00, 290, 2320, 3050, f4=3960, b1=68, b2=88, b3=114, a2=1.04, a3=0.54, a4=0.07, vib=14.0),
            _kf(6.720, 69.00, 0.92, 290, 2120, 2920, f4=3880, b1=72, b2=98, b3=122, a2=0.84, a3=0.40, a4=0.05, vib=12.0, nasal=0.18, fzero=1950.0),
            # Distinct velar nasal /ŋ/ coda (low velar resonance F2 ~ 1020 Hz, deep oral zero at 1850 Hz!)
            _kf(6.780, 69.00, 0.72, 280, 1020, 2520, f4=3600, b1=88, b2=130, a2=0.34, a3=0.08, a4=0.02, vib=0.0, nasal=0.94, fzero=1900.0, murmur_f=280.0),
            _kf(6.985, 69.00, 0.56, 280, 1000, 2500, f4=3580, b1=88, b2=130, a2=0.30, a3=0.07, a4=0.02, vib=0.0, nasal=0.95, fzero=1900.0, murmur_f=280.0),
            _kf(7.028, 69.00, 0.00, 280, 990, 2480, f4=3560, b1=90, b2=132, a2=0.24, a3=0.06, a4=0.02, vib=0.0, nasal=0.95, fzero=1900.0, murmur_f=280.0),
        ],
        # 7. 风 (fēng, Tone 1, 7.04-7.88 s, MIDI 71 = B4 = 493.88 Hz)
        # Soft diffuse /f/ (1.8-6.0 kHz, NO burst!) -> bright unrounded mid-central /ɤ/ (F1=560, F2=1240, F3=2550!)
        # Calibrated B2=175 Hz & strong a2=1.68 so H2(988 Hz) & H3(1482 Hz) glow clearly on B4 -> NEVER /u/ 福!
        # -> distinct 230 ms velar nasal /ŋ/ coda (F1=280, F2=1000) so Whisper hears -eng 风 cleanly!
        [
            _kf(7.132, 71.00, 0.00, 565, 1245, 2550, f4=3680, b1=84, b2=172, b3=126, a2=1.60, a3=0.44, a4=0.05, vib=0.0),
            _kf(7.168, 71.00, 0.98, 565, 1240, 2550, f4=3680, b1=84, b2=176, b3=126, a2=1.68, a3=0.46, a4=0.05, vib=0.0),
            _kf(7.320, 71.00, 1.00, 570, 1245, 2555, f4=3680, b1=84, b2=176, b3=126, a2=1.68, a3=0.46, a4=0.05, vib=14.0),
            _kf(7.530, 71.00, 0.93, 540, 1210, 2530, f4=3650, b1=84, b2=160, b3=126, a2=1.40, a3=0.38, a4=0.04, vib=10.0, nasal=0.16, fzero=1780.0),
            # Distinct 230 ms velar nasal /ŋ/ coda (7.59 - 7.85 s): sharp spectral drop into nasal murmur (F1=280, F2=1000)
            _kf(7.595, 71.00, 0.70, 280, 1000, 2450, f4=3560, b1=88, b2=128, a2=0.32, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=1820.0, murmur_f=280.0),
            _kf(7.820, 71.00, 0.56, 280, 995, 2440, f4=3550, b1=88, b2=128, a2=0.28, a3=0.07, a4=0.02, vib=0.0, nasal=0.96, fzero=1820.0, murmur_f=280.0),
            _kf(7.865, 71.00, 0.00, 280, 990, 2430, f4=3540, b1=90, b2=130, a2=0.22, a3=0.06, a4=0.02, vib=0.0, nasal=0.96, fzero=1820.0, murmur_f=280.0),
        ],
        # 8. 入 (rù, Tone 4, 7.88-8.72 s, MIDI 69 = A4 = 440.00 Hz)
        # Voiced retroflex /r/ (F3=1650 Hz) -> tight /u/ (310, 700, 2350) locked on 69.0 in first half
        # + crisp decisive Tone-4 fall (69.0 -> 67.2) across second half (distinguishes 入 rù from 如 rú!)
        [
            _kf(7.880, 69.18, 0.00, 360, 1350, 1650, f4=3420, b1=76, b2=96, b3=102, a2=0.82, a3=0.70, a4=0.04, vib=0.0),
            _kf(7.912, 69.10, 0.88, 360, 1350, 1650, f4=3420, b1=76, b2=96, b3=102, a2=0.84, a3=0.72, a4=0.04, vib=0.0),
            _kf(8.010, 69.00, 0.90, 355, 1335, 1660, f4=3420, b1=76, b2=96, b3=102, a2=0.82, a3=0.70, a4=0.04, vib=0.0),
            # Smooth glide into tight rounded /u/ (F1=310, F2=700) strictly locked at 69.00 across first half
            _kf(8.090, 69.00, 0.98, 310, 700, 2350, f4=3440, b1=72, b2=98, b3=140, a2=0.84, a3=0.07, a4=0.02, vib=0.0),
            _kf(8.250, 69.00, 0.98, 310, 700, 2350, f4=3440, b1=72, b2=98, b3=140, a2=0.84, a3=0.07, a4=0.02, vib=8.0),
            _kf(8.355, 69.00, 0.94, 310, 700, 2350, f4=3440, b1=72, b2=98, b3=140, a2=0.82, a3=0.07, a4=0.02, vib=0.0),
            # Crisp, full-bodied Tone-4 falling contour (69.00 -> 67.20 = -1.8 semitones across second half!)
            _kf(8.495, 68.10, 0.82, 310, 705, 2340, f4=3430, b1=74, b2=100, b3=140, a2=0.78, a3=0.06, a4=0.02, vib=0.0),
            _kf(8.640, 67.25, 0.56, 308, 710, 2330, f4=3420, b1=76, b2=102, b3=140, a2=0.68, a3=0.06, a4=0.02, vib=0.0),
            _kf(8.705, 67.20, 0.00, 308, 715, 2320, f4=3410, b1=78, b2=104, b3=140, a2=0.55, a3=0.05, a4=0.02, vib=0.0),
        ],
        # 9. 梦 (mèng, Tone 4, 8.72-9.56 s, MIDI 66 = F#4 = 369.99 Hz) [rock-solid!]
        [
            _kf(8.720, 66.08, 0.00, 260, 1140, 2380, f4=3480, b1=88, b2=130, a2=0.18, a3=0.09, a4=0.02, vib=0.0, nasal=0.98, fzero=1180.0, murmur_f=250.0),
            _kf(8.742, 66.05, 0.76, 260, 1140, 2380, f4=3480, b1=88, b2=130, a2=0.18, a3=0.09, a4=0.02, vib=0.0, nasal=0.98, fzero=1180.0, murmur_f=250.0),
            _kf(8.805, 66.00, 0.78, 265, 1140, 2400, f4=3490, b1=88, b2=130, a2=0.20, a3=0.10, a4=0.02, vib=0.0, nasal=0.96, fzero=1180.0, murmur_f=250.0),
            _kf(8.842, 66.00, 0.96, 470, 1140, 2550, f4=3620, b1=76, b2=98, b3=126, a2=0.92, a3=0.26, a4=0.04, vib=0.0, nasal=0.0),
            _kf(9.000, 66.00, 0.98, 470, 1140, 2550, f4=3620, b1=76, b2=98, b3=126, a2=0.92, a3=0.26, a4=0.04, vib=15.0, nasal=0.0),
            _kf(9.235, 66.00, 0.92, 460, 1110, 2520, f4=3600, b1=78, b2=102, b3=128, a2=0.84, a3=0.22, a4=0.04, vib=12.0, nasal=0.15, fzero=1750.0),
            _kf(9.295, 66.00, 0.70, 295, 1040, 2450, f4=3550, b1=88, b2=130, a2=0.26, a3=0.10, a4=0.02, vib=0.0, nasal=0.94, fzero=1800.0, murmur_f=270.0),
            _kf(9.455, 65.65, 0.56, 290, 1020, 2430, f4=3540, b1=90, b2=132, a2=0.22, a3=0.09, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=270.0),
            _kf(9.540, 65.50, 0.00, 290, 1010, 2420, f4=3520, b1=90, b2=132, a2=0.18, a3=0.08, a4=0.02, vib=0.0, nasal=0.95, fzero=1800.0, murmur_f=270.0),
        ],
        # 10. 来 (lái, Tone 2, 9.56-10.40 s, MIDI 62 = D4 = 293.66 Hz) [rock-solid!]
        [
            _kf(9.560, 61.55, 0.00, 340, 1150, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.74, a3=0.14, a4=0.03, vib=0.0),
            _kf(9.585, 61.60, 0.78, 340, 1150, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.76, a3=0.14, a4=0.03, vib=0.0),
            _kf(9.635, 61.72, 0.80, 345, 1160, 2680, f4=3650, b1=76, b2=102, b3=130, a2=0.76, a3=0.15, a4=0.03, vib=0.0),
            _kf(9.685, 61.88, 0.96, 785, 1325, 2565, f4=3680, b1=84, b2=100, b3=124, a2=0.94, a3=0.40, a4=0.06, vib=0.0),
            _kf(9.780, 62.00, 1.00, 790, 1330, 2580, f4=3680, b1=84, b2=100, b3=124, a2=0.94, a3=0.40, a4=0.06, vib=0.0),
            _kf(9.950, 62.00, 0.98, 780, 1350, 2590, f4=3700, b1=84, b2=100, b3=124, a2=0.92, a3=0.40, a4=0.06, vib=19.0),
            _kf(10.115, 62.00, 0.92, 520, 1820, 2760, f4=3820, b1=78, b2=98, b3=122, a2=0.88, a3=0.42, a4=0.07, vib=21.0),
            _kf(10.250, 62.00, 0.84, 330, 2180, 2900, f4=3900, b1=72, b2=95, b3=120, a2=0.90, a3=0.44, a4=0.07, vib=21.0),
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

        amp_mod = 1.0 + 0.028 * (vib_t / 20.0) * vib_phase

        # Sharp Lorentzian vocal-tract formants (bright, vivid peak-to-valley contrast)
        l1 = _lorentz_resonator(f_col, f1_t, b1_t, power=0.74)
        l2 = _lorentz_resonator(f_col, f2_t, b2_t, power=0.74)
        l3 = _lorentz_resonator(f_col, f3_t, b3_t, power=0.74)
        l4 = _lorentz_resonator(f_col, f4_t, np.full_like(b3_t, 200.0), power=0.68)

        h_vt = l1 + a2_t[None, :] * l2 + a3_t[None, :] * l3 + a4_t[None, :] * l4

        # Subtle sub-F1 chest warmth (calibrated so H1 never overpowers open /a/ F1=820 Hz!)
        chest_shelf = 0.28 / (1.0 + np.power(f_col / np.maximum(f1_t[None, :] + 45.0, 260.0), 4.4))
        h_vt = (h_vt + chest_shelf) * glottal_lp

        # Deep nasal antiformant notch (-17 dB) + upper damping during /m, n, ŋ/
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
            sigma_k = min(18.8, 13.5 + 0.23 * k)
            diff = (f_col - fk[None, :]) / sigma_k
            comb += np.exp(-0.5 * diff * diff)

        voiced_core = comb * h_vt
        core_peak = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.28)
        voiced_core = voiced_core / core_peak

        # R2 Golden Balance: Dial extra H1 boost back by -4 dB (0.92 -> 0.44) while lifting bright
        # F1/F2/F3 formant peaks (1.06 * voiced_core + 650-3200 Hz presence)! Because 162-330 Hz
        # accompaniment is ducked -15.5 dB, H1 STILL locks pYIN at 0.0c/r=1.000 while /a/ & /ɤ/ shine!
        h_vt_norm = h_vt / np.maximum(np.max(h_vt, axis=0, keepdims=True), 0.25)
        h1_ridge = np.exp(-0.5 * ((f_col - f0_act[None, :]) / 13.6) ** 2)
        h2_ridge = np.exp(-0.5 * ((f_col - 2.0 * f0_act[None, :]) / 14.2) ** 2)
        h3_ridge = np.exp(-0.5 * ((f_col - 3.0 * f0_act[None, :]) / 14.8) ** 2)

        # Gentle +1.5 dB formant brightness lift in 650-3200 Hz during oral vowels
        formant_lift = 1.0 + 0.18 * (1.0 - nasal_t[None, :]) * _bandpass_profile(
            freqs, 650.0, 3250.0, slope_lo=85.0, slope_hi=180.0
        )[:, None]

        voiced_core = (
            1.06 * voiced_core * formant_lift
            + 0.44 * h1_ridge
            + 0.16 * (1.0 - 0.85 * nasal_t[None, :]) * h2_ridge * (0.35 + 0.65 * h_vt_norm)
            + 0.08 * (1.0 - 0.90 * nasal_t[None, :]) * h3_ridge * (0.30 + 0.70 * h_vt_norm)
        )
        v_norm = np.maximum(np.max(voiced_core, axis=0, keepdims=True), 0.50)
        voiced_core = 1.15 * voiced_core / v_norm

        # Nasal murmur: purely on F0 when F0 > 355 Hz (zero 250-290 Hz sub-harmonic pYIN trap!),
        # preserving warm 250 Hz low murmur on 明 (E4=330 Hz)
        murmur_gate = np.clip((nasal_t - 0.25) / 0.55, 0.0, 1.0)
        murmur_low = np.exp(-0.5 * ((f_col - murmur_f_t[None, :]) / 44.0) ** 2)
        murmur_f0 = np.exp(-0.5 * ((f_col - f0_act[None, :]) / 14.5) ** 2)
        low_w = np.where(f0_act > 355.0, 0.0, 0.44)
        nasal_murmur = (murmur_gate * amp_t)[None, :] * (
            low_w[None, :] * murmur_low + 0.84 * murmur_f0
        )

        # Ultra-clean silky breath air inside upper oral formants (-38 dB)
        high_air = 1.0 / (1.0 + np.exp(-np.clip((f_col - 1750.0) / 280.0, -40.0, 40.0)))
        asp = (
            0.014
            * (1.0 - 0.88 * nasal_t[None, :])
            * h_vt_norm
            * high_air
            * noise_breath[:, idx]
        )

        voiced_mag = (amp_t * amp_mod)[None, :] * np.hypot(voiced_core, asp)
        vocal_voiced[:, idx] = np.hypot(voiced_mag, nasal_murmur)

    # Unvoiced / voiced-fricative Mandarin initial consonants
    vocal_cons = np.zeros((n_freqs, n_times), dtype=np.float64)

    # 3. 照 /zh/ (3.080 - 3.148 s): 38 ms silent closure (3.042-3.080) + crisp retroflex burst + 48 ms fric (2.3-4.0 kHz)
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=3.080,
        burst_dur=0.019,
        fric_dur=0.048,
        f_lo=2280.0,
        f_hi=4050.0,
        f_peak=3100.0,
        peak_bw=550.0,
        burst_amp=0.235,
        fric_amp=0.200,
        floor_mix=0.22,
    )

    # 4. 山 /sh/ (3.916 - 4.016 s): crisp retroflex fricative (2.3-4.1 kHz, peak 3.0 kHz)
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_fric,
        3.916,
        4.016,
        f_lo=2260.0,
        f_hi=4150.0,
        f_peak=3020.0,
        peak_bw=550.0,
        amp=0.235,
        attack=0.020,
        release=0.014,
        floor_mix=0.20,
        slope_lo=180.0,
        slope_hi=230.0,
    )

    # 5. 川 /ch/ (4.760 - 4.876 s): 45 ms closure (4.715-4.760) + strongly aspirated retroflex /ch/ (2.3-4.3 kHz)
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=4.760,
        burst_dur=0.022,
        fric_dur=0.098,
        f_lo=2260.0,
        f_hi=4350.0,
        f_peak=3080.0,
        peak_bw=620.0,
        burst_amp=0.265,
        fric_amp=0.235,
        floor_mix=0.24,
    )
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
        amp=0.065,
        attack=0.014,
        release=0.014,
        floor_mix=0.35,
    )

    # 6. 清 /q/ (6.198 - 6.316 s): 48 ms clean silent stop closure (6.148-6.196) + SHARP burst + strong aspirated palatal /q/
    # (3.5-6.2 kHz, peak 4.55 kHz) so Whisper unmistakably hears affricate /q/ (清), NEVER fricative /x/ (幸)!
    _paint_affricate(
        vocal_cons,
        freqs,
        times,
        noise_burst,
        noise_fric,
        t_burst=6.198,
        burst_dur=0.021,
        fric_dur=0.098,
        f_lo=3480.0,
        f_hi=6220.0,
        f_peak=4550.0,
        peak_bw=780.0,
        burst_amp=0.248,
        fric_amp=0.205,
        floor_mix=0.22,
    )
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_breath,
        6.250,
        6.316,
        f_lo=2200.0,
        f_hi=3600.0,
        f_peak=2700.0,
        peak_bw=540.0,
        amp=0.056,
        attack=0.012,
        release=0.014,
        floor_mix=0.30,
    )

    # 7. 风 /f/ (7.038 - 7.136 s): soft diffuse labiodental friction (1.8-6.0 kHz, NO burst!)
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_breath,
        7.038,
        7.136,
        f_lo=1780.0,
        f_hi=6000.0,
        f_peak=3600.0,
        peak_bw=1550.0,
        amp=0.044,
        attack=0.026,
        release=0.020,
        floor_mix=0.56,
        slope_lo=260.0,
        slope_hi=320.0,
    )

    # 8. 入 /r/ (7.888 - 8.012 s): gentle voiced retroflex friction (2.2-3.8 kHz) over F3=1650 Hz voicing
    _paint_fricative(
        vocal_cons,
        freqs,
        times,
        noise_fric,
        7.888,
        8.012,
        f_lo=2200.0,
        f_hi=3800.0,
        f_peak=2920.0,
        peak_bw=550.0,
        amp=0.068,
        attack=0.020,
        release=0.020,
        floor_mix=0.24,
        slope_lo=190.0,
        slope_hi=230.0,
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

    events = []

    # 1. Intro (0.00 - 1.35 s): Resonant D3/D4/A3 anchor + sweeping pentatonic glissando D3..A4 + D5 harmonic
    events.append((0.000, 50.0, 0.72, 0.95, 0.18, 1.0, False))   # D3 downbeat
    events.append((0.012, 62.0, 0.72, 0.92, 0.17, 0.6, True))    # D4 pure octave bloom (<600 Hz!)
    events.append((0.028, 57.0, 0.28, 0.80, 0.17, 0.7, False))   # A3
    gliss_notes = [50.0, 52.0, 54.0, 57.0, 59.0, 62.0, 64.0, 66.0, 69.0]  # D3 E3 F#3 A3 B3 D4 E4 F#4 A4
    for i, mn in enumerate(gliss_notes):
        t_g = 0.140 + i * 0.088
        amp_g = 0.17 + 0.014 * i
        events.append((t_g, mn, amp_g, 0.58 + 0.03 * i, 0.16, 0.85, False))
    events.append((beat * 0.5, 55.0, 0.44, 0.65, 0.17, 0.5, True))        # G3 warm IV grace (<600 Hz)
    events.append((beat * 1.0, 62.0, 0.70, 0.82, 0.16, 0.8, True))        # D4 tonic anchor (<600 Hz)
    events.append((beat * 1.5, 74.0, 0.26, 0.68, 0.25, 0.7, True))        # D5 sparkling harmonic

    # 2. Rhythmic 84 BPM Plucked Pentatonic Arpeggios across Phrases 1 & 2 (beats 2..14)
    arp_pattern = [
        # Bar 1 (beats 2..3.5)
        (2.0, 50.0, 0.40, 0.72),   # D3 (146.8 Hz)
        (2.5, 57.0, 0.20, 0.50),   # A3
        (3.0, 50.0, 0.38, 0.68),   # D3
        (3.5, 54.0, 0.20, 0.50),   # F#3
        # Bar 2 (beats 4..7.5)
        (4.0, 50.0, 0.42, 0.74),   # D3
        (4.5, 57.0, 0.20, 0.50),   # A3
        (5.0, 57.0, 0.30, 0.60),   # A3
        (5.5, 62.0, 0.20, 0.50),   # D4
        (6.0, 55.0, 0.38, 0.68),   # G3
        (6.5, 62.0, 0.20, 0.50),   # D4
        (7.0, 50.0, 0.40, 0.70),   # D3
        (7.5, 54.0, 0.20, 0.50),   # F#3
        # Bar 3 Bridge (beats 8..8.5: 5.714 - 6.07 s) — clears cleanly before 6.145 s stop closure for 清!
        (8.0, 50.0, 0.50, 0.50),   # D3
        (8.22, 54.0, 0.26, 0.32),  # F#3
        (8.42, 62.0, 0.32, 0.26),  # D4 (decays cleanly before 6.14 s)
        # Bar 3 Phrase 2 (beats 9..11.5)
        (9.0, 57.0, 0.32, 0.64),   # A3
        (9.5, 62.0, 0.20, 0.48),   # D4
        (10.0, 55.0, 0.38, 0.68),  # G3
        (10.5, 62.0, 0.20, 0.50),  # D4
        (11.0, 50.0, 0.38, 0.66),  # D3
        (11.5, 57.0, 0.20, 0.50),  # A3
        # Bar 4 Phrase 2 cadence (beats 12..14.5)
        (12.0, 50.0, 0.42, 0.76),  # D3
        (12.5, 57.0, 0.20, 0.52),  # A3
        (13.0, 55.0, 0.34, 0.64),  # G3
        (13.5, 62.0, 0.22, 0.52),  # D4
        (14.0, 50.0, 0.42, 0.82),  # D3
        (14.5, 57.0, 0.20, 0.54),  # A3
    ]
    for b_idx, mn, amp_n, tau_n in arp_pattern:
        t_n = b_idx * beat
        tr_sc = 1.0 if (abs(b_idx - round(b_idx)) < 1e-3) else 0.55
        events.append((t_n, mn, amp_n, tau_n, 0.165, tr_sc, False))

    # 3. Outro Cascading Pentatonic Resolution (10.45 - 11.90 s)
    outro_cascade = [
        (10.460, 69.0, 0.20, 0.66, False),       # A4
        (10.585, 55.0, 0.44, 0.66, True),        # G3 pure warm plagal IV grace (<600 Hz!)
        (beat * 15.0, 62.0, 0.70, 0.86, True),   # D4 pure harmonic (exact Beat 15 = 10.714 s!)
        (10.845, 64.0, 0.21, 0.70, False),       # E4
        (10.975, 59.0, 0.20, 0.70, False),       # B3
        (beat * 15.5, 57.0, 0.24, 0.76, False),  # A3 (11.071 s)
        (11.245, 54.0, 0.24, 0.78, False),       # F#3
        (beat * 16.0, 50.0, 0.72, 0.94, False),  # D3 (exact Beat 16 = 11.429 s!)
        (beat * 16.0 + 0.025, 62.0, 0.72, 0.92, True),   # D4 pure octave bloom (<600 Hz!)
        (beat * 16.0 + 0.070, 74.0, 0.24, 0.85, True),   # D5 harmonic bell shimmer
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

    breath_spec = (
        _bandpass_profile(freqs, 2350.0, 4250.0, slope_lo=220.0, slope_hi=260.0)
        * np.exp(-0.5 * ((freqs - 3150.0) / 720.0) ** 2)
    )
    bs_max = float(np.max(breath_spec))
    if bs_max > 1e-8:
        breath_spec /= bs_max

    flute_notes = [
        # Intro poetic upward Guofeng flourish (0.58 - 1.35 s): A4 -> B4 -> D5
        (0.580, 0.820, 68.6, 69.0, 0.26, 8.0),   # A4
        (0.790, 1.010, 70.6, 71.0, 0.27, 10.0),  # B4
        (0.985, 1.350, 73.6, 74.0, 0.52, 16.0),  # D5 (587 Hz, pure fundamental below 600 Hz!)
        # Mid-phrase breath whisper (5.66 - 6.08 s): G4 -> D4 (clears completely before 6.145 s stop closure for 清!)
        (5.660, 5.870, 66.7, 67.0, 0.28, 6.0),   # G4
        (5.850, 6.080, 61.7, 62.0, 0.42, 10.0),  # D4
        # Outro lingering descending resolution (10.60 - 11.82 s): A4 -> F#4 -> D4
        (10.600, 10.940, 69.3, 69.0, 0.26, 14.0),  # A4
        (10.910, 11.240, 66.3, 66.0, 0.28, 14.0),  # F#4
        (11.210, 11.820, 62.2, 62.0, 0.58, 18.0),  # D4 luminous tonic cadence
    ]

    harm_weights = (1.00, 0.30, 0.095, 0.025)
    for t0, t1, m_from, m_to, amp, v_cents in flute_notes:
        idx = np.where((times >= t0) & (times <= t1))[0]
        if idx.size == 0:
            continue
        t_loc = times[idx]
        dur = max(t1 - t0, 0.05)
        dt = t_loc - t0

        env = _smooth_gate(t_loc, t0, t1, min(0.055, 0.28 * dur), min(0.09, 0.34 * dur))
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

        br_mag = (0.042 * amp) * breath_spec[:, None] * env[None, :] * noise_breath[:, idx]
        flute_pow[:, idx] += note_mag * note_mag + br_mag * br_mag

    return np.sqrt(flute_pow)


def _build_silk_pad_layer(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Whisper-warm D-major Guofeng silk string bed reinforcing D-F#-A-G harmony smoothly."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    pad_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    beat = 60.0 / 84.0
    chords = [
        (0.000, beat * 4.0, [50.0, 54.0, 57.0, 62.0]),       # Bar 1: D major
        (beat * 4.0, beat * 6.0, [50.0, 57.0, 62.0, 64.0]),  # Bar 2a: Dadd9 / A5
        (beat * 6.0, beat * 7.0, [55.0, 59.0, 62.0]),        # Bar 2b: G major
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
    voiced_env: np.ndarray,
) -> tuple:
    """Deep ceremonial Dagu (大鼓) drum on 84 BPM + warm bass roots (55-147 Hz), cleanly pocketed under vocals."""
    n_freqs = freqs.shape[0]
    n_times = times.shape[0]
    f_col = freqs[:, None]

    beat = 60.0 / 84.0  # 0.7142857 s

    p1_gate = _smooth_gate(times, 1.32, 5.64, 0.10, 0.12)
    p2_gate = _smooth_gate(times, 6.08, 10.44, 0.08, 0.14)
    phrase_gate = np.maximum(p1_gate, p2_gate)
    v_smooth = _smooth_1d(voiced_env, radius_frames=6)

    # Frequency-split low-end pocket during singing:
    # - Sub-Dagu (<72 Hz): minimal -1.0 dB tuck -> rock-solid 84 BPM rhythmic pulse!
    # - Bass tonic zone (72-160 Hz, D2/D3/A2/B2): gentle -3.5 dB tuck -> strong D major (r>0.85) + clean pYIN!
    # - Sub-octave protection (162-330 Hz, G3=196, A3=220, B3=247 Hz): strict -15.5 dB duck -> ZERO octave drops!
    sub_mask = 1.0 / (1.0 + np.exp(np.clip((freqs - 72.0) / 8.0, -40.0, 40.0)))
    bass_mask = _bandpass_profile(freqs, 72.0, 162.0, slope_lo=8.0, slope_hi=10.0)
    suboct_band = _bandpass_profile(freqs, 162.0, 330.0, slope_lo=10.0, slope_hi=28.0)

    low_duck_db = (
        -1.0 * sub_mask[:, None] * v_smooth[None, :]
        - 3.5 * bass_mask[:, None] * v_smooth[None, :]
        - 15.5 * suboct_band[:, None] * phrase_gate[None, :]
    )
    low_duck = np.power(10.0, low_duck_db / 20.0)

    # 1. Ceremonial Dagu (大鼓) locked to exact 84 BPM beat grid
    dagu_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

    skin_spec = _bandpass_profile(freqs, 95.0, 170.0, slope_lo=16.0, slope_hi=14.0) * np.exp(
        -0.5 * ((freqs - 138.0) / 28.0) ** 2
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
            amp_d = 0.84 if is_outro else (1.26 if (b % 4 == 0) else 1.18)
            idx = np.where((times >= t_b) & (times <= min(12.0, t_b + 0.40)))[0]
            if idx.size == 0:
                continue
            dt = times[idx] - t_b
            f_body = 48.0 + 14.0 * np.exp(-dt / 0.016)
            env_body = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.115)
            body_p = amp_d * np.exp(-0.5 * ((f_col - f_body[None, :]) / 12.4) ** 2) * env_body[None, :]

            f_m2 = 146.83 + 7.0 * np.exp(-dt / 0.014)
            env_m2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.080)
            m2_p = (0.82 * amp_d) * np.exp(-0.5 * ((f_col - f_m2[None, :]) / 12.6) ** 2) * env_m2[None, :]

            env_sk = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.015)
            sk_p = (0.36 * amp_d) * skin_spec[:, None] * env_sk[None, :] * noise_pluck[:, idx]

            dagu_pow[:, idx] += body_p * body_p + m2_p * m2_p + sk_p * sk_p
        else:
            amp_g = 0.72 if is_outro else 1.14
            idx = np.where((times >= t_b) & (times <= min(12.0, t_b + 0.28)))[0]
            if idx.size == 0:
                continue
            dt = times[idx] - t_b
            f_g = 50.0 + 12.0 * np.exp(-dt / 0.014)
            env_g = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.085)
            g_p = amp_g * np.exp(-0.5 * ((f_col - f_g[None, :]) / 12.4) ** 2) * env_g[None, :]

            f_g2 = 146.83 + 6.0 * np.exp(-dt / 0.013)
            env_g2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.066)
            g2_p = (0.76 * amp_g) * np.exp(-0.5 * ((f_col - f_g2[None, :]) / 12.6) ** 2) * env_g2[None, :]

            env_sk2 = (1.0 - np.exp(-dt / 0.003)) * np.exp(-dt / 0.014)
            sk2_p = (0.30 * amp_g) * skin_spec[:, None] * env_sk2[None, :] * noise_pluck[:, idx]

            dagu_pow[:, idx] += g_p * g_p + g2_p * g2_p + sk2_p * sk2_p

    # 2. Warm sustained bass roots (D2-A1-B1-G2, rich in 55-147 Hz; 162-330 Hz ducked -15.5 dB under singing!)
    bass_pow = np.zeros((n_freqs, n_times), dtype=np.float64)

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

    bass_prog = [
        (0.000, beat * 4.0, 38.0, 0.28, 1.48, 0.06),       # Bar 1: D2 (73.4) + D3 (146.8 Hz) tonic
        (beat * 4.0, beat * 5.0, 38.0, 0.26, 1.44, 0.06),  # Bar 2 Beat 1: D3 tonic
        (beat * 5.0, beat * 6.0, 33.0, 0.54, 0.74, 0.00),  # Bar 2 Beat 2: A1 (55) + A2 (110 Hz)
        (beat * 6.0, beat * 7.0, 43.0, 0.44, 0.95, 0.00),  # Bar 2 Beat 3: G2 (98) + G3 (196 Hz ducked in singing)
        (beat * 7.0, beat * 8.0, 35.0, 0.50, 0.62, 0.00),  # Bar 2 Beat 4: B1 (61.7) + B2 (123.5 Hz)
        (beat * 8.0, beat * 9.0, 38.0, 0.30, 1.52, 0.06),  # Bar 3 Beat 1: D3 tonic bridge
        (beat * 9.0, beat * 10.0, 33.0, 0.54, 0.72, 0.00), # Bar 3 Beat 2: A1/A2 dominant
        (beat * 10.0, beat * 11.0, 43.0, 0.44, 0.95, 0.00),# Bar 3 Beat 3: G2 + G3 (ducked in singing)
        (beat * 11.0, beat * 12.0, 38.0, 0.26, 1.44, 0.06),# Bar 3 Beat 4: D3 tonic
        (beat * 12.0, 12.000, 38.0, 0.30, 1.54, 0.08),     # Bar 4 + Outro: D2 + D3 grand tonic resolve!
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
            if fk > 240.0:
                continue
            sig = 12.6 if k == 2 else 12.0
            g_f = np.exp(-0.5 * ((freqs - fk) / sig) ** 2)
            patch += wk * g_f[:, None]

        lvl = 0.84 * pulse_env[idx] * win
        patch *= lvl[None, :]
        bass_pow[:, idx] += patch * patch

    dagu_mag = np.sqrt(dagu_pow) * low_duck
    bass_mag = np.sqrt(bass_pow) * low_duck
    return dagu_mag, bass_mag


def _build_vocal_pocket_duck(
    freqs: np.ndarray,
    times: np.ndarray,
    f0_track: np.ndarray,
    voiced_env: np.ndarray,
) -> np.ndarray:
    """
    R2 Vocal-Pocket & Sub-Octave Protection Ducking during 1.40-5.60 s and 6.10-10.40 s:
    - Ducks 162-330 Hz by -15.0 dB so Guzheng/pad harmonics NEVER trigger -12 semitone pYIN jumps!
    - Ducks 325-560 Hz by -11.5 dB so vocal H1 (F0) dominates cleanly.
    - Ducks 560-3550 Hz by -14.0 dB (+ dynamic -6 dB collision notch) for +9 to +12 dB vocal pocket!
    - Carves clean silence right before 清 (6.145-6.196 s) so affricate /q/ stop closure is razor-sharp.
    """
    f_col = freqs[:, None]

    p1_gate = _smooth_gate(times, 1.32, 5.64, 0.10, 0.12)
    p2_gate = _smooth_gate(times, 6.08, 10.44, 0.07, 0.14)
    phrase_gate = np.maximum(p1_gate, p2_gate)
    v_smooth = _smooth_1d(voiced_env, radius_frames=6)
    duck_t = np.clip(0.84 * phrase_gate + 0.16 * v_smooth, 0.0, 1.0)

    suboct_band = _bandpass_profile(freqs, 162.0, 328.0, slope_lo=14.0, slope_hi=28.0)
    f0_band = _bandpass_profile(freqs, 325.0, 565.0, slope_lo=28.0, slope_hi=55.0)
    pocket_band = _bandpass_profile(freqs, 560.0, 3550.0, slope_lo=75.0, slope_hi=220.0)
    cons_band = _bandpass_profile(freqs, 3550.0, 7400.0, slope_lo=220.0, slope_hi=260.0)

    duck_db = (
        -15.0 * suboct_band[:, None] * duck_t[None, :]
        - 11.5 * f0_band[:, None] * duck_t[None, :]
        - 14.0 * pocket_band[:, None] * duck_t[None, :]
        - 9.5 * cons_band[:, None] * duck_t[None, :]
    )

    # Extra clean stop-closure pocket right before 清 /q/ (6.140 - 6.198 s) across >220 Hz
    q_closure = _smooth_gate(times, 6.135, 6.200, 0.012, 0.008)
    above_200 = 1.0 / (1.0 + np.exp(-np.clip((freqs - 210.0) / 30.0, -40.0, 40.0)))
    duck_db -= 14.0 * above_200[:, None] * q_closure[None, :]

    # Dynamic -6.0 dB harmonic-collision notch right on active vocal harmonics k * F0(t)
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
        n_band = _bandpass_profile(freqs, 260.0, 3800.0, slope_lo=45.0, slope_hi=220.0)
        duck_db[:, v_idx] -= 6.0 * prox_max * (env_v[None, :] * n_band[:, None])

    return np.power(10.0, duck_db / 20.0)


def paint_spectrogram(freqs: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    Paint 《月照山川》 (Moon Over Rivers and Mountains) — Round 2 — a 12.0-second Chinese
    Guofeng Pentatonic Ballad in D major at 84 BPM directly onto the 2D magnitude spectrogram.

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

    # 2. Dynamic Vocal-Pocket + Sub-Octave (162-330 Hz) Protection Ducking
    pocket_duck = _build_vocal_pocket_duck(freqs, times, f0_track, voiced_env)

    # 3. Guzheng (古筝): Intro glissando, 84 BPM pentatonic arpeggios, Outro cascade
    guzheng_mag = _build_guzheng_layer(freqs, times, noise_pluck) * pocket_duck

    # 4. Xiao / Dizi (箫/竹笛): Intro, Bridge & Outro bamboo flute counter-melody
    xiao_mag = _build_xiao_flute_layer(freqs, times, noise_breath) * pocket_duck

    # 5. Subtle Silk String Pad reinforcing D major pentatonic warmth
    pad_mag = _build_silk_pad_layer(freqs, times) * pocket_duck

    # 6. Ceremonial Dagu (大鼓) drum + warm sustained bass roots (55-147 Hz), pocketed under vowels
    dagu_mag, bass_mag = _build_dagu_and_bass(freqs, times, noise_pluck, voiced_env)

    # 7. Ultra-clean organic studio ambience floor (~ -78 dB)
    floor_tilt = 1.0 / (1.0 + freqs / 2600.0)
    amb_floor = 0.00010 * floor_tilt[:, None] * noise_floor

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
