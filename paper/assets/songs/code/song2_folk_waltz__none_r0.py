import numpy as np
import math


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _make_stft_speckle(rng: np.random.Generator, n_freq: int, n_time: int, floor_lift: float = 0.35) -> np.ndarray:
    """Generate realistic 2D STFT-correlated Rayleigh-like magnitude speckle (mean RMS ~ 1.0)."""
    re = rng.standard_normal((n_freq, n_time))
    im = rng.standard_normal((n_freq, n_time))

    # 3-bin frequency correlation (Hann main-lobe correlation)
    re_p = np.pad(re, ((1, 1), (0, 0)), mode="edge")
    im_p = np.pad(im, ((1, 1), (0, 0)), mode="edge")
    re = 0.25 * re_p[:-2, :] + 0.50 * re_p[1:-1, :] + 0.25 * re_p[2:, :]
    im = 0.25 * im_p[:-2, :] + 0.50 * im_p[1:-1, :] + 0.25 * im_p[2:, :]

    # 5-frame time correlation (87.5% STFT overlap correlation)
    re_q = np.pad(re, ((0, 0), (2, 2)), mode="edge")
    im_q = np.pad(im, ((0, 0), (2, 2)), mode="edge")
    re = (
        0.10 * re_q[:, :-4]
        + 0.20 * re_q[:, 1:-3]
        + 0.40 * re_q[:, 2:-2]
        + 0.20 * re_q[:, 3:-1]
        + 0.10 * re_q[:, 4:]
    )
    im = (
        0.10 * im_q[:, :-4]
        + 0.20 * im_q[:, 1:-3]
        + 0.40 * im_q[:, 2:-2]
        + 0.20 * im_q[:, 3:-1]
        + 0.10 * im_q[:, 4:]
    )

    mag = np.sqrt(re * re + im * im)
    rms = float(np.sqrt(np.mean(mag * mag) + 1e-12))
    mag = mag / rms
    mag = floor_lift + (1.0 - floor_lift) * mag
    mag /= float(np.sqrt(np.mean(mag * mag) + 1e-12))
    return mag


def _interp_knots_smooth(times_s: np.ndarray, knots: list, log_cols: tuple = ()) -> list:
    """Interpolate strictly-increasing time knots with C1 smoothstep easing."""
    arr = np.asarray(knots, dtype=np.float64)
    t_k = arr[:, 0]
    n_k = t_k.shape[0]
    n_cols = arr.shape[1] - 1

    idx = np.searchsorted(t_k, times_s, side="right") - 1
    idx = np.clip(idx, 0, n_k - 2)
    t0 = t_k[idx]
    t1 = t_k[idx + 1]
    u = np.clip((times_s - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)

    out = []
    for c in range(n_cols):
        v0 = arr[idx, c + 1]
        v1 = arr[idx + 1, c + 1]
        if c in log_cols:
            val = np.exp((1.0 - s) * np.log(np.maximum(v0, 1.0)) + s * np.log(np.maximum(v1, 1.0)))
        else:
            val = (1.0 - s) * v0 + s * v1
        out.append(val)
    return out


def _cascade_resonator(f_col: np.ndarray, f_center: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """Single 2-pole Klatt/Fant vocal-tract resonator normalized to 1.0 at DC."""
    half_bw = 0.5 * bw
    num = f_center * f_center + half_bw * half_bw
    d_minus = (f_col - f_center) ** 2 + half_bw * half_bw
    d_plus = (f_col + f_center) ** 2 + half_bw * half_bw
    return num / np.sqrt(d_minus * d_plus + 1e-12)


def _apply_reverb_power(src_mag: np.ndarray, freqs_hz: np.ndarray, dt: float, rt_low: float, rt_high: float) -> np.ndarray:
    """Causal frequency-dependent exponential decay tail directly in the 2D STFT power domain."""
    n_freq, n_time = src_mag.shape
    src_pow = src_mag * src_mag

    # Shorter decay at high frequencies (warm wooden room absorption)
    f_norm = np.clip(freqs_hz / 4500.0, 0.0, 1.0)
    tau_f = rt_low * ((rt_high / max(rt_low, 1e-4)) ** (f_norm ** 0.85))
    alpha = np.exp(-dt / np.maximum(tau_f, 1e-4))
    one_minus_alpha = 1.0 - alpha

    rev_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    state = np.zeros(n_freq, dtype=np.float64)
    for t_i in range(n_time):
        state = alpha * state + one_minus_alpha * src_pow[:, t_i]
        rev_pow[:, t_i] = state
    return rev_pow


def _smooth_gate(times_s: np.ndarray, t_start: float, t_end: float, attack_s: float, release_s: float) -> np.ndarray:
    """Smooth raised-cosine temporal gate on [t_start, t_end]."""
    env = np.zeros_like(times_s, dtype=np.float64)
    if t_end <= t_start:
        return env
    atk = max(attack_s, 1e-4)
    rel = max(release_s, 1e-4)
    u_up = np.clip((times_s - t_start) / atk, 0.0, 1.0)
    u_dn = np.clip((t_end - times_s) / rel, 0.0, 1.0)
    up = 0.5 - 0.5 * np.cos(math.pi * u_up)
    dn = 0.5 - 0.5 * np.cos(math.pi * u_dn)
    env = up * dn
    env[(times_s < t_start) | (times_s > t_end)] = 0.0
    return env


def _paint_guitar_and_bass(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    dt: float,
    df: float,
    speckle_pluck: np.ndarray,
) -> tuple:
    """Paint warm 3/4 acoustic folk guitar arpeggios and resonant acoustic bass directly on 2D STFT."""
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    guitar_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    bass_pow = np.zeros((n_freq, n_time), dtype=np.float64)

    # Acoustic guitar body resonance curve (Helmholtz A0 ~105 Hz, main top T1 ~215 Hz, warm wood ~430 Hz)
    body_eq = (
        1.0
        + 0.48 * np.exp(-0.5 * ((freqs_hz - 105.0) / 32.0) ** 2)
        + 0.40 * np.exp(-0.5 * ((freqs_hz - 215.0) / 55.0) ** 2)
        + 0.20 * np.exp(-0.5 * ((freqs_hz - 430.0) / 120.0) ** 2)
        + 0.18 * np.exp(-0.5 * ((freqs_hz - 2050.0) / 680.0) ** 2)
    ) / np.sqrt(1.0 + (freqs_hz / 5200.0) ** 4)

    # Pluck transient spectral templates (low wood knock + crisp nail/pick attack)
    wood_shape = np.exp(-0.5 * ((freqs_hz - 220.0) / 115.0) ** 2)
    wood_shape[freqs_hz < 65.0] *= np.clip((freqs_hz[freqs_hz < 65.0] - 30.0) / 35.0, 0.0, 1.0)
    pick_shape = (
        np.exp(-0.5 * ((freqs_hz - 2900.0) / 1250.0) ** 2)
        * np.clip((freqs_hz - 900.0) / 600.0, 0.0, 1.0)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5800.0) ** 4))
    )

    # 6 bars of 3/4 Waltz at 90 BPM (beat = 0.6667 s, eighth = 0.3333 s, bar = 2.000 s)
    # Chord progression: G (Bar 1) - Em7 (Bar 2) - Cadd9 -> C (Bar 3) - D (Bar 4) - G (Bar 5) - Gmaj7 -> G (Bar 6)
    # Each entry: (t_onset_s, midi_note, velocity, decay_base_s, pluck_pos, transient_scale)
    guitar_notes = [
        # Bar 1 (0.0-2.0 s): G major Intro showcase (G2-D3-G3-B3-D4)
        (0.016, 43, 1.00, 2.50, 0.20, 1.00),  # G2
        (0.028, 55, 0.42, 1.70, 0.19, 0.55),  # G3 gentle rolled companion
        (0.333, 50, 0.72, 1.95, 0.21, 0.85),  # D3
        (0.667, 55, 0.78, 1.80, 0.19, 0.90),  # G3
        (1.000, 59, 0.82, 1.65, 0.18, 0.92),  # B3
        (1.333, 62, 0.84, 1.55, 0.18, 0.95),  # D4 (leads into singer's D4!)
        (1.667, 59, 0.52, 1.35, 0.20, 0.45),  # B3
        # Bar 2 (2.0-4.0 s): Em7 (E2-B2-D3-G3-B3-D4)
        (2.000, 40, 0.96, 2.60, 0.21, 0.60),  # E2
        (2.333, 47, 0.62, 1.85, 0.20, 0.45),  # B2
        (2.667, 50, 0.64, 1.65, 0.20, 0.45),  # D3
        (2.680, 55, 0.48, 1.55, 0.19, 0.35),  # G3
        (3.000, 59, 0.56, 1.45, 0.19, 0.40),  # B3
        (3.333, 55, 0.58, 1.50, 0.19, 0.42),  # G3
        (3.346, 62, 0.44, 1.35, 0.18, 0.35),  # D4
        (3.667, 59, 0.50, 1.35, 0.20, 0.38),  # B3
        # Bar 3 (4.0-6.0 s): Cadd9 (C3-E3-G3-D4) -> Breath Roll C (5.70-6.00 s)
        (4.000, 48, 0.94, 2.35, 0.21, 0.60),  # C3
        (4.333, 55, 0.62, 1.65, 0.19, 0.42),  # G3
        (4.667, 52, 0.54, 1.60, 0.20, 0.40),  # E3
        (4.680, 62, 0.58, 1.45, 0.18, 0.40),  # D4
        (5.000, 55, 0.54, 1.50, 0.19, 0.38),  # G3
        (5.333, 48, 0.64, 1.85, 0.21, 0.42),  # C3
        (5.346, 52, 0.50, 1.50, 0.20, 0.35),  # E3
        # Tender Breath Guitar Roll: C -> D (5.70-6.40 s)
        (5.700, 48, 0.80, 1.80, 0.20, 0.85),  # C3
        (5.800, 52, 0.70, 1.55, 0.19, 0.82),  # E3
        (5.900, 55, 0.74, 1.45, 0.18, 0.85),  # G3
        (5.970, 60, 0.68, 1.30, 0.17, 0.82),  # C4
        # Bar 4 (6.0-8.0 s): D major (D3-A3-D4-F#4)
        (6.020, 50, 0.96, 2.35, 0.21, 0.90),  # D3
        (6.140, 57, 0.76, 1.65, 0.19, 0.85),  # A3
        (6.260, 62, 0.78, 1.50, 0.18, 0.85),  # D4
        (6.370, 66, 0.66, 1.35, 0.18, 0.78),  # F#4
        (6.667, 57, 0.58, 1.50, 0.20, 0.40),  # A3
        (7.000, 62, 0.56, 1.40, 0.19, 0.40),  # D4
        (7.333, 45, 0.60, 1.95, 0.21, 0.45),  # A2 gentle bass color
        (7.346, 57, 0.52, 1.45, 0.20, 0.38),  # A3
        (7.667, 62, 0.48, 1.35, 0.19, 0.35),  # D4
        # Bar 5 (8.0-10.0 s): G major home resolution (G2-D3-G3-B3-D4)
        (8.000, 43, 0.98, 2.65, 0.21, 0.60),  # G2
        (8.333, 50, 0.62, 1.80, 0.20, 0.42),  # D3
        (8.667, 55, 0.64, 1.65, 0.19, 0.42),  # G3
        (8.680, 59, 0.54, 1.50, 0.19, 0.35),  # B3
        (9.000, 62, 0.52, 1.45, 0.18, 0.38),  # D4
        (9.333, 55, 0.56, 1.55, 0.19, 0.40),  # G3
        (9.667, 50, 0.54, 1.65, 0.20, 0.40),  # D3
        # Bar 6 (10.0-12.0 s): Outro rolled Gmaj7 -> G fading softly
        (10.000, 43, 0.80, 2.20, 0.21, 0.65),  # G2
        (10.220, 50, 0.58, 1.75, 0.20, 0.65),  # D3
        (10.400, 55, 0.72, 1.65, 0.19, 0.82),  # G3 (Gmaj7 roll begins)
        (10.540, 59, 0.74, 1.55, 0.18, 0.82),  # B3
        (10.680, 62, 0.76, 1.45, 0.18, 0.84),  # D4
        (10.820, 66, 0.72, 1.25, 0.17, 0.82),  # F#4 (luminous maj7)
        # Final resolved rolled G chord
        (11.120, 43, 0.76, 1.65, 0.21, 0.75),  # G2
        (11.210, 50, 0.66, 1.50, 0.20, 0.72),  # D3
        (11.300, 55, 0.68, 1.40, 0.19, 0.72),  # G3
        (11.390, 59, 0.66, 1.30, 0.18, 0.70),  # B3
        (11.480, 62, 0.64, 1.20, 0.18, 0.68),  # D4
        (11.570, 67, 0.54, 1.15, 0.17, 0.65),  # G4 (warm F#4 -> G4 resolution!)
    ]

    for t0, midi_n, vel, tau0, pluck_p, tr_scale in guitar_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.012) / dt)))
        if t_idx0 >= n_time:
            continue

        # Subtle acoustic string inharmonicity (higher on wound bass strings)
        inharm_b = 0.00011 if midi_n < 52 else 0.000055
        n_max = min(26, int(7600.0 / f0))

        # Pluck wood-body & pick transient (crisp ~14 ms burst at onset)
        tr_end = min(n_time, t_idx0 + int(math.ceil(0.090 / dt)))
        if tr_end > t_idx0:
            t_loc = times_s[t_idx0:tr_end] - t0
            t_pos = np.maximum(t_loc, 0.0)
            atk_tr = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.008) / 0.012, 0.0, 1.0))
            wood_env = atk_tr * np.exp(-t_pos / 0.018)
            pick_env = atk_tr * np.exp(-t_pos / 0.011)
            wood_env[t_loc < -0.008] = 0.0
            pick_env[t_loc < -0.008] = 0.0

            sp = speckle_pluck[:, t_idx0:tr_end]
            tr_mag = (
                vel
                * tr_scale
                * (0.042 * wood_shape[:, None] * wood_env[None, :] + 0.017 * pick_shape[:, None] * pick_env[None, :])
                * sp
            )
            guitar_pow[:, t_idx0:tr_end] += tr_mag * tr_mag

        # Discrete plucked string harmonics with faster upper-harmonic decay
        for k in range(1, n_max + 1):
            fk = k * f0 * math.sqrt(1.0 + inharm_b * k * k)
            if fk >= freqs_hz[-1] - 40.0:
                break

            # Frequency-dependent exponential damping (upper harmonics decay much faster!)
            tau_k = tau0 / (1.0 + 0.62 * ((fk / 380.0) ** 1.38))
            dur_k = min(12.0 - t0, 5.2 * tau_k + 0.02)
            t_idx1 = min(n_time, int(math.ceil((t0 + dur_k) / dt)) + 1)
            if t_idx1 <= t_idx0:
                continue

            # Local frequency slice (+/- 5.5 sigma -> zero approximation error, blazing fast)
            sigma_k = 13.0 + 0.0005 * fk
            f_idx0 = max(0, int(math.floor((fk - 5.5 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk + 5.5 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue

            # Pluck-position comb + harmonic rolloff + guitar body resonance
            comb_k = abs(math.sin(k * math.pi * pluck_p)) + 0.24
            amp_k = vel * comb_k / (k ** 1.16)
            if k == 1 and midi_n < 52:
                amp_k *= 1.18  # warm resonant guitar bass fundamental

            f_slice = freqs_hz[f_idx0:f_idx1]
            g_f = np.exp(-0.5 * ((f_slice - fk) / sigma_k) ** 2) * body_eq[f_idx0:f_idx1]

            t_loc = times_s[t_idx0:t_idx1] - t0
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.014, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            env_t = atk_env * dec_env
            env_t[t_loc < -0.006] = 0.0

            h_mag = amp_k * g_f[:, None] * env_t[None, :]
            guitar_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    # Warm resonant acoustic upright/thumb bass foundation (G2, E2, C3, D3, G2, G2) strictly below ~550 Hz
    bass_notes = [
        (0.016, 43, 0.95, 2.05),   # Bar 1: G2
        (2.000, 40, 1.00, 2.15),   # Bar 2: E2
        (4.000, 48, 0.92, 1.85),   # Bar 3: C3
        (5.700, 48, 0.60, 0.45),   # Breath roll: C3 gentle pickup
        (6.020, 50, 0.94, 2.00),   # Bar 4: D3
        (8.000, 43, 1.00, 2.25),   # Bar 5: G2
        (10.000, 43, 0.78, 1.35),  # Bar 6: G2
        (11.120, 43, 0.72, 1.20),  # Outro final G2
    ]
    bass_h_weights = (1.00, 0.56, 0.24, 0.09, 0.03)

    for t0, midi_n, vel, tau0 in bass_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.012) / dt)))
        if t_idx0 >= n_time:
            continue

        for k, w_k in enumerate(bass_h_weights, start=1):
            fk = k * f0
            if fk > 650.0:
                break
            tau_k = tau0 / (1.0 + 0.42 * (k - 1))
            dur_k = min(12.0 - t0, 4.8 * tau_k + 0.03)
            t_idx1 = min(n_time, int(math.ceil((t0 + dur_k) / dt)) + 1)
            if t_idx1 <= t_idx0:
                continue

            sigma_k = 12.8
            f_idx0 = max(0, int(math.floor((fk - 5.5 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk + 5.5 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue

            f_slice = freqs_hz[f_idx0:f_idx1]
            g_f = np.exp(-0.5 * ((f_slice - fk) / sigma_k) ** 2)

            t_loc = times_s[t_idx0:t_idx1] - t0
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.008) / 0.024, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            env_t = atk_env * dec_env
            env_t[t_loc < -0.008] = 0.0

            h_mag = (vel * w_k) * g_f[:, None] * env_t[None, :]
            bass_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    return np.sqrt(guitar_pow), np.sqrt(bass_pow)


def _paint_lead_vocal(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    speckle_cons: np.ndarray,
) -> tuple:
    """Paint intelligible English folk singing: discrete glottal harmonics + 5-pole cascade formants + consonants."""
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    f_col = freqs_hz[:, None]

    # Exact melody pitches (G major folk ballad)
    D4 = _midi_to_hz(62)  # 293.665 Hz
    E4 = _midi_to_hz(64)  # 329.628 Hz
    G4 = _midi_to_hz(67)  # 391.995 Hz
    A4 = _midi_to_hz(69)  # 440.000 Hz
    B4 = _midi_to_hz(71)  # 493.883 Hz

    # Vocal timeline knots:
    # (t, f0_hz, amp, F1, F2, F3, F4, B1, B2, B3, nasal, f_zero, constrict, vib_cents, breath)
    # Phrase 1 (1.50-5.68 s): "Silver moon shines so free" -> [D4, E4, G4, B4, A4, G4]
    # Phrase 2 (6.40-10.36 s): "Lead me home" -> [A4, B4, G4]
    voiced_knots = [
        # Intro silence
        (0.000, D4, 0.00, 465.0, 2280.0, 2950.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (1.605, D4 * 0.975, 0.00, 465.0, 1900.0, 2850.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "Sil-" (D4): /s/ (1.495-1.622) -> /ɪ/ (1.615-1.805) -> dark /ɫ/ (1.805-1.910)
        (1.625, D4 * 0.992, 0.78, 465.0, 2220.0, 2930.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.14),
        (1.665, D4,         0.85, 465.0, 2290.0, 2960.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (1.775, D4,         0.82, 465.0, 2260.0, 2940.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (1.825, D4,         0.60, 450.0, 1120.0, 2720.0, 3850.0, 80.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (1.895, D4 * 1.028, 0.54, 440.0, 990.0,  2650.0, 3850.0, 80.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),

        # "-ver" (E4): voiced /v/ (1.910-1.995) -> rhotic /ɚ/ (1.995-2.340) with classic low F3 ~ 1790 Hz
        (1.918, E4 * 0.985, 0.34, 380.0, 1060.0, 2400.0, 3800.0, 85.0, 120.0, 150.0, 0.00, 1050.0, 0.90, 0.0, 0.05),
        (1.985, E4,         0.34, 380.0, 1100.0, 2250.0, 3800.0, 85.0, 120.0, 150.0, 0.00, 1050.0, 0.90, 0.0, 0.05),
        (2.015, E4,         0.72, 515.0, 1440.0, 1850.0, 3750.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 0.0, 0.12),
        (2.075, E4,         0.76, 520.0, 1480.0, 1790.0, 3720.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 5.0, 0.10),
        (2.275, E4,         0.70, 515.0, 1460.0, 1780.0, 3720.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 6.0, 0.10),
        (2.330, E4 * 1.030, 0.50, 460.0, 1180.0, 2100.0, 3780.0, 80.0, 115.0, 140.0, 0.25, 1050.0, 0.00, 0.0, 0.06),

        # "moon" (G4): /m/ (2.345-2.460) -> /uː/ (2.460-3.010) -> /n/ (3.010-3.125)
        (2.355, G4 * 0.972, 0.54, 380.0, 950.0,  2500.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (2.405, G4,         0.56, 380.0, 950.0,  2520.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (2.452, G4,         0.56, 380.0, 940.0,  2520.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (2.475, G4,         0.88, 385.0, 960.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (2.590, G4,         0.92, 385.0, 940.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.09),
        (2.740, G4,         0.92, 385.0, 930.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 17.0, 0.09),
        (2.930, G4,         0.88, 390.0, 970.0,  2580.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 14.0, 0.10),
        (2.995, G4,         0.78, 395.0, 1650.0, 2680.0, 3850.0, 75.0, 115.0, 150.0, 0.15, 1750.0, 0.00, 4.0, 0.08),
        (3.018, G4,         0.54, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.105, G4,         0.46, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.128, G4,         0.00, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.00),

        # "shines" (B4): /ʃ/ (3.128-3.272) -> /aɪ/ (3.265-3.840) -> /n/ (3.840-3.920) -> /z/ (3.920-4.000)
        (3.255, B4 * 0.985, 0.00, 820.0, 1680.0, 2780.0, 3900.0, 85.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 0.0, 0.00),
        (3.278, B4 * 0.996, 0.92, 890.0, 1520.0, 2830.0, 3900.0, 85.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 0.0, 0.12),
        (3.330, B4,         1.00, 905.0, 1480.0, 2850.0, 3900.0, 85.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 4.0, 0.10),
        (3.510, B4,         1.00, 895.0, 1495.0, 2860.0, 3900.0, 85.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 17.0, 0.10),
        (3.640, B4,         0.96, 700.0, 1950.0, 2930.0, 3920.0, 80.0, 108.0, 142.0, 0.00, 1750.0, 0.00, 16.0, 0.10),
        (3.770, B4,         0.90, 495.0, 2430.0, 3010.0, 3940.0, 75.0, 110.0, 140.0, 0.00, 1750.0, 0.00, 10.0, 0.10),
        (3.828, B4,         0.80, 480.0, 2120.0, 2940.0, 3920.0, 75.0, 115.0, 145.0, 0.15, 1750.0, 0.00, 2.0, 0.08),
        (3.848, B4,         0.52, 460.0, 1850.0, 2850.0, 3900.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.912, B4,         0.48, 460.0, 1850.0, 2850.0, 3900.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.928, B4 * 0.990, 0.28, 450.0, 1800.0, 2800.0, 3900.0, 80.0, 120.0, 150.0, 0.00, 1750.0, 0.92, 0.0, 0.04),
        (3.988, B4 * 0.970, 0.22, 450.0, 1800.0, 2800.0, 3900.0, 80.0, 120.0, 150.0, 0.00, 1750.0, 0.92, 0.0, 0.04),
        (4.005, A4,         0.00, 530.0, 1450.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "so" (A4): /s/ (4.032-4.158) -> /oʊ/ (4.150-4.532)
        (4.142, A4,         0.00, 530.0, 1450.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (4.165, A4,         0.78, 535.0, 1180.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.12),
        (4.215, A4,         0.84, 530.0, 1060.0, 2640.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (4.340, A4,         0.82, 510.0, 1020.0, 2620.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 8.0, 0.10),
        (4.480, A4,         0.72, 435.0, 810.0,  2550.0, 3820.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.12),
        (4.532, G4,         0.00, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "free" (G4): /f/ (4.532-4.632) -> /ɹ/ (4.625-4.745, low F3!) -> expressive /iː/ (4.745-5.685)
        (4.618, G4 * 0.985, 0.00, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (4.640, G4 * 0.995, 0.68, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.12),
        (4.690, G4,         0.76, 415.0, 1320.0, 1670.0, 3780.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (4.745, G4,         0.90, 385.0, 2580.0, 3100.0, 3940.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 2.0, 0.10),
        (4.820, G4,         0.94, 380.0, 2660.0, 3160.0, 3950.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 6.0, 0.10),
        (5.020, G4,         0.95, 380.0, 2670.0, 3170.0, 3950.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 20.0, 0.10),
        (5.360, G4,         0.88, 380.0, 2660.0, 3160.0, 3950.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 19.0, 0.12),
        (5.560, G4,         0.48, 385.0, 2620.0, 3130.0, 3940.0, 72.0, 112.0, 142.0, 0.00, 1050.0, 0.00, 10.0, 0.22),
        (5.685, G4,         0.00, 390.0, 2580.0, 3100.0, 3920.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Breath / Guitar Roll (5.685-6.400 s)
        (6.390, A4 * 0.975, 0.00, 410.0, 1320.0, 2850.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "Lead" (A4): light /l/ (6.400-6.535, high F3!) -> /iː/ (6.535-7.205) -> voiced /d/ closure (7.205-7.285) + burst
        (6.415, A4 * 0.988, 0.56, 410.0, 1320.0, 2850.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (6.465, A4,         0.62, 410.0, 1330.0, 2860.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (6.525, A4,         0.62, 410.0, 1360.0, 2880.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (6.555, A4,         0.88, 405.0, 2610.0, 3080.0, 3940.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (6.640, A4,         0.92, 405.0, 2645.0, 3100.0, 3950.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (6.850, A4,         0.92, 405.0, 2650.0, 3100.0, 3950.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 16.0, 0.10),
        (7.145, A4,         0.86, 405.0, 2620.0, 3080.0, 3940.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 8.0, 0.10),
        (7.195, A4,         0.74, 340.0, 1880.0, 2720.0, 3880.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (7.212, A4,         0.25, 320.0, 1800.0, 2680.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.96, 0.0, 0.00),
        (7.280, A4,         0.23, 320.0, 1800.0, 2680.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.96, 0.0, 0.00),
        (7.292, A4,         0.00, 360.0, 1750.0, 2700.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "me" (B4): /m/ (7.360-7.495) -> /iː/ (7.495-8.165)
        (7.345, B4 * 0.972, 0.00, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.00),
        (7.368, B4 * 0.985, 0.54, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.415, B4,         0.58, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.488, B4,         0.58, 440.0, 1180.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.510, B4,         0.90, 445.0, 2200.0, 2960.0, 3940.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (7.550, B4,         0.96, 445.0, 2525.0, 3040.0, 3950.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (7.780, B4,         0.96, 445.0, 2530.0, 3040.0, 3950.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 17.0, 0.10),
        (8.020, B4,         0.84, 445.0, 2510.0, 3020.0, 3940.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 12.0, 0.14),
        (8.135, B4,         0.28, 450.0, 2450.0, 2980.0, 3920.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.22),
        (8.165, G4,         0.00, 520.0, 1060.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # "home" (G4): breathy /h/ (8.168-8.338) -> warm expressive /oʊ/ (8.315-9.930) -> humming /m/ (9.930-10.365)
        (8.295, G4 * 0.992, 0.00, 525.0, 1065.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (8.335, G4,         0.78, 525.0, 1065.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.22),
        (8.420, G4,         0.94, 520.0, 1060.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 2.0, 0.12),
        (8.720, G4,         0.96, 515.0, 1050.0, 2640.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 16.0, 0.10),
        (9.060, G4,         0.94, 495.0, 995.0,  2610.0, 3840.0, 74.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 20.0, 0.10),
        (9.460, G4,         0.84, 430.0, 820.0,  2530.0, 3820.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 19.0, 0.12),
        (9.780, G4,         0.68, 410.0, 785.0,  2500.0, 3800.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 12.0, 0.14),
        (9.910, G4,         0.56, 395.0, 730.0,  2480.0, 3800.0, 72.0, 110.0, 150.0, 0.20, 1050.0, 0.00, 4.0, 0.10),
        (9.935, G4,         0.48, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.03),
        (10.120, G4,        0.34, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.03),
        (10.280, G4,        0.12, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (10.365, G4,        0.00, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.00),

        # Outro silence
        (12.000, G4,        0.00, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.00),
    ]

    (
        f0_base,
        amp_v,
        F1,
        F2,
        F3,
        F4,
        B1,
        B2,
        B3,
        nasal_mix,
        f_zero,
        constrict,
        vib_cents,
        breath_lvl,
    ) = _interp_knots_smooth(times_s, voiced_knots, log_cols=(0,))

    # Organic singing vibrato (~5.0 Hz, +/- 16-20 cents on sustained vowels) + gentle micro-inflection
    vib_phase = 2.0 * math.pi * 5.0 * times_s - 0.55 * np.cos(2.0 * math.pi * 0.18 * times_s)
    micro_drift_cents = 3.5 * np.sin(2.0 * math.pi * 0.62 * times_s + 0.7)
    f0_t = f0_base * (2.0 ** ((vib_cents * np.sin(vib_phase) + micro_drift_cents) / 1200.0))

    # Subtle coupled amplitude vibrato (natural subglottal/formant ripple)
    amp_mod = amp_v * (1.0 + 0.045 * (vib_cents / 20.0) * np.sin(vib_phase - 0.45))

    # Compute voiced singing harmonics ONLY on active voiced columns
    voice_voiced = np.zeros((n_freq, n_time), dtype=np.float64)
    breath_vowel = np.zeros((n_freq, n_time), dtype=np.float64)

    active_idx = np.flatnonzero(amp_mod > 1e-4)
    if active_idx.size > 0:
        f0_a = f0_t[active_idx][None, :]
        amp_a = amp_mod[active_idx][None, :]
        F1_a = F1[active_idx][None, :]
        F2_a = F2[active_idx][None, :]
        F3_a = F3[active_idx][None, :]
        F4_a = F4[active_idx][None, :]
        B1_a = B1[active_idx][None, :]
        B2_a = B2[active_idx][None, :]
        B3_a = B3[active_idx][None, :]
        nas_a = np.clip(nasal_mix[active_idx][None, :], 0.0, 1.0)
        fz_a = f_zero[active_idx][None, :]
        con_a = np.clip(constrict[active_idx][None, :], 0.0, 1.0)
        oral_a = np.clip(1.0 - nas_a - con_a, 0.0, 1.0)
        br_a = breath_lvl[active_idx][None, :]

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freq, active_idx.size), dtype=np.float64)
        f0_min = float(np.min(f0_a))
        max_k = min(25, int(math.ceil(8100.0 / max(f0_min, 100.0))))
        for k in range(1, max_k + 1):
            fk = k * f0_a
            # Physical STFT harmonic bandwidth (14.2 Hz base + tiny high-harmonic vibrato dispersion)
            sigma_k = 14.2 + 0.00075 * fk
            comb += np.exp(-0.5 * ((f_col - fk) / sigma_k) ** 2)

        # 1) Oral 5-pole Klatt/Fant cascade formant vocal-tract transfer function
        H_cas = (
            _cascade_resonator(f_col, F1_a, B1_a)
            * _cascade_resonator(f_col, F2_a, B2_a)
            * _cascade_resonator(f_col, F3_a, B3_a)
            * _cascade_resonator(f_col, F4_a, 185.0)
            * _cascade_resonator(f_col, 4850.0, 240.0)
        )
        # Combined glottal flow + lip radiation + higher-pole tilt + silky glottal return-phase rolloff
        source_tilt = ((400.0 / np.maximum(f_col, 200.0)) ** 0.62) / np.sqrt(1.0 + (f_col / 3800.0) ** 4)
        H_oral = H_cas * source_tilt

        # Frame-by-frame perceptual RMS normalization of harmonic-sampled oral spectrum
        V_oral = comb * H_oral
        oral_rms = np.sqrt(np.sum(V_oral * V_oral, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_oral = V_oral / oral_rms

        # 2) Nasal tract transfer function (low FN1 murmur + oral-branch antiresonance zero + soft FN2)
        H_nas_base = _cascade_resonator(f_col, 305.0, 95.0) * (1.0 / np.sqrt(1.0 + (f_col / 2900.0) ** 4))
        nas_zero = 1.0 - 0.86 * np.exp(-0.5 * ((f_col - fz_a) / 285.0) ** 2)
        H_nas = H_nas_base * nas_zero
        # Add authentic weak upper nasal pole (~2450 Hz) scaled cleanly relative to fundamental
        h_nas_f0 = _cascade_resonator(f0_a, 305.0, 95.0)
        H_nas = H_nas + 0.085 * h_nas_f0 * np.exp(-0.5 * ((f_col - 2450.0) / 165.0) ** 2)
        V_nas = comb * H_nas
        nas_rms = np.sqrt(np.sum(V_nas * V_nas, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_nas = V_nas / nas_rms

        # 3) Constricted vocal-tract voice bar (/v/, /d/ closure, /z/): clean H1 bar, damped upper harmonics
        H_vbar = 1.0 / np.sqrt(1.0 + (f_col / (1.15 * f0_a)) ** 6)
        V_vbar = comb * H_vbar
        vbar_rms = np.sqrt(np.sum(V_vbar * V_vbar, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_vbar = V_vbar / vbar_rms

        # Seamless blend across oral vowels, nasals, and voiced obstructions
        V_blend = (oral_a * V_oral + nas_a * V_nas + con_a * V_vbar) * amp_a
        voice_voiced[:, active_idx] = V_blend

        # Subtle silky vocal breathiness (aspiration through upper oral formants above 1100 Hz)
        hi_mask = np.clip((f_col - 1000.0) / 700.0, 0.0, 1.0) * (1.0 / np.sqrt(1.0 + (f_col / 4800.0) ** 4))
        H_hi = H_oral * hi_mask
        H_hi_peak = np.max(H_hi, axis=0, keepdims=True) + 1e-12
        breath_mag = 0.018 * br_a * amp_a * oral_a * (H_hi / H_hi_peak) * speckle_cons[:, active_idx]
        breath_vowel[:, active_idx] = breath_mag

    # Normalize voiced singing peak cleanly to 1.0 so Parseval-calibrated consonants sit at exact target dB
    v_peak = float(np.max(voice_voiced))
    if v_peak > 1e-12:
        voice_voiced = voice_voiced / v_peak
        breath_vowel = breath_vowel / v_peak

    # Paint crisp, acoustically authentic consonants (fricatives, /d/ burst, /h/ aspiration, soft breath)
    cons_pow = breath_vowel * breath_vowel

    # Spectral shapes for each consonant place of articulation
    # /s/ (alveolar sibilant): sharp cutoff below 3.8 kHz, bright 4.4-7.8 kHz peaking ~6.1 kHz
    shape_s = (
        np.clip((freqs_hz - 3750.0) / 950.0, 0.0, 1.0) ** 1.6
        * (0.65 * np.exp(-0.5 * ((freqs_hz - 6150.0) / 1350.0) ** 2) + 0.42 * np.exp(-0.5 * ((freqs_hz - 5150.0) / 750.0) ** 2))
    )
    shape_s /= float(np.max(shape_s) + 1e-12)

    # /ʃ/ (postalveolar "sh"): distinct lower energy 2.1-6.5 kHz with bold resonant peak 2.6-3.5 kHz
    shape_sh = (
        np.clip((freqs_hz - 1750.0) / 550.0, 0.0, 1.0) ** 1.5
        * (0.85 * np.exp(-0.5 * ((freqs_hz - 2950.0) / 720.0) ** 2) + 0.48 * np.exp(-0.5 * ((freqs_hz - 4400.0) / 1150.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 6600.0) ** 4))
    )
    shape_sh /= float(np.max(shape_sh) + 1e-12)

    # /f/ and /v/ (labiodental): weak, diffuse, flat broadband 1.5-7.6 kHz
    shape_f = (
        np.clip((freqs_hz - 1250.0) / 650.0, 0.0, 1.0)
        * (0.55 + 0.45 * np.exp(-0.5 * ((freqs_hz - 4100.0) / 2100.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7600.0) ** 4))
    )
    shape_f /= float(np.max(shape_f) + 1e-12)

    # /d/ alveolar stop release burst: crisp transient broadband energy peaking 2.4-4.8 kHz
    shape_d_burst = (
        np.clip((freqs_hz - 1400.0) / 650.0, 0.0, 1.0)
        * np.exp(-0.5 * ((freqs_hz - 3450.0) / 1150.0) ** 2)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 6200.0) ** 4))
    )
    shape_d_burst /= float(np.max(shape_d_burst) + 1e-12)

    # /h/ glottal aspiration before "home" (/oʊ/): filtered directly through the /oʊ/ vocal tract!
    H_h_tract = (
        _cascade_resonator(freqs_hz, 525.0, 95.0)
        * _cascade_resonator(freqs_hz, 1065.0, 125.0)
        * _cascade_resonator(freqs_hz, 2650.0, 175.0)
        * _cascade_resonator(freqs_hz, 3850.0, 220.0)
    )
    # Glottal turbulence has less sub-500 Hz energy than voiced flow and more airy F2/F3 presence
    H_h_hp = np.clip((freqs_hz - 350.0) / 480.0, 0.0, 1.0) / np.sqrt(1.0 + (freqs_hz / 4500.0) ** 4)
    shape_h = H_h_tract * H_h_hp
    shape_h /= float(np.max(shape_h) + 1e-12)
    # Blend gentle upper breath air across 1.5-4.6 kHz
    shape_h = np.maximum(shape_h, 0.24 * np.exp(-0.5 * ((freqs_hz - 2650.0) / 1200.0) ** 2))
    shape_h /= float(np.max(shape_h) + 1e-12)

    # Soft inhalation breath between Phrase 1 and Phrase 2
    shape_inhale = (
        np.clip((freqs_hz - 650.0) / 450.0, 0.0, 1.0)
        * np.exp(-0.5 * ((freqs_hz - 2050.0) / 980.0) ** 2)
    )
    shape_inhale /= float(np.max(shape_inhale) + 1e-12)

    # Consonant events: (shape_vec, t_start, t_end, attack_s, release_s, peak_amp)
    consonant_events = [
        # "Silver": /s/ onset + /v/ voiced labiodental friction
        (shape_s, 1.495, 1.622, 0.020, 0.016, 0.036),
        (shape_f, 1.908, 2.002, 0.016, 0.016, 0.011),
        # "shines": /ʃ/ onset + /z/ voiced alveolar coda
        (shape_sh, 3.128, 3.272, 0.020, 0.016, 0.037),
        (shape_s, 3.918, 4.002, 0.014, 0.014, 0.026),
        # "so": crisp unvoiced /s/ onset
        (shape_s, 4.032, 4.158, 0.018, 0.016, 0.036),
        # "free": diffuse labiodental /f/ onset
        (shape_f, 4.532, 4.632, 0.016, 0.015, 0.014),
        # Mid-phrase gentle singer breath during guitar C -> D roll
        (shape_inhale, 5.880, 6.180, 0.075, 0.085, 0.0038),
        # "home": warm breathy /h/ crossfading smoothly into /oʊ/
        (shape_h, 8.168, 8.338, 0.026, 0.038, 0.028),
    ]

    for shape_vec, t0, t1, atk, rel, a_pk in consonant_events:
        env = _smooth_gate(times_s, t0, t1, atk, rel)
        idx_c = np.flatnonzero(env > 1e-4)
        if idx_c.size > 0:
            c_mag = (a_pk * shape_vec[:, None]) * env[None, idx_c] * speckle_cons[:, idx_c]
            cons_pow[:, idx_c] += c_mag * c_mag

    # Crisp /d/ alveolar stop release burst at end of "Lead" (7.284-7.326 s)
    t_b0 = 7.284
    idx_b = np.flatnonzero((times_s >= t_b0 - 0.004) & (times_s <= t_b0 + 0.044))
    if idx_b.size > 0:
        t_loc = times_s[idx_b] - t_b0
        atk_b = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.003) / 0.006, 0.0, 1.0))
        dec_b = np.exp(-np.maximum(t_loc, 0.0) / 0.010)
        env_b = atk_b * dec_b
        env_b[t_loc < -0.003] = 0.0
        b_mag = (0.036 * shape_d_burst[:, None]) * env_b[None, :] * speckle_cons[:, idx_b]
        cons_pow[:, idx_b] += b_mag * b_mag

    return voice_voiced, np.sqrt(cons_pow)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint "Silver Moon, Lead Me Home" (G major, 3/4 folk waltz, 90 BPM, 12.0 s)
    directly onto a 2D STFT magnitude spectrogram (dB, peak-normalized to 0.0 dB).
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    n_freq = freqs.shape[0]
    n_time = times.shape[0]
    df = float(freqs[1] - freqs[0]) if n_freq > 1 else 15.625
    dt = float(times[1] - times[0]) if n_time > 1 else 0.008

    # Deterministic 2D STFT-correlated speckle textures for consonants and guitar wood/pick transients
    rng = np.random.default_rng(2026)
    speckle_cons = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.36)
    speckle_pluck = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.38)

    # 1. Paint lead singing voice (voiced harmonic formants + dry crisp consonants)
    voice_voiced, voice_cons = _paint_lead_vocal(freqs, times, speckle_cons)
    voice_rev_pow = _apply_reverb_power(voice_voiced, freqs, dt, rt_low=0.22, rt_high=0.09)
    # Keep consonants dry and razor-sharp; wrap voiced singing in warm studio room tail (-18 dB)
    voice_total = np.sqrt(voice_voiced * voice_voiced + voice_cons * voice_cons + 0.016 * voice_rev_pow)

    # 2. Paint 3/4 acoustic guitar arpeggios and warm resonant bass
    guitar_raw, bass_raw = _paint_guitar_and_bass(freqs, times, dt, df, speckle_pluck)
    g_peak = float(np.max(guitar_raw))
    if g_peak > 1e-12:
        guitar_raw = guitar_raw / g_peak
    b_peak = float(np.max(bass_raw))
    if b_peak > 1e-12:
        bass_raw = bass_raw / b_peak

    # 3. Vocal-pocket spectral ducking for acoustic guitar:
    # Full lush showcase during Intro (0.0-1.5 s), Breath Roll (5.7-6.4 s), Outro (10.4-12.0 s);
    # Gentle -13.5 dB carve in 700-3500 Hz during sung phrases while preserving warm <500 Hz bass!
    p1_gate = _smooth_gate(times, 1.43, 5.74, 0.09, 0.09)
    p2_gate = _smooth_gate(times, 6.33, 10.42, 0.09, 0.11)
    vocal_active = np.clip(p1_gate + p2_gate, 0.0, 1.0)

    # Smooth frequency pocket curve: 0.0 below 480 Hz -> 1.0 across 720-3600 Hz -> 0.78 above 4600 Hz
    low_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 480.0) / 240.0, 0.0, 1.0))
    hi_taper = 1.0 - 0.22 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 3600.0) / 1000.0, 0.0, 1.0)))
    f_pocket = low_rise * hi_taper

    duck_db = -(3.0 + 10.5 * f_pocket[:, None]) * vocal_active[None, :]
    guitar_ducked = guitar_raw * (10.0 ** (duck_db / 20.0))

    # Warm wooden acoustic room tail on guitar (-16 dB wet)
    guitar_rev_pow = _apply_reverb_power(guitar_ducked, freqs, dt, rt_low=0.28, rt_high=0.11)
    guitar_mix = 0.54 * np.sqrt(guitar_ducked * guitar_ducked + 0.025 * guitar_rev_pow)

    # Warm acoustic bass sits softly underneath the voice (-8.0 dB peak, untouched below 500 Hz)
    bass_mix = 0.40 * bass_raw

    # Very faint warm studio air floor (-72 dB pink-tilted, fading cleanly at boundaries)
    air_shape = 1.0 / np.sqrt(1.0 + (freqs / 900.0) ** 2)
    room_air = (2.5e-4 * air_shape[:, None]) * speckle_pluck

    # 4. Power-sum all musical layers + gentle outro fade-out (11.78-12.00 s)
    total_mag = np.sqrt(
        voice_total * voice_total
        + guitar_mix * guitar_mix
        + bass_mix * bass_mix
        + room_air * room_air
    )

    outro_fade = 0.5 + 0.5 * np.cos(math.pi * np.clip((times - 11.76) / 0.24, 0.0, 1.0))
    total_mag = total_mag * outro_fade[None, :]

    # 5. Peak-normalize to 0.0 dB and clamp cleanly to [-80.0, 0.0] dB float64
    peak = float(np.max(total_mag))
    if peak <= 1e-12 or not math.isfinite(peak):
        return np.full((n_freq, n_time), -80.0, dtype=np.float64)

    mag_norm = np.clip(total_mag / peak, 1e-4, 1.0)
    spec_db = 20.0 * np.log10(mag_norm)
    spec_db = np.nan_to_num(spec_db, nan=-80.0, posinf=0.0, neginf=-80.0)
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64)
    return spec_db
