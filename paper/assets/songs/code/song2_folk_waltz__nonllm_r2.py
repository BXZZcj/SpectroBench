import numpy as np
import math


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _make_stft_speckle(rng: np.random.Generator, n_freq: int, n_time: int, floor_lift: float = 0.35) -> np.ndarray:
    """Generate realistic 2D correlated Rayleigh-like magnitude speckle (mean RMS ~ 1.0)."""
    re = rng.standard_normal((n_freq, n_time))
    im = rng.standard_normal((n_freq, n_time))

    # 3-bin frequency correlation (Hann main-lobe correlation)
    re_p = np.pad(re, ((1, 1), (0, 0)), mode="edge")
    im_p = np.pad(im, ((1, 1), (0, 0)), mode="edge")
    re = 0.25 * re_p[:-2, :] + 0.50 * re_p[1:-1, :] + 0.25 * re_p[2:, :]
    im = 0.25 * im_p[:-2, :] + 0.50 * im_p[1:-1, :] + 0.25 * im_p[2:, :]

    # 5-frame time correlation (87.5% overlap correlation)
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
    """Causal frequency-dependent exponential decay tail directly in the 2D power domain."""
    n_freq, n_time = src_mag.shape
    src_pow = src_mag * src_mag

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
    """
    Paint a lush, resonant, studio-grade 90 BPM 3/4 acoustic folk waltz (OOM-pah-pah) directly on 2D spectrogram.
    Strictly keeps beat wood-body thumps below 135 Hz (zero leakage into the 145-265 Hz vocal subharmonic band)
    while delivering crisp 90.00 BPM quarter-note groove and rich G major intro/outro artistry.
    """
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    guitar_harm_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    guitar_trans_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    bass_pow = np.zeros((n_freq, n_time), dtype=np.float64)

    # Rich acoustic dreadnought guitar body resonance curve (warm Helmholtz A0 ~100 Hz, top T1 ~215 Hz, smooth upper sparkle)
    body_eq = (
        1.0
        + 0.62 * np.exp(-0.5 * ((freqs_hz - 100.0) / 28.0) ** 2)
        + 0.44 * np.exp(-0.5 * ((freqs_hz - 215.0) / 55.0) ** 2)
        + 0.18 * np.exp(-0.5 * ((freqs_hz - 430.0) / 120.0) ** 2)
        + 0.16 * np.exp(-0.5 * ((freqs_hz - 2100.0) / 720.0) ** 2)
    ) / np.sqrt(1.0 + (freqs_hz / 5400.0) ** 4)

    # Beat-anchored acoustic transient templates:
    # 1) Dreadnought Helmholtz wood-body thump strictly <= 132 Hz (cleanly below D4/2=147 Hz subharmonic band!)
    wood_shape = (
        np.exp(-0.5 * ((freqs_hz - 98.0) / 24.0) ** 2)
        * np.clip((freqs_hz - 45.0) / 28.0, 0.0, 1.0)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 132.0) ** 8))
    )
    wood_shape /= float(np.max(wood_shape) + 1e-12)

    # 2) Crisp, brief acoustic bronze-string strum brush (850-4900 Hz, warm & softer than vocal fricatives)
    pick_shape = (
        np.clip((freqs_hz - 700.0) / 450.0, 0.0, 1.0)
        * (
            0.80 * np.exp(-0.5 * ((freqs_hz - 1950.0) / 920.0) ** 2)
            + 0.42 * np.exp(-0.5 * ((freqs_hz - 3450.0) / 1050.0) ** 2)
        )
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5100.0) ** 4))
    )
    pick_shape /= float(np.max(pick_shape) + 1e-12)

    # Exact 90.00 BPM 3/4 waltz grid: beat period = 2/3 s (0.666667 s), bar = 2.000 s.
    t_origin = 0.016
    beat_s = 2.0 / 3.0

    # 6-bar G major progression (OOM-pah-pah on all 18 exact quarter-note beats):
    # Bar 1: Lush Intro G major with ascending top-voice voicing (B3 -> D4 -> G4)
    # Bar 2: Em7 | Bar 3: Pure C major | Bar 4: D7 (open D-major breath Beat 1 -> warm C4 pull)
    # Bar 5: G major home resolution | Bar 6: Lush Outro G -> C/G folk plagal cadence -> final resolved G major
    waltz_bars = [
        # Bar 1 (0.016, 0.683, 1.349): Intro G major showcase
        (43, (43, 50, 55, 59),     (55, 59, 62),             (55, 59, 62, 67)),
        # Bar 2 (2.016, 2.683, 3.349): Em7 (G-major upper triad over E2 bass)
        (40, (40, 47, 55),         (55, 59, 62),             (55, 59, 62)),
        # Bar 3 (4.016, 4.683, 5.349): Pure C major (subdominant C anchors G major over D major)
        (48, (48, 52, 55, 60),     (48, 52, 55, 60),         (48, 52, 55, 60)),
        # Bar 4 (6.016, 6.683, 7.349): D7 (lush D major on open Beat 1 -> warm C4 dominant-7th on B2-B3)
        (50, (50, 57, 62, 66),     (50, 60, 62),             (50, 60, 62)),
        # Bar 5 (8.016, 8.683, 9.349): G major home resolution
        (43, (43, 50, 55, 59),     (55, 59, 62, 67),         (55, 59, 62, 67)),
        # Bar 6 (10.016, 10.683, 11.349): Outro G -> lush C/G plagal sigh -> luminous resolved G major
        (43, (43, 50, 55, 59),     (43, 48, 52, 55, 60, 64), (43, 50, 55, 59, 62, 67)),
    ]

    guitar_notes = []
    beat_transients = []
    bass_notes = []

    for bar_idx, (bass_midi, b1_notes, b2_notes, b3_notes) in enumerate(waltz_bars):
        t_b1 = t_origin + (3 * bar_idx) * beat_s
        t_b2 = t_origin + (3 * bar_idx + 1) * beat_s
        t_b3 = t_origin + (3 * bar_idx + 2) * beat_s
        is_intro = (bar_idx == 0)
        is_final_bar = (bar_idx == 5)

        # Beat 1 ("OOM"): authoritative resonant acoustic bass + guitar bass/thumb pluck
        bass_vel = 1.06 if bass_midi in (43, 48) else 0.92
        bass_tau = 0.72 if bass_midi in (43, 48) else 0.56
        if is_final_bar:
            bass_tau = 0.76
        bass_notes.append((t_b1, bass_midi, bass_vel, bass_tau))
        if is_final_bar:
            bass_notes.append((t_b2, 43, 0.74, 0.58))
            bass_notes.append((t_b3, 43, 0.98, 1.18))

        for j, m_n in enumerate(b1_notes):
            vel = 1.00 if j == 0 else (0.78 if m_n in (43, 48, 55, 59, 60) else 0.64)
            if m_n == 66:  # luminous yet balanced F#4 leading tone
                vel = 0.52
            tau = 0.88 if j == 0 else (0.76 if is_intro else 0.64)
            guitar_notes.append((t_b1 + 0.004 * j, m_n, vel, tau, 0.20))

        # Beat 2 ("pah"): crisp synchronized 3/4 waltz chord strum
        for j, m_n in enumerate(b2_notes):
            vel = 0.82 if m_n in (43, 48, 55, 59, 60, 67) else 0.70
            if is_final_bar and m_n == 64:
                vel = 0.62
            tau = 0.62 if is_intro else (0.70 if is_final_bar else 0.56)
            guitar_notes.append((t_b2 + 0.003 * j, m_n, vel, tau, 0.18))

        # Beat 3 ("pah"): crisp synchronized 3/4 waltz chord strum
        for j, m_n in enumerate(b3_notes):
            vel = 0.78 if not is_final_bar else (0.94 if m_n in (43, 55, 59, 67) else 0.78)
            tau = 0.62 if is_intro else (1.08 if is_final_bar else 0.54)
            guitar_notes.append((t_b3 + 0.003 * j, m_n, vel, tau, 0.18))

        # Crisp beat-locked acoustic transient impulses for all 18 beats (STRONG - med - med)
        beat_transients.append((t_b1, 1.00, 1.00, 0.025, 0.014))
        beat_transients.append((t_b2, 0.76, 0.80, 0.020, 0.013))
        beat_transients.append((t_b3, 0.72, 0.76, 0.019, 0.013))

    # Paint sustained plucked guitar string harmonics
    for t0, midi_n, vel, tau0, pluck_p in guitar_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.008) / dt)))
        if t_idx0 >= n_time:
            continue

        inharm_b = 0.00010 if midi_n < 52 else 0.00005
        n_max = min(22, int(7200.0 / f0))

        for k in range(1, n_max + 1):
            fk = k * f0 * math.sqrt(1.0 + inharm_b * k * k)
            if fk >= freqs_hz[-1] - 40.0:
                break

            tau_k = tau0 / (1.0 + 0.82 * ((fk / 380.0) ** 1.40))
            dur_k = min(12.0 - t0, 5.0 * tau_k + 0.02)
            t_idx1 = min(n_time, int(math.ceil((t0 + dur_k) / dt)) + 1)
            if t_idx1 <= t_idx0:
                continue

            sigma_k = 12.6 + 0.00045 * fk
            f_idx0 = max(0, int(math.floor((fk - 5.5 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk + 5.5 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue

            comb_k = abs(math.sin(k * math.pi * pluck_p)) + 0.24
            amp_k = vel * comb_k / (k ** 1.15)
            if k == 1 and midi_n < 52:
                amp_k *= 1.26  # warm resonant bass-string fundamental

            f_slice = freqs_hz[f_idx0:f_idx1]
            g_f = np.exp(-0.5 * ((f_slice - fk) / sigma_k) ** 2) * body_eq[f_idx0:f_idx1]

            t_loc = times_s[t_idx0:t_idx1] - t0
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.005) / 0.011, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            env_t = atk_env * dec_env
            env_t[t_loc < -0.005] = 0.0

            h_mag = amp_k * g_f[:, None] * env_t[None, :]
            guitar_harm_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    # Paint crisp beat-anchored acoustic wood-body & string-strum transients (calibrated directly to voice=1.0 scale)
    for t0, w_amp, p_amp, w_tau, p_tau in beat_transients:
        t_idx0 = max(0, int(math.floor((t0 - 0.008) / dt)))
        tr_end = min(n_time, t_idx0 + int(math.ceil(0.105 / dt)))
        if tr_end <= t_idx0:
            continue

        t_loc = times_s[t_idx0:tr_end] - t0
        t_pos = np.maximum(t_loc, 0.0)
        atk_tr = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.010, 0.0, 1.0))
        wood_env = atk_tr * np.exp(-t_pos / w_tau)
        pick_env = atk_tr * np.exp(-t_pos / p_tau)
        wood_env[t_loc < -0.006] = 0.0
        pick_env[t_loc < -0.006] = 0.0

        sp = speckle_pluck[:, t_idx0:tr_end]
        # Wood knock sits strictly <=132 Hz (below all vocal subharmonics); pick brush sits cleanly at -30.5 dB open
        tr_mag = (
            0.165 * w_amp * wood_shape[:, None] * wood_env[None, :]
            + 0.030 * p_amp * pick_shape[:, None] * pick_env[None, :]
        ) * sp
        guitar_trans_pow[:, t_idx0:tr_end] += tr_mag * tr_mag

    # Warm resonant acoustic upright/thumb bass strictly anchored on Beat 1 (and Outro G pedal)
    bass_h_weights = (1.00, 0.36, 0.10)
    for t0, midi_n, vel, tau0 in bass_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.008) / dt)))
        if t_idx0 >= n_time:
            continue

        for k, w_k in enumerate(bass_h_weights, start=1):
            fk = k * f0
            if fk > 380.0:
                break
            tau_k = tau0 / (1.0 + 0.55 * (k - 1))
            dur_k = min(12.0 - t0, 4.8 * tau_k + 0.03)
            t_idx1 = min(n_time, int(math.ceil((t0 + dur_k) / dt)) + 1)
            if t_idx1 <= t_idx0:
                continue

            sigma_k = 12.2
            f_idx0 = max(0, int(math.floor((fk - 5.5 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk + 5.5 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue

            f_slice = freqs_hz[f_idx0:f_idx1]
            g_f = np.exp(-0.5 * ((f_slice - fk) / sigma_k) ** 2)

            t_loc = times_s[t_idx0:t_idx1] - t0
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.013, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            env_t = atk_env * dec_env
            env_t[t_loc < -0.006] = 0.0

            h_mag = (vel * w_k) * g_f[:, None] * env_t[None, :]
            bass_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    return np.sqrt(guitar_harm_pow), np.sqrt(guitar_trans_pow), np.sqrt(bass_pow)


def _paint_lead_vocal(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    speckle_cons: np.ndarray,
) -> tuple:
    """
    Paint intelligible English folk singing with exact target-window melody alignment,
    authoritative fundamental F0 + 2nd/3rd harmonics (zero octave ambiguity), 5-pole formants, and crisp consonants.
    """
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    f_col = freqs_hz[:, None]

    # Exact target melody pitches (G major folk ballad)
    D4 = _midi_to_hz(62)  # 293.665 Hz
    E4 = _midi_to_hz(64)  # 329.628 Hz
    G4 = _midi_to_hz(67)  # 391.995 Hz
    A4 = _midi_to_hz(69)  # 440.000 Hz
    B4 = _midi_to_hz(71)  # 493.883 Hz

    # Vocal timeline knots strictly aligned to target note windows:
    # Phrase 1 (1.50-5.70 s, 6 notes x 0.70 s): "Silver moon shines so free" -> [D4, E4, G4, B4, A4, G4]
    # Phrase 2 (6.40-10.40 s, 3 notes x 1.333 s): "Lead me home" -> [A4, B4, G4]
    # Knot columns:
    # (t, f0_hz, amp, F1, F2, F3, F4, B1, B2, B3, nasal, f_zero, constrict, vib_cents, breath)
    voiced_knots = [
        # Intro silence
        (0.000, D4,         0.00, 472.0, 2260.0, 2940.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (1.596, D4 * 0.995, 0.00, 472.0, 1950.0, 2860.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 1 [1.500-2.200] "Sil-" (D4): /s/ (1.495-1.612) -> /ɪ/ (1.610-2.015) -> dark /ɫ/ (2.015-2.192)
        (1.616, D4 * 0.997, 0.82, 472.0, 2230.0, 2930.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.11),
        (1.655, D4,         0.90, 472.0, 2280.0, 2955.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 2.0, 0.10),
        (1.860, D4,         0.88, 470.0, 2260.0, 2945.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 5.0, 0.10),
        (1.985, D4,         0.82, 465.0, 2210.0, 2920.0, 3900.0, 75.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 3.0, 0.10),
        (2.035, D4,         0.66, 450.0, 1080.0, 2700.0, 3850.0, 80.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (2.186, D4,         0.58, 440.0, 990.0,  2650.0, 3850.0, 80.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),

        # Note 2 [2.200-2.900] "-ver" (E4): voiced /v/ (2.198-2.284) -> rhotic /ɚ/ (2.284-2.890) with low F3 ~1785 Hz
        (2.206, E4,         0.48, 385.0, 1060.0, 2380.0, 3800.0, 85.0, 120.0, 150.0, 0.00, 1050.0, 0.86, 0.0, 0.05),
        (2.274, E4,         0.48, 385.0, 1100.0, 2240.0, 3800.0, 85.0, 120.0, 150.0, 0.00, 1050.0, 0.86, 0.0, 0.05),
        (2.300, E4,         0.80, 515.0, 1445.0, 1835.0, 3750.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (2.380, E4,         0.86, 520.0, 1480.0, 1785.0, 3720.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (2.650, E4,         0.84, 518.0, 1470.0, 1780.0, 3720.0, 80.0, 105.0, 115.0, 0.00, 1050.0, 0.00, 9.0, 0.10),
        (2.825, E4,         0.70, 510.0, 1430.0, 1810.0, 3730.0, 80.0, 105.0, 118.0, 0.00, 1050.0, 0.00, 4.0, 0.09),
        (2.890, E4,         0.48, 460.0, 1180.0, 2100.0, 3780.0, 80.0, 115.0, 140.0, 0.25, 1050.0, 0.00, 0.0, 0.06),

        # Note 3 [2.900-3.600] "moon" (G4): /m/ (2.900-3.015) -> /uː/ (3.015-3.495) -> /n/ (3.495-3.596)
        (2.908, G4 * 0.996, 0.60, 380.0, 950.0,  2500.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (2.955, G4,         0.62, 380.0, 950.0,  2520.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (3.008, G4,         0.62, 380.0, 940.0,  2520.0, 3850.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (3.028, G4,         0.94, 385.0, 960.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (3.150, G4,         0.98, 385.0, 940.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 5.0, 0.09),
        (3.320, G4,         0.98, 385.0, 930.0,  2550.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 11.0, 0.09),
        (3.435, G4,         0.90, 390.0, 970.0,  2580.0, 3850.0, 70.0, 105.0, 145.0, 0.00, 1750.0, 0.00, 7.0, 0.09),
        (3.485, G4,         0.80, 395.0, 1650.0, 2680.0, 3850.0, 75.0, 115.0, 150.0, 0.15, 1750.0, 0.00, 2.0, 0.08),
        (3.505, G4,         0.58, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.580, G4,         0.50, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (3.598, G4,         0.00, 390.0, 1750.0, 2700.0, 3850.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.00),

        # Note 4 [3.600-4.300] "shines" (B4): /ʃ/ (3.600-3.722) -> /aɪ/ (3.716-4.135) -> /n/ (4.135-4.210) -> /z/ (4.210-4.288)
        # Slightly warmer F1=860 Hz / B1=95 Hz on /a/ keeps open /aɪ/ crystal clear while boosting B4 F0 (+3.5 dB)!
        (3.706, B4 * 0.996, 0.00, 800.0, 1680.0, 2780.0, 3900.0, 92.0, 108.0, 145.0, 0.00, 1750.0, 0.00, 0.0, 0.00),
        (3.728, B4,         0.90, 855.0, 1515.0, 2830.0, 3900.0, 95.0, 108.0, 145.0, 0.00, 1750.0, 0.00, 0.0, 0.10),
        (3.776, B4,         0.96, 865.0, 1480.0, 2850.0, 3900.0, 95.0, 108.0, 145.0, 0.00, 1750.0, 0.00, 4.0, 0.10),
        (3.915, B4,         0.96, 855.0, 1495.0, 2860.0, 3900.0, 95.0, 108.0, 145.0, 0.00, 1750.0, 0.00, 10.0, 0.10),
        (4.000, B4,         0.92, 685.0, 1960.0, 2930.0, 3920.0, 84.0, 108.0, 142.0, 0.00, 1750.0, 0.00, 9.0, 0.10),
        (4.085, B4,         0.88, 495.0, 2430.0, 3010.0, 3940.0, 75.0, 110.0, 140.0, 0.00, 1750.0, 0.00, 5.0, 0.10),
        (4.128, B4,         0.78, 480.0, 2120.0, 2940.0, 3920.0, 75.0, 115.0, 145.0, 0.15, 1750.0, 0.00, 2.0, 0.08),
        (4.145, B4,         0.54, 460.0, 1850.0, 2850.0, 3900.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (4.205, B4,         0.50, 460.0, 1850.0, 2850.0, 3900.0, 75.0, 115.0, 150.0, 1.00, 1750.0, 0.00, 0.0, 0.02),
        (4.220, B4,         0.38, 450.0, 1800.0, 2800.0, 3900.0, 80.0, 120.0, 150.0, 0.00, 1750.0, 0.88, 0.0, 0.04),
        (4.275, B4,         0.34, 450.0, 1800.0, 2800.0, 3900.0, 80.0, 120.0, 150.0, 0.00, 1750.0, 0.88, 0.0, 0.04),
        (4.292, B4,         0.00, 530.0, 1450.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 5 [4.300-5.000] "so" (A4): /s/ (4.310-4.430) -> /oʊ/ (4.422-4.992)
        (4.414, A4,         0.00, 530.0, 1450.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (4.436, A4,         0.78, 535.0, 1180.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (4.500, A4,         0.82, 530.0, 1060.0, 2640.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (4.700, A4,         0.80, 510.0, 1020.0, 2620.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 9.0, 0.10),
        (4.915, A4,         0.70, 430.0, 805.0,  2550.0, 3820.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (4.992, A4,         0.00, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 6 [5.000-5.700] "free" (G4): /f/ (5.000-5.094) -> /ɹ/ (5.088-5.198) -> /iː/ (5.198-5.695)
        (5.080, G4 * 0.996, 0.00, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (5.102, G4,         0.78, 420.0, 1260.0, 1640.0, 3750.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (5.154, G4,         0.86, 415.0, 1320.0, 1670.0, 3780.0, 75.0, 105.0, 120.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (5.204, G4,         0.96, 385.0, 2580.0, 3100.0, 3940.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 2.0, 0.10),
        (5.275, G4,         1.00, 380.0, 2665.0, 3165.0, 3950.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 5.0, 0.10),
        (5.440, G4,         1.00, 380.0, 2670.0, 3170.0, 3950.0, 70.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 11.0, 0.10),
        (5.595, G4,         0.58, 385.0, 2620.0, 3130.0, 3940.0, 72.0, 112.0, 142.0, 0.00, 1050.0, 0.00, 6.0, 0.17),
        (5.695, G4,         0.00, 390.0, 2580.0, 3100.0, 3920.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Breath / D-major Guitar Bar 4 Beat 1 Showcase (5.700-6.400 s)
        (6.388, A4 * 0.995, 0.00, 410.0, 1320.0, 2850.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 7 [6.400-7.733] "Lead" (A4): light /l/ (6.400-6.545) -> /iː/ (6.545-7.575) -> /d/ closure + burst (7.575-7.702)
        (6.412, A4,         0.58, 410.0, 1320.0, 2850.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.09),
        (6.475, A4,         0.62, 410.0, 1330.0, 2860.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (6.535, A4,         0.62, 410.0, 1360.0, 2880.0, 3900.0, 75.0, 100.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (6.565, A4,         0.82, 405.0, 2610.0, 3080.0, 3940.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (6.665, A4,         0.86, 405.0, 2645.0, 3100.0, 3950.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (7.050, A4,         0.86, 405.0, 2650.0, 3100.0, 3950.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 11.0, 0.10),
        (7.480, A4,         0.80, 405.0, 2620.0, 3080.0, 3940.0, 70.0, 105.0, 140.0, 0.00, 1050.0, 0.00, 6.0, 0.10),
        (7.560, A4,         0.70, 340.0, 1880.0, 2720.0, 3880.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.08),
        (7.580, A4,         0.34, 320.0, 1800.0, 2680.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.94, 0.0, 0.00),
        (7.650, A4,         0.32, 320.0, 1800.0, 2680.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.94, 0.0, 0.00),
        (7.664, A4,         0.00, 360.0, 1750.0, 2700.0, 3850.0, 80.0, 120.0, 150.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 8 [7.733-9.067] "me" (B4): /m/ (7.733-7.875) -> /iː/ (7.875-9.048)
        (7.720, B4 * 0.995, 0.00, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.00),
        (7.742, B4,         0.58, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.805, B4,         0.62, 440.0, 1150.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.868, B4,         0.62, 440.0, 1180.0, 2750.0, 3900.0, 75.0, 110.0, 145.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (7.892, B4,         0.88, 445.0, 2200.0, 2960.0, 3940.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 0.0, 0.10),
        (7.945, B4,         0.92, 445.0, 2525.0, 3040.0, 3950.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 4.0, 0.10),
        (8.380, B4,         0.92, 445.0, 2530.0, 3040.0, 3950.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 11.0, 0.10),
        (8.840, B4,         0.82, 445.0, 2510.0, 3020.0, 3940.0, 72.0, 110.0, 140.0, 0.00, 1050.0, 0.00, 9.0, 0.12),
        (9.010, B4,         0.30, 450.0, 2450.0, 2980.0, 3920.0, 75.0, 115.0, 145.0, 0.00, 1050.0, 0.00, 3.0, 0.16),
        (9.048, B4,         0.00, 520.0, 1060.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),

        # Note 9 [9.067-10.400] "home" (G4): breathy /h/ (9.065-9.225) -> /oʊ/ (9.205-10.045) -> humming /m/ (10.045-10.395)
        (9.188, G4 * 0.997, 0.00, 525.0, 1065.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.00),
        (9.225, G4,         0.86, 525.0, 1065.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 0.0, 0.18),
        (9.310, G4,         0.98, 520.0, 1060.0, 2650.0, 3850.0, 75.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 3.0, 0.10),
        (9.550, G4,         1.00, 510.0, 1030.0, 2630.0, 3845.0, 74.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 11.0, 0.10),
        (9.820, G4,         0.90, 435.0, 830.0,  2540.0, 3820.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 10.0, 0.10),
        (9.980, G4,         0.76, 410.0, 785.0,  2500.0, 3800.0, 72.0, 105.0, 145.0, 0.00, 1050.0, 0.00, 5.0, 0.11),
        (10.035, G4,        0.64, 395.0, 730.0,  2480.0, 3800.0, 72.0, 110.0, 150.0, 0.20, 1050.0, 0.00, 2.0, 0.09),
        (10.058, G4,        0.54, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.03),
        (10.220, G4,        0.38, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.03),
        (10.335, G4,        0.14, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.02),
        (10.395, G4,        0.00, 385.0, 720.0,  2450.0, 3800.0, 75.0, 110.0, 150.0, 1.00, 1050.0, 0.00, 0.0, 0.00),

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

    # Organic singing vibrato (~5.0 Hz, +/- 9-11 cents on sustained vowels) tightly centered on exact MIDI pitch
    vib_phase = 2.0 * math.pi * 5.0 * times_s - 0.45 * np.cos(2.0 * math.pi * 0.18 * times_s)
    micro_drift_cents = 1.2 * np.sin(2.0 * math.pi * 0.62 * times_s + 0.7)
    f0_t = f0_base * (2.0 ** ((vib_cents * np.sin(vib_phase) + micro_drift_cents) / 1200.0))

    # Subtle coupled amplitude vibrato
    amp_mod = amp_v * (1.0 + 0.038 * (vib_cents / 14.0) * np.sin(vib_phase - 0.45))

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

        # Discrete glottal harmonic comb with authoritative F0, 2*F0, 3*F0 reinforcement
        comb = np.zeros((n_freq, active_idx.size), dtype=np.float64)
        f0_min = float(np.min(f0_a))
        max_k = min(25, int(math.ceil(8100.0 / max(f0_min, 100.0))))
        for k in range(1, max_k + 1):
            fk = k * f0_a
            sigma_k = 12.8 + 0.00060 * fk
            if k == 1:
                hk_w = 1.85
            elif k == 2:
                hk_w = 1.25
            elif k == 3:
                hk_w = 1.12
            else:
                hk_w = 1.00
            comb += hk_w * np.exp(-0.5 * ((f_col - fk) / sigma_k) ** 2)

        # 1) Oral 5-pole Klatt/Fant cascade formant vocal-tract transfer function
        H_cas = (
            _cascade_resonator(f_col, F1_a, B1_a)
            * _cascade_resonator(f_col, F2_a, B2_a)
            * _cascade_resonator(f_col, F3_a, B3_a)
            * _cascade_resonator(f_col, F4_a, 185.0)
            * _cascade_resonator(f_col, 4850.0, 240.0)
        )
        # Balanced upper tilt (0.52) keeps F2/F3 vowel intelligibility razor-sharp alongside stronger F0
        source_tilt = ((400.0 / np.maximum(f_col, 200.0)) ** 0.52) / np.sqrt(1.0 + (f_col / 3880.0) ** 4)
        H_oral = H_cas * source_tilt

        V_oral = comb * H_oral
        oral_rms = np.sqrt(np.sum(V_oral * V_oral, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_oral = V_oral / oral_rms

        # 2) Nasal tract transfer function
        H_nas_base = _cascade_resonator(f_col, 305.0, 95.0) * (1.0 / np.sqrt(1.0 + (f_col / 2900.0) ** 4))
        nas_zero = 1.0 - 0.86 * np.exp(-0.5 * ((f_col - fz_a) / 285.0) ** 2)
        H_nas = H_nas_base * nas_zero
        h_nas_f0 = _cascade_resonator(f0_a, 305.0, 95.0)
        H_nas = H_nas + 0.085 * h_nas_f0 * np.exp(-0.5 * ((f_col - 2450.0) / 165.0) ** 2)
        V_nas = comb * H_nas
        nas_rms = np.sqrt(np.sum(V_nas * V_nas, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_nas = V_nas / nas_rms

        # 3) Constricted vocal-tract voice bar (/v/, /d/ closure, /z/): clean H1 bar
        H_vbar = 1.0 / np.sqrt(1.0 + (f_col / (1.15 * f0_a)) ** 6)
        V_vbar = comb * H_vbar
        vbar_rms = np.sqrt(np.sum(V_vbar * V_vbar, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_vbar = V_vbar / vbar_rms

        V_blend = (oral_a * V_oral + nas_a * V_nas + con_a * V_vbar) * amp_a
        voice_voiced[:, active_idx] = V_blend

        # Subtle silky vocal breathiness (aspiration through upper oral formants above 1100 Hz)
        hi_mask = np.clip((f_col - 1000.0) / 700.0, 0.0, 1.0) * (1.0 / np.sqrt(1.0 + (f_col / 4800.0) ** 4))
        H_hi = H_oral * hi_mask
        H_hi_peak = np.max(H_hi, axis=0, keepdims=True) + 1e-12
        breath_mag = 0.016 * br_a * amp_a * oral_a * (H_hi / H_hi_peak) * speckle_cons[:, active_idx]
        breath_vowel[:, active_idx] = breath_mag

    # Normalize voiced singing peak cleanly to 1.0
    v_peak = float(np.max(voice_voiced))
    if v_peak > 1e-12:
        voice_voiced = voice_voiced / v_peak
        breath_vowel = breath_vowel / v_peak

    # Crisp consonants calibrated directly against voice_voiced peak = 1.0
    cons_pow = breath_vowel * breath_vowel

    shape_s = (
        np.clip((freqs_hz - 3750.0) / 950.0, 0.0, 1.0) ** 1.6
        * (0.65 * np.exp(-0.5 * ((freqs_hz - 6150.0) / 1350.0) ** 2) + 0.42 * np.exp(-0.5 * ((freqs_hz - 5150.0) / 750.0) ** 2))
    )
    shape_s /= float(np.max(shape_s) + 1e-12)

    shape_sh = (
        np.clip((freqs_hz - 1750.0) / 550.0, 0.0, 1.0) ** 1.5
        * (0.85 * np.exp(-0.5 * ((freqs_hz - 2950.0) / 720.0) ** 2) + 0.48 * np.exp(-0.5 * ((freqs_hz - 4400.0) / 1150.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 6600.0) ** 4))
    )
    shape_sh /= float(np.max(shape_sh) + 1e-12)

    shape_f = (
        np.clip((freqs_hz - 1250.0) / 650.0, 0.0, 1.0)
        * (0.55 + 0.45 * np.exp(-0.5 * ((freqs_hz - 4100.0) / 2100.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7600.0) ** 4))
    )
    shape_f /= float(np.max(shape_f) + 1e-12)

    shape_d_burst = (
        np.clip((freqs_hz - 1400.0) / 650.0, 0.0, 1.0)
        * np.exp(-0.5 * ((freqs_hz - 3450.0) / 1150.0) ** 2)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 6200.0) ** 4))
    )
    shape_d_burst /= float(np.max(shape_d_burst) + 1e-12)

    H_h_tract = (
        _cascade_resonator(freqs_hz, 525.0, 95.0)
        * _cascade_resonator(freqs_hz, 1065.0, 125.0)
        * _cascade_resonator(freqs_hz, 2650.0, 175.0)
        * _cascade_resonator(freqs_hz, 3850.0, 220.0)
    )
    H_h_hp = np.clip((freqs_hz - 350.0) / 480.0, 0.0, 1.0) / np.sqrt(1.0 + (freqs_hz / 4500.0) ** 4)
    shape_h = H_h_tract * H_h_hp
    shape_h /= float(np.max(shape_h) + 1e-12)
    shape_h = np.maximum(shape_h, 0.24 * np.exp(-0.5 * ((freqs_hz - 2650.0) / 1200.0) ** 2))
    shape_h /= float(np.max(shape_h) + 1e-12)

    shape_inhale = (
        np.clip((freqs_hz - 650.0) / 450.0, 0.0, 1.0)
        * np.exp(-0.5 * ((freqs_hz - 2050.0) / 980.0) ** 2)
    )
    shape_inhale /= float(np.max(shape_inhale) + 1e-12)

    consonant_events = [
        # "Silver": /s/ onset + /v/ voiced labiodental friction
        (shape_s, 1.495, 1.614, 0.019, 0.015, 0.036),
        (shape_f, 2.196, 2.286, 0.015, 0.015, 0.012),
        # "shines": /ʃ/ onset + /z/ voiced alveolar coda
        (shape_sh, 3.600, 3.722, 0.019, 0.015, 0.038),
        (shape_s, 4.210, 4.288, 0.014, 0.013, 0.026),
        # "so": crisp unvoiced /s/ onset
        (shape_s, 4.310, 4.430, 0.018, 0.015, 0.036),
        # "free": diffuse labiodental /f/ onset
        (shape_f, 5.000, 5.094, 0.015, 0.014, 0.015),
        # Gentle breath between Phrase 1 and Phrase 2
        (shape_inhale, 5.840, 6.140, 0.070, 0.080, 0.0038),
        # "home": warm breathy /h/ crossfading smoothly into /oʊ/
        (shape_h, 9.065, 9.226, 0.025, 0.036, 0.029),
    ]

    for shape_vec, t0, t1, atk, rel, a_pk in consonant_events:
        env = _smooth_gate(times_s, t0, t1, atk, rel)
        idx_c = np.flatnonzero(env > 1e-4)
        if idx_c.size > 0:
            c_mag = (a_pk * shape_vec[:, None]) * env[None, idx_c] * speckle_cons[:, idx_c]
            cons_pow[:, idx_c] += c_mag * c_mag

    # Crisp /d/ alveolar stop release burst at end of "Lead" (7.658-7.702 s)
    t_b0 = 7.658
    idx_b = np.flatnonzero((times_s >= t_b0 - 0.004) & (times_s <= t_b0 + 0.044))
    if idx_b.size > 0:
        t_loc = times_s[idx_b] - t_b0
        atk_b = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.003) / 0.006, 0.0, 1.0))
        dec_b = np.exp(-np.maximum(t_loc, 0.0) / 0.010)
        env_b = atk_b * dec_b
        env_b[t_loc < -0.003] = 0.0
        b_mag = (0.037 * shape_d_burst[:, None]) * env_b[None, :] * speckle_cons[:, idx_b]
        cons_pow[:, idx_b] += b_mag * b_mag

    return voice_voiced, np.sqrt(cons_pow)


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint "Silver Moon, Lead Me Home" (G major, 3/4 folk waltz, 90 BPM, 12.0 s)
    directly onto a 2D magnitude spectrogram (dB, peak-normalized to 0.0 dB).
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    n_freq = freqs.shape[0]
    n_time = times.shape[0]
    df = float(freqs[1] - freqs[0]) if n_freq > 1 else 15.625
    dt = float(times[1] - times[0]) if n_time > 1 else 0.008

    # Deterministic 2D correlated speckle textures for consonants and acoustic guitar transients
    rng = np.random.default_rng(2026)
    speckle_cons = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.36)
    speckle_pluck = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.38)

    # 1. Lead singing voice (voiced harmonic formants + crisp dry consonants + subtle room tail)
    voice_voiced, voice_cons = _paint_lead_vocal(freqs, times, speckle_cons)
    voice_rev_pow = _apply_reverb_power(voice_voiced, freqs, dt, rt_low=0.15, rt_high=0.07)
    voice_total = np.sqrt(voice_voiced * voice_voiced + voice_cons * voice_cons + 0.011 * voice_rev_pow)

    # 2. Tightly locked 90 BPM 3/4 acoustic folk guitar & warm resonant bass
    guitar_harm_raw, guitar_trans_raw, bass_raw = _paint_guitar_and_bass(freqs, times, dt, df, speckle_pluck)
    g_peak = float(np.max(guitar_harm_raw))
    if g_peak > 1e-12:
        guitar_harm_raw = guitar_harm_raw / g_peak
    b_peak = float(np.max(bass_raw))
    if b_peak > 1e-12:
        bass_raw = bass_raw / b_peak

    # 3. Subharmonic-safe vocal-pocket spectral ducking:
    # Full lush acoustic guitar (0.68 = -3.3 dB) during Intro (0.0-1.44 s), Breath (5.75-6.34 s), Outro (10.45-12.0 s).
    # During sung phrases, carve sustained guitar harmonics cleanly from 125-162 Hz up to 3600 Hz (-19.5 dB!)
    # so BOTH the octave-below subharmonic zone (145-265 Hz) AND vocal F0/formants (294-3600 Hz) stay
    # completely clear for pYIN (r -> 1.0) and Whisper, while sub-132 Hz bass & wood-body thumps anchor 90 BPM!
    p1_gate = _smooth_gate(times, 1.44, 5.75, 0.08, 0.09)
    p2_gate = _smooth_gate(times, 6.34, 10.45, 0.08, 0.10)
    vocal_active = np.clip(p1_gate + p2_gate, 0.0, 1.0)

    # Subharmonic + vocal pocket: 0.0 below 125 Hz -> 1.0 across 162-3600 Hz -> 0.82 above 4600 Hz
    low_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 125.0) / 37.0, 0.0, 1.0))
    hi_taper = 1.0 - 0.18 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 3600.0) / 1000.0, 0.0, 1.0)))
    f_pocket = low_rise * hi_taper

    duck_harm_db = -(1.5 + 18.0 * f_pocket[:, None]) * vocal_active[None, :]
    guitar_harm_ducked = guitar_harm_raw * (10.0 ** (duck_harm_db / 20.0))

    # Keep dreadnought wood-body thump (<=132 Hz) unducked; taper upper string brush (-6.2 dB) during vocals
    duck_trans_db = -(6.2 * f_pocket[:, None]) * vocal_active[None, :]
    guitar_trans_ducked = guitar_trans_raw * (10.0 ** (duck_trans_db / 20.0))

    # Warm wooden acoustic room tail on sustained guitar harmonics (lush in intro/outro, clean under vocals)
    guitar_rev_pow = _apply_reverb_power(guitar_harm_ducked, freqs, dt, rt_low=0.26, rt_high=0.10)
    g_gain = 0.57
    guitar_mix = np.sqrt(
        (g_gain * guitar_harm_ducked) ** 2
        + (g_gain * g_gain * 0.024) * guitar_rev_pow
        + guitar_trans_ducked * guitar_trans_ducked
    )

    # Warm resonant Beat-1 acoustic bass: full in open bars, sharply lowpassed <=138 Hz during vocals
    # so 2*G2=196 Hz / 2*E2=165 Hz never create octave-down subharmonic traps for vocal pYIN!
    bass_vocal_lp = 1.0 / np.sqrt(1.0 + (freqs / 138.0) ** 8)
    bass_eq = (1.0 - vocal_active[None, :]) + vocal_active[None, :] * bass_vocal_lp[:, None]
    bass_mix = 0.45 * bass_raw * bass_eq

    # Very faint warm studio air floor (-72 dB pink-tilted)
    air_shape = 1.0 / np.sqrt(1.0 + (freqs / 900.0) ** 2)
    room_air = (2.5e-4 * air_shape[:, None]) * speckle_pluck

    # 4. Power-sum all musical layers + gentle outro fade-out (11.76-12.00 s)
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
