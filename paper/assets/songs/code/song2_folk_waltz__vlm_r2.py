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


def _formant_peak(f_col: np.ndarray, f_center: np.ndarray, bw: np.ndarray, sharp: float = 1.35) -> np.ndarray:
    """2-pole bandpass vocal-tract formant peak normalized to 1.0 at f_center with clean valleys."""
    num = f_center * bw
    denom = np.sqrt((f_col * f_col - f_center * f_center) ** 2 + (f_col * bw) ** 2 + 1e-12)
    return (num / denom) ** sharp


def _cascade_resonator(f_col: np.ndarray, f_center: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """Single 2-pole Klatt/Fant resonator normalized to 1.0 at DC."""
    half_bw = 0.5 * bw
    num = f_center * f_center + half_bw * half_bw
    d_minus = (f_col - f_center) ** 2 + half_bw * half_bw
    d_plus = (f_col + f_center) ** 2 + half_bw * half_bw
    return num / np.sqrt(d_minus * d_plus + 1e-12)


def _apply_reverb_power(src_mag: np.ndarray, freqs_hz: np.ndarray, dt: float, rt_low: float, rt_high: float) -> np.ndarray:
    """Causal frequency-dependent exponential decay tail directly in the 2D STFT power domain."""
    n_freq, n_time = src_mag.shape
    src_pow = src_mag * src_mag

    # Shorter decay at high frequencies (warm wooden studio room absorption)
    f_norm = np.clip(freqs_hz / 4000.0, 0.0, 1.0)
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


def _paint_guitar_bass_and_fills(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    dt: float,
    df: float,
    speckle_pluck: np.ndarray,
) -> tuple:
    """
    Paint a crisp, studio-clean 3/4 acoustic folk waltz ("BOOM - chick - chick" at 90 BPM, 2.0 s/bar):
      - Crisp bar-downbeat bass roots ONLY on Beat 1 (0, 2, 4, 6, 8, 10 s), muted before the next barline.
      - Airy rolled guitar chord strums on Beats 2 and 3 (+0.667 s and +1.333 s), high-passed at 150 Hz,
        200-400 Hz mud trimmed, warm 4-5.8 kHz acoustic shimmer, and >6 kHz rolled off smoothly.
      - Expressive melodic folk guitar/fiddle fills in the mid-phrase breath gap (5.7-6.3 s)
        and Outro (10.4-12.0 s: D5 -> B4 -> G4 descending resolution).
    """
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    guitar_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    bass_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    fill_pow = np.zeros((n_freq, n_time), dtype=np.float64)

    # Clean acoustic guitar chord EQ:
    # 1) High-pass at 150 Hz so chords never muddy the bar-downbeat bass roots
    hp_150 = 1.0 / np.sqrt(1.0 + (155.0 / np.maximum(freqs_hz, 1.0)) ** 6)
    # 2) Trim 200-400 Hz mud by -4.0 dB while preserving warm 400-600 Hz body
    mud_cut_db = -4.0 * np.exp(-0.5 * ((freqs_hz - 285.0) / 95.0) ** 2)
    mud_eq = 10.0 ** (mud_cut_db / 20.0)
    # 3) Gentle acoustic body around 460 Hz + subtle sparkle at 4.2-5.6 kHz, rolled off >6.0 kHz
    body_sparkle = (
        1.0
        + 0.22 * np.exp(-0.5 * ((freqs_hz - 470.0) / 140.0) ** 2)
        + 0.28 * np.exp(-0.5 * ((freqs_hz - 4750.0) / 680.0) ** 2)
    )
    lp_warm = 1.0 / np.sqrt(1.0 + (freqs_hz / 5400.0) ** 4)
    hi_shelf_db = -8.0 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs_hz - 5500.0) / 1200.0, 0.0, 1.0)))
    chord_eq = hp_150 * mud_eq * body_sparkle * lp_warm * (10.0 ** (hi_shelf_db / 20.0))

    # Very delicate, clean strum pick sparkle (strictly 3.0-5.8 kHz, zero broadband 0-5 kHz smear!)
    pick_shape = (
        np.clip((freqs_hz - 2600.0) / 800.0, 0.0, 1.0) ** 1.6
        * np.exp(-0.5 * ((freqs_hz - 4550.0) / 850.0) ** 2)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5900.0) ** 6))
    )
    pick_shape /= float(np.max(pick_shape) + 1e-12)

    # 6 bars of 3/4 Waltz at 90 BPM (beat = 0.6667 s, bar = 2.000 s)
    # Chord progression: G (Bar 1) - Em7 (Bar 2) - Cadd9 (Bar 3) - D (Bar 4) - G (Bar 5) - Gmaj7 -> G (Bar 6)
    # Each entry: (t_onset_s, t_mute_s, midi_note, velocity, decay_base_s, pluck_pos, transient_scale)
    guitar_notes = [
        # --- Bar 1 (0.0-2.0 s): G major Intro establishing crisp 3/4 waltz pulse ---
        (0.020, 0.640, 50, 0.44, 0.50, 0.21, 0.28),  # D3 companion to G2 downbeat
        (0.036, 0.640, 55, 0.48, 0.50, 0.19, 0.30),  # G3
        # Beat 2 (+0.667 s): Warm rolled G major "chick"
        (0.667, 1.310, 55, 0.78, 0.55, 0.19, 0.52),  # G3
        (0.681, 1.310, 59, 0.76, 0.53, 0.18, 0.50),  # B3
        (0.695, 1.310, 62, 0.78, 0.51, 0.18, 0.52),  # D4
        # Beat 3 (+1.333 s): Lighter rolled G major "chick"
        (1.333, 1.960, 55, 0.64, 0.47, 0.19, 0.42),  # G3
        (1.347, 1.960, 59, 0.62, 0.45, 0.18, 0.40),  # B3
        (1.361, 1.960, 62, 0.66, 0.45, 0.18, 0.42),  # D4

        # --- Bar 2 (2.0-4.0 s): Em7 (E2 bass BOOM on Beat 1; clean "chick-chick" on Beats 2 & 3) ---
        (2.667, 3.300, 55, 0.62, 0.44, 0.19, 0.32),  # G3
        (2.681, 3.300, 59, 0.58, 0.42, 0.19, 0.30),  # B3
        (2.695, 3.300, 62, 0.54, 0.40, 0.18, 0.28),  # D4
        (3.333, 3.960, 55, 0.54, 0.42, 0.19, 0.28),  # G3
        (3.347, 3.960, 59, 0.52, 0.40, 0.19, 0.26),  # B3
        (3.361, 3.960, 62, 0.48, 0.38, 0.18, 0.24),  # D4

        # --- Bar 3 (4.0-6.0 s): Cadd9 (C3 bass BOOM on Beat 1; "chick-chick" on Beats 2 & 3) ---
        (4.667, 5.300, 52, 0.58, 0.46, 0.20, 0.30),  # E3
        (4.681, 5.300, 55, 0.62, 0.45, 0.19, 0.32),  # G3
        (4.695, 5.300, 62, 0.56, 0.42, 0.18, 0.28),  # D4
        (5.333, 5.960, 52, 0.50, 0.44, 0.20, 0.26),  # E3
        (5.347, 5.960, 55, 0.54, 0.42, 0.19, 0.28),  # G3
        (5.361, 5.960, 60, 0.52, 0.40, 0.18, 0.26),  # C4

        # --- Bar 4 (6.0-8.0 s): D major (D3 bass BOOM on Beat 1 -> Beats 2 & 3) ---
        # Soft warm D chord pad under the breath fill, clearing cleanly before "Lead" /l/ at 6.33 s
        (6.020, 6.340, 57, 0.48, 0.28, 0.19, 0.24),  # A3
        (6.040, 6.340, 62, 0.46, 0.26, 0.18, 0.22),  # D4
        # Beat 2 (+0.667 s = 6.667 s)
        (6.667, 7.300, 57, 0.60, 0.44, 0.19, 0.30),  # A3
        (6.681, 7.300, 62, 0.58, 0.42, 0.18, 0.28),  # D4
        (6.695, 7.300, 66, 0.48, 0.40, 0.18, 0.24),  # F#4
        # Beat 3 (+1.333 s = 7.333 s)
        (7.333, 7.960, 57, 0.48, 0.40, 0.19, 0.24),  # A3
        (7.347, 7.960, 62, 0.46, 0.38, 0.18, 0.22),  # D4
        (7.361, 7.960, 66, 0.38, 0.36, 0.18, 0.20),  # F#4

        # --- Bar 5 (8.0-10.0 s): G major home (G2 bass BOOM on Beat 1; "chick-chick" on Beats 2 & 3) ---
        (8.667, 9.300, 55, 0.60, 0.44, 0.19, 0.30),  # G3
        (8.681, 9.300, 59, 0.56, 0.42, 0.19, 0.28),  # B3
        (8.695, 9.300, 62, 0.54, 0.40, 0.18, 0.26),  # D4
        (9.333, 9.960, 55, 0.48, 0.40, 0.19, 0.24),  # G3
        (9.347, 9.960, 59, 0.46, 0.38, 0.19, 0.22),  # B3
        (9.361, 9.960, 62, 0.42, 0.36, 0.18, 0.20),  # D4

        # --- Bar 6 (10.0-12.0 s): Outro Gmaj7 -> G supporting the descending melodic fill ---
        # Beat 2 (+0.667 s = 10.667 s): Warm rolled Gmaj7
        (10.667, 11.310, 55, 0.68, 0.60, 0.19, 0.46),  # G3
        (10.705, 11.310, 59, 0.66, 0.56, 0.18, 0.44),  # B3
        (10.743, 11.310, 62, 0.66, 0.54, 0.18, 0.44),  # D4
        (10.781, 11.310, 66, 0.58, 0.50, 0.17, 0.40),  # F#4
        # Beat 3 (+1.333 s = 11.333 s): Final warm resolved rolled G chord
        (11.333, 12.000, 50, 0.58, 0.72, 0.20, 0.40),  # D3
        (11.370, 12.000, 55, 0.62, 0.68, 0.19, 0.42),  # G3
        (11.407, 12.000, 59, 0.60, 0.64, 0.18, 0.40),  # B3
        (11.444, 12.000, 62, 0.58, 0.62, 0.18, 0.38),  # D4
    ]

    for t0, t_mute, midi_n, vel, tau0, pluck_p, tr_scale in guitar_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.010) / dt)))
        if t_idx0 >= n_time:
            continue

        inharm_b = 0.00009 if midi_n < 52 else 0.000050
        n_max = min(22, int(6200.0 / f0))

        # Delicate high-frequency strum sparkle transient (strictly 3-5.8 kHz, zero 0-2.5 kHz smudge!)
        tr_end = min(n_time, t_idx0 + int(math.ceil(0.055 / dt)))
        if tr_end > t_idx0:
            t_loc = times_s[t_idx0:tr_end] - t0
            t_pos = np.maximum(t_loc, 0.0)
            atk_tr = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.012, 0.0, 1.0))
            pick_env = atk_tr * np.exp(-t_pos / 0.009)
            pick_env[t_loc < -0.006] = 0.0

            sp = speckle_pluck[:, t_idx0:tr_end]
            tr_mag = (vel * tr_scale * 0.0075 * pick_shape[:, None] * pick_env[None, :]) * sp
            guitar_pow[:, t_idx0:tr_end] += tr_mag * tr_mag

        # Discrete plucked string harmonics
        for k in range(1, n_max + 1):
            fk = k * f0 * math.sqrt(1.0 + inharm_b * k * k)
            if fk >= 6200.0 or fk >= freqs_hz[-1] - 40.0:
                break

            tau_k = tau0 / (1.0 + 0.72 * ((fk / 400.0) ** 1.40))
            t_end_k = min(t_mute + 0.08, t0 + 4.8 * tau_k + 0.02, 12.0)
            t_idx1 = min(n_time, int(math.ceil(t_end_k / dt)) + 1)
            if t_idx1 <= t_idx0:
                continue

            sigma_k = 12.8 + 0.00045 * fk
            f_idx0 = max(0, int(math.floor((fk - 5.5 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk + 5.5 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue

            comb_k = abs(math.sin(k * math.pi * pluck_p)) + 0.22
            amp_k = vel * comb_k / (k ** 1.24)

            f_slice = freqs_hz[f_idx0:f_idx1]
            g_f = np.exp(-0.5 * ((f_slice - fk) / sigma_k) ** 2) * chord_eq[f_idx0:f_idx1]

            t_loc = times_s[t_idx0:t_idx1] - t0
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.014, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            rel_env = 0.5 + 0.5 * np.cos(math.pi * np.clip((times_s[t_idx0:t_idx1] - (t_mute - 0.04)) / 0.11, 0.0, 1.0))
            env_t = atk_env * dec_env * rel_env
            env_t[t_loc < -0.006] = 0.0

            h_mag = amp_k * g_f[:, None] * env_t[None, :]
            guitar_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    # Subtle 3-8 kHz acoustic brush hit in the breath gap (5.95-6.10 s, -8 dB quieter, zero <3 kHz smear!)
    brush_shape = (
        np.clip((freqs_hz - 2900.0) / 700.0, 0.0, 1.0) ** 1.8
        * (0.75 * np.exp(-0.5 * ((freqs_hz - 4800.0) / 1450.0) ** 2) + 0.35 * np.exp(-0.5 * ((freqs_hz - 6500.0) / 1100.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7600.0) ** 6))
    )
    brush_shape /= float(np.max(brush_shape) + 1e-12)
    brush_env = _smooth_gate(times_s, 5.955, 6.095, 0.025, 0.055)
    idx_br = np.flatnonzero(brush_env > 1e-4)
    if idx_br.size > 0:
        br_mag = (0.0030 * brush_shape[:, None]) * brush_env[None, idx_br] * speckle_pluck[:, idx_br]
        guitar_pow[:, idx_br] += br_mag * br_mag

    # Expressive melodic acoustic guitar / warm folk fiddle fills in the two structural gaps:
    # 1) Mid-phrase breath gap (5.68-6.31 s): gentle descending turn D5 (587) -> B4 (494) -> A4 (440) leading into "Lead"!
    # 2) Outro (10.42-12.00 s): iconic G-major folk waltz descending triad D5 (587) -> B4 (494) -> G4 (392) resolving on Beat 3!
    # Format: (t_start, t_end, midi_note, vel, vib_cents)
    fill_notes = [
        # Mid-phrase lyrical breath turn (5.68-6.30 s, consonant across Cadd9 -> D major)
        (5.680, 5.895, 74, 0.78, 6.0),   # D5 (587.3 Hz)
        (5.880, 6.095, 71, 0.74, 6.0),   # B4 (493.9 Hz)
        (6.075, 6.305, 69, 0.70, 5.0),   # A4 (440.0 Hz -> leads directly into "Lead" A4!)
        # Outro descending folk resolution (10.42-11.96 s, spacing ~0.46-0.67 s onto Beat 3 resolve!)
        (10.420, 10.900, 74, 0.96, 10.0),  # D5 (587.3 Hz)
        (10.875, 11.360, 71, 0.92, 10.0),  # B4 (493.9 Hz)
        (11.333, 11.960, 67, 0.94, 12.0),  # G4 (392.0 Hz - warm tonic resolution on Beat 3!)
    ]
    # Warm bowed-fiddle / nylon-guitar harmonic body filter (silky <3.8 kHz rolloff)
    fill_body_eq = (
        (1.0 + 0.35 * np.exp(-0.5 * ((freqs_hz - 620.0) / 260.0) ** 2) + 0.25 * np.exp(-0.5 * ((freqs_hz - 2100.0) / 600.0) ** 2))
        / np.sqrt(1.0 + (freqs_hz / 3400.0) ** 4)
        / np.sqrt(1.0 + (freqs_hz / 4800.0) ** 6)
    )
    fill_h_weights = (1.00, 0.56, 0.30, 0.14, 0.06, 0.025)

    for t0, t1, midi_n, vel, v_cents in fill_notes:
        f0 = _midi_to_hz(midi_n)
        idx_t = np.flatnonzero((times_s >= t0) & (times_s <= t1))
        if idx_t.size == 0:
            continue
        t_loc = times_s[idx_t]
        dur = max(t1 - t0, 0.05)
        env_t = _smooth_gate(t_loc, t0, t1, min(0.045, 0.25 * dur), min(0.11, 0.38 * dur))
        # Subtle lyrical vibrato after brief 140 ms straight-tone onset
        vib_ramp = np.clip((t_loc - t0 - 0.14) / 0.16, 0.0, 1.0)
        f0_loc = f0 * (2.0 ** ((v_cents * vib_ramp * np.sin(2.0 * math.pi * 5.0 * (t_loc - t0))) / 1200.0))

        for k, w_k in enumerate(fill_h_weights, start=1):
            fk_vec = k * f0_loc
            fk_mid = k * f0
            if fk_mid > 5000.0:
                break
            sigma_k = 13.5 + 0.0006 * fk_mid
            f_idx0 = max(0, int(math.floor((fk_mid - 6.0 * sigma_k) / df)))
            f_idx1 = min(n_freq, int(math.ceil((fk_mid + 6.0 * sigma_k) / df)) + 1)
            if f_idx1 <= f_idx0:
                continue
            f_slice = freqs_hz[f_idx0:f_idx1, None]
            g_ft = np.exp(-0.5 * ((f_slice - fk_vec[None, :]) / sigma_k) ** 2) * fill_body_eq[f_idx0:f_idx1, None]
            h_mag = (vel * w_k) * g_ft * env_t[None, :]
            fill_pow[f_idx0:f_idx1, idx_t] += h_mag * h_mag

    # Resonant acoustic bass roots STRICTLY on each bar's Beat 1 downbeat (0, 2, 4, 6, 8, 10 s)
    # Clear root movement: G2 (98 Hz) -> E2 (82.4 Hz) -> C3 (130.8 Hz) -> D3 (146.8 Hz) -> G2 (98 Hz) -> G2 (98 Hz)
    bass_notes = [
        (0.016, 1.880, 43, 1.00, 0.88),   # Bar 1 downbeat: G2 (98.0 Hz)
        (2.000, 3.880, 40, 1.00, 0.90),   # Bar 2 downbeat: E2 (82.4 Hz)
        (4.000, 5.880, 48, 0.98, 0.86),   # Bar 3 downbeat: C3 (130.8 Hz)
        (6.000, 7.880, 50, 0.98, 0.88),   # Bar 4 downbeat: D3 (146.8 Hz)
        (8.000, 9.880, 43, 1.00, 0.92),   # Bar 5 downbeat: G2 (98.0 Hz)
        (10.000, 11.240, 43, 0.86, 0.80), # Bar 6 downbeat: G2 (98.0 Hz)
        (11.333, 12.000, 43, 0.56, 0.68), # Final Beat 3 gentle G2 resolve
    ]
    bass_h_weights = (1.00, 0.42, 0.13)

    for t0, t_mute, midi_n, vel, tau0 in bass_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.012) / dt)))
        if t_idx0 >= n_time:
            continue

        for k, w_k in enumerate(bass_h_weights, start=1):
            fk = k * f0
            if fk > 460.0:
                break
            tau_k = tau0 / (1.0 + 0.55 * (k - 1))
            t_end_k = min(t_mute + 0.08, t0 + 4.5 * tau_k + 0.03, 12.0)
            t_idx1 = min(n_time, int(math.ceil(t_end_k / dt)) + 1)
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
            atk_env = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.006) / 0.018, 0.0, 1.0))
            dec_env = np.exp(-np.maximum(t_loc, 0.0) / tau_k)
            rel_env = 0.5 + 0.5 * np.cos(math.pi * np.clip((times_s[t_idx0:t_idx1] - (t_mute - 0.04)) / 0.10, 0.0, 1.0))
            env_t = atk_env * dec_env * rel_env
            env_t[t_loc < -0.006] = 0.0

            h_mag = (vel * w_k) * g_f[:, None] * env_t[None, :]
            bass_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    return np.sqrt(guitar_pow), np.sqrt(bass_pow), np.sqrt(fill_pow)


def _paint_lead_and_harmony_vocal(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    speckle_cons: np.ndarray,
) -> tuple:
    """
    Paint studio-grade intelligible English folk singing ("Silver moon shines so free, lead me home"):
      - Authentic back-vowel formants on "moon" (/u:/), "so" (/oU/), "home" (/oU/ -> /U/) with F3 cut
        by -12 dB so back vowels NEVER mimic front vowels, plus strong F1/F2 articulation.
      - Silky -12 dB/oct+ spectral rolloff above 4 kHz on all vowels (zero synthetic 5-8 kHz buzz!).
      - Rich, glowing low nasal murmurs (/m/, /n/) with exact-octave warm chest resonance + deep anti-formants.
      - Crisp consonants: weak diffuse /f/ (-10 dB), soft <6 kHz voiced /v/ (-8 dB), 2.0-5.5 kHz /sh/,
        clean 55 ms /d/ stop silence + 15 ms 3-5 kHz burst, sweeping 65 ms /l/ -> /i:/ glide,
        and formant-shaped >400 Hz /h/ (-8 dB).
      - Discrete lyrical pitch transitions (60-75 ms glides), ~300 ms delayed vibrato onset on held notes,
        and a tender third-above vocal harmony (B4 at -10 dB) blooming across "home" (8.34-9.92 s).
    """
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    f_col = freqs_hz[:, None]

    # Exact G-major folk ballad melody pitches
    D4 = _midi_to_hz(62)  # 293.665 Hz
    E4 = _midi_to_hz(64)  # 329.628 Hz
    G4 = _midi_to_hz(67)  # 391.995 Hz
    A4 = _midi_to_hz(69)  # 440.000 Hz
    B4 = _midi_to_hz(71)  # 493.883 Hz

    # Vocal timeline knots:
    # (t, f0_hz, amp, F1, F2, F3, F4, B1, B2, B3, w2, w3, nasal, f_zero, nas_hi, nas_hi_f, constrict, vib_cents, breath)
    # Phrase 1 (1.50-5.69 s): "Silver moon shines so free" -> [D4, E4, G4, B4, A4, G4]
    # Phrase 2 (6.33-10.40 s): "Lead me home" -> [A4, B4, G4]
    voiced_knots = [
        # Intro silence
        (0.000, D4, 0.00, 465.0, 2280.0, 2950.0, 3850.0, 74.0, 118.0, 145.0, 0.52, 0.28, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),
        (1.605, D4, 0.00, 465.0, 2280.0, 2950.0, 3850.0, 74.0, 118.0, 145.0, 0.52, 0.28, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),

        # "Sil-" (steady D4 = 294 Hz): /s/ (1.495-1.615) -> smooth steady /I/ (1.610-1.815) -> dark /l/ (1.815-1.915)
        (1.622, D4, 0.68, 465.0, 2280.0, 2950.0, 3850.0, 74.0, 118.0, 145.0, 0.52, 0.28, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.12),
        (1.805, D4, 0.72, 465.0, 2280.0, 2950.0, 3850.0, 74.0, 118.0, 145.0, 0.52, 0.28, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.10),
        (1.850, D4, 0.58, 440.0, 1050.0, 2660.0, 3800.0, 78.0, 120.0, 150.0, 0.56, 0.24, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.06),
        (1.912, D4, 0.56, 435.0, 1010.0, 2640.0, 3800.0, 78.0, 120.0, 150.0, 0.54, 0.22, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.05),

        # "-ver" (clean 75 ms glide D4 -> E4 across /v/, then rock-steady E4 = 330 Hz!):
        # Voiced /v/ bar (1.918-2.002) + soft -8 dB <6 kHz friction -> separated F1 (480) & rhotic F2/F3 (1420/1720)
        (1.922, D4, 0.62, 380.0, 1060.0, 2250.0, 3750.0, 80.0, 120.0, 140.0, 0.35, 0.16, 0.00, 1250.0, 0.02, 2000.0, 0.95, 0.0, 0.03),
        (1.995, E4, 0.62, 380.0, 1160.0, 2050.0, 3750.0, 80.0, 120.0, 140.0, 0.35, 0.16, 0.00, 1250.0, 0.02, 2000.0, 0.95, 0.0, 0.03),
        (2.018, E4, 0.74, 480.0, 1420.0, 1730.0, 3650.0, 70.0, 105.0, 115.0, 0.56, 0.40, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.10),
        (2.310, E4, 0.76, 480.0, 1430.0, 1720.0, 3650.0, 70.0, 105.0, 115.0, 0.56, 0.40, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.09),
        (2.405, E4, 0.70, 465.0, 1340.0, 1800.0, 3680.0, 72.0, 110.0, 125.0, 0.50, 0.30, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.06),

        # "moon" (clean 70 ms glide E4 -> G4 at /m/ onset, then rock-steady G4 = 392 Hz!):
        # 1) Rich low /m/ murmur (2.435-2.565): strong low murmur (<450 Hz) + >1 kHz cut by -24+ dB!
        (2.435, E4, 0.78, 330.0, 900.0,  2300.0, 3600.0, 75.0, 130.0, 150.0, 0.50, 0.08, 1.00, 1350.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        (2.495, G4, 0.80, 330.0, 900.0,  2300.0, 3600.0, 75.0, 130.0, 150.0, 0.50, 0.08, 1.00, 1350.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        (2.558, G4, 0.80, 330.0, 900.0,  2300.0, 3600.0, 75.0, 130.0, 150.0, 0.50, 0.08, 1.00, 1350.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        # 2) Pure, dark rounded /u:/ (2.565-3.035): strong F1=320 & F2=895 (+6 dB), F3=2300 CUT BY -12 dB (w3=0.065)!
        #    Vibrato delayed ~280 ms (straight tone 2.57-2.84 s, then warm bloom!)
        (2.582, G4, 0.86, 320.0, 895.0,  2300.0, 3550.0, 72.0, 135.0, 155.0, 0.86, 0.065, 0.00, 1250.0, 0.14, 1980.0, 0.00, 0.0, 0.06),
        (2.835, G4, 0.88, 320.0, 890.0,  2300.0, 3550.0, 72.0, 135.0, 155.0, 0.88, 0.065, 0.00, 1250.0, 0.14, 1980.0, 0.00, 0.0, 0.06),
        (2.975, G4, 0.86, 325.0, 910.0,  2310.0, 3550.0, 72.0, 135.0, 155.0, 0.84, 0.065, 0.00, 1250.0, 0.14, 1980.0, 0.00, 14.0, 0.06),
        # Crisp alveolar F2 uptick into closing /n/
        (3.030, G4, 0.78, 355.0, 1580.0, 2360.0, 3580.0, 75.0, 135.0, 155.0, 0.62, 0.08, 0.20, 1250.0, 0.14, 1980.0, 0.00, 4.0, 0.04),
        # 3) Clear /n/ murmur (3.040-3.145): strong low murmur (<450 Hz) + antiresonance + weak 2.0 kHz band!
        (3.048, G4, 0.72, 350.0, 1680.0, 2380.0, 3600.0, 75.0, 135.0, 155.0, 0.45, 0.08, 1.00, 1250.0, 0.15, 1980.0, 0.00, 0.0, 0.02),
        (3.128, G4, 0.64, 350.0, 1680.0, 2380.0, 3600.0, 75.0, 135.0, 155.0, 0.45, 0.08, 1.00, 1250.0, 0.15, 1980.0, 0.00, 0.0, 0.02),
        (3.148, G4, 0.00, 350.0, 1680.0, 2380.0, 3600.0, 75.0, 135.0, 155.0, 0.45, 0.08, 1.00, 1250.0, 0.15, 1980.0, 0.00, 0.0, 0.00),

        # "shines" (rock-steady B4 = 494 Hz, Phrase 1 climax +3 dB arch, 300 ms delayed vibrato!):
        # /sh/ (3.150-3.280, 2.0-5.5 kHz peaking 2.8-3.5 kHz) -> /aI/ (3.275-3.835) -> /n/ (3.835-3.920) -> /z/ (3.920-4.010)
        (3.268, B4, 0.00, 860.0, 1520.0, 2820.0, 3850.0, 92.0, 122.0, 148.0, 0.72, 0.30, 0.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.00),
        (3.290, B4, 0.94, 895.0, 1480.0, 2850.0, 3850.0, 92.0, 122.0, 148.0, 0.74, 0.32, 0.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.08),
        (3.550, B4, 1.00, 890.0, 1495.0, 2860.0, 3850.0, 92.0, 122.0, 148.0, 0.74, 0.32, 0.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.08),
        (3.670, B4, 0.96, 680.0, 1980.0, 2940.0, 3880.0, 82.0, 120.0, 145.0, 0.68, 0.34, 0.00, 1350.0, 0.13, 2000.0, 0.00, 14.0, 0.08),
        (3.780, B4, 0.90, 490.0, 2440.0, 3020.0, 3900.0, 76.0, 118.0, 142.0, 0.62, 0.36, 0.00, 1350.0, 0.13, 2000.0, 0.00, 12.0, 0.08),
        (3.828, B4, 0.78, 465.0, 1980.0, 2900.0, 3880.0, 76.0, 122.0, 145.0, 0.56, 0.28, 0.20, 1350.0, 0.13, 2000.0, 0.00, 2.0, 0.05),
        # /n/ murmur (3.835-3.920)
        (3.842, B4, 0.68, 455.0, 1800.0, 2740.0, 3850.0, 76.0, 125.0, 148.0, 0.48, 0.16, 1.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.02),
        (3.914, B4, 0.64, 455.0, 1800.0, 2740.0, 3850.0, 76.0, 125.0, 148.0, 0.48, 0.16, 1.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.02),
        # Clean steady-pitch voiced /z/ (3.920-4.010, NO blurry dip, 30 ms gap before "so" /s/!)
        (3.926, B4, 0.58, 440.0, 1780.0, 2740.0, 3850.0, 78.0, 125.0, 148.0, 0.35, 0.14, 0.00, 1350.0, 0.13, 2000.0, 0.95, 0.0, 0.02),
        (4.000, B4, 0.50, 440.0, 1780.0, 2740.0, 3850.0, 78.0, 125.0, 148.0, 0.35, 0.14, 0.00, 1350.0, 0.13, 2000.0, 0.95, 0.0, 0.02),
        (4.014, B4, 0.00, 440.0, 1780.0, 2740.0, 3850.0, 78.0, 125.0, 148.0, 0.35, 0.14, 0.00, 1350.0, 0.13, 2000.0, 0.00, 0.0, 0.00),

        # "so" (rock-steady A4 = 440 Hz): crisp /s/ (4.040-4.135) -> unmistakable round /oU/ (4.130-4.545)!
        # Strong F1=505 Hz & F2=900 Hz (on H2=880 Hz), soft rounded F3=2360 Hz (w3=0.11 -> -22 dB, zero front-vowel confusion!)
        (4.122, A4, 0.00, 505.0, 935.0,  2360.0, 3680.0, 76.0, 130.0, 175.0, 0.86, 0.11, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),
        (4.142, A4, 0.86, 505.0, 910.0,  2360.0, 3680.0, 76.0, 130.0, 175.0, 0.88, 0.11, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.360, A4, 0.90, 495.0, 895.0,  2350.0, 3660.0, 76.0, 130.0, 175.0, 0.88, 0.11, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.495, A4, 0.78, 435.0, 795.0,  2320.0, 3640.0, 75.0, 130.0, 175.0, 0.80, 0.09, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.545, A4, 0.00, 435.0, 795.0,  2320.0, 3640.0, 75.0, 130.0, 175.0, 0.80, 0.09, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),

        # "free" (rock-steady G4 = 392 Hz): weak diffuse /f/ (4.550-4.655, -10 dB) -> /r/ (4.650-4.755) -> /i:/ (4.755-5.690)
        # Vibrato delayed ~300 ms (straight tone 4.75-5.05 s, then warm vibrato bloom!) + +2 dB swell at 4.88-5.05 s
        (4.645, G4, 0.00, 415.0, 1220.0, 1620.0, 3620.0, 76.0, 122.0, 138.0, 0.62, 0.56, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),
        (4.662, G4, 0.74, 415.0, 1225.0, 1625.0, 3640.0, 76.0, 122.0, 138.0, 0.64, 0.58, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.730, G4, 0.82, 410.0, 1310.0, 1680.0, 3680.0, 76.0, 122.0, 138.0, 0.64, 0.56, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        # Smooth upward /r/ -> /i:/ glide
        (4.780, G4, 0.92, 385.0, 2180.0, 2720.0, 3850.0, 72.0, 118.0, 142.0, 0.62, 0.44, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.840, G4, 0.97, 380.0, 2650.0, 3120.0, 3920.0, 70.0, 115.0, 142.0, 0.62, 0.42, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (4.960, G4, 1.00, 380.0, 2660.0, 3135.0, 3920.0, 70.0, 115.0, 142.0, 0.62, 0.42, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        # Vibrato blooms cleanly 300 ms into /i:/ (5.05 s onward!)
        (5.060, G4, 0.96, 380.0, 2660.0, 3135.0, 3920.0, 70.0, 115.0, 142.0, 0.62, 0.42, 0.00, 1250.0, 0.02, 2000.0, 0.00, 6.0, 0.09),
        (5.220, G4, 0.90, 380.0, 2660.0, 3135.0, 3920.0, 70.0, 115.0, 142.0, 0.60, 0.40, 0.00, 1250.0, 0.02, 2000.0, 0.00, 19.0, 0.10),
        (5.520, G4, 0.46, 385.0, 2610.0, 3100.0, 3900.0, 72.0, 118.0, 145.0, 0.56, 0.36, 0.00, 1250.0, 0.02, 2000.0, 0.00, 10.0, 0.18),
        (5.690, G4, 0.00, 390.0, 2560.0, 3070.0, 3880.0, 74.0, 120.0, 148.0, 0.54, 0.34, 0.00, 1250.0, 0.02, 2000.0, 0.00, 0.0, 0.00),

        # Breath & Lyrical Guitar/Fiddle Turn (5.690-6.325 s)
        (6.322, A4, 0.00, 355.0, 1100.0, 2680.0, 3820.0, 74.0, 195.0, 145.0, 1.15, 0.11, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.00),

        # "Lead" (rock-steady A4 = 440 Hz):
        # 1) Unmistakable /l/ onset (6.330-6.435): F1=355, strong F2=1100, restrained F3=2680!
        # 2) Clear sweeping 65 ms F2 ramp (6.435 -> 6.500 s) from 1100 -> 2520 Hz!
        # 3) /i:/ (6.500-7.185, 300 ms delayed vibrato starting at 6.80 s!)
        # 4) Clean 55 ms silent /d/ closure (7.188-7.242 s) + crisp 15 ms 3-5 kHz burst (7.244-7.265 s)!
        (6.342, A4, 0.72, 355.0, 1100.0, 2680.0, 3820.0, 74.0, 195.0, 145.0, 1.15, 0.11, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.06),
        (6.432, A4, 0.74, 355.0, 1110.0, 2690.0, 3820.0, 74.0, 195.0, 145.0, 1.15, 0.11, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.06),
        # Visible 65 ms sweeping lateral-to-vowel F2 glide (1110 -> 1820 -> 2520 Hz)
        (6.468, A4, 0.80, 375.0, 1820.0, 2880.0, 3870.0, 72.0, 118.0, 142.0, 0.74, 0.30, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (6.505, A4, 0.86, 395.0, 2520.0, 3060.0, 3910.0, 70.0, 115.0, 142.0, 0.64, 0.40, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        (6.790, A4, 0.88, 395.0, 2560.0, 3080.0, 3920.0, 70.0, 115.0, 142.0, 0.64, 0.40, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.08),
        # Vibrato blooms cleanly 300 ms into /i:/ (6.80 s onward!)
        (6.880, A4, 0.88, 395.0, 2560.0, 3080.0, 3920.0, 70.0, 115.0, 142.0, 0.64, 0.40, 0.00, 1300.0, 0.02, 2000.0, 0.00, 12.0, 0.08),
        (7.110, A4, 0.82, 395.0, 2520.0, 3060.0, 3910.0, 70.0, 118.0, 142.0, 0.62, 0.38, 0.00, 1300.0, 0.02, 2000.0, 0.00, 10.0, 0.07),
        # Fast alveolar closure into clean 55 ms silent stop gap (7.188-7.242 s)
        (7.168, A4, 0.66, 340.0, 1850.0, 2720.0, 3850.0, 75.0, 125.0, 148.0, 0.50, 0.25, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.04),
        (7.186, A4, 0.00, 320.0, 1780.0, 2680.0, 3840.0, 78.0, 125.0, 150.0, 0.35, 0.15, 0.00, 1300.0, 0.02, 2000.0, 0.00, 0.0, 0.00),
        (7.278, A4, 0.00, 400.0, 1100.0, 2550.0, 3820.0, 76.0, 128.0, 148.0, 0.48, 0.10, 1.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.00),

        # "me" (clean 65 ms glide A4 -> B4 during /m/, then rock-steady B4 = 494 Hz, Phrase 2 climax +3 dB arch!):
        # 1) Rich low /m/ murmur (7.285-7.420): bright H1 + exact sub-octave 220->247 Hz nasal glow, >1 kHz cut -24 dB!
        (7.292, A4, 0.78, 400.0, 1100.0, 2550.0, 3820.0, 76.0, 128.0, 148.0, 0.48, 0.10, 1.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        (7.358, B4, 0.80, 400.0, 1100.0, 2550.0, 3820.0, 76.0, 128.0, 148.0, 0.48, 0.10, 1.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        (7.412, B4, 0.80, 400.0, 1120.0, 2560.0, 3820.0, 76.0, 128.0, 148.0, 0.48, 0.10, 1.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.02),
        # 2) Bilabial release into radiant /i:/ (7.420-8.140, 300 ms delayed vibrato starting at 7.75 s!)
        (7.458, B4, 0.94, 440.0, 2460.0, 3030.0, 3910.0, 72.0, 118.0, 142.0, 0.64, 0.40, 0.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.08),
        (7.740, B4, 0.98, 440.0, 2530.0, 3060.0, 3920.0, 72.0, 118.0, 142.0, 0.64, 0.42, 0.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.08),
        (7.850, B4, 0.98, 440.0, 2530.0, 3060.0, 3920.0, 72.0, 118.0, 142.0, 0.64, 0.42, 0.00, 1450.0, 0.015, 2000.0, 0.00, 15.0, 0.08),
        (8.010, B4, 0.80, 445.0, 2500.0, 3040.0, 3900.0, 74.0, 120.0, 145.0, 0.60, 0.38, 0.00, 1450.0, 0.015, 2000.0, 0.00, 10.0, 0.12),
        (8.110, B4, 0.24, 450.0, 2420.0, 2980.0, 3880.0, 76.0, 122.0, 146.0, 0.56, 0.34, 0.00, 1450.0, 0.015, 2000.0, 0.00, 2.0, 0.18),
        (8.142, B4, 0.00, 450.0, 2420.0, 2980.0, 3880.0, 76.0, 122.0, 146.0, 0.56, 0.34, 0.00, 1450.0, 0.015, 2000.0, 0.00, 0.0, 0.00),

        # "home" (rock-steady G4 = 392 Hz, paired with soft 3rd-above B4 harmony at -10 dB!):
        # 1) Formant-shaped >400 Hz /h/ (-8 dB quieter, 8.150-8.295 s)
        # 2) Authentic back-vowel /oU/ -> /U/ glide (F1: 520->420 Hz, F2: 1050->850 Hz across 8.3-9.9 s, F3 CUT BY -12 dB!)
        #    Vibrato delayed ~300 ms (straight tone 8.30-8.62 s, then lush expressive bloom!) + +2 dB swell at 8.55-8.75 s
        (8.292, G4, 0.00, 520.0, 1055.0, 2360.0, 3580.0, 76.0, 175.0, 165.0, 1.08, 0.052, 0.00, 1150.0, 0.012, 2000.0, 0.00, 0.0, 0.00),
        (8.330, G4, 0.78, 520.0, 1050.0, 2360.0, 3580.0, 76.0, 175.0, 165.0, 1.08, 0.052, 0.00, 1150.0, 0.012, 2000.0, 0.00, 0.0, 0.14),
        (8.440, G4, 0.90, 515.0, 1035.0, 2355.0, 3580.0, 76.0, 175.0, 165.0, 1.08, 0.052, 0.00, 1150.0, 0.012, 2000.0, 0.00, 0.0, 0.08),
        # +2 dB warm swell peaking at 8.60-8.75 s; vibrato blooms after 300 ms straight-tone!
        (8.620, G4, 0.98, 505.0, 1010.0, 2350.0, 3570.0, 76.0, 175.0, 165.0, 1.08, 0.052, 0.00, 1150.0, 0.012, 2000.0, 0.00, 0.0, 0.07),
        (8.760, G4, 0.96, 495.0, 990.0,  2345.0, 3560.0, 76.0, 175.0, 165.0, 1.08, 0.050, 0.00, 1150.0, 0.012, 2000.0, 0.00, 14.0, 0.07),
        (9.120, G4, 0.90, 470.0, 945.0,  2335.0, 3550.0, 75.0, 170.0, 165.0, 1.04, 0.048, 0.00, 1150.0, 0.012, 2000.0, 0.00, 19.0, 0.08),
        (9.520, G4, 0.82, 445.0, 895.0,  2320.0, 3540.0, 74.0, 162.0, 165.0, 0.96, 0.045, 0.00, 1150.0, 0.012, 2000.0, 0.00, 16.0, 0.08),
        (9.900, G4, 0.72, 420.0, 850.0,  2300.0, 3520.0, 74.0, 155.0, 165.0, 0.90, 0.042, 0.00, 1150.0, 0.012, 2000.0, 0.00, 4.0, 0.07),
        # 3) Strengthened final /m/ murmur (+4 dB stronger, 9.95-10.40 s): rich low murmur + -20 dB anti-formant dip at 1.0-1.5 kHz!
        (9.935, G4, 0.74, 390.0, 780.0,  2260.0, 3500.0, 74.0, 135.0, 165.0, 0.55, 0.04, 0.25, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.04),
        (9.958, G4, 0.80, 360.0, 740.0,  2240.0, 3500.0, 74.0, 135.0, 165.0, 0.35, 0.02, 1.00, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.01),
        (10.170, G4, 0.62, 360.0, 740.0, 2240.0, 3500.0, 74.0, 135.0, 165.0, 0.35, 0.02, 1.00, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.01),
        (10.330, G4, 0.28, 360.0, 740.0, 2240.0, 3500.0, 74.0, 135.0, 165.0, 0.35, 0.02, 1.00, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.01),
        (10.405, G4, 0.00, 360.0, 740.0, 2240.0, 3500.0, 74.0, 135.0, 165.0, 0.35, 0.02, 1.00, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.00),

        # Outro silence
        (12.000, G4, 0.00, 360.0, 740.0, 2240.0, 3500.0, 74.0, 135.0, 165.0, 0.35, 0.02, 1.00, 1150.0, 0.010, 2000.0, 0.00, 0.0, 0.00),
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
        w2,
        w3,
        nasal_mix,
        f_zero,
        nas_hi,
        nas_hi_f,
        constrict,
        vib_cents,
        breath_lvl,
    ) = _interp_knots_smooth(times_s, voiced_knots, log_cols=(0,))

    # Organic singing vibrato (~5.1 Hz, delayed ~300 ms on held notes) + subtle pitch breath
    vib_phase = 2.0 * math.pi * 5.1 * times_s - 0.45 * np.cos(2.0 * math.pi * 0.17 * times_s)
    micro_drift_cents = 2.5 * np.sin(2.0 * math.pi * 0.56 * times_s + 0.7)
    f0_t = f0_base * (2.0 ** ((vib_cents * np.sin(vib_phase) + micro_drift_cents) / 1200.0))

    # Subtle coupled amplitude vibrato
    amp_mod = amp_v * (1.0 + 0.042 * (vib_cents / 20.0) * np.sin(vib_phase - 0.45))

    voice_voiced = np.zeros((n_freq, n_time), dtype=np.float64)
    breath_vowel = np.zeros((n_freq, n_time), dtype=np.float64)

    # Silky vocal high-frequency spectral tilt: -12 dB/oct+ above 3.5-4.0 kHz so vowels NEVER buzz at 5-8 kHz!
    glottal_lp = (
        1.0
        / np.sqrt(1.0 + (f_col / 3450.0) ** 4)
        / np.sqrt(1.0 + (f_col / 4750.0) ** 6)
    )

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
        w2_a = w2[active_idx][None, :]
        w3_a = w3[active_idx][None, :]
        nas_a = np.clip(nasal_mix[active_idx][None, :], 0.0, 1.0)
        fz_a = f_zero[active_idx][None, :]
        nhi_a = nas_hi[active_idx][None, :]
        nhif_a = nas_hi_f[active_idx][None, :]
        con_a = np.clip(constrict[active_idx][None, :], 0.0, 1.0)
        oral_a = np.clip(1.0 - nas_a - con_a, 0.0, 1.0)
        br_a = breath_lvl[active_idx][None, :]

        # Discrete glottal harmonic comb at k * F0(t) (up to ~6.6 kHz, naturally tapered by glottal_lp)
        comb = np.zeros((n_freq, active_idx.size), dtype=np.float64)
        f0_min = float(np.min(f0_a))
        max_k = min(22, int(math.ceil(7200.0 / max(f0_min, 100.0))))
        for k in range(1, max_k + 1):
            fk = k * f0_a
            sigma_k = 13.8 + 0.00065 * fk
            comb += np.exp(-0.5 * ((f_col - fk) / sigma_k) ** 2)

        # 1) Calibrated Parallel-Formant Vocal Tract Transfer Function with clean inter-formant valleys
        P1 = _formant_peak(f_col, F1_a, B1_a, sharp=1.38)
        P2 = _formant_peak(f_col, F2_a, B2_a, sharp=1.38)
        P3 = _formant_peak(f_col, F3_a, B3_a, sharp=1.38)
        P4 = _formant_peak(f_col, F4_a, 195.0, sharp=1.32)

        # Gentle sub-F1 glottal fundamental support (keeps F0 clear on open /a/ without filling F1-F2 valley!)
        glottal_sub = 0.30 / np.sqrt(1.0 + (f_col / np.maximum(F1_a, 330.0)) ** 4)
        # Scale F4 softly with F3 so dark rounded back vowels stay genuinely dark above 2.5 kHz!
        w4_a = 0.025 + 0.14 * w3_a

        H_par = (
            np.sqrt(
                glottal_sub * glottal_sub
                + (1.00 * P1) ** 2
                + (w2_a * P2) ** 2
                + (w3_a * P3) ** 2
                + (w4_a * P4) ** 2
            )
            + 0.12 * (w2_a * w3_a * P2 * P3)
        )
        H_oral = H_par * glottal_lp

        V_oral = comb * H_oral
        oral_rms = np.sqrt(np.sum(V_oral * V_oral, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_oral = V_oral / oral_rms

        # 2) Rich, unmistakable Nasal Tract Murmur (/m/, /n/):
        # Strong low nasal murmur (H1 + exact consonant sub-octave 0.5*F0 warm chest/nasal resonance around 196-247 Hz!)
        # + deep -22 dB anti-formant notch around 1.0-1.6 kHz + controllable weak upper pole (~2.0 kHz for /n/, dark for /m/)
        nas_h1 = np.exp(-0.5 * ((f_col - f0_a) / 18.0) ** 2)
        nas_chest = 0.68 * np.exp(-0.5 * ((f_col - 0.5 * f0_a) / 24.0) ** 2)
        H_nas_low = 1.0 / np.sqrt(1.0 + (f_col / (1.12 * f0_a)) ** 8)
        nas_notch = 1.0 - 0.96 * np.exp(-0.5 * ((f_col - fz_a) / 480.0) ** 2)
        H_nas_mid = 0.065 * _cascade_resonator(f_col, 300.0, 90.0) * nas_notch / np.sqrt(1.0 + (f_col / 2300.0) ** 4)
        H_nas_hi = nhi_a * np.exp(-0.5 * ((f_col - nhif_a) / 160.0) ** 2)

        V_nas = nas_h1 + nas_chest + comb * (0.20 * H_nas_low + H_nas_mid + H_nas_hi) * glottal_lp
        nas_rms = np.sqrt(np.sum(V_nas * V_nas, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_nas = V_nas / nas_rms

        # 3) Constricted Voiced-Obstruent Voice Bar (/v/, /z/):
        # Strong crisp H1 bar + gentle exact-octave chest warmth, deeply dark above 1.15 * F0
        vbar_h1 = np.exp(-0.5 * ((f_col - f0_a) / 16.5) ** 2)
        vbar_chest = 0.36 * np.exp(-0.5 * ((f_col - 0.5 * f0_a) / 22.0) ** 2)
        V_vbar = vbar_h1 + vbar_chest + 0.08 * comb / np.sqrt(1.0 + (f_col / (1.12 * f0_a)) ** 8)
        vbar_rms = np.sqrt(np.sum(V_vbar * V_vbar, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_vbar = V_vbar / vbar_rms

        # Blend oral vowels, nasals, and voiced bars
        V_blend = (oral_a * V_oral + nas_a * V_nas + con_a * V_vbar) * amp_a
        voice_voiced[:, active_idx] = V_blend

        # Subtle silky breathiness strictly inside upper oral formants (1.1-4.2 kHz, no high buzz)
        hi_mask = np.clip((f_col - 1100.0) / 650.0, 0.0, 1.0) * glottal_lp
        H_hi = H_oral * hi_mask
        H_hi_peak = np.max(H_hi, axis=0, keepdims=True) + 1e-12
        breath_mag = 0.008 * br_a * amp_a * oral_a * (H_hi / H_hi_peak) * speckle_cons[:, active_idx]
        breath_vowel[:, active_idx] = breath_mag

    # Normalize lead voiced singing peak cleanly to 1.0
    v_peak = float(np.max(voice_voiced))
    if v_peak > 1e-12:
        voice_voiced = voice_voiced / v_peak
        breath_vowel = breath_vowel / v_peak

    # Soft third-above vocal harmony on "home" (B4 = 493.9 Hz, -10 dB relative to lead, 8.32-9.92 s)
    # Uses the exact same warm /oU/ -> /U/ back-vowel formants so it enriches "home" with zero front-vowel bleed!
    harm_env = _smooth_gate(times_s, 8.330, 9.920, 0.220, 0.240)
    idx_h = np.flatnonzero(harm_env > 1e-4)
    if idx_h.size > 0:
        t_h = times_s[idx_h]
        # Delayed vibrato (~320 ms straight tone before gentle 4.9 Hz harmony vibrato)
        h_vib_ramp = np.clip((t_h - 8.650) / 0.220, 0.0, 1.0)
        f0_h = (B4 * (2.0 ** ((14.0 * h_vib_ramp * np.sin(2.0 * math.pi * 4.9 * (t_h - 8.33) + 0.8)) / 1200.0)))[None, :]
        comb_h = np.zeros((n_freq, idx_h.size), dtype=np.float64)
        for k in range(1, 13):
            fk = k * f0_h
            sigma_k = 14.0 + 0.00065 * fk
            comb_h += np.exp(-0.5 * ((f_col - fk) / sigma_k) ** 2)

        F1_h = F1[idx_h][None, :]
        F2_h = F2[idx_h][None, :]
        F3_h = F3[idx_h][None, :]
        B1_h = B1[idx_h][None, :]
        B2_h = B2[idx_h][None, :]
        B3_h = B3[idx_h][None, :]
        w2_h = w2[idx_h][None, :]
        w3_h = w3[idx_h][None, :]

        P1_h = _formant_peak(f_col, F1_h, B1_h, sharp=1.38)
        P2_h = _formant_peak(f_col, F2_h, B2_h, sharp=1.38)
        P3_h = _formant_peak(f_col, F3_h, B3_h, sharp=1.38)
        sub_h = 0.30 / np.sqrt(1.0 + (f_col / np.maximum(F1_h, 330.0)) ** 4)
        H_h = np.sqrt(sub_h * sub_h + P1_h * P1_h + (w2_h * P2_h) ** 2 + (w3_h * P3_h) ** 2) * glottal_lp

        V_h = comb_h * H_h
        h_rms = np.sqrt(np.sum(V_h * V_h, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_h = (V_h / h_rms) / max(v_peak, 1e-12)
        # -10 dB (0.316 amplitude) relative to lead vocal peak
        harm_mag = (0.316 * amp_mod[idx_h][None, :] * harm_env[None, idx_h]) * V_h
        voice_voiced[:, idx_h] = np.sqrt(voice_voiced[:, idx_h] ** 2 + harm_mag * harm_mag)

    # Paint crisp, properly calibrated consonants
    cons_pow = breath_vowel * breath_vowel

    # /s/ & /z/ (alveolar sibilant): sharp cutoff below 3.8 kHz, crisp 4.2-7.8 kHz peaking ~6.0 kHz
    shape_s = (
        np.clip((freqs_hz - 3750.0) / 850.0, 0.0, 1.0) ** 1.6
        * (0.68 * np.exp(-0.5 * ((freqs_hz - 6050.0) / 1350.0) ** 2) + 0.42 * np.exp(-0.5 * ((freqs_hz - 5050.0) / 750.0) ** 2))
    )
    shape_s /= float(np.max(shape_s) + 1e-12)

    # /sh/ (postalveolar): strictly limited to 2.0-5.5 kHz with a bold +4 dB peak at 2.8-3.5 kHz!
    shape_sh = (
        np.clip((freqs_hz - 1950.0) / 480.0, 0.0, 1.0) ** 1.8
        * (1.00 * np.exp(-0.5 * ((freqs_hz - 3150.0) / 560.0) ** 2) + 0.36 * np.exp(-0.5 * ((freqs_hz - 4150.0) / 680.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 4850.0) ** 10))
    )
    shape_sh /= float(np.max(shape_sh) + 1e-12)

    # /v/ (voiced labiodental): weak diffuse frication strictly below 6.0 kHz (2.2-5.8 kHz), -8 dB quieter than Round 1!
    shape_v = (
        np.clip((freqs_hz - 2050.0) / 600.0, 0.0, 1.0) ** 1.6
        * (0.65 + 0.35 * np.exp(-0.5 * ((freqs_hz - 3950.0) / 1150.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5750.0) ** 10))
    )
    shape_v /= float(np.max(shape_v) + 1e-12)

    # /f/ (unvoiced labiodental): weak, flat, diffuse 1.5-7.9 kHz noise (-10 dB quieter than Round 1!)
    shape_f = (
        np.clip((freqs_hz - 1350.0) / 550.0, 0.0, 1.0) ** 1.5
        * (0.68 + 0.32 * np.exp(-0.5 * ((freqs_hz - 4500.0) / 2200.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7850.0) ** 6))
    )
    shape_f /= float(np.max(shape_f) + 1e-12)

    # /d/ alveolar stop release burst: crisp transient strictly in 3.0-5.0 kHz
    shape_d_burst = (
        np.clip((freqs_hz - 2750.0) / 450.0, 0.0, 1.0) ** 1.8
        * np.exp(-0.5 * ((freqs_hz - 3950.0) / 720.0) ** 2)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5150.0) ** 10))
    )
    shape_d_burst /= float(np.max(shape_d_burst) + 1e-12)

    # /h/ glottal aspiration before "home": strictly high-passed at 400 Hz AFTER formant shaping (520, 1050, 2450 Hz)!
    H_h_formants = (
        0.85 * _formant_peak(freqs_hz, 520.0, 110.0, sharp=1.20)
        + 1.00 * _formant_peak(freqs_hz, 1050.0, 165.0, sharp=1.20)
        + 0.62 * _formant_peak(freqs_hz, 2450.0, 220.0, sharp=1.20)
    )
    # Apply strict 400 Hz high-pass and 4.5 kHz low-pass AFTER shaping (zero energy below 400 Hz!)
    H_h_hp = 1.0 / np.sqrt(1.0 + (420.0 / np.maximum(freqs_hz, 1.0)) ** 10)
    H_h_lp = 1.0 / np.sqrt(1.0 + (freqs_hz / 4200.0) ** 6)
    shape_h = H_h_formants * H_h_hp * H_h_lp
    shape_h /= float(np.max(shape_h) + 1e-12)

    # Consonant events: (shape_vec, t_start, t_end, attack_s, release_s, peak_amp)
    consonant_events = [
        # "Silver": crisp /s/ onset + weak <6 kHz voiced /v/ (-8 dB cut from Round 1)
        (shape_s, 1.495, 1.615, 0.020, 0.016, 0.036),
        (shape_v, 1.918, 2.002, 0.020, 0.020, 0.0036),
        # "shines": limited 2.0-5.5 kHz /sh/ (peak 2.8-3.5 kHz) + separated /z/ coda
        (shape_sh, 3.150, 3.280, 0.020, 0.016, 0.035),
        (shape_s, 3.920, 4.010, 0.014, 0.014, 0.022),
        # "so": crisp /s/ cleanly separated from "shines" /z/ by 30 ms
        (shape_s, 4.040, 4.135, 0.016, 0.015, 0.036),
        # "free": weak diffuse 105 ms /f/ (-10 dB cut from Round 1!)
        (shape_f, 4.550, 4.655, 0.028, 0.028, 0.0038),
        # "home": delicate formant-shaped >400 Hz /h/ (-8 dB cut from Round 1!)
        (shape_h, 8.150, 8.295, 0.026, 0.036, 0.0115),
    ]

    for shape_vec, t0, t1, atk, rel, a_pk in consonant_events:
        env = _smooth_gate(times_s, t0, t1, atk, rel)
        idx_c = np.flatnonzero(env > 1e-4)
        if idx_c.size > 0:
            c_mag = (a_pk * shape_vec[:, None]) * env[None, idx_c] * speckle_cons[:, idx_c]
            cons_pow[:, idx_c] += c_mag * c_mag

    # Crisp 15 ms /d/ release burst strictly in 3.0-5.0 kHz right after the 55 ms silent closure (7.188-7.242 s)
    t_b0 = 7.244
    idx_b = np.flatnonzero((times_s >= t_b0 - 0.003) & (times_s <= t_b0 + 0.030))
    if idx_b.size > 0:
        t_loc = times_s[idx_b] - t_b0
        atk_b = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.002) / 0.004, 0.0, 1.0))
        dec_b = np.exp(-np.maximum(t_loc, 0.0) / 0.0075)
        env_b = atk_b * dec_b
        env_b[t_loc < -0.002] = 0.0
        b_mag = (0.056 * shape_d_burst[:, None]) * env_b[None, :] * speckle_cons[:, idx_b]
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

    # Deterministic 2D STFT-correlated speckle textures for consonants and subtle strum sparkle
    rng = np.random.default_rng(2026)
    speckle_cons = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.36)
    speckle_pluck = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.38)

    # 1. Paint lead vocal + soft 3rd-above "home" harmony + crisp dry consonants
    voice_voiced, voice_cons = _paint_lead_and_harmony_vocal(freqs, times, speckle_cons)
    voice_rev_pow = _apply_reverb_power(voice_voiced, freqs, dt, rt_low=0.17, rt_high=0.065)
    # Keep the 55 ms /d/ stop closure (7.190-7.242 s) crisp and clean of reverb bleed
    d_stop_duck = 1.0 - 0.92 * _smooth_gate(times, 7.186, 7.244, 0.008, 0.006)
    voice_rev_pow = voice_rev_pow * (d_stop_duck[None, :] ** 2)
    voice_total = np.sqrt(voice_voiced * voice_voiced + voice_cons * voice_cons + 0.011 * voice_rev_pow)

    # 2. Paint 3/4 acoustic waltz guitar chords, bar-downbeat bass roots, and melodic breath/outro fills
    guitar_raw, bass_raw, fill_raw = _paint_guitar_bass_and_fills(freqs, times, dt, df, speckle_pluck)
    g_peak = float(np.max(guitar_raw))
    if g_peak > 1e-12:
        guitar_raw = guitar_raw / g_peak
    b_peak = float(np.max(bass_raw))
    if b_peak > 1e-12:
        bass_raw = bass_raw / b_peak
    f_peak = float(np.max(fill_raw))
    if f_peak > 1e-12:
        fill_raw = fill_raw / f_peak

    # 3. Surgical accompaniment ducking during sung vowels:
    # Deep -21.5 dB carve across 700-3200 Hz during ALL sung phrases (eliminating horizontal chord lines
    # through "free", "home", "moon", "so"), while keeping warm guitar body <600 Hz and delicate sparkle at 4-5.8 kHz!
    p1_gate = _smooth_gate(times, 1.46, 5.70, 0.07, 0.08)
    p2_gate = _smooth_gate(times, 6.30, 10.42, 0.07, 0.09)
    vocal_active = np.clip(p1_gate + p2_gate, 0.0, 1.0)

    moon_gate = _smooth_gate(times, 2.40, 3.16, 0.05, 0.05)
    so_gate = _smooth_gate(times, 4.02, 4.56, 0.05, 0.05)
    d_stop_gate = _smooth_gate(times, 7.17, 7.28, 0.015, 0.015)
    home_tail_gate = _smooth_gate(times, 8.95, 10.44, 0.08, 0.08)
    extra_clear = np.clip(moon_gate + so_gate + d_stop_gate + home_tail_gate, 0.0, 1.0)

    # Band-limited vocal pocket: 0.0 below 560 Hz -> 1.0 across 720-3200 Hz -> 0.35 in 4.0-5.8 kHz sparkle zone!
    low_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 560.0) / 180.0, 0.0, 1.0))
    hi_release = 1.0 - 0.62 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 3200.0) / 850.0, 0.0, 1.0)))
    f_pocket = low_rise * hi_release

    duck_db = -(3.0 + 18.5 * f_pocket[:, None]) * vocal_active[None, :] - (5.0 * f_pocket[:, None]) * extra_clear[None, :]
    guitar_ducked = guitar_raw * (10.0 ** (duck_db / 20.0))

    # Clean, short wooden room tail on guitar (-19 dB wet)
    guitar_rev_pow = _apply_reverb_power(guitar_ducked, freqs, dt, rt_low=0.18, rt_high=0.07)
    guitar_mix = 0.35 * np.sqrt(guitar_ducked * guitar_ducked + 0.014 * guitar_rev_pow)

    # Melodic acoustic guitar/fiddle fills at -8 dB (0.39 amplitude) with lush warm studio tail
    fill_rev_pow = _apply_reverb_power(fill_raw, freqs, dt, rt_low=0.22, rt_high=0.09)
    fill_mix = 0.38 * np.sqrt(fill_raw * fill_raw + 0.020 * fill_rev_pow)

    # Bar-downbeat bass BOOM (+4 dB above Beat 2/3 chord strums, strictly <460 Hz)
    bass_mix = 0.56 * bass_raw

    # Ultra-clean studio air floor (-76 dB pink-tilted)
    air_shape = 1.0 / np.sqrt(1.0 + (freqs / 800.0) ** 2)
    room_air = (1.6e-4 * air_shape[:, None]) * speckle_pluck

    # 4. Power-sum all musical layers + gentle outro fade-out (11.74-12.00 s)
    total_mag = np.sqrt(
        voice_total * voice_total
        + guitar_mix * guitar_mix
        + fill_mix * fill_mix
        + bass_mix * bass_mix
        + room_air * room_air
    )

    outro_fade = 0.5 + 0.5 * np.cos(math.pi * np.clip((times - 11.74) / 0.26, 0.0, 1.0))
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
