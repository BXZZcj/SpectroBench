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


def _formant_peak(f_col: np.ndarray, f_center: np.ndarray, bw: np.ndarray, sharp: float = 1.25) -> np.ndarray:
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
    f_norm = np.clip(freqs_hz / 4200.0, 0.0, 1.0)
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
    Paint a genuine 3/4 acoustic folk waltz ("BOOM - chick - chick" at 90 BPM, 2.0 s/bar):
      - Crisp bar-downbeat bass roots ONLY on Beat 1 (0, 2, 4, 6, 8, 10 s), muted before the next barline.
      - Airy rolled guitar chord strums on Beats 2 and 3 (+0.667 s and +1.333 s), high-passed at 150 Hz,
        200-400 Hz mud cut by -4.5 dB, and >6 kHz gently rolled off by -6+ dB.
    """
    n_freq = freqs_hz.shape[0]
    n_time = times_s.shape[0]
    guitar_pow = np.zeros((n_freq, n_time), dtype=np.float64)
    bass_pow = np.zeros((n_freq, n_time), dtype=np.float64)

    # Clean acoustic guitar chord EQ:
    # 1) High-pass at 150 Hz so guitar chords never muddy the bass roots
    hp_150 = 1.0 / np.sqrt(1.0 + (155.0 / np.maximum(freqs_hz, 1.0)) ** 6)
    # 2) Cut 200-400 Hz by ~4.5 dB to clear low-mid mud
    mud_cut_db = -4.5 * np.exp(-0.5 * ((freqs_hz - 295.0) / 105.0) ** 2)
    mud_eq = 10.0 ** (mud_cut_db / 20.0)
    # 3) Warm woody presence + smooth rolloff above 5.0-6.0 kHz (-6 to -10 dB above 6 kHz)
    wood_shine = 1.0 + 0.16 * np.exp(-0.5 * ((freqs_hz - 920.0) / 360.0) ** 2)
    lp_warm = 1.0 / np.sqrt(1.0 + (freqs_hz / 4400.0) ** 4)
    # Extra gentle -6 dB shelf above 6 kHz
    hi_shelf_db = -6.0 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs_hz - 4800.0) / 1400.0, 0.0, 1.0)))
    chord_eq = hp_150 * mud_eq * wood_shine * lp_warm * (10.0 ** (hi_shelf_db / 20.0))

    # Softened wooden strum transient (strictly high-passed >160 Hz and rolled off >5.5 kHz)
    wood_shape = (
        np.exp(-0.5 * ((freqs_hz - 480.0) / 180.0) ** 2)
        * hp_150
        * mud_eq
    )
    pick_shape = (
        np.exp(-0.5 * ((freqs_hz - 2450.0) / 950.0) ** 2)
        * np.clip((freqs_hz - 1000.0) / 550.0, 0.0, 1.0)
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 4600.0) ** 4))
    )

    # 6 bars of 3/4 Waltz at 90 BPM (beat = 0.6667 s, bar = 2.000 s)
    # Chord progression: G (Bar 1) - Em7 (Bar 2) - Cadd9 (Bar 3) - D (Bar 4) - G (Bar 5) - Gmaj7 -> G (Bar 6)
    # Each entry: (t_onset_s, t_mute_s, midi_note, velocity, decay_base_s, pluck_pos, transient_scale)
    guitar_notes = [
        # --- Bar 1 (0.0-2.0 s): G major Intro establishing 3/4 waltz pulse ---
        # Beat 1 (+0.00 s): soft warm mid-register companion to the G2 bass BOOM
        (0.020, 0.640, 50, 0.44, 0.52, 0.21, 0.42),  # D3
        (0.036, 0.640, 55, 0.48, 0.52, 0.19, 0.46),  # G3
        # Beat 2 (+0.667 s): Lush rolled G major "chick" (-3 dB vs downbeat)
        (0.667, 1.310, 55, 0.78, 0.56, 0.19, 0.72),  # G3
        (0.681, 1.310, 59, 0.76, 0.54, 0.18, 0.70),  # B3
        (0.695, 1.310, 62, 0.78, 0.52, 0.18, 0.72),  # D4
        # Beat 3 (+1.333 s): Lighter rolled G major "chick" leading to singer's D4
        (1.333, 1.960, 55, 0.64, 0.48, 0.19, 0.58),  # G3
        (1.347, 1.960, 59, 0.62, 0.46, 0.18, 0.56),  # B3
        (1.361, 1.960, 62, 0.66, 0.46, 0.18, 0.58),  # D4

        # --- Bar 2 (2.0-4.0 s): Em7 (E2 bass BOOM on Beat 1; clean "chick-chick" on Beats 2 & 3) ---
        # Beat 2 (+0.667 s = 2.667 s)
        (2.667, 3.300, 55, 0.62, 0.44, 0.19, 0.40),  # G3
        (2.681, 3.300, 59, 0.58, 0.42, 0.19, 0.38),  # B3
        (2.695, 3.300, 62, 0.54, 0.40, 0.18, 0.36),  # D4
        # Beat 3 (+1.333 s = 3.333 s)
        (3.333, 3.960, 55, 0.54, 0.42, 0.19, 0.36),  # G3
        (3.347, 3.960, 59, 0.52, 0.40, 0.19, 0.34),  # B3
        (3.361, 3.960, 62, 0.48, 0.38, 0.18, 0.32),  # D4

        # --- Bar 3 (4.0-6.0 s): Cadd9 (C3 bass BOOM on Beat 1; "chick-chick" on Beats 2 & 3) ---
        # Beat 2 (+0.667 s = 4.667 s, cleanly AFTER /f/ in "free"!)
        (4.667, 5.300, 52, 0.58, 0.46, 0.20, 0.38),  # E3
        (4.681, 5.300, 55, 0.62, 0.45, 0.19, 0.40),  # G3
        (4.695, 5.300, 62, 0.56, 0.42, 0.18, 0.36),  # D4
        # Beat 3 (+1.333 s = 5.333 s)
        (5.333, 5.960, 52, 0.50, 0.44, 0.20, 0.34),  # E3
        (5.347, 5.960, 55, 0.54, 0.42, 0.19, 0.36),  # G3
        (5.361, 5.960, 60, 0.52, 0.40, 0.18, 0.34),  # C4
        # Tender quiet breath pickup into Bar 4 D major
        (5.830, 6.020, 55, 0.38, 0.24, 0.19, 0.34),  # G3
        (5.915, 6.040, 60, 0.40, 0.22, 0.18, 0.36),  # C4

        # --- Bar 4 (6.0-8.0 s): D major (D3 bass BOOM on Beat 1 + tender breath bloom -> Beats 2 & 3) ---
        # Gentle breath showcase roll after D3 downbeat, clearing before "Lead" /l/ at 6.40 s
        (6.028, 6.410, 57, 0.56, 0.34, 0.19, 0.52),  # A3
        (6.110, 6.410, 62, 0.58, 0.32, 0.18, 0.52),  # D4
        (6.192, 6.410, 66, 0.50, 0.30, 0.18, 0.46),  # F#4
        # Beat 2 (+0.667 s = 6.667 s)
        (6.667, 7.300, 57, 0.60, 0.44, 0.19, 0.38),  # A3
        (6.681, 7.300, 62, 0.58, 0.42, 0.18, 0.38),  # D4
        (6.695, 7.300, 66, 0.50, 0.40, 0.18, 0.34),  # F#4
        # Beat 3 (+1.333 s = 7.333 s, gentle under "me" /m/)
        (7.333, 7.960, 57, 0.48, 0.40, 0.19, 0.30),  # A3
        (7.347, 7.960, 62, 0.46, 0.38, 0.18, 0.30),  # D4
        (7.361, 7.960, 66, 0.40, 0.36, 0.18, 0.26),  # F#4

        # --- Bar 5 (8.0-10.0 s): G major home (G2 bass BOOM on Beat 1; "chick-chick" on Beats 2 & 3) ---
        # Beat 2 (+0.667 s = 8.667 s)
        (8.667, 9.300, 55, 0.60, 0.44, 0.19, 0.38),  # G3
        (8.681, 9.300, 59, 0.56, 0.42, 0.19, 0.36),  # B3
        (8.695, 9.300, 62, 0.54, 0.40, 0.18, 0.34),  # D4
        # Beat 3 (+1.333 s = 9.333 s, very gentle under "home" offglide & /m/)
        (9.333, 9.960, 55, 0.48, 0.40, 0.19, 0.30),  # G3
        (9.347, 9.960, 59, 0.46, 0.38, 0.19, 0.28),  # B3
        (9.361, 9.960, 62, 0.42, 0.36, 0.18, 0.26),  # D4

        # --- Bar 6 (10.0-12.0 s): Outro Gmaj7 -> G fading warmly ---
        # Beat 2 (+0.667 s = 10.667 s): Luminous rolled Gmaj7 (cleanly after final /m/ ends at 10.40 s!)
        (10.667, 11.310, 55, 0.72, 0.62, 0.19, 0.64),  # G3
        (10.715, 11.310, 59, 0.70, 0.58, 0.18, 0.62),  # B3
        (10.763, 11.310, 62, 0.72, 0.56, 0.18, 0.64),  # D4
        (10.811, 11.310, 66, 0.66, 0.52, 0.17, 0.60),  # F#4 (warm maj7 color)
        # Beat 3 (+1.333 s = 11.333 s): Final resolved rolled G chord fading tenderly
        (11.333, 12.000, 50, 0.60, 0.72, 0.20, 0.56),  # D3
        (11.375, 12.000, 55, 0.64, 0.68, 0.19, 0.58),  # G3
        (11.417, 12.000, 59, 0.62, 0.64, 0.18, 0.56),  # B3
        (11.459, 12.000, 62, 0.60, 0.62, 0.18, 0.54),  # D4
        (11.501, 12.000, 67, 0.52, 0.58, 0.17, 0.50),  # G4 (warm F#4 -> G4 resolution)
    ]

    for t0, t_mute, midi_n, vel, tau0, pluck_p, tr_scale in guitar_notes:
        f0 = _midi_to_hz(midi_n)
        t_idx0 = max(0, int(math.floor((t0 - 0.012) / dt)))
        if t_idx0 >= n_time:
            continue

        inharm_b = 0.00009 if midi_n < 52 else 0.000050
        n_max = min(22, int(6200.0 / f0))

        # Softened acoustic strum transient
        tr_end = min(n_time, t_idx0 + int(math.ceil(0.075 / dt)))
        if tr_end > t_idx0:
            t_loc = times_s[t_idx0:tr_end] - t0
            t_pos = np.maximum(t_loc, 0.0)
            atk_tr = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.008) / 0.014, 0.0, 1.0))
            wood_env = atk_tr * np.exp(-t_pos / 0.016)
            pick_env = atk_tr * np.exp(-t_pos / 0.010)
            wood_env[t_loc < -0.008] = 0.0
            pick_env[t_loc < -0.008] = 0.0

            sp = speckle_pluck[:, t_idx0:tr_end]
            tr_mag = (
                vel
                * tr_scale
                * (0.026 * wood_shape[:, None] * wood_env[None, :] + 0.010 * pick_shape[:, None] * pick_env[None, :])
                * sp
            )
            guitar_pow[:, t_idx0:tr_end] += tr_mag * tr_mag

        # Discrete plucked string harmonics with rapid upper-harmonic damping and clean beat release
        for k in range(1, n_max + 1):
            fk = k * f0 * math.sqrt(1.0 + inharm_b * k * k)
            if fk >= 6400.0 or fk >= freqs_hz[-1] - 40.0:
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
            # Clean gentle palm-damp mute before next beat/bar so harmonics never pile up into wash
            rel_env = 0.5 + 0.5 * np.cos(math.pi * np.clip((times_s[t_idx0:t_idx1] - (t_mute - 0.04)) / 0.11, 0.0, 1.0))
            env_t = atk_env * dec_env * rel_env
            env_t[t_loc < -0.006] = 0.0

            h_mag = amp_k * g_f[:, None] * env_t[None, :]
            guitar_pow[f_idx0:f_idx1, t_idx0:t_idx1] += h_mag * h_mag

    # Resonant upright/acoustic thumb bass roots STRICTLY on each bar's Beat 1 downbeat (0, 2, 4, 6, 8, 10 s)
    # Clear root movement: G2 (98 Hz) -> E2 (82.4 Hz) -> C3 (130.8 Hz) -> D3 (146.8 Hz) -> G2 (98 Hz) -> G2 (98 Hz)
    # Each note is cleanly damped before the next barline so downbeat changes are razor-clear (zero bass smear!)
    # Format: (t_onset_s, t_mute_s, midi_note, velocity, tau0_s)
    bass_notes = [
        (0.016, 1.880, 43, 1.00, 0.88),   # Bar 1 downbeat: G2 (98.0 Hz)
        (2.000, 3.880, 40, 1.00, 0.90),   # Bar 2 downbeat: E2 (82.4 Hz)
        (4.000, 5.880, 48, 0.98, 0.86),   # Bar 3 downbeat: C3 (130.8 Hz)
        (6.000, 7.880, 50, 0.98, 0.88),   # Bar 4 downbeat: D3 (146.8 Hz)
        (8.000, 9.880, 43, 1.00, 0.92),   # Bar 5 downbeat: G2 (98.0 Hz)
        (10.000, 11.240, 43, 0.86, 0.80), # Bar 6 downbeat: G2 (98.0 Hz)
        (11.333, 12.000, 43, 0.56, 0.68), # Final Beat 3 gentle G2 resolve
    ]
    # Tight warm fundamental-focused bass harmonics (strictly below ~460 Hz, zero 500-1500 Hz clutter!)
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

    return np.sqrt(guitar_pow), np.sqrt(bass_pow)


def _paint_lead_vocal(
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    speckle_cons: np.ndarray,
) -> tuple:
    """
    Paint warm, super-intelligible English folk singing ("Silver moon shines so free, lead me home"):
      - Calibrated parallel-formant vocal tract with strong F1/F2/F3 visibility on back & front vowels.
      - Unmistakable nasal murmurs (/m/, /n/) with deep 800-2100 Hz antiresonance and separated final /m/.
      - Voiced obstruent bars (/v/, /z/), crisp /d/ stop gap + release burst, diffuse /f/, shifted /sh/.
      - Smooth lyrical pitch scoops, +3 dB phrase-middle dynamic arches, and +2 dB swells at 4.85 s & 8.60 s.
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
    # (t, f0_hz, amp, F1, F2, F3, F4, B1, B2, B3, w2, w3, nasal, f_zero, nas_hi, constrict, vib_cents, breath)
    # Phrase 1 (1.50-5.69 s): "Silver moon shines so free" -> [D4, E4, G4, B4, A4, G4]
    # Phrase 2 (6.40-10.40 s): "Lead me home" -> [A4, B4, G4]
    voiced_knots = [
        # Intro silence
        (0.000, D4 * 0.982, 0.00, 465.0, 2260.0, 2950.0, 3900.0, 75.0, 120.0, 150.0, 0.50, 0.30, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),
        (1.608, D4 * 0.982, 0.00, 465.0, 2120.0, 2900.0, 3900.0, 75.0, 120.0, 150.0, 0.50, 0.30, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),

        # "Sil-" (D4): /s/ (1.495-1.620) -> /I/ (1.615-1.815) -> dark /l/ (1.815-1.915)
        # Tender phrase opening (~-3 dB below phrase-middle climax on "shines")
        (1.628, D4 * 0.990, 0.66, 465.0, 2250.0, 2950.0, 3900.0, 75.0, 120.0, 150.0, 0.52, 0.30, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.14),
        (1.685, D4,         0.72, 465.0, 2290.0, 2970.0, 3900.0, 75.0, 120.0, 150.0, 0.52, 0.30, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.10),
        (1.785, D4,         0.70, 465.0, 2240.0, 2940.0, 3900.0, 75.0, 120.0, 150.0, 0.50, 0.28, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.10),
        (1.830, D4,         0.58, 445.0, 1080.0, 2700.0, 3850.0, 80.0, 130.0, 155.0, 0.54, 0.28, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.08),
        (1.905, D4 * 0.985, 0.56, 435.0, 990.0,  2650.0, 3850.0, 80.0, 130.0, 155.0, 0.52, 0.26, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.06),

        # "-ver" (E4): strong voiced /v/ bar (1.915-2.005) + 3-7 kHz friction -> rhotic /er/ (2.005-2.395)
        # Natural obstruent F0 depression during /v/ (~280 Hz), then smooth S-glide up to E4 (330 Hz)
        (1.922, 282.0,      0.60, 380.0, 1060.0, 2350.0, 3800.0, 85.0, 130.0, 155.0, 0.40, 0.20, 0.00, 1250.0, 0.05, 0.94, 0.0, 0.04),
        (1.992, 294.0,      0.60, 380.0, 1140.0, 2150.0, 3800.0, 85.0, 130.0, 155.0, 0.40, 0.20, 0.00, 1250.0, 0.05, 0.94, 0.0, 0.04),
        (2.020, E4 * 0.980, 0.72, 515.0, 1450.0, 1810.0, 3720.0, 82.0, 125.0, 135.0, 0.54, 0.40, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.12),
        (2.085, E4,         0.76, 520.0, 1490.0, 1765.0, 3700.0, 82.0, 125.0, 135.0, 0.54, 0.40, 0.00, 1250.0, 0.05, 0.00, 5.0, 0.10),
        (2.315, E4,         0.72, 515.0, 1460.0, 1775.0, 3700.0, 82.0, 125.0, 135.0, 0.52, 0.38, 0.00, 1250.0, 0.05, 0.00, 6.0, 0.10),
        (2.382, E4 * 1.040, 0.64, 440.0, 1120.0, 2150.0, 3780.0, 80.0, 130.0, 150.0, 0.42, 0.25, 0.35, 1250.0, 0.05, 0.00, 0.0, 0.05),

        # "moon" (G4): /m/ murmur (2.395-2.515) -> rich /u:/ (2.515-3.000) -> /n/ murmur (3.005-3.125)
        # Smooth continuous glide E4 -> G4 across /m/ murmur (no stepped scoop!)
        (2.400, E4 * 1.075, 0.72, 340.0, 900.0,  2380.0, 3700.0, 78.0, 140.0, 155.0, 0.50, 0.22, 1.00, 1250.0, 0.05, 0.00, 0.0, 0.02),
        (2.470, G4,         0.74, 340.0, 900.0,  2380.0, 3700.0, 78.0, 140.0, 155.0, 0.50, 0.22, 1.00, 1250.0, 0.05, 0.00, 0.0, 0.02),
        (2.508, G4,         0.74, 340.0, 900.0,  2380.0, 3700.0, 78.0, 140.0, 155.0, 0.50, 0.22, 1.00, 1250.0, 0.05, 0.00, 0.0, 0.02),
        # Lips open into crisp, warm /u:/ (F1=330, F2=885, F3=2340 all clearly articulated!)
        (2.530, G4,         0.84, 330.0, 890.0,  2340.0, 3600.0, 75.0, 145.0, 155.0, 0.64, 0.18, 0.00, 1250.0, 0.05, 0.00, 2.0, 0.09),
        (2.650, G4,         0.88, 325.0, 885.0,  2345.0, 3600.0, 75.0, 145.0, 155.0, 0.66, 0.19, 0.00, 1250.0, 0.05, 0.00, 9.0, 0.08),
        (2.830, G4,         0.88, 325.0, 885.0,  2345.0, 3600.0, 75.0, 145.0, 155.0, 0.66, 0.19, 0.00, 1650.0, 0.16, 0.00, 16.0, 0.08),
        (2.940, G4,         0.84, 335.0, 960.0,  2380.0, 3620.0, 75.0, 145.0, 155.0, 0.64, 0.19, 0.00, 1650.0, 0.16, 0.00, 8.0, 0.08),
        # Alveolar F2 transition upward into closing /n/
        (2.995, G4,         0.76, 365.0, 1620.0, 2480.0, 3650.0, 78.0, 140.0, 155.0, 0.56, 0.26, 0.20, 1650.0, 0.16, 0.00, 2.0, 0.05),
        # /n/ murmur (3.005-3.125): strong low nasal bar + dark 900-2100 Hz zero + distinct weak ~2.5 kHz band
        (3.012, G4,         0.68, 360.0, 1720.0, 2520.0, 3680.0, 78.0, 140.0, 155.0, 0.50, 0.25, 1.00, 1650.0, 0.17, 0.00, 0.0, 0.02),
        (3.105, G4,         0.60, 360.0, 1720.0, 2520.0, 3680.0, 78.0, 140.0, 155.0, 0.50, 0.25, 1.00, 1650.0, 0.17, 0.00, 0.0, 0.02),
        (3.128, G4,         0.00, 360.0, 1720.0, 2520.0, 3680.0, 78.0, 140.0, 155.0, 0.50, 0.25, 1.00, 1650.0, 0.17, 0.00, 0.0, 0.00),

        # "shines" (B4): /sh/ (3.135-3.275) -> /aI/ (3.270-3.835) -> /n/ (3.835-3.925) -> /z/ (3.925-4.020)
        # Phrase 1 middle-of-phrase peak (+3 dB dynamic arch!)
        (3.262, B4 * 0.978, 0.00, 840.0, 1600.0, 2800.0, 3900.0, 95.0, 125.0, 150.0, 0.70, 0.34, 0.00, 1700.0, 0.16, 0.00, 0.0, 0.00),
        (3.282, B4 * 0.985, 0.92, 885.0, 1500.0, 2840.0, 3900.0, 95.0, 125.0, 150.0, 0.72, 0.35, 0.00, 1700.0, 0.16, 0.00, 0.0, 0.10),
        (3.350, B4,         1.00, 900.0, 1480.0, 2860.0, 3900.0, 95.0, 125.0, 150.0, 0.72, 0.35, 0.00, 1700.0, 0.16, 0.00, 6.0, 0.09),
        (3.520, B4,         1.00, 890.0, 1495.0, 2870.0, 3900.0, 95.0, 125.0, 150.0, 0.72, 0.35, 0.00, 1700.0, 0.16, 0.00, 17.0, 0.09),
        (3.650, B4,         0.96, 680.0, 1980.0, 2940.0, 3920.0, 85.0, 125.0, 148.0, 0.66, 0.38, 0.00, 1700.0, 0.16, 0.00, 15.0, 0.09),
        (3.775, B4,         0.90, 490.0, 2450.0, 3030.0, 3940.0, 78.0, 120.0, 145.0, 0.60, 0.40, 0.00, 1700.0, 0.16, 0.00, 8.0, 0.09),
        (3.828, B4,         0.78, 470.0, 2020.0, 2920.0, 3920.0, 78.0, 125.0, 148.0, 0.56, 0.35, 0.20, 1700.0, 0.16, 0.00, 2.0, 0.06),
        # /n/ murmur (3.835-3.925)
        (3.842, B4,         0.64, 460.0, 1820.0, 2750.0, 3900.0, 78.0, 130.0, 150.0, 0.50, 0.30, 1.00, 1700.0, 0.16, 0.00, 0.0, 0.02),
        (3.918, B4 * 0.992, 0.60, 460.0, 1820.0, 2750.0, 3900.0, 78.0, 130.0, 150.0, 0.50, 0.30, 1.00, 1700.0, 0.16, 0.00, 0.0, 0.02),
        # Extended voiced /z/ (3.925-4.020, ~80 ms FWHM) with strong voicing bar + 4-8 kHz sibilance
        (3.930, B4 * 0.960, 0.56, 440.0, 1780.0, 2750.0, 3900.0, 80.0, 130.0, 150.0, 0.40, 0.20, 0.00, 1700.0, 0.16, 0.94, 0.0, 0.03),
        (4.010, A4 * 0.980, 0.50, 440.0, 1780.0, 2750.0, 3900.0, 80.0, 130.0, 150.0, 0.40, 0.20, 0.00, 1700.0, 0.16, 0.94, 0.0, 0.03),
        (4.025, A4,         0.00, 505.0, 1080.0, 2400.0, 3750.0, 80.0, 135.0, 155.0, 0.68, 0.32, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),

        # "so" (A4): crisp /s/ (4.030-4.128) -> stretched, rich /oU/ (4.122-4.545, 423 ms!)
        # F1=505 Hz, F2=900 Hz (right on H2=880 Hz!), F3=2360 Hz (+6 dB open presence!)
        (4.115, A4 * 0.986, 0.00, 505.0, 960.0,  2360.0, 3750.0, 80.0, 135.0, 220.0, 0.68, 0.44, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),
        (4.136, A4 * 0.994, 0.84, 505.0, 920.0,  2360.0, 3750.0, 80.0, 135.0, 220.0, 0.70, 0.46, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.10),
        (4.200, A4,         0.90, 505.0, 905.0,  2360.0, 3750.0, 80.0, 135.0, 220.0, 0.72, 0.48, 0.00, 1250.0, 0.05, 0.00, 4.0, 0.09),
        (4.360, A4,         0.88, 495.0, 885.0,  2350.0, 3740.0, 80.0, 135.0, 220.0, 0.72, 0.46, 0.00, 1250.0, 0.05, 0.00, 9.0, 0.09),
        (4.495, A4,         0.76, 435.0, 775.0,  2320.0, 3700.0, 78.0, 135.0, 210.0, 0.66, 0.36, 0.00, 1250.0, 0.05, 0.00, 4.0, 0.10),
        (4.545, G4 * 0.985, 0.00, 415.0, 1220.0, 1610.0, 3650.0, 78.0, 125.0, 145.0, 0.58, 0.56, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),

        # "free" (G4): diffuse 110 ms /f/ (4.545-4.655) -> clear low-F3 /r/ (4.650-4.765) -> /i:/ with +2 dB swell at 4.85-5.00 s!
        (4.645, G4 * 0.982, 0.00, 415.0, 1210.0, 1610.0, 3650.0, 78.0, 125.0, 145.0, 0.58, 0.56, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),
        # Unmistakable /r/ onset: F3 dips to 1610-1670 Hz (strong H4=1568 Hz!), then glides up to 3120 Hz!
        (4.662, G4 * 0.990, 0.72, 415.0, 1220.0, 1615.0, 3660.0, 78.0, 125.0, 145.0, 0.62, 0.58, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.10),
        (4.730, G4,         0.80, 410.0, 1300.0, 1675.0, 3700.0, 78.0, 125.0, 145.0, 0.62, 0.56, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.09),
        # Smooth upward /r/ -> /i:/ glide (4.730 -> 4.825 s): F2 1310->2650 Hz, F3 1710->3130 Hz!
        (4.780, G4,         0.90, 390.0, 2120.0, 2680.0, 3860.0, 75.0, 120.0, 145.0, 0.60, 0.44, 0.00, 1250.0, 0.05, 0.00, 3.0, 0.09),
        (4.835, G4,         0.96, 380.0, 2640.0, 3120.0, 3940.0, 72.0, 118.0, 145.0, 0.60, 0.42, 0.00, 1250.0, 0.05, 0.00, 8.0, 0.09),
        # +2 dB expressive vocal swell around 4.85-5.05 s
        (4.940, G4,         1.00, 380.0, 2660.0, 3140.0, 3950.0, 72.0, 118.0, 145.0, 0.62, 0.44, 0.00, 1250.0, 0.05, 0.00, 18.0, 0.09),
        (5.220, G4,         0.90, 380.0, 2660.0, 3140.0, 3950.0, 72.0, 118.0, 145.0, 0.60, 0.42, 0.00, 1250.0, 0.05, 0.00, 20.0, 0.11),
        (5.520, G4,         0.46, 385.0, 2610.0, 3110.0, 3930.0, 74.0, 120.0, 148.0, 0.56, 0.38, 0.00, 1250.0, 0.05, 0.00, 10.0, 0.20),
        (5.690, G4,         0.00, 390.0, 2560.0, 3080.0, 3920.0, 75.0, 122.0, 150.0, 0.54, 0.36, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),

        # Breath / Guitar C -> D waltz transition (5.690-6.395 s) - clear dynamic dip!
        (6.390, A4 * 0.978, 0.00, 365.0, 970.0,  2680.0, 3880.0, 78.0, 130.0, 150.0, 0.64, 0.34, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.00),

        # "Lead" (A4): clear /l/ onset (6.395-6.495, F1=365, F2=970, F3=2680) -> 45 ms jump -> /i:/ (6.540-7.200) -> /d/ (7.200-7.308)
        (6.410, A4 * 0.986, 0.68, 365.0, 970.0,  2680.0, 3880.0, 78.0, 130.0, 150.0, 0.64, 0.34, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.08),
        (6.485, A4,         0.72, 365.0, 990.0,  2690.0, 3880.0, 78.0, 130.0, 150.0, 0.64, 0.34, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.08),
        # Crisp 45 ms lateral-to-vowel formant jump (6.495 -> 6.540 s)
        (6.540, A4,         0.82, 395.0, 2500.0, 3060.0, 3940.0, 72.0, 118.0, 145.0, 0.60, 0.42, 0.00, 1250.0, 0.05, 0.00, 2.0, 0.09),
        (6.660, A4,         0.86, 395.0, 2580.0, 3090.0, 3950.0, 72.0, 118.0, 145.0, 0.62, 0.42, 0.00, 1250.0, 0.05, 0.00, 8.0, 0.09),
        (6.920, A4,         0.86, 395.0, 2580.0, 3090.0, 3950.0, 72.0, 118.0, 145.0, 0.62, 0.42, 0.00, 1250.0, 0.05, 0.00, 16.0, 0.09),
        (7.155, A4,         0.78, 395.0, 2520.0, 3060.0, 3940.0, 72.0, 120.0, 145.0, 0.60, 0.40, 0.00, 1250.0, 0.05, 0.00, 6.0, 0.08),
        # Rapid alveolar stop closure transition into /d/
        (7.198, A4,         0.62, 335.0, 1820.0, 2720.0, 3880.0, 78.0, 130.0, 150.0, 0.50, 0.30, 0.00, 1250.0, 0.05, 0.00, 0.0, 0.04),
        # Brief weak closure onset -> crisp 28 ms silent stop closure (7.228-7.256) -> +6 dB /d/ burst (7.256-7.308)!
        (7.212, A4 * 0.985, 0.16, 320.0, 1780.0, 2680.0, 3850.0, 80.0, 130.0, 150.0, 0.30, 0.15, 0.00, 1250.0, 0.05, 0.96, 0.0, 0.00),
        (7.226, A4 * 0.980, 0.00, 320.0, 1780.0, 2680.0, 3850.0, 80.0, 130.0, 150.0, 0.30, 0.15, 0.00, 1250.0, 0.05, 0.96, 0.0, 0.00),
        (7.310, A4 * 1.020, 0.00, 420.0, 1100.0, 2650.0, 3880.0, 78.0, 130.0, 150.0, 0.50, 0.22, 1.00, 1650.0, 0.04, 0.00, 0.0, 0.00),

        # "me" (B4): clear /m/ murmur (7.320-7.445, 1-2.5 kHz deeply cut) -> Phrase 2 peak /i:/ (7.445-8.150, +3 dB arch!)
        (7.328, A4 * 1.035, 0.72, 420.0, 1100.0, 2650.0, 3880.0, 78.0, 130.0, 150.0, 0.50, 0.22, 1.00, 1650.0, 0.04, 0.00, 0.0, 0.02),
        (7.405, B4,         0.74, 420.0, 1100.0, 2650.0, 3880.0, 78.0, 130.0, 150.0, 0.50, 0.22, 1.00, 1650.0, 0.04, 0.00, 0.0, 0.02),
        (7.442, B4,         0.74, 420.0, 1120.0, 2660.0, 3880.0, 78.0, 130.0, 150.0, 0.50, 0.22, 1.00, 1650.0, 0.04, 0.00, 0.0, 0.02),
        # Bilabial opening jump into radiant /i:/
        (7.485, B4,         0.92, 440.0, 2440.0, 3020.0, 3940.0, 74.0, 120.0, 145.0, 0.62, 0.42, 0.00, 1650.0, 0.04, 0.00, 2.0, 0.09),
        (7.580, B4,         0.98, 440.0, 2530.0, 3060.0, 3950.0, 74.0, 120.0, 145.0, 0.64, 0.44, 0.00, 1650.0, 0.04, 0.00, 8.0, 0.09),
        (7.840, B4,         0.98, 440.0, 2530.0, 3060.0, 3950.0, 74.0, 120.0, 145.0, 0.64, 0.44, 0.00, 1650.0, 0.04, 0.00, 17.0, 0.09),
        (8.020, B4,         0.80, 445.0, 2500.0, 3040.0, 3940.0, 75.0, 122.0, 146.0, 0.60, 0.40, 0.00, 1650.0, 0.04, 0.00, 10.0, 0.14),
        (8.120, B4,         0.26, 450.0, 2420.0, 2980.0, 3920.0, 78.0, 125.0, 148.0, 0.56, 0.36, 0.00, 1650.0, 0.04, 0.00, 4.0, 0.22),
        (8.152, G4 * 0.990, 0.00, 505.0, 915.0,  2380.0, 3620.0, 80.0, 140.0, 160.0, 0.74, 0.36, 0.00, 1250.0, 0.02, 0.00, 0.0, 0.00),

        # "home" (G4): breathy /h/ (8.155-8.320) -> open /oU/ with +2 dB swell at 8.55 s -> /U/ glide (9.4-9.9) -> separated /m/ (9.95-10.40)
        (8.295, G4 * 0.990, 0.00, 505.0, 915.0,  2380.0, 3620.0, 80.0, 140.0, 160.0, 0.74, 0.24, 0.00, 1250.0, 0.02, 0.00, 0.0, 0.00),
        (8.335, G4 * 0.996, 0.76, 505.0, 915.0,  2380.0, 3620.0, 80.0, 140.0, 160.0, 0.74, 0.24, 0.00, 1250.0, 0.02, 0.00, 0.0, 0.20),
        (8.430, G4,         0.90, 505.0, 910.0,  2380.0, 3620.0, 80.0, 140.0, 160.0, 0.76, 0.25, 0.00, 1250.0, 0.02, 0.00, 4.0, 0.11),
        # +2 dB warm expressive swell peaking around 8.55-8.75 s
        (8.620, G4,         0.98, 505.0, 910.0,  2385.0, 3620.0, 80.0, 140.0, 160.0, 0.78, 0.26, 0.00, 1250.0, 0.02, 0.00, 15.0, 0.10),
        (9.050, G4,         0.90, 495.0, 900.0,  2375.0, 3610.0, 80.0, 140.0, 160.0, 0.76, 0.25, 0.00, 1250.0, 0.02, 0.00, 20.0, 0.10),
        (9.380, G4,         0.82, 480.0, 895.0,  2370.0, 3600.0, 78.0, 140.0, 160.0, 0.74, 0.23, 0.00, 1250.0, 0.02, 0.00, 18.0, 0.11),
        # Smooth /U/ offglide (9.40 -> 9.90 s): F2 glides cleanly from 900 -> 750 Hz!
        (9.660, G4,         0.72, 435.0, 815.0,  2335.0, 3580.0, 76.0, 138.0, 160.0, 0.68, 0.19, 0.00, 1250.0, 0.02, 0.00, 13.0, 0.12),
        (9.895, G4,         0.62, 400.0, 750.0,  2300.0, 3550.0, 75.0, 138.0, 160.0, 0.62, 0.16, 0.00, 1250.0, 0.02, 0.00, 6.0, 0.10),
        # Crisp separation into final humming /m/ murmur (9.95-10.40 s): pure low murmur, >1 kHz cut by -24 dB!
        (9.935, G4,         0.56, 390.0, 740.0,  2280.0, 3550.0, 75.0, 138.0, 160.0, 0.56, 0.18, 0.20, 1250.0, 0.015, 0.00, 2.0, 0.06),
        (9.955, G4,         0.56, 370.0, 720.0,  2250.0, 3550.0, 75.0, 138.0, 160.0, 0.40, 0.10, 1.00, 1250.0, 0.015, 0.00, 0.0, 0.02),
        (10.160, G4,        0.42, 370.0, 720.0,  2250.0, 3550.0, 75.0, 138.0, 160.0, 0.40, 0.10, 1.00, 1250.0, 0.015, 0.00, 0.0, 0.02),
        (10.320, G4,        0.18, 370.0, 720.0,  2250.0, 3550.0, 75.0, 138.0, 160.0, 0.40, 0.10, 1.00, 1250.0, 0.015, 0.00, 0.0, 0.01),
        (10.400, G4,        0.00, 370.0, 720.0,  2250.0, 3550.0, 75.0, 138.0, 160.0, 0.40, 0.10, 1.00, 1250.0, 0.015, 0.00, 0.0, 0.00),

        # Outro silence
        (12.000, G4,        0.00, 370.0, 720.0,  2250.0, 3550.0, 75.0, 138.0, 160.0, 0.40, 0.10, 1.00, 1250.0, 0.015, 0.00, 0.0, 0.00),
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
        constrict,
        vib_cents,
        breath_lvl,
    ) = _interp_knots_smooth(times_s, voiced_knots, log_cols=(0,))

    # Organic singing vibrato (~5.2 Hz, +/- 16-20 cents on sustained vowels) + gentle micro-inflection
    vib_phase = 2.0 * math.pi * 5.2 * times_s - 0.50 * np.cos(2.0 * math.pi * 0.18 * times_s)
    micro_drift_cents = 3.0 * np.sin(2.0 * math.pi * 0.58 * times_s + 0.7)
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
        w2_a = w2[active_idx][None, :]
        w3_a = w3[active_idx][None, :]
        nas_a = np.clip(nasal_mix[active_idx][None, :], 0.0, 1.0)
        fz_a = f_zero[active_idx][None, :]
        nhi_a = nas_hi[active_idx][None, :]
        con_a = np.clip(constrict[active_idx][None, :], 0.0, 1.0)
        oral_a = np.clip(1.0 - nas_a - con_a, 0.0, 1.0)
        br_a = breath_lvl[active_idx][None, :]

        # Discrete glottal harmonic comb at k * F0(t)
        comb = np.zeros((n_freq, active_idx.size), dtype=np.float64)
        f0_min = float(np.min(f0_a))
        max_k = min(25, int(math.ceil(8100.0 / max(f0_min, 100.0))))
        for k in range(1, max_k + 1):
            fk = k * f0_a
            sigma_k = 14.0 + 0.00072 * fk
            comb += np.exp(-0.5 * ((f_col - fk) / sigma_k) ** 2)

        # 1) Calibrated Parallel-Formant Vocal Tract Transfer Function (Klatt/Holmes singing model)
        # Prevents low-F1/low-F2 cascade collapse so /u:/ ("moon") and /oU/ ("so", "home") project clear F2 & F3!
        P1 = _formant_peak(f_col, F1_a, B1_a, sharp=1.25)
        P2 = _formant_peak(f_col, F2_a, B2_a, sharp=1.25)
        P3 = _formant_peak(f_col, F3_a, B3_a, sharp=1.25)
        P4 = _formant_peak(f_col, F4_a, 200.0, sharp=1.20)
        P5 = _formant_peak(f_col, 4850.0, 260.0, sharp=1.20)

        # Natural sub-F1 glottal fundamental support (keeps F0 line continuous even on high-F1 open /a/)
        glottal_sub = 0.34 / np.sqrt(1.0 + (f_col / np.maximum(F1_a, 340.0)) ** 4)
        # Silky high-frequency glottal return-phase rolloff above ~3.9 kHz
        glottal_lp = 1.0 / np.sqrt(1.0 + (f_col / 3900.0) ** 4)

        H_par = (
            np.sqrt(
                glottal_sub * glottal_sub
                + (1.00 * P1) ** 2
                + (w2_a * P2) ** 2
                + (w3_a * P3) ** 2
                + (0.11 * P4) ** 2
                + (0.042 * P5) ** 2
            )
            + 0.16 * (w2_a * P1 * P2 + w2_a * w3_a * P2 * P3)
        )
        H_oral = H_par * glottal_lp

        # Frame-by-frame perceptual RMS normalization of harmonic-sampled oral spectrum
        V_oral = comb * H_oral
        oral_rms = np.sqrt(np.sum(V_oral * V_oral, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_oral = V_oral / oral_rms

        # 2) Nasal tract transfer function (/m/, /n/):
        # Strong concentrated low nasal murmur (H1) + deep -22 dB antiresonance notch across 750-2150 Hz
        # + controllable upper nasal resonance around ~2.5 kHz (clear on /n/, very dark on final /m/)
        H_nas_low = 1.0 / np.sqrt(1.0 + (f_col / (1.15 * f0_a)) ** 8)
        # Broad oral-branch antiresonance zero suppressing 800-2150 Hz deeply (-20 to -26 dB)
        nas_notch = 1.0 - 0.95 * np.exp(-0.5 * ((f_col - fz_a) / 560.0) ** 2)
        H_nas_mid = 0.11 * _cascade_resonator(f_col, 310.0, 95.0) * nas_notch / np.sqrt(1.0 + (f_col / 2500.0) ** 4)
        H_nas_hi = nhi_a * np.exp(-0.5 * ((f_col - 2480.0) / 170.0) ** 2)
        H_nas = H_nas_low + H_nas_mid + H_nas_hi
        V_nas = comb * H_nas
        nas_rms = np.sqrt(np.sum(V_nas * V_nas, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_nas = V_nas / nas_rms

        # 3) Constricted vocal-tract voice bar (/v/, /z/, /d/ closure onset):
        # Clean, strong H1 voicing bar with steep suppression above 1.18 * F0 (-20+ dB gap before frication!)
        H_vbar = 1.0 / np.sqrt(1.0 + (f_col / (1.18 * f0_a)) ** 8)
        V_vbar = comb * H_vbar
        vbar_rms = np.sqrt(np.sum(V_vbar * V_vbar, axis=0, keepdims=True) / 1.65 + 1e-12)
        V_vbar = V_vbar / vbar_rms

        # Seamless blend across oral vowels, nasals, and voiced obstructions
        V_blend = (oral_a * V_oral + nas_a * V_nas + con_a * V_vbar) * amp_a
        voice_voiced[:, active_idx] = V_blend

        # Subtle silky vocal breathiness (aspiration through upper oral formants above 1100 Hz)
        hi_mask = np.clip((f_col - 1050.0) / 650.0, 0.0, 1.0) * (1.0 / np.sqrt(1.0 + (f_col / 4700.0) ** 4))
        H_hi = H_oral * hi_mask
        H_hi_peak = np.max(H_hi, axis=0, keepdims=True) + 1e-12
        breath_mag = 0.016 * br_a * amp_a * oral_a * (H_hi / H_hi_peak) * speckle_cons[:, active_idx]
        breath_vowel[:, active_idx] = breath_mag

    # Normalize voiced singing peak cleanly to 1.0 so Parseval-calibrated consonants sit at exact target dB
    v_peak = float(np.max(voice_voiced))
    if v_peak > 1e-12:
        voice_voiced = voice_voiced / v_peak
        breath_vowel = breath_vowel / v_peak

    # Paint acoustically authentic consonants (fricatives, /d/ burst, /h/ aspiration, soft breath)
    cons_pow = breath_vowel * breath_vowel

    # /s/ & /z/ (alveolar sibilant): sharp cutoff below 3.8 kHz, crisp 4.2-7.9 kHz peaking ~6.0 kHz
    shape_s = (
        np.clip((freqs_hz - 3750.0) / 850.0, 0.0, 1.0) ** 1.6
        * (0.68 * np.exp(-0.5 * ((freqs_hz - 6050.0) / 1350.0) ** 2) + 0.42 * np.exp(-0.5 * ((freqs_hz - 5050.0) / 750.0) ** 2))
    )
    shape_s /= float(np.max(shape_s) + 1e-12)

    # /sh/ (postalveolar): raised lower cutoff (>2.25 kHz) with bold resonant peak cleanly in 2.5-5.0 kHz
    shape_sh = (
        np.clip((freqs_hz - 2150.0) / 550.0, 0.0, 1.0) ** 1.8
        * (0.85 * np.exp(-0.5 * ((freqs_hz - 3350.0) / 780.0) ** 2) + 0.58 * np.exp(-0.5 * ((freqs_hz - 4450.0) / 920.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5900.0) ** 4))
    )
    shape_sh /= float(np.max(shape_sh) + 1e-12)

    # /v/ (voiced labiodental): soft diffuse 3.0-7.0 kHz noise ONLY (paired with strong low voicing bar!)
    shape_v = (
        np.clip((freqs_hz - 2700.0) / 600.0, 0.0, 1.0) ** 1.6
        * (0.65 + 0.35 * np.exp(-0.5 * ((freqs_hz - 4800.0) / 1600.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7100.0) ** 6))
    )
    shape_v /= float(np.max(shape_v) + 1e-12)

    # /f/ (unvoiced labiodental): weak, diffuse broadband 1.5-7.9 kHz (110 ms wide, -10 dB vs /s/)
    shape_f = (
        np.clip((freqs_hz - 1350.0) / 550.0, 0.0, 1.0) ** 1.4
        * (0.60 + 0.40 * np.exp(-0.5 * ((freqs_hz - 4400.0) / 2200.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 7850.0) ** 6))
    )
    shape_f /= float(np.max(shape_f) + 1e-12)

    # /d/ alveolar stop release burst: bold crisp 2.0-5.2 kHz broadband release (+6 dB stronger than baseline)
    shape_d_burst = (
        np.clip((freqs_hz - 1750.0) / 500.0, 0.0, 1.0) ** 1.5
        * (0.85 * np.exp(-0.5 * ((freqs_hz - 3350.0) / 1050.0) ** 2) + 0.40 * np.exp(-0.5 * ((freqs_hz - 4550.0) / 850.0) ** 2))
        * (1.0 / np.sqrt(1.0 + (freqs_hz / 5600.0) ** 4))
    )
    shape_d_burst /= float(np.max(shape_d_burst) + 1e-12)

    # /h/ glottal aspiration before "home" (/oU/): filtered directly through the open /oU/ formants (505, 910, 2380 Hz)
    H_h_tract = (
        0.75 * _formant_peak(freqs_hz, 505.0, 100.0, sharp=1.15)
        + 0.90 * _formant_peak(freqs_hz, 910.0, 150.0, sharp=1.15)
        + 0.65 * _formant_peak(freqs_hz, 2380.0, 200.0, sharp=1.15)
        + 0.30 * _formant_peak(freqs_hz, 3600.0, 260.0, sharp=1.10)
    )
    H_h_hp = np.clip((freqs_hz - 340.0) / 420.0, 0.0, 1.0) / np.sqrt(1.0 + (freqs_hz / 4500.0) ** 4)
    shape_h = H_h_tract * H_h_hp
    shape_h /= float(np.max(shape_h) + 1e-12)
    shape_h = np.maximum(shape_h, 0.25 * np.exp(-0.5 * ((freqs_hz - 2450.0) / 1200.0) ** 2))
    shape_h /= float(np.max(shape_h) + 1e-12)

    # Soft inhalation breath between Phrase 1 and Phrase 2
    shape_inhale = (
        np.clip((freqs_hz - 650.0) / 450.0, 0.0, 1.0)
        * np.exp(-0.5 * ((freqs_hz - 2050.0) / 980.0) ** 2)
    )
    shape_inhale /= float(np.max(shape_inhale) + 1e-12)

    # Consonant events: (shape_vec, t_start, t_end, attack_s, release_s, peak_amp)
    consonant_events = [
        # "Silver": crisp /s/ onset + voiced /v/ (3-7 kHz at -12 dB vs /s/, paired with strong voicing bar)
        (shape_s, 1.495, 1.620, 0.020, 0.016, 0.036),
        (shape_v, 1.915, 2.005, 0.018, 0.018, 0.0090),
        # "shines": shifted /sh/ (2.5-5.0 kHz) + extended 95 ms /z/ (4-8 kHz + voicing bar)
        (shape_sh, 3.135, 3.275, 0.020, 0.016, 0.038),
        (shape_s, 3.925, 4.020, 0.012, 0.012, 0.029),
        # "so": crisp unvoiced /s/ onset
        (shape_s, 4.030, 4.128, 0.016, 0.015, 0.036),
        # "free": wide 110 ms diffuse labiodental /f/ (1.5-7.9 kHz at -10 dB vs /s/, smooth soft ramps)
        (shape_f, 4.545, 4.655, 0.028, 0.028, 0.0115),
        # Mid-phrase gentle singer breath during quiet C -> D breath turn
        (shape_inhale, 5.840, 6.160, 0.075, 0.085, 0.0036),
        # "home": warm breathy /h/ crossfading smoothly into open /oU/
        (shape_h, 8.155, 8.320, 0.026, 0.038, 0.029),
    ]

    for shape_vec, t0, t1, atk, rel, a_pk in consonant_events:
        env = _smooth_gate(times_s, t0, t1, atk, rel)
        idx_c = np.flatnonzero(env > 1e-4)
        if idx_c.size > 0:
            c_mag = (a_pk * shape_vec[:, None]) * env[None, idx_c] * speckle_cons[:, idx_c]
            cons_pow[:, idx_c] += c_mag * c_mag

    # Bold crisp /d/ alveolar stop release burst at end of "Lead" (7.256-7.308 s, after 28 ms silent closure)
    t_b0 = 7.256
    idx_b = np.flatnonzero((times_s >= t_b0 - 0.004) & (times_s <= t_b0 + 0.056))
    if idx_b.size > 0:
        t_loc = times_s[idx_b] - t_b0
        atk_b = 0.5 - 0.5 * np.cos(math.pi * np.clip((t_loc + 0.003) / 0.006, 0.0, 1.0))
        dec_b = np.exp(-np.maximum(t_loc, 0.0) / 0.015)
        env_b = atk_b * dec_b
        env_b[t_loc < -0.003] = 0.0
        b_mag = (0.076 * shape_d_burst[:, None]) * env_b[None, :] * speckle_cons[:, idx_b]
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

    # Deterministic 2D STFT-correlated speckle textures for consonants and guitar strum transients
    rng = np.random.default_rng(2026)
    speckle_cons = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.36)
    speckle_pluck = _make_stft_speckle(rng, n_freq, n_time, floor_lift=0.38)

    # 1. Paint lead singing voice (parallel-formant voiced singing + dry crisp consonants)
    voice_voiced, voice_cons = _paint_lead_vocal(freqs, times, speckle_cons)
    voice_rev_pow = _apply_reverb_power(voice_voiced, freqs, dt, rt_low=0.19, rt_high=0.075)
    # Keep consonants razor-sharp and dry; wrap voiced singing in warm, clean studio tail (-19 dB)
    voice_total = np.sqrt(voice_voiced * voice_voiced + voice_cons * voice_cons + 0.012 * voice_rev_pow)

    # 2. Paint 3/4 acoustic waltz guitar chords (Beats 2 & 3) and bar-downbeat bass roots (Beat 1)
    guitar_raw, bass_raw = _paint_guitar_and_bass(freqs, times, dt, df, speckle_pluck)
    g_peak = float(np.max(guitar_raw))
    if g_peak > 1e-12:
        guitar_raw = guitar_raw / g_peak
    b_peak = float(np.max(bass_raw))
    if b_peak > 1e-12:
        bass_raw = bass_raw / b_peak

    # 3. Surgical vocal-pocket ducking on guitar chords to eliminate 1-3.5 kHz masking:
    # Base vocal-phrase pocket (-15.5 dB across 600-3600 Hz) + extra -8 dB targeted pocket
    # on "moon" (2.38-3.14 s), "so" (4.05-4.56 s), "Lead/me" transitions (6.38-7.48 s),
    # and "home" offglide & final /m/ (8.95-10.45 s).
    p1_gate = _smooth_gate(times, 1.44, 5.72, 0.08, 0.09)
    p2_gate = _smooth_gate(times, 6.34, 10.44, 0.08, 0.10)
    vocal_active = np.clip(p1_gate + p2_gate, 0.0, 1.0)

    moon_gate = _smooth_gate(times, 2.36, 3.16, 0.05, 0.06)
    so_gate = _smooth_gate(times, 4.02, 4.58, 0.05, 0.06)
    lead_m_gate = _smooth_gate(times, 6.38, 7.48, 0.05, 0.06)
    home_tail_gate = _smooth_gate(times, 8.95, 10.46, 0.08, 0.08)
    extra_clear_gate = np.clip(moon_gate + so_gate + 0.65 * lead_m_gate + home_tail_gate, 0.0, 1.0)

    # Frequency pocket curve: 0.0 below 450 Hz -> 1.0 across 620-3600 Hz -> 0.85 above 4600 Hz
    low_rise = 0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 450.0) / 180.0, 0.0, 1.0))
    hi_taper = 1.0 - 0.15 * (0.5 - 0.5 * np.cos(math.pi * np.clip((freqs - 3600.0) / 1000.0, 0.0, 1.0)))
    f_pocket = low_rise * hi_taper

    duck_db = -(3.5 + 12.0 * f_pocket[:, None]) * vocal_active[None, :] - (8.0 * f_pocket[:, None]) * extra_clear_gate[None, :]
    guitar_ducked = guitar_raw * (10.0 ** (duck_db / 20.0))

    # Gentle warm studio room tail on guitar (-18 dB wet, short so beats stay crisp and clean)
    guitar_rev_pow = _apply_reverb_power(guitar_ducked, freqs, dt, rt_low=0.20, rt_high=0.08)
    # Guitar strums sit cleanly ~-3 to -4 dB below the downbeat bass BOOM!
    guitar_mix = 0.36 * np.sqrt(guitar_ducked * guitar_ducked + 0.016 * guitar_rev_pow)

    # Bar-downbeat bass BOOM (+4 dB above Beat 2/3 chord strums, clean <460 Hz)
    bass_mix = 0.56 * bass_raw

    # Very faint warm studio air floor (-74 dB pink-tilted)
    air_shape = 1.0 / np.sqrt(1.0 + (freqs / 850.0) ** 2)
    room_air = (2.0e-4 * air_shape[:, None]) * speckle_pluck

    # 4. Power-sum all musical layers + gentle outro fade-out (11.74-12.00 s)
    total_mag = np.sqrt(
        voice_total * voice_total
        + guitar_mix * guitar_mix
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
