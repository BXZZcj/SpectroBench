import math
import numpy as np


def _note_hz(semitones_from_a4: int) -> float:
    return 440.0 * (2.0 ** (semitones_from_a4 / 12.0))


# D major (Gong) pentatonic scale: D, E, F#, A, B
_NOTES = {
    "D2": _note_hz(-31),
    "A2": _note_hz(-24),
    "D3": _note_hz(-19),
    "E3": _note_hz(-17),
    "Fs3": _note_hz(-15),
    "A3": _note_hz(-12),
    "B3": _note_hz(-10),
    "D4": _note_hz(-7),
    "E4": _note_hz(-5),
    "Fs4": _note_hz(-3),
    "A4": _note_hz(0),
    "B4": _note_hz(2),
    "D5": _note_hz(5),
    "E5": _note_hz(7),
    "Fs5": _note_hz(9),
    "A5": _note_hz(12),
    "B5": _note_hz(14),
    "D6": _note_hz(17),
}


def _paint_broadband_burst(
    canvas_pow: np.ndarray,
    times_s: np.ndarray,
    t_center: float,
    sigma_t: float,
    spectral_profile: np.ndarray,
    amp: float,
) -> None:
    t0_i = int(np.searchsorted(times_s, t_center - 4.5 * sigma_t, side="left"))
    t1_i = int(np.searchsorted(times_s, t_center + 4.5 * sigma_t, side="right"))
    if t0_i >= t1_i:
        return
    t_sub = times_s[t0_i:t1_i]
    t_env = amp * np.exp(-0.5 * ((t_sub - t_center) / sigma_t) ** 2)
    burst = spectral_profile[:, None] * t_env[None, :]
    canvas_pow[:, t0_i:t1_i] += burst * burst


def _paint_drone_note(
    canvas_pow: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    f0: float,
    t_onset: float,
    amp: float,
    decay_s: float,
    t_damp: float = 99.0,
) -> None:
    """Paint a resonant low guzheng/guqin D2 or A2 bass drone string."""
    t_end = min(float(times_s[-1]), t_onset + 6.5 * decay_s)
    t0_i = int(np.searchsorted(times_s, t_onset - 0.045, side="left"))
    t1_i = int(np.searchsorted(times_s, t_end, side="right"))
    if t0_i >= t1_i:
        return

    t_sub = times_s[t0_i:t1_i]
    dt = t_sub - t_onset
    dt_pos = np.maximum(dt, 0.0)

    # Smooth STFT-consistent attack and optional hand-damping at harmonic change
    attack = 0.5 * (1.0 + np.tanh(dt / 0.014))
    damp = np.exp(-np.maximum(t_sub - t_damp, 0.0) / 0.34)

    # Subtle initial string-deflection pitch drop (8 cents settling over 60 ms)
    cents_drop = 8.0 * np.exp(-dt_pos / 0.060)
    f0_t = f0 * (2.0 ** (cents_drop / 1200.0))

    # Rich, warm deep bass string overtones (strong 2nd/3rd harmonics for speaker warmth)
    harm_weights = (0.80, 1.00, 0.72, 0.46, 0.28, 0.17, 0.10, 0.060, 0.035, 0.020)
    max_freq = min(float(freqs_hz[-1]) - 100.0, 7600.0)

    for idx, base_w in enumerate(harm_weights):
        h = idx + 1
        inharm = math.sqrt(1.0 + 0.00009 * h * h)
        f_h = h * f0_t * inharm
        if float(np.min(f_h)) > max_freq:
            break

        # Higher harmonics decay progressively faster than the fundamental
        tau_h = decay_s / (1.0 + 0.28 * (h - 1) + 0.055 * (h - 1) ** 2)
        env_h = amp * base_w * attack * damp * np.exp(-dt_pos / tau_h)

        sigma_h = min(15.8, 12.8 + 0.32 * (h - 1))
        margin = 5.0 * sigma_h
        f_lo = int(np.searchsorted(freqs_hz, float(np.min(f_h)) - margin, side="left"))
        f_hi = int(np.searchsorted(freqs_hz, float(np.max(f_h)) + margin, side="right"))
        if f_lo >= f_hi:
            continue

        f_sub = freqs_hz[f_lo:f_hi, None]
        ridge = env_h[None, :] * np.exp(-0.5 * ((f_sub - f_h[None, :]) / sigma_h) ** 2)
        canvas_pow[f_lo:f_hi, t0_i:t1_i] += ridge * ridge

    # Warm low-mid thumb-pluck body resonance transient
    dc_taper = 1.0 - np.exp(-((freqs_hz / 65.0) ** 2))
    hi_taper = np.exp(-((freqs_hz / 2600.0) ** 2))
    body_spec = (
        0.75 * np.exp(-0.5 * ((freqs_hz - 240.0) / 130.0) ** 2)
        + 0.45 * np.exp(-0.5 * ((freqs_hz - 850.0) / 380.0) ** 2)
    ) * dc_taper * hi_taper
    _paint_broadband_burst(
        canvas_pow,
        times_s,
        t_center=t_onset + 0.008,
        sigma_t=0.017,
        spectral_profile=body_spec,
        amp=0.024 * amp,
    )


def _paint_guzheng_pluck(
    canvas_pow: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    f0: float,
    t_onset: float,
    amp: float,
    decay_s: float,
    pluck_beta: float = 0.165,
    transient_scale: float = 1.0,
    is_harmonic: bool = False,
) -> None:
    """Paint a plucked guzheng note with broadband attack transient and frequency-dependent decay."""
    t_end = min(float(times_s[-1]), t_onset + 6.5 * decay_s)
    t0_i = int(np.searchsorted(times_s, t_onset - 0.036, side="left"))
    t1_i = int(np.searchsorted(times_s, t_end, side="right"))
    if t0_i >= t1_i:
        return

    t_sub = times_s[t0_i:t1_i]
    dt = t_sub - t_onset
    dt_pos = np.maximum(dt, 0.0)

    # Crisp yet STFT-consistent onset envelope
    rise_tau = 0.009 if not is_harmonic else 0.012
    attack = 0.5 * (1.0 + np.tanh(dt / rise_tau))

    # Realistic initial tension pitch drop on plucked strings
    if is_harmonic:
        f0_t = np.full(t_sub.shape, f0, dtype=np.float64)
        n_harm = 3
        raw_weights = [1.0, 0.26, 0.07]
    else:
        cents_drop = 11.0 * np.exp(-dt_pos / 0.042)
        f0_t = f0 * (2.0 ** (cents_drop / 1200.0))
        n_harm = 14
        raw_weights = []
        for h in range(1, n_harm + 1):
            # Pluck-position comb spectrum softened by bridge coupling
            comb = 0.24 + 0.76 * abs(math.sin(math.pi * h * pluck_beta))
            raw_weights.append(comb / (h ** 1.12))
        w_max = max(raw_weights)
        raw_weights = [w / w_max for w in raw_weights]

    max_freq = min(float(freqs_hz[-1]) - 120.0, 7650.0)

    for idx in range(n_harm):
        h = idx + 1
        inharm = math.sqrt(1.0 + 0.00014 * h * h)
        f_h = h * f0_t * inharm
        f_h_min = float(np.min(f_h))
        if f_h_min > max_freq:
            break

        # Paulownia soundboard & bridge formant shaping
        f_ref = h * f0
        body_formant = (
            1.0
            + 0.24 * math.exp(-0.5 * ((f_ref - 360.0) / 170.0) ** 2)
            + 0.28 * math.exp(-0.5 * ((f_ref - 1450.0) / 580.0) ** 2)
        ) / (1.0 + (f_ref / 5200.0) ** 3)

        nyq_taper = max(0.0, min(1.0, (max_freq - f_ref) / 450.0))
        if nyq_taper <= 0.0:
            break

        # Exponential decay with higher harmonics decaying much faster than fundamentals
        if is_harmonic:
            tau_h = decay_s / (1.0 + 0.45 * (h - 1))
        else:
            tau_h = decay_s / (1.0 + 0.32 * (h - 1) + 0.060 * (h - 1) ** 2)

        env_h = amp * raw_weights[idx] * body_formant * nyq_taper * attack * np.exp(-dt_pos / tau_h)

        sigma_h = min(18.5, 13.4 + 0.38 * (h - 1))
        margin = 5.0 * sigma_h
        f_lo = int(np.searchsorted(freqs_hz, f_h_min - margin, side="left"))
        f_hi = int(np.searchsorted(freqs_hz, float(np.max(f_h)) + margin, side="right"))
        if f_lo >= f_hi:
            continue

        f_sub = freqs_hz[f_lo:f_hi, None]
        ridge = env_h[None, :] * np.exp(-0.5 * ((f_sub - f_h[None, :]) / sigma_h) ** 2)
        canvas_pow[f_lo:f_hi, t0_i:t1_i] += ridge * ridge

    # Sharp broadband plectrum (yizhi) + paulownia soundboard pluck transient
    dc_taper = 1.0 - np.exp(-((freqs_hz / 95.0) ** 2))
    hi_taper = 1.0 / (1.0 + (freqs_hz / 5900.0) ** 4)
    # Deterministic per-note spectral texture for natural wooden/nail articulation
    seed = 0.017 * f0 + 3.1 * t_onset
    texture = (
        0.78
        + 0.13 * np.cos(0.0095 * freqs_hz + seed)
        + 0.09 * np.sin(0.0230 * freqs_hz + 1.7 * seed)
    )
    if is_harmonic:
        spec = (
            0.55 * np.exp(-0.5 * ((freqs_hz - 2600.0) / 900.0) ** 2)
            + 0.45 * np.exp(-0.5 * ((freqs_hz - 4400.0) / 1100.0) ** 2)
        ) * dc_taper * hi_taper * texture
        burst_amp = 0.026 * amp * transient_scale
        burst_sigma_t = 0.010
    else:
        spec = (
            0.52 * np.exp(-0.5 * ((freqs_hz - 310.0) / 160.0) ** 2)
            + 0.65 * np.exp(-0.5 * ((freqs_hz - 1250.0) / 520.0) ** 2)
            + 0.88 * np.exp(-0.5 * ((freqs_hz - 3450.0) / 1280.0) ** 2)
        ) * dc_taper * hi_taper * texture
        burst_amp = 0.048 * amp * transient_scale
        burst_sigma_t = 0.0115

    _paint_broadband_burst(
        canvas_pow,
        times_s,
        t_center=t_onset + 0.006,
        sigma_t=burst_sigma_t,
        spectral_profile=spec,
        amp=burst_amp,
    )


def _paint_melody_phrase(
    canvas_pow: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    notes: list,
    end_release_s: float,
    final_vib_release_s: float,
) -> None:
    """
    Paint a continuous lyrical bamboo-flute (dizi) / erhu phrase directly in 2D TF space.

    Each note tuple:
        (t_start, t_end, slide_from_hz, target_hz, slide_dur_s,
         amp_peak, vib_rate_hz, vib_cents, vib_delay_s)
    """
    if not notes:
        return

    t_phrase_start = float(notes[0][0])
    t_phrase_end = float(notes[-1][1])
    t0_i = int(np.searchsorted(times_s, t_phrase_start, side="left"))
    t1_i = int(np.searchsorted(times_s, t_phrase_end, side="right"))
    if t1_i - t0_i < 2:
        return

    t_phrase = times_s[t0_i:t1_i]
    f0_phrase = np.full(t_phrase.shape, float(notes[0][3]), dtype=np.float64)
    amp_phrase = np.zeros(t_phrase.shape, dtype=np.float64)

    n_notes = len(notes)
    # Continuous legato boundary amplitudes between consecutive notes
    edges = [0.0]
    for i in range(n_notes - 1):
        edges.append(0.76 * min(float(notes[i][5]), float(notes[i + 1][5])))
    edges.append(0.0)

    for i, note in enumerate(notes):
        (
            t_s,
            t_e,
            f_from,
            f_to,
            slide_dur,
            amp_pk,
            vib_rate,
            vib_cents,
            vib_delay,
        ) = note
        is_first = i == 0
        is_last = i == n_notes - 1

        if is_last:
            mask = (t_phrase >= t_s) & (t_phrase <= t_e)
        else:
            mask = (t_phrase >= t_s) & (t_phrase < t_e)
        if not np.any(mask):
            continue

        t_n = t_phrase[mask]
        dur = max(1e-6, t_e - t_s)

        # Huayin pitch-bend contour (C1 raised-cosine interpolation in log2-frequency)
        u_slide = np.clip((t_n - t_s) / max(1e-4, slide_dur), 0.0, 1.0)
        ease = 0.5 * (1.0 - np.cos(math.pi * u_slide))
        log2_f = math.log2(f_from) + (math.log2(f_to) - math.log2(f_from)) * ease
        f_base = 2.0 ** log2_f

        # Smoothly gated delayed vibrato (vanishes smoothly at every note boundary)
        vib_env = np.zeros(t_n.shape, dtype=np.float64)
        if vib_cents > 0.0 and vib_rate > 0.0:
            t_vib_on = t_s + 0.70 * slide_dur + vib_delay
            rel_vib = final_vib_release_s if is_last else 0.09
            t_vib_off = t_e - rel_vib
            if t_vib_off > t_vib_on + 0.05:
                ramp_in = np.clip((t_n - t_vib_on) / 0.14, 0.0, 1.0)
                ramp_in = 0.5 * (1.0 - np.cos(math.pi * ramp_in))
                ramp_out = np.clip((t_e - t_n) / rel_vib, 0.0, 1.0)
                ramp_out = 0.5 * (1.0 - np.cos(math.pi * ramp_out))
                vib_env = ramp_in * ramp_out

        vib_wave = np.sin(2.0 * math.pi * vib_rate * (t_n - t_s))
        f0_n = f_base * (2.0 ** ((vib_cents * vib_env * vib_wave) / 1200.0))

        # Smooth C1 expressive amplitude envelope with gentle vibrato-coupled shimmer
        a_in = edges[i]
        a_out = edges[i + 1]
        p = np.clip((t_n - t_s) / dur, 0.0, 1.0)
        atk_s = 0.11 if is_first else 0.055
        rel_s = end_release_s if is_last else 0.055
        p_atk = min(0.28, atk_s / dur)
        p_rel = min(0.58 if is_last else 0.28, rel_s / dur)

        env_n = np.full(t_n.shape, amp_pk, dtype=np.float64)
        atk_mask = p < p_atk
        if np.any(atk_mask) and p_atk > 0.0:
            w = 0.5 * (1.0 - np.cos(math.pi * (p[atk_mask] / p_atk)))
            env_n[atk_mask] = a_in + (amp_pk - a_in) * w

        rel_start = 1.0 - p_rel
        rel_mask = p > rel_start
        if np.any(rel_mask) and p_rel > 0.0:
            w = 0.5 * (1.0 + np.cos(math.pi * ((p[rel_mask] - rel_start) / p_rel)))
            env_n[rel_mask] = a_out + (amp_pk - a_out) * w

        mid_mask = (~atk_mask) & (~rel_mask)
        if np.any(mid_mask) and rel_start > p_atk + 1e-4:
            u_mid = (p[mid_mask] - p_atk) / (rel_start - p_atk)
            env_n[mid_mask] = amp_pk * (1.0 + 0.055 * np.sin(math.pi * u_mid))

        env_n = env_n * (1.0 + 0.04 * vib_env * vib_wave)

        f0_phrase[mask] = f0_n
        amp_phrase[mask] = env_n

    # Frequency sweep rate for STFT-consistent chirp bandwidth during huayin slides
    df0_dt = np.gradient(f0_phrase, t_phrase)

    # Singing bamboo-flute (dizi dimo) + silk-string erhu harmonic spectrum
    harm_weights = (1.00, 0.62, 0.42, 0.24, 0.15, 0.095, 0.055, 0.032, 0.018, 0.010)
    max_freq = min(float(freqs_hz[-1]) - 100.0, 7700.0)

    for idx, base_w in enumerate(harm_weights):
        h = idx + 1
        f_h = h * f0_phrase
        f_h_min = float(np.min(f_h))
        if f_h_min > max_freq:
            break

        # Bamboo bore + dimo membrane / erhu resonator formants evaluated at f_h(t)
        formant = (
            1.0
            + 0.30 * np.exp(-0.5 * ((f_h - 1150.0) / 420.0) ** 2)
            + 0.35 * np.exp(-0.5 * ((f_h - 2450.0) / 650.0) ** 2)
        ) / (1.0 + (f_h / 4600.0) ** 3)

        nyq_taper = np.clip((max_freq - f_h) / 500.0, 0.0, 1.0)
        sigma_0 = min(17.5, 13.8 + 0.32 * (h - 1))
        rate_h = np.abs(h * df0_dt)
        sigma_eff = np.minimum(20.0, np.sqrt(sigma_0 * sigma_0 + (0.0085 * rate_h) ** 2))
        energy_scale = np.sqrt(sigma_0 / sigma_eff)

        # Higher harmonics bloom dynamically with breath/bow intensity
        amp_safe = np.maximum(amp_phrase, 0.0)
        h_env = (amp_safe ** (1.0 + 0.13 * (h - 1))) * base_w * formant * nyq_taper * energy_scale

        margin = 5.0 * 20.0
        f_lo = int(np.searchsorted(freqs_hz, f_h_min - margin, side="left"))
        f_hi = int(np.searchsorted(freqs_hz, float(np.max(f_h)) + margin, side="right"))
        if f_lo >= f_hi:
            continue

        f_sub = freqs_hz[f_lo:f_hi, None]
        ridge = h_env[None, :] * np.exp(-0.5 * ((f_sub - f_h[None, :]) / sigma_eff[None, :]) ** 2)
        canvas_pow[f_lo:f_hi, t0_i:t1_i] += ridge * ridge

    # Delicate embouchure breath chiff at phrase entry
    dc_taper = 1.0 - np.exp(-((freqs_hz / 400.0) ** 2))
    hi_taper = 1.0 / (1.0 + (freqs_hz / 4800.0) ** 4)
    chiff_spec = np.exp(-0.5 * ((freqs_hz - 2350.0) / 920.0) ** 2) * dc_taper * hi_taper
    _paint_broadband_burst(
        canvas_pow,
        times_s,
        t_center=t_phrase_start + 0.045,
        sigma_t=0.036,
        spectral_profile=chiff_spec,
        amp=0.013 * float(notes[0][5]),
    )

    # Ultra-subtle airy bamboo breath halo tracking the melody register
    f_air_center = 2.4 * f0_phrase
    air_lo = int(np.searchsorted(freqs_hz, 500.0, side="left"))
    air_hi = int(np.searchsorted(freqs_hz, min(float(freqs_hz[-1]), 5200.0), side="right"))
    if air_lo < air_hi:
        f_air_sub = freqs_hz[air_lo:air_hi, None]
        air_band = np.exp(-0.5 * ((f_air_sub - f_air_center[None, :]) / 680.0) ** 2)
        air_halo = (0.0052 * amp_phrase[None, :]) * air_band
        canvas_pow[air_lo:air_hi, t0_i:t1_i] += air_halo * air_halo


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint 'Moonlit Bamboo', an original 8.0-second D major (Gong) pentatonic
    piece (~90 BPM) directly onto a 2D STFT magnitude spectrogram canvas.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    canvas_pow = np.zeros((len(freqs), len(times)), dtype=np.float64)
    if len(freqs) == 0 or len(times) == 0:
        return np.full((len(freqs), len(times)), -80.0, dtype=np.float64)

    N = _NOTES

    # ------------------------------------------------------------------
    # Layer 3: Resonant Low D2 / A2 Bass Drones (two 4-second phrases)
    # ------------------------------------------------------------------
    drone_events = [
        # Phrase 1 ("Call", 0.0 - 4.0 s): D2 tonic opening -> A2 open-fifth lift
        (N["D2"], 0.04, 0.56, 2.35, 2.00),
        (N["A2"], 2.00, 0.52, 2.20, 4.00),
        # Phrase 2 ("Response", 4.0 - 8.0 s): D2 return -> A2 -> home D2 (+ soft A2 fifth)
        (N["D2"], 4.00, 0.58, 2.20, 5.33),
        (N["A2"], 5.33, 0.51, 2.00, 6.67),
        (N["D2"], 6.67, 0.58, 2.65, 99.0),
        (N["A2"], 6.69, 0.25, 2.10, 99.0),
    ]
    for f0, t_on, amp, dec, t_damp in drone_events:
        _paint_drone_note(canvas_pow, freqs, times, f0, t_on, amp, dec, t_damp=t_damp)

    # ------------------------------------------------------------------
    # Layer 1: Plucked Guzheng Arpeggios, Guazou Sweep & Fanyin Harmonics
    # ------------------------------------------------------------------
    # (note_name, t_onset, amp, decay_s, pluck_beta, transient_scale, is_harmonic)
    guzheng_events = [
        # Phrase 1, Bar 1 (0.00 - 2.00 s, over D2): flowing D pentatonic arpeggio
        ("D3", 0.06, 0.48, 1.45, 0.175, 1.00, False),
        ("A3", 0.23, 0.44, 1.25, 0.165, 0.95, False),
        ("D4", 0.40, 0.46, 1.15, 0.160, 0.95, False),
        ("Fs4", 0.67, 0.44, 1.05, 0.170, 0.90, False),
        ("A4", 1.00, 0.40, 0.95, 0.155, 0.85, False),
        ("D4", 1.33, 0.42, 1.10, 0.168, 0.90, False),
        ("E4", 1.50, 0.38, 1.00, 0.160, 0.85, False),
        ("Fs4", 1.67, 0.43, 1.00, 0.165, 0.90, False),
        # Phrase 1, Bar 2 (2.00 - 3.50 s, over A2): shimmering fifth suspension
        ("A3", 2.02, 0.48, 1.30, 0.172, 1.00, False),
        ("E4", 2.19, 0.44, 1.10, 0.162, 0.95, False),
        ("A4", 2.36, 0.44, 0.98, 0.158, 0.90, False),
        ("B4", 2.67, 0.40, 0.90, 0.166, 0.85, False),
        ("A4", 3.00, 0.38, 0.92, 0.160, 0.85, False),
        ("E4", 3.26, 0.40, 1.05, 0.170, 0.88, False),
        # Signature rising pentatonic guazou sweep bridging Call -> Response (3.54 - 3.88 s)
        ("D4", 3.54, 0.34, 0.95, 0.150, 0.72, False),
        ("E4", 3.60, 0.37, 0.92, 0.155, 0.74, False),
        ("Fs4", 3.66, 0.41, 0.90, 0.160, 0.78, False),
        ("A4", 3.73, 0.45, 0.88, 0.165, 0.82, False),
        ("B4", 3.80, 0.48, 0.85, 0.160, 0.86, False),
        ("D5", 3.88, 0.50, 0.88, 0.155, 0.90, False),
        # Phrase 2, Bar 3 (4.00 - 5.33 s, over D2): luminous arpeggio beneath peak
        ("D3", 4.02, 0.50, 1.50, 0.175, 1.00, False),
        ("A3", 4.19, 0.46, 1.25, 0.165, 0.95, False),
        ("Fs4", 4.36, 0.46, 1.10, 0.160, 0.95, False),
        ("A4", 4.67, 0.44, 1.00, 0.168, 0.90, False),
        ("D5", 5.00, 0.42, 0.88, 0.155, 0.88, False),
        # Phrase 2, Bar 3.5 (5.33 - 6.67 s, over A2): tender pre-cadential ripples
        ("A3", 5.35, 0.48, 1.25, 0.172, 1.00, False),
        ("E4", 5.52, 0.44, 1.08, 0.162, 0.92, False),
        ("A4", 5.69, 0.44, 0.96, 0.158, 0.90, False),
        ("B4", 6.00, 0.42, 0.90, 0.165, 0.88, False),
        ("Fs4", 6.33, 0.40, 1.00, 0.170, 0.85, False),
        # Phrase 2, Bar 4 (6.67 - 8.00 s, final D2 resolution): rolled home chord + fanyin chimes
        ("D3", 6.67, 0.50, 1.65, 0.176, 1.00, False),
        ("A3", 6.78, 0.46, 1.45, 0.168, 0.92, False),
        ("D4", 6.89, 0.46, 1.35, 0.162, 0.90, False),
        ("Fs4", 7.00, 0.44, 1.25, 0.166, 0.86, False),
        ("A4", 7.11, 0.42, 1.15, 0.158, 0.82, False),
        ("D5", 7.22, 0.40, 1.05, 0.154, 0.78, False),
        ("Fs5", 7.34, 0.28, 1.05, 0.160, 0.75, True),
        ("D6", 7.46, 0.25, 1.05, 0.160, 0.70, True),
    ]
    for name, t_on, amp, dec, beta, tr_sc, is_harm in guzheng_events:
        _paint_guzheng_pluck(
            canvas_pow,
            freqs,
            times,
            f0=N[name],
            t_onset=t_on,
            amp=amp,
            decay_s=dec,
            pluck_beta=beta,
            transient_scale=tr_sc,
            is_harmonic=is_harm,
        )

    # ------------------------------------------------------------------
    # Layer 2: Lyrical Flute (Dizi) / Erhu Upper Melody with Huayin & Vibrato
    # ------------------------------------------------------------------
    # Phrase 1 ("Call", 0.54 - 3.62 s): rises from B4->D5->E5->F#5, rests poised on A4 (Zhi)
    phrase_1_notes = [
        (0.54, 1.24, N["B4"], N["D5"], 0.18, 0.80, 4.9, 16.0, 0.05),
        (1.24, 1.62, N["D5"], N["E5"], 0.06, 0.84, 5.0, 12.0, 0.04),
        (1.62, 2.02, N["E5"], N["Fs5"], 0.07, 0.90, 5.1, 15.0, 0.04),
        (2.02, 2.74, N["Fs5"], N["E5"], 0.13, 0.88, 5.2, 19.0, 0.05),
        (2.74, 3.04, N["E5"], N["D5"], 0.06, 0.76, 4.9, 10.0, 0.04),
        (3.04, 3.24, N["D5"], N["B4"], 0.06, 0.68, 0.0, 0.0, 0.00),
        (3.24, 3.62, N["B4"], N["A4"], 0.12, 0.64, 4.8, 14.0, 0.02),
    ]
    _paint_melody_phrase(
        canvas_pow,
        freqs,
        times,
        phrase_1_notes,
        end_release_s=0.22,
        final_vib_release_s=0.14,
    )

    # Phrase 2 ("Response", 4.10 - 7.76 s): soars E5->F#5->A5, resolves via E5->B4->D5 (Gong)
    phrase_2_notes = [
        (4.10, 4.78, N["E5"], N["Fs5"], 0.16, 0.86, 5.2, 18.0, 0.04),
        (4.78, 5.38, N["Fs5"], N["A5"], 0.14, 1.00, 5.4, 20.0, 0.03),
        (5.38, 5.82, N["A5"], N["Fs5"], 0.07, 0.86, 5.1, 15.0, 0.04),
        (5.82, 6.26, N["Fs5"], N["E5"], 0.07, 0.78, 5.0, 14.0, 0.04),
        (6.26, 6.68, N["E5"], N["B4"], 0.12, 0.72, 4.8, 11.0, 0.03),
        (6.68, 7.76, N["B4"], N["D5"], 0.18, 0.84, 4.8, 15.0, 0.04),
    ]
    _paint_melody_phrase(
        canvas_pow,
        freqs,
        times,
        phrase_2_notes,
        end_release_s=0.56,
        final_vib_release_s=0.42,
    )

    # ------------------------------------------------------------------
    # Combine to Linear Magnitude, Smooth Endpoints, Peak-Normalize to dB
    # ------------------------------------------------------------------
    mag = np.sqrt(np.maximum(canvas_pow, 0.0))

    # Gentle raised-cosine master fade-in (32 ms) and fade-out (320 ms)
    t_total = float(times[-1])
    fade_in = np.clip(times / 0.032, 0.0, 1.0)
    fade_in = 0.5 * (1.0 - np.cos(math.pi * fade_in))
    fade_out = np.clip((t_total - times) / 0.32, 0.0, 1.0)
    fade_out = 0.5 * (1.0 - np.cos(math.pi * fade_out))
    mag *= (fade_in * fade_out)[None, :]

    peak = float(np.max(mag))
    if peak > 0.0 and math.isfinite(peak):
        mag = mag / peak

    spec_db = 20.0 * np.log10(np.maximum(mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64, copy=False)
    return spec_db
