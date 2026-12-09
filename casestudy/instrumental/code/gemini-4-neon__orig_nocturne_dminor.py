import math
import numpy as np


_SEMITONE_OFFSETS = {
    "C": -9,
    "C#": -8,
    "Db": -8,
    "D": -7,
    "D#": -6,
    "Eb": -6,
    "E": -5,
    "F": -4,
    "F#": -3,
    "Gb": -3,
    "G": -2,
    "G#": -1,
    "Ab": -1,
    "A": 0,
    "A#": 1,
    "Bb": 1,
    "B": 2,
}


def _pitch_hz(note: str) -> float:
    """Return equal-temperament fundamental frequency in Hz (A4 = 440 Hz)."""
    octave = int(note[-1])
    pitch_class = note[:-1]
    semitones = _SEMITONE_OFFSETS[pitch_class] + 12 * (octave - 4)
    return 440.0 * (2.0 ** (semitones / 12.0))


def _adsr_envelope(
    dt: np.ndarray,
    dur: float,
    attack: float,
    decay: float,
    sustain: float,
    release: float,
) -> np.ndarray:
    """Compute a smooth, continuous ADSR envelope over relative times dt."""
    env = np.zeros_like(dt, dtype=np.float64)
    eff_dur = max(dur, 1e-4)
    eff_attack = min(max(attack, 1e-4), eff_dur * 0.55)
    eff_decay = max(decay, 1e-4)
    eff_release = max(release, 1e-4)

    mask_atk = (dt >= 0.0) & (dt < eff_attack)
    if np.any(mask_atk):
        x = dt[mask_atk] / eff_attack
        env[mask_atk] = 0.5 * (1.0 - np.cos(math.pi * x))

    mask_ds = (dt >= eff_attack) & (dt < eff_dur)
    if np.any(mask_ds):
        env[mask_ds] = sustain + (1.0 - sustain) * np.exp(
            -(dt[mask_ds] - eff_attack) / eff_decay
        )

    end_level = sustain + (1.0 - sustain) * math.exp(
        -(eff_dur - eff_attack) / eff_decay
    )
    mask_rel = dt >= eff_dur
    if np.any(mask_rel):
        env[mask_rel] = end_level * np.exp(-(dt[mask_rel] - eff_dur) / eff_release)

    return env


def _smooth_noise_texture(
    rng: np.random.Generator, n_freq: int, n_time: int
) -> np.ndarray:
    """Generate Rayleigh-like spectral noise smoothed lightly across adjacent frames."""
    raw = rng.rayleigh(scale=0.80, size=(n_freq, n_time))
    if n_time >= 3:
        smoothed = raw.copy()
        smoothed[:, 1:-1] = (
            0.25 * raw[:, :-2] + 0.50 * raw[:, 1:-1] + 0.25 * raw[:, 2:]
        )
        smoothed[:, 0] = 0.70 * raw[:, 0] + 0.30 * raw[:, 1]
        smoothed[:, -1] = 0.30 * raw[:, -2] + 0.70 * raw[:, -1]
        return smoothed
    return raw


def _build_sidechain(
    times_s: np.ndarray,
    kick_times: list,
    depth: float = 0.32,
    tau: float = 0.11,
) -> np.ndarray:
    """Create a smooth pumping gain curve ducked briefly on each kick transient."""
    curve = np.ones_like(times_s, dtype=np.float64)
    for t_kick in kick_times:
        dt = times_s - t_kick
        active = (dt >= 0.0) & (dt < 0.55)
        if np.any(active):
            dt_a = dt[active]
            atk = 0.5 * (1.0 - np.cos(math.pi * np.clip(dt_a / 0.012, 0.0, 1.0)))
            dip = 1.0 - depth * atk * np.exp(-dt_a / tau)
            curve[active] = np.minimum(curve[active], dip)
    return curve


def _paint_harmonic_note(
    power: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    t_start: float,
    dur: float,
    f0_hz: float,
    amp: float,
    harmonics: tuple,
    attack: float = 0.024,
    decay: float = 0.18,
    sustain: float = 0.80,
    release: float = 0.095,
    sigma_base: float = 13.0,
    sigma_step: float = 0.55,
    vib_rate: float = 0.0,
    vib_depth: float = 0.0,
    vib_delay: float = 0.18,
    vib_phase: float = 0.0,
    glide_from_hz: float = 0.0,
    glide_tau: float = 0.022,
    bright_decay: float = 0.35,
    swell_rate: float = 0.0,
    swell_depth: float = 0.0,
    sidechain: np.ndarray = None,
) -> None:
    """Paint a pitched harmonic note directly onto the 2D power spectrogram canvas."""
    t_end = t_start + dur + 5.5 * max(release, 0.02)
    i0 = int(np.searchsorted(times_s, t_start, side="left"))
    i1 = int(np.searchsorted(times_s, t_end, side="right"))
    if i1 <= i0:
        return

    t_seg = times_s[i0:i1]
    dt = t_seg - t_start
    dt_pos = np.maximum(dt, 0.0)

    env = _adsr_envelope(dt, dur, attack, decay, sustain, release)
    if sidechain is not None:
        env = env * sidechain[i0:i1]

    if glide_from_hz > 0.0 and glide_tau > 0.0:
        f_base = f0_hz + (glide_from_hz - f0_hz) * np.exp(-dt_pos / glide_tau)
    else:
        f_base = np.full_like(dt, f0_hz)

    if vib_depth > 0.0 and vib_rate > 0.0:
        if vib_delay > 0.0:
            ramp_x = np.clip((dt - vib_delay) / max(vib_delay, 0.14), 0.0, 1.0)
            vib_ramp = 0.5 * (1.0 - np.cos(math.pi * ramp_x))
        else:
            vib_ramp = np.ones_like(dt)
        f_t = f_base * (
            1.0
            + vib_depth
            * vib_ramp
            * np.sin(2.0 * math.pi * vib_rate * dt + vib_phase)
        )
    else:
        f_t = f_base

    f_nyq = float(freqs_hz[-1]) if len(freqs_hz) > 0 else 8000.0

    for idx, weight in enumerate(harmonics):
        if weight <= 0.0:
            continue
        h = idx + 1
        center_f = h * f_t
        if float(np.min(center_f)) > f_nyq - 90.0:
            break

        sigma = min(max(sigma_base + sigma_step * idx, 12.0), 19.5)
        nyq_taper = np.clip((f_nyq - 90.0 - center_f) / 320.0, 0.0, 1.0)

        if h == 1:
            h_env = env * nyq_taper * (amp * weight)
        else:
            filt = 0.42 + 0.58 * np.exp(-dt_pos * bright_decay * (h - 1))
            if swell_depth > 0.0 and swell_rate > 0.0:
                swell = 1.0 + swell_depth * np.sin(math.pi * swell_rate * dt_pos)
                filt = filt * np.clip(swell, 0.4, 1.5)
            h_env = env * filt * nyq_taper * (amp * weight)

        f_lo = max(0.0, float(np.min(center_f)) - 4.5 * sigma)
        f_hi = min(f_nyq, float(np.max(center_f)) + 4.5 * sigma)
        k0 = int(np.searchsorted(freqs_hz, f_lo, side="left"))
        k1 = int(np.searchsorted(freqs_hz, f_hi, side="right"))
        if k1 <= k0:
            continue

        df = freqs_hz[k0:k1, None] - center_f[None, :]
        mag_h = h_env[None, :] * np.exp(-0.5 * (df / sigma) ** 2)
        power[k0:k1, i0:i1] += mag_h * mag_h


def _paint_kick(
    power: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    t_hit: float,
    gain: float,
    rng: np.random.Generator,
) -> None:
    """Paint a warm synthwave kick with downward pitch chirp (136 -> 54 Hz)."""
    i0 = int(np.searchsorted(times_s, t_hit, side="left"))
    i1 = int(np.searchsorted(times_s, t_hit + 0.46, side="right"))
    if i1 <= i0:
        return

    dt = times_s[i0:i1] - t_hit
    dt_pos = np.maximum(dt, 0.0)
    atk = 0.5 * (1.0 - np.cos(math.pi * np.clip(dt_pos / 0.010, 0.0, 1.0)))

    # Pitch sweep from punchy 136 Hz down to warm 54 Hz sub thump
    f_kick = 54.0 + 82.0 * np.exp(-dt_pos / 0.030)

    # Fundamental thump ridge
    env1 = gain * 0.94 * atk * np.exp(-dt_pos / 0.145)
    k1_hi = int(np.searchsorted(freqs_hz, 260.0, side="right"))
    if k1_hi > 0:
        df1 = freqs_hz[:k1_hi, None] - f_kick[None, :]
        m1 = env1[None, :] * np.exp(-0.5 * (df1 / 14.0) ** 2)
        power[:k1_hi, i0:i1] += m1 * m1

    # Warm second harmonic punch
    env2 = gain * 0.22 * atk * np.exp(-dt_pos / 0.058)
    k2_hi = int(np.searchsorted(freqs_hz, 420.0, side="right"))
    if k2_hi > 0:
        df2 = freqs_hz[:k2_hi, None] - (2.0 * f_kick)[None, :]
        m2 = env2[None, :] * np.exp(-0.5 * (df2 / 16.0) ** 2)
        power[:k2_hi, i0:i1] += m2 * m2

    # Soft muted lo-fi beater tap
    k_lo = int(np.searchsorted(freqs_hz, 350.0, side="left"))
    k_hi = int(np.searchsorted(freqs_hz, 2100.0, side="right"))
    if k_hi > k_lo:
        f_sub = freqs_hz[k_lo:k_hi]
        band = np.exp(-0.5 * ((f_sub - 950.0) / 360.0) ** 2)
        env_click = gain * 0.025 * atk * np.exp(-dt_pos / 0.016)
        tex = _smooth_noise_texture(rng, k_hi - k_lo, i1 - i0)
        m_click = band[:, None] * env_click[None, :] * tex
        power[k_lo:k_hi, i0:i1] += m_click * m_click


def _paint_snare_clap(
    power: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    t_hit: float,
    gain: float,
    rng: np.random.Generator,
) -> None:
    """Paint a lo-fi synthwave snare/clap with shell body and filtered noise burst."""
    i0 = int(np.searchsorted(times_s, t_hit, side="left"))
    i1 = int(np.searchsorted(times_s, t_hit + 0.56, side="right"))
    if i1 <= i0:
        return

    dt = times_s[i0:i1] - t_hit
    dt_pos = np.maximum(dt, 0.0)
    atk = 0.5 * (1.0 - np.cos(math.pi * np.clip(dt_pos / 0.010, 0.0, 1.0)))

    # Drum shell resonance (~220 -> 188 Hz) plus warm secondary body mode
    f_body = 188.0 + 34.0 * np.exp(-dt_pos / 0.024)
    env_b1 = gain * 0.34 * atk * np.exp(-dt_pos / 0.068)
    env_b2 = gain * 0.13 * atk * np.exp(-dt_pos / 0.042)

    kb_hi = int(np.searchsorted(freqs_hz, 520.0, side="right"))
    if kb_hi > 0:
        f_b = freqs_hz[:kb_hi]
        m_b1 = env_b1[None, :] * np.exp(-0.5 * ((f_b[:, None] - f_body[None, :]) / 17.5) ** 2)
        m_b2 = env_b2[None, :] * np.exp(-0.5 * ((f_b[:, None] - 338.0) / 19.0) ** 2)
        power[:kb_hi, i0:i1] += m_b1 * m_b1 + m_b2 * m_b2

    # Filtered snare wire + micro-flam clap noise burst + dark reverb tail
    k_lo = int(np.searchsorted(freqs_hz, 450.0, side="left"))
    k_hi = int(np.searchsorted(freqs_hz, 6800.0, side="right"))
    if k_hi > k_lo:
        f_n = freqs_hz[k_lo:k_hi]
        hp = 1.0 / (1.0 + np.exp(-(f_n - 880.0) / 190.0))
        lp = 1.0 / (1.0 + np.exp((f_n - 5200.0) / 620.0))
        presence = 0.80 + 0.30 * np.exp(-0.5 * ((f_n - 2350.0) / 880.0) ** 2)
        band_main = hp * lp * presence

        lp_tail = 1.0 / (1.0 + np.exp((f_n - 3000.0) / 480.0))
        band_tail = hp * lp_tail

        dt2 = np.maximum(dt - 0.014, 0.0)
        atk2 = 0.5 * (1.0 - np.cos(math.pi * np.clip(dt2 / 0.009, 0.0, 1.0)))
        env_snap = gain * 0.056 * atk * np.exp(-dt_pos / 0.085)
        env_flam = gain * 0.030 * (dt >= 0.014) * atk2 * np.exp(-dt2 / 0.072)
        env_tail = gain * 0.015 * atk * np.exp(-dt_pos / 0.190)

        tex1 = _smooth_noise_texture(rng, k_hi - k_lo, i1 - i0)
        tex2 = _smooth_noise_texture(rng, k_hi - k_lo, i1 - i0)

        m_main = band_main[:, None] * (env_snap + env_flam)[None, :] * tex1
        m_tail = band_tail[:, None] * env_tail[None, :] * tex2
        power[k_lo:k_hi, i0:i1] += m_main * m_main + m_tail * m_tail


def _paint_hihat(
    power: np.ndarray,
    freqs_hz: np.ndarray,
    times_s: np.ndarray,
    t_hit: float,
    gain: float,
    decay_s: float,
    rng: np.random.Generator,
) -> None:
    """Paint crisp metallic hi-hat ticks above 4 kHz."""
    i0 = int(np.searchsorted(times_s, t_hit, side="left"))
    i1 = int(np.searchsorted(times_s, t_hit + max(0.24, 6.0 * decay_s), side="right"))
    if i1 <= i0:
        return

    dt_pos = np.maximum(times_s[i0:i1] - t_hit, 0.0)
    atk = 0.5 * (1.0 - np.cos(math.pi * np.clip(dt_pos / 0.008, 0.0, 1.0)))

    k_lo = int(np.searchsorted(freqs_hz, 3800.0, side="left"))
    if k_lo >= len(freqs_hz):
        return

    f_h = freqs_hz[k_lo:]
    hp = 1.0 / (1.0 + np.exp(-(f_h - 4450.0) / 210.0))
    lp = 1.0 / (1.0 + np.exp((f_h - 7650.0) / 190.0))
    metal = (
        0.72
        + 0.28 * np.exp(-0.5 * ((f_h - 4880.0) / 115.0) ** 2)
        + 0.30 * np.exp(-0.5 * ((f_h - 5690.0) / 120.0) ** 2)
        + 0.32 * np.exp(-0.5 * ((f_h - 6430.0) / 125.0) ** 2)
        + 0.26 * np.exp(-0.5 * ((f_h - 7140.0) / 120.0) ** 2)
    )
    band = hp * lp * metal

    env = gain * 0.028 * atk * np.exp(-dt_pos / max(decay_s, 0.012))
    tex = _smooth_noise_texture(rng, len(f_h), i1 - i0)
    m_hat = band[:, None] * env[None, :] * tex
    power[k_lo:, i0:i1] += m_hat * m_hat


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """Paint 'Nocturne in D Minor' (110 BPM, 4/4, lo-fi synthwave) onto a 2D STFT canvas.

    Parameters
    ----------
    freqs_hz : np.ndarray
        1D array of frequency bin centers in Hz, e.g. shape (513,) over 0..8000 Hz.
    times_s : np.ndarray
        1D array of frame timestamps in seconds, e.g. shape (1001,) over 0..8.0 s.

    Returns
    -------
    np.ndarray
        Finite float64 magnitude spectrogram in dB, shape (len(freqs_hz), len(times_s)),
        strictly within [-80.0, 0.0] dB and peak-normalized to 0.0 dB.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    n_freq = len(freqs)
    n_time = len(times)

    power = np.zeros((n_freq, n_time), dtype=np.float64)
    rng = np.random.default_rng(20260419)

    # Tempo grid: 110.0 BPM, 4/4 time, brief 32 ms lead-in for clean initial attack
    bpm = 110.0
    beat = 60.0 / bpm  # 0.54545... s
    t0 = 0.032

    def bt(beat_idx: float) -> float:
        return t0 + beat_idx * beat

    # -------------------------------------------------------------------------
    # 1. RHYTHM GRID & SIDECHAIN CURVES
    # -------------------------------------------------------------------------
    # Kick on beats 1, 3, and syncopated 'a' of 3 in Bars 1-3; resolving beat 1 in Bar 4
    kick_events = [
        (0.00, 1.00),
        (2.00, 0.90),
        (2.75, 0.66),
        (4.00, 0.98),
        (6.00, 0.90),
        (6.75, 0.66),
        (8.00, 0.98),
        (10.00, 0.90),
        (10.75, 0.68),
        (12.00, 0.96),
    ]
    kick_times = [bt(b) for b, _ in kick_events]
    sidechain_bass = _build_sidechain(times, kick_times, depth=0.36, tau=0.11)
    sidechain_pad = _build_sidechain(times, kick_times, depth=0.22, tau=0.12)

    for b_idx, gain in kick_events:
        _paint_kick(power, freqs, times, bt(b_idx), gain=gain, rng=rng)

    # Snare / soft clap on backbeats (beats 2 and 4 across Bars 1-3)
    snare_events = [
        (1.00, 0.92),
        (3.00, 0.96),
        (5.00, 0.92),
        (7.00, 0.96),
        (9.00, 0.94),
        (11.00, 1.00),
    ]
    for b_idx, gain in snare_events:
        _paint_snare_clap(power, freqs, times, bt(b_idx), gain=gain, rng=rng)

    # Crisp hi-hat ticks > 4 kHz with gentle lo-fi swing on off-beats
    for step in range(24):  # Eighth notes across Bars 1-3 (beats 0.0 .. 11.5)
        b_idx = 0.5 * step
        is_offbeat = (step % 2) == 1
        swing_s = 0.010 if is_offbeat else 0.0
        is_semi_open = step in (7, 15, 23)  # 'and' of beat 4 each bar
        if is_semi_open:
            gain = 0.92
            decay_s = 0.072
        elif step % 4 == 0:
            gain = 0.95
            decay_s = 0.028
        elif is_offbeat:
            gain = 0.72
            decay_s = 0.024
        else:
            gain = 0.80
            decay_s = 0.026
        _paint_hihat(
            power,
            freqs,
            times,
            bt(b_idx) + swing_s,
            gain=gain,
            decay_s=decay_s,
            rng=rng,
        )

    # Delicate 16th-note pickup ticks before bar transitions
    for b_idx in (3.75, 7.75, 11.75):
        _paint_hihat(
            power, freqs, times, bt(b_idx), gain=0.52, decay_s=0.020, rng=rng
        )

    # Soft shimmering open hat / ride breath on final resolving downbeat
    _paint_hihat(
        power, freqs, times, bt(12.00), gain=0.62, decay_s=0.19, rng=rng
    )

    # -------------------------------------------------------------------------
    # 2. DEEP SYNTHWAVE BASSLINE (Dm9 -> Bbmaj7 -> Gm7 -> A7 -> Dm9)
    # -------------------------------------------------------------------------
    bass_harmonics_mid = (1.00, 0.70, 0.35, 0.17, 0.075, 0.030)
    bass_harmonics_sub = (1.00, 0.84, 0.42, 0.21, 0.095, 0.040)

    # (start_beat, dur_beats, note, amp, is_sub_octave)
    bass_notes = [
        # Bar 1: Dm9 (D2 -> passing C2)
        (0.00, 2.42, "D2", 0.75, False),
        (2.50, 0.94, "D2", 0.70, False),
        (3.50, 0.46, "C2", 0.66, True),
        # Bar 2: Bbmaj7 (Bb1 -> passing F2 up to G2)
        (4.00, 2.42, "Bb1", 0.76, True),
        (6.50, 0.94, "Bb1", 0.70, True),
        (7.50, 0.46, "F2", 0.66, False),
        # Bar 3: Gm7 -> A7 (G2 -> A2 -> deep A1 dominant drop)
        (8.00, 1.44, "G2", 0.74, False),
        (9.50, 0.46, "G2", 0.68, False),
        (10.00, 1.44, "A2", 0.74, False),
        (11.50, 0.46, "A1", 0.74, True),
        # Bar 4: Dm9 final tonic resolution
        (12.00, 2.15, "D2", 0.76, False),
    ]
    for b_start, b_dur, note, amp, is_sub in bass_notes:
        _paint_harmonic_note(
            power,
            freqs,
            times,
            t_start=bt(b_start),
            dur=b_dur * beat,
            f0_hz=_pitch_hz(note),
            amp=amp,
            harmonics=bass_harmonics_sub if is_sub else bass_harmonics_mid,
            attack=0.022,
            decay=0.22,
            sustain=0.82,
            release=0.14 if b_start >= 12.0 else 0.065,
            sigma_base=12.5,
            sigma_step=0.55,
            bright_decay=0.55,
            sidechain=sidechain_bass,
        )

    # Subtle sub-octave anchor shadow under A2 on Bar 3 beats 10.0-11.5
    _paint_harmonic_note(
        power,
        freqs,
        times,
        t_start=bt(10.00),
        dur=1.44 * beat,
        f0_hz=_pitch_hz("A1"),
        amp=0.38,
        harmonics=(1.00, 0.40),
        attack=0.028,
        decay=0.24,
        sustain=0.82,
        release=0.070,
        sigma_base=12.5,
        sigma_step=0.50,
        sidechain=sidechain_bass,
    )

    # -------------------------------------------------------------------------
    # 3. WARM SUSTAINED MINOR CHORD PAD (Juno-style polysynth)
    # -------------------------------------------------------------------------
    pad_harmonics = (1.00, 0.42, 0.18, 0.080, 0.032)

    # Carefully spaced open voicings (adjacent voices >= 37 Hz apart)
    pad_chords = [
        # Bar 1: Dm9
        (0.00, 3.92, ("F3", "A3", "C4", "E4"), 0.195),
        # Bar 2: Bbmaj7
        (4.00, 3.92, ("F3", "A3", "D4", "F4"), 0.195),
        # Bar 3a: Gm7
        (8.00, 1.94, ("G3", "Bb3", "D4", "F4"), 0.195),
        # Bar 3b: A7sus4 -> A7 (common tones E3, A3, G4 held smoothly across 2 beats)
        (10.00, 1.94, ("E3", "A3", "G4"), 0.195),
        (10.00, 0.96, ("D4",), 0.195),   # 4th suspension
        (11.00, 0.94, ("C#4",), 0.200),  # Resolves to major 3rd (leading tone)
        # Bar 4: Dm9 warm final resolution bloom
        (12.00, 2.15, ("F3", "A3", "C4", "E4"), 0.215),
    ]
    for chord_idx, (b_start, b_dur, notes, base_amp) in enumerate(pad_chords):
        for v_idx, note in enumerate(notes):
            # Subtle vintage analog drift with distinct LFO phase per voice
            phase = 1.3 * chord_idx + 1.9 * v_idx
            rate = 0.38 + 0.07 * (v_idx % 3)
            _paint_harmonic_note(
                power,
                freqs,
                times,
                t_start=bt(b_start),
                dur=b_dur * beat,
                f0_hz=_pitch_hz(note),
                amp=base_amp,
                harmonics=pad_harmonics,
                attack=0.115 if b_dur >= 1.5 else 0.055,
                decay=0.35,
                sustain=0.88,
                release=0.22 if b_start >= 12.0 else 0.11,
                sigma_base=14.8,
                sigma_step=0.60,
                vib_rate=rate,
                vib_depth=0.0017,
                vib_delay=0.0,
                vib_phase=phase,
                bright_decay=0.22,
                swell_rate=0.45,
                swell_depth=0.28,
                sidechain=sidechain_pad,
            )

    # -------------------------------------------------------------------------
    # 4. DELICATE LO-FI RHODES / BELL ARPEGGIO TEXTURE
    # -------------------------------------------------------------------------
    arp_harmonics = (1.00, 0.28, 0.085, 0.025)
    arp_pattern = [
        # Bar 1: Dm9
        (0.0, "D4"), (0.5, "F4"), (1.0, "A4"), (1.5, "E4"),
        (2.0, "F4"), (2.5, "A4"), (3.0, "C4"), (3.5, "E4"),
        # Bar 2: Bbmaj7
        (4.0, "Bb3"), (4.5, "D4"), (5.0, "F4"), (5.5, "A4"),
        (6.0, "F4"), (6.5, "D4"), (7.0, "C4"), (7.5, "F4"),
        # Bar 3: Gm7 -> A7sus4 -> A7
        (8.0, "G3"), (8.5, "Bb3"), (9.0, "D4"), (9.5, "F4"),
        (10.0, "A3"), (10.5, "D4"), (11.0, "C#4"), (11.5, "G4"),
    ]
    for idx, (b_start, note) in enumerate(arp_pattern):
        accent = 1.08 if (idx % 2 == 0) else 0.88
        _paint_harmonic_note(
            power,
            freqs,
            times,
            t_start=bt(b_start),
            dur=0.24 * beat,
            f0_hz=_pitch_hz(note),
            amp=0.105 * accent,
            harmonics=arp_harmonics,
            attack=0.015,
            decay=0.11,
            sustain=0.35,
            release=0.14,
            sigma_base=13.2,
            sigma_step=0.50,
            bright_decay=1.4,
        )

    # Final Bar 4 ascending nocturnal chime roll beneath the sustained tonic melody
    coda_chimes = [
        (12.25, "D4", 0.135),
        (12.50, "F4", 0.145),
        (12.75, "A4", 0.155),
        (13.00, "E5", 0.140),
    ]
    for b_start, note, amp in coda_chimes:
        _paint_harmonic_note(
            power,
            freqs,
            times,
            t_start=bt(b_start),
            dur=0.65 * beat,
            f0_hz=_pitch_hz(note),
            amp=amp,
            harmonics=(1.00, 0.30, 0.10, 0.03),
            attack=0.018,
            decay=0.24,
            sustain=0.45,
            release=0.28,
            sigma_base=13.4,
            sigma_step=0.55,
            bright_decay=1.1,
        )

    # -------------------------------------------------------------------------
    # 5. EXPRESSIVE TWO-PHRASE LEAD MELODY (with vibrato, portamento & tape echo)
    # -------------------------------------------------------------------------
    lead_harmonics = (1.00, 0.56, 0.33, 0.175, 0.095, 0.050, 0.025, 0.012)
    echo1_harmonics = (1.00, 0.36, 0.14, 0.045)
    echo2_harmonics = (1.00, 0.22, 0.06)

    # (start_beat, dur_beats, note, amp, glide_from, vib_depth, vib_delay, echo_mode)
    # echo_mode: 0 = none, 1 = single dotted-8th echo, 2 = two tape-delay taps
    melody_notes = [
        # --- Phrase 1 (Antecedent: Dm9 -> Bbmaj7) ---
        (0.50, 0.46, "A4", 0.68, None, 0.0020, 0.14, 0),
        (1.00, 1.44, "D5", 0.85, "A4", 0.0056, 0.16, 2),
        (2.50, 0.46, "E5", 0.78, None, 0.0025, 0.14, 0),
        (3.00, 0.46, "F5", 0.86, "E5", 0.0038, 0.12, 0),
        (3.50, 0.46, "E5", 0.76, None, 0.0022, 0.14, 0),
        (4.00, 1.44, "D5", 0.84, "E5", 0.0058, 0.16, 2),
        (5.50, 0.46, "C5", 0.74, None, 0.0025, 0.14, 0),
        (6.00, 1.54, "A4", 0.80, "C5", 0.0060, 0.17, 1),
        # --- Phrase 2 (Consequent: Gm7 -> A7 -> Dm9) ---
        (8.00, 0.46, "Bb4", 0.76, None, 0.0025, 0.14, 0),
        (8.50, 0.46, "D5", 0.82, "Bb4", 0.0030, 0.14, 0),
        (9.00, 0.94, "G5", 0.88, "D5", 0.0062, 0.12, 1),
        (10.00, 0.46, "F5", 0.82, None, 0.0030, 0.12, 0),
        (10.50, 0.94, "E5", 0.80, "F5", 0.0055, 0.14, 0),
        (11.50, 0.46, "C#5", 0.76, None, 0.0025, 0.12, 0),
        (12.00, 2.02, "D5", 0.86, "C#5", 0.0062, 0.19, 1),
    ]

    for idx, (
        b_start,
        b_dur,
        note,
        amp,
        glide_note,
        vib_depth,
        vib_delay,
        echo_mode,
    ) in enumerate(melody_notes):
        f0 = _pitch_hz(note)
        f_glide = _pitch_hz(glide_note) if glide_note is not None else 0.0
        is_final = b_start >= 12.0
        _paint_harmonic_note(
            power,
            freqs,
            times,
            t_start=bt(b_start),
            dur=b_dur * beat,
            f0_hz=f0,
            amp=amp,
            harmonics=lead_harmonics,
            attack=0.026 if b_dur >= 0.9 else 0.020,
            decay=0.22,
            sustain=0.80,
            release=0.24 if is_final else 0.095,
            sigma_base=13.0,
            sigma_step=0.52,
            vib_rate=4.8 if is_final else 5.25,
            vib_depth=vib_depth,
            vib_delay=vib_delay,
            vib_phase=0.6 * idx,
            glide_from_hz=f_glide,
            glide_tau=0.022,
            bright_decay=0.45,
        )

        # Painted dotted-eighth tape delay echoes for synthwave depth
        if echo_mode >= 1:
            t_echo1 = bt(b_start + 0.75)
            dur_echo1 = min(b_dur * 0.72, 0.90) * beat
            _paint_harmonic_note(
                power,
                freqs,
                times,
                t_start=t_echo1,
                dur=dur_echo1,
                f0_hz=f0,
                amp=amp * 0.17,
                harmonics=echo1_harmonics,
                attack=0.032,
                decay=0.24,
                sustain=0.72,
                release=0.18,
                sigma_base=14.6,
                sigma_step=0.65,
                vib_rate=5.1,
                vib_depth=vib_depth * 0.85,
                vib_delay=0.14,
                vib_phase=0.6 * idx + 1.0,
                bright_decay=0.70,
            )
        if echo_mode >= 2:
            t_echo2 = bt(b_start + 1.50)
            dur_echo2 = min(b_dur * 0.55, 0.70) * beat
            _paint_harmonic_note(
                power,
                freqs,
                times,
                t_start=t_echo2,
                dur=dur_echo2,
                f0_hz=f0,
                amp=amp * 0.075,
                harmonics=echo2_harmonics,
                attack=0.038,
                decay=0.26,
                sustain=0.68,
                release=0.20,
                sigma_base=15.6,
                sigma_step=0.70,
                vib_rate=5.0,
                vib_depth=vib_depth * 0.75,
                vib_delay=0.14,
                vib_phase=0.6 * idx + 2.0,
                bright_decay=0.90,
            )

    # -------------------------------------------------------------------------
    # 6. SPECTRAL BOUNDARY CONDITIONING, MASTER FADE & dB NORMALIZATION
    # -------------------------------------------------------------------------
    # Suppress DC / sub-20 Hz rumble and gently taper near Nyquist
    f_nyq = float(freqs[-1]) if n_freq > 0 else 8000.0
    dc_taper = np.clip((freqs - 12.0) / 22.0, 0.0, 1.0) ** 2
    nyq_taper = 0.25 + 0.75 * np.clip((f_nyq - freqs) / 300.0, 0.0, 1.0)
    spec_taper = dc_taper * nyq_taper
    power *= (spec_taper * spec_taper)[:, None]

    # Smooth micro fade-in at start and nocturnal fade-out into silence by 8.0 s
    t_total = float(times[-1]) if n_time > 0 else 8.0
    fade_in = 0.5 * (1.0 - np.cos(math.pi * np.clip(times / 0.016, 0.0, 1.0)))
    fade_start = max(0.0, min(7.42, t_total - 0.55))
    fade_end = max(fade_start + 0.05, min(7.98, t_total))
    fade_out_x = np.clip((times - fade_start) / (fade_end - fade_start), 0.0, 1.0)
    fade_out = 0.5 * (1.0 + np.cos(math.pi * fade_out_x))
    master_env = fade_in * fade_out
    power *= (master_env * master_env)[None, :]

    # Whisper-quiet warm lo-fi room/tape floor (~ -75 dB) for natural acoustics
    floor_shape = (0.35 + 0.65 * np.exp(-freqs / 3200.0)) * dc_taper
    floor_tex = _smooth_noise_texture(rng, n_freq, n_time)
    floor_mag = 1.6e-4 * floor_shape[:, None] * floor_tex
    power += floor_mag * floor_mag

    mag = np.sqrt(np.maximum(power, 0.0))
    peak = float(np.max(mag))
    if peak > 0.0:
        mag = mag / peak

    spec_db = 20.0 * np.log10(np.maximum(mag, 1e-4))
    spec_db = np.clip(spec_db, -80.0, 0.0).astype(np.float64)
    return spec_db
