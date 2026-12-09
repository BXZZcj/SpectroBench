import numpy as np
import math


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    'Nocturne in D Minor' (~110 BPM, 4/4, lo-fi synthwave / ambient electronic).
    Painted directly onto the 2D (F, T) STFT magnitude spectrogram.
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    F, T = freqs.shape[0], times.shape[0]
    spec = np.zeros((F, T), dtype=np.float64)

    rng = np.random.default_rng(2026)
    beat = 60.0 / 110.0  # ~0.5455 s per quarter note

    def add_harmonic_note(
        t0: float,
        t1: float,
        f0: float,
        amp: float,
        harmonics: list[float],
        sigma_hz: float = 16.0,
        attack: float = 0.04,
        release: float = 0.12,
        vib_rate: float = 0.0,
        vib_depth: float = 0.0,
        f_end: float | None = None,
    ) -> None:
        mask = (times >= t0) & (times <= t1)
        if not np.any(mask):
            return
        t_seg = times[mask]
        dur = max(t1 - t0, 1e-6)

        # Smooth ADSR-like temporal envelope
        env = np.ones_like(t_seg)
        if attack > 0.0:
            env *= np.clip((t_seg - t0) / attack, 0.0, 1.0)
        if release > 0.0:
            env *= np.clip((t1 - t_seg) / release, 0.0, 1.0)
        # Gentle organic decay across sustained notes
        env *= np.exp(-0.22 * (t_seg - t0) / dur)

        # Pitch contour (optional glide + delayed vibrato)
        if f_end is not None:
            glide = np.clip((t_seg - t0) / min(0.09, dur * 0.4), 0.0, 1.0)
            f_base = f0 + (f_end - f0) * (1.0 - (1.0 - glide) ** 2)
        else:
            f_base = np.full_like(t_seg, f0)

        if vib_rate > 0.0 and vib_depth > 0.0:
            vib_env = np.clip((t_seg - t0 - 0.14) / 0.20, 0.0, 1.0)
            f_contour = f_base * (
                1.0 + vib_depth * vib_env * np.sin(2.0 * math.pi * vib_rate * (t_seg - t0))
            )
        else:
            f_contour = f_base

        # Paint each harmonic partial as a narrow Gaussian ridge in frequency
        block = np.zeros((F, t_seg.shape[0]), dtype=np.float64)
        for h_idx, h_weight in enumerate(harmonics, start=1):
            if h_weight <= 0.0:
                continue
            f_h = f_contour * h_idx
            if np.min(f_h) > freqs[-1] + 3.0 * sigma_hz:
                break
            gauss_f = np.exp(-0.5 * ((freqs[:, None] - f_h[None, :]) / sigma_hz) ** 2)
            block += (amp * h_weight) * gauss_f * env[None, :]

        spec[:, mask] += block

    # =========================================================================
    # LAYER 1: Deep Synthwave Bassline & Warm Sustained Minor Pad
    # Progression: Dm9 (beats 0-4) -> Bbmaj7 (4-8) -> Gm7 (8-12) -> A7 (12-14.66)
    # =========================================================================
    chords = [
        (0.0 * beat, 4.0 * beat, 73.42, [293.66, 349.23, 440.00, 659.25]),   # Dm9
        (4.0 * beat, 8.0 * beat, 58.27, [233.08, 293.66, 349.23, 440.00]),   # Bbmaj7
        (8.0 * beat, 12.0 * beat, 98.00, [196.00, 233.08, 293.66, 349.23]),  # Gm7
        (12.0 * beat, 8.00, 110.00, [220.00, 277.18, 329.63, 392.00]),       # A7
    ]

    # Warm analog pad chords (soft attack, wide gentle tail)
    for t_start, t_end, _, pad_notes in chords:
        rel = 0.65 if t_end >= 7.9 else 0.30
        for note_f in pad_notes:
            add_harmonic_note(
                t_start,
                t_end,
                note_f,
                amp=0.14,
                harmonics=[1.0, 0.30, 0.08],
                sigma_hz=18.5,
                attack=0.28,
                release=rel,
            )

    # Pulsing eighth-note lo-fi bassline with gentle sidechain ducking on beats
    bass_harmonics = [1.0, 0.62, 0.25, 0.08]
    for t_start, t_end, bass_f, _ in chords:
        step = 0.5 * beat
        n_steps = int((t_end - t_start) / step)
        for s in range(n_steps):
            b0 = t_start + s * step
            b1 = min(b0 + step * 0.92, t_end)
            if b1 - b0 < 0.08:
                continue
            # Slightly softer on downbeats to leave room for the kick thump
            is_downbeat = (s % 2 == 0)
            vel = 0.34 if is_downbeat else 0.44
            att = 0.065 if is_downbeat else 0.025
            add_harmonic_note(
                b0,
                b1,
                bass_f,
                amp=vel,
                harmonics=bass_harmonics,
                sigma_hz=15.0,
                attack=att,
                release=0.08,
            )

    # =========================================================================
    # LAYER 2: Expressive Original Lead Melody (Two 4-second phrases)
    # Warm analog lead with gentle portamento, vibrato, and rich overtones
    # =========================================================================
    lead_harmonics = [1.0, 0.48, 0.24, 0.11, 0.04]
    melody = [
        # Phrase 1 (0.0 - 4.0 s): Reflective ascent and cadence over Dm9 -> Bbmaj7
        (0.15, 1.05, 440.00, 0.52, None, 5.2, 0.007),     # A4
        (1.05, 1.55, 523.25, 0.56, 440.00, 0.0, 0.0),     # C5 (glide from A4)
        (1.55, 2.15, 466.16, 0.50, None, 5.0, 0.006),     # Bb4
        (2.18, 3.25, 440.00, 0.54, None, 5.3, 0.008),     # A4 (maj7 color)
        (3.25, 3.92, 349.23, 0.46, None, 4.8, 0.005),     # F4
        # Phrase 2 (4.0 - 8.0 s): Soaring peak on D5 and tender resolution on A4
        (4.10, 4.65, 392.00, 0.50, None, 0.0, 0.0),       # G4
        (4.65, 5.15, 466.16, 0.54, 392.00, 0.0, 0.0),     # Bb4
        (5.15, 6.00, 587.33, 0.62, 523.25, 5.4, 0.009),   # D5 (climax)
        (6.00, 6.55, 523.25, 0.52, None, 0.0, 0.0),       # C5
        (6.55, 7.90, 440.00, 0.54, None, 5.1, 0.008),     # A4 (resolving fade)
    ]

    for t0, t1, f_note, amp, f_prev, v_rate, v_depth in melody:
        f_start = f_prev if f_prev is not None else f_note
        f_target = f_note if f_prev is not None else None
        rel = 0.55 if t1 >= 7.8 else 0.14
        add_harmonic_note(
            t0,
            t1,
            f_start,
            amp=amp,
            harmonics=lead_harmonics,
            sigma_hz=15.5,
            attack=0.045,
            release=rel,
            vib_rate=v_rate,
            vib_depth=v_depth,
            f_end=f_target,
        )

    # =========================================================================
    # LAYER 3: Rhythmic Texture (Kick thump, lo-fi snare burst, crisp hi-hats)
    # =========================================================================
    def add_kick(t_hit: float, amp: float = 0.82) -> None:
        mask = (times >= t_hit) & (times <= t_hit + 0.22)
        if not np.any(mask):
            return
        dt = times[mask] - t_hit
        f_sweep = 52.0 + 88.0 * np.exp(-dt / 0.032)
        env = np.clip(dt / 0.008, 0.0, 1.0) * np.exp(-dt / 0.068)
        gauss_f = np.exp(-0.5 * ((freqs[:, None] - f_sweep[None, :]) / 18.0) ** 2)
        spec[:, mask] += amp * gauss_f * env[None, :]

    def add_snare(t_hit: float, amp: float = 0.42) -> None:
        mask = (times >= t_hit) & (times <= t_hit + 0.20)
        if not np.any(mask):
            return
        dt = times[mask] - t_hit
        # Low-mid snare body thump (~195 Hz)
        body_env = np.clip(dt / 0.006, 0.0, 1.0) * np.exp(-dt / 0.045)
        body_f = np.exp(-0.5 * ((freqs[:, None] - 195.0) / 22.0) ** 2)
        spec[:, mask] += (amp * 0.70) * body_f * body_env[None, :]
        # Band-shaped noise burst (1.1 - 5.2 kHz)
        noise_band = np.exp(-0.5 * ((freqs - 2700.0) / 1150.0) ** 2)
        noise_tex = 0.65 + 0.35 * rng.random((F, dt.shape[0]))
        noise_env = np.clip(dt / 0.006, 0.0, 1.0) * np.exp(-dt / 0.075)
        spec[:, mask] += (amp * 0.48) * noise_band[:, None] * noise_tex * noise_env[None, :]

    def add_hihat(t_hit: float, amp: float = 0.16, open_hat: bool = False) -> None:
        dur = 0.16 if open_hat else 0.065
        decay = 0.055 if open_hat else 0.022
        mask = (times >= t_hit) & (times <= t_hit + dur)
        if not np.any(mask):
            return
        dt = times[mask] - t_hit
        # Crisp high-frequency ticks above 4 kHz
        hat_band = (
            np.exp(-0.5 * ((freqs - 5600.0) / 950.0) ** 2)
            + 0.7 * np.exp(-0.5 * ((freqs - 7200.0) / 700.0) ** 2)
        )
        hat_tex = 0.55 + 0.45 * rng.random((F, dt.shape[0]))
        env = np.clip(dt / 0.004, 0.0, 1.0) * np.exp(-dt / decay)
        spec[:, mask] += amp * hat_band[:, None] * hat_tex * env[None, :]

    # Kick on beats 0, 2, 4, 6, ... plus syncopated lo-fi ghost kicks
    for b in range(14):
        t_b = b * beat
        if b % 2 == 0:
            add_kick(t_b, amp=0.84)
        else:
            add_snare(t_b, amp=0.44)
        if b in (2, 6, 10):
            add_kick(t_b + 0.75 * beat, amp=0.55)

    # Eighth-note hi-hats with subtle groove accents and open hat before bar 3
    for idx in range(28):
        t_h = idx * 0.5 * beat
        if t_h > 7.6:
            break
        is_open = idx in (15, 27)
        hat_amp = 0.20 if (idx % 2 == 0) else 0.12
        add_hihat(t_h, amp=hat_amp, open_hat=is_open)

    # Convert linear magnitude to dB within [-80.0, 0.0], peak-normalized near 0.0 dB
    peak = float(np.max(spec))
    if peak <= 1e-12 or not math.isfinite(peak):
        return np.full((F, T), -80.0, dtype=np.float64)

    spec_db = 20.0 * np.log10(np.maximum(spec, peak * 1e-4) / peak)
    return np.clip(spec_db, -80.0, 0.0).astype(np.float64)
