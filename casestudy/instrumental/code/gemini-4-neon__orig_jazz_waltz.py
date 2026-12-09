import numpy as np
import math


def _midi_to_hz(midi: float) -> float:
    """Convert MIDI note number to frequency in Hz (A4 = 440 Hz)."""
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _smooth_2d_separable(arr: np.ndarray) -> np.ndarray:
    """Apply lightweight STFT-consistent 2D smoothing (3-bin freq, 5-frame time)."""
    p0 = np.pad(arr, ((1, 1), (0, 0)), mode="edge")
    s0 = 0.20 * p0[:-2, :] + 0.60 * p0[1:-1, :] + 0.20 * p0[2:, :]
    p1 = np.pad(s0, ((0, 0), (2, 2)), mode="edge")
    s1 = (
        0.10 * p1[:, :-4]
        + 0.20 * p1[:, 1:-3]
        + 0.40 * p1[:, 2:-2]
        + 0.20 * p1[:, 3:-1]
        + 0.10 * p1[:, 4:]
    )
    return s1


def _note_envelope(
    t_rel: np.ndarray,
    dur: float,
    t_att: float,
    tau_dec: float,
    tau_rel: float,
) -> np.ndarray:
    """Compute smooth C1 attack, natural exponential decay, and post-note release."""
    att_phase = np.clip(t_rel / max(t_att, 1e-4), 0.0, 1.0)
    att = 0.5 * (1.0 - np.cos(math.pi * att_phase))
    dec = np.exp(-np.maximum(0.0, t_rel - 0.4 * t_att) / max(tau_dec, 1e-4))
    rel = np.exp(-np.maximum(0.0, t_rel - dur) / max(tau_rel, 1e-4))
    return att * dec * rel


def _paint_partial(
    power: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    t_start: float,
    t_end: float,
    f_curve_fn,
    amp_curve_fn,
    sigma_hz: float,
) -> None:
    """Paint a single harmonic partial's power directly onto the 2D (F, T) canvas."""
    n_f = freqs.shape[0]
    n_t = times.shape[0]
    ti0 = int(np.searchsorted(times, t_start, side="left"))
    ti1 = int(np.searchsorted(times, t_end, side="right"))
    if ti0 >= n_t or ti1 <= ti0:
        return
    ti0 = max(0, ti0)
    ti1 = min(n_t, ti1)

    t_seg = times[ti0:ti1]
    t_rel = t_seg - t_start
    f_seg = f_curve_fn(t_rel)
    a_seg = amp_curve_fn(t_seg, t_rel)

    f_min = float(np.min(f_seg)) - 5.5 * sigma_hz
    f_max = float(np.max(f_seg)) + 5.5 * sigma_hz
    if f_min >= float(freqs[-1]) or f_max <= float(freqs[0]):
        return

    fi0 = max(0, int(np.searchsorted(freqs, f_min, side="left")) - 1)
    fi1 = min(n_f, int(np.searchsorted(freqs, f_max, side="right")) + 1)
    if fi1 <= fi0:
        return

    f_slice = freqs[fi0:fi1, None]
    diff = (f_slice - f_seg[None, :]) / sigma_hz
    mag_patch = a_seg[None, :] * np.exp(-0.5 * diff * diff)
    power[fi0:fi1, ti0:ti1] += mag_patch * mag_patch


def _paint_upright_bass(
    power: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    beat_time,
) -> None:
    """Layer 1: Acoustic walking upright bassline on beats 1-2-3 in 65-220 Hz."""
    # (bar, beat, midi, dur, amp)
    # All fundamentals lie cleanly in C2 (65.41 Hz) .. E3 (164.81 Hz)
    bass_notes = [
        # Bar 1: Am9  (A2 -> G2 -> E2)
        (1, 1.0, 45, 0.42, 1.05),
        (1, 2.0, 43, 0.41, 0.86),
        (1, 3.0, 40, 0.41, 0.90),
        # Bar 2: Dm9  (D2 -> F2 -> F#2 chromatic walk into G2)
        (2, 1.0, 38, 0.42, 1.04),
        (2, 2.0, 41, 0.41, 0.86),
        (2, 3.0, 42, 0.41, 0.90),
        # Bar 3: G13  (G2 -> F2 -> D2 approach into C2)
        (3, 1.0, 43, 0.42, 1.05),
        (3, 2.0, 41, 0.41, 0.86),
        (3, 3.0, 38, 0.41, 0.90),
        # Bar 4: Cmaj9 (C2 -> G2 -> A2 walk into B2)
        (4, 1.0, 36, 0.42, 1.04),
        (4, 2.0, 43, 0.41, 0.88),
        (4, 3.0, 45, 0.41, 0.90),
        # Bar 5: Bm7b5 -> E7#9 (B2 -> F2 b5 -> E2 dominant root)
        (5, 1.0, 47, 0.42, 1.02),
        (5, 2.0, 41, 0.41, 0.88),
        (5, 3.0, 40, 0.42, 0.96),
        # Bar 6: Am9 final cadence (A2 -> E3 soft -> A2 gentle close)
        (6, 1.0, 45, 0.52, 1.04),
        (6, 2.0, 52, 0.38, 0.72),
        (6, 3.0, 45, 0.24, 0.62),
    ]

    # Harmonic weights and decay scaling for warm wooden pizzicato double bass
    harm_specs = [
        (1, 1.00, 1.00, 13.5),
        (2, 0.72, 0.72, 13.5),
        (3, 0.36, 0.42, 14.2),
        (4, 0.16, 0.26, 14.5),
        (5, 0.07, 0.17, 15.0),
        (6, 0.03, 0.12, 15.5),
    ]

    n_f = freqs.shape[0]
    n_t = times.shape[0]

    for bar, beat, midi, dur, amp in bass_notes:
        t_start = beat_time(bar, beat)
        f0 = _midi_to_hz(midi)
        tau_base = max(0.36, dur * 0.92)
        tau_rel = 0.085

        for h, h_weight, tau_scale, sigma_hz in harm_specs:
            f_h = f0 * h
            if f_h > 2800.0:
                continue
            # Wooden Helmholtz body resonance boost around 115-165 Hz
            body_boost = 1.0 + 0.28 * math.exp(-0.5 * ((f_h - 135.0) / 55.0) ** 2)
            # Slightly attenuate sub-75 Hz fundamental relative to 2nd harmonic
            low_taper = 0.92 if f_h < 78.0 else 1.0
            part_amp = amp * h_weight * body_boost * low_taper
            tau_dec = tau_base * tau_scale
            t_att = 0.018 if h <= 2 else 0.012
            t_end = t_start + dur + 5.5 * tau_rel

            def make_f_curve(freq_center: float):
                def _f_fn(t_rel: np.ndarray) -> np.ndarray:
                    # Subtle string-tension pluck deflection settling in ~30 ms
                    return freq_center * (1.0 + 0.0045 * np.exp(-t_rel / 0.028))
                return _f_fn

            def make_a_curve(a0: float, d0: float, ta: float, td: float, tr: float):
                def _a_fn(t_abs: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
                    return a0 * _note_envelope(t_rel, d0, ta, td, tr)
                return _a_fn

            _paint_partial(
                power,
                freqs,
                times,
                t_start,
                t_end,
                make_f_curve(f_h),
                make_a_curve(part_amp, dur, t_att, tau_dec, tau_rel),
                sigma_hz,
            )

        # Tactile finger-on-fingerboard woody pluck transient (~28 ms, 220-850 Hz)
        ti0 = max(0, int(np.searchsorted(times, t_start, side="left")))
        ti1 = min(n_t, int(np.searchsorted(times, t_start + 0.055, side="right")))
        if ti1 > ti0:
            t_rel = times[ti0:ti1] - t_start
            env_pluck = _note_envelope(t_rel, 0.014, 0.008, 0.018, 0.014)
            fi0 = max(0, int(np.searchsorted(freqs, 140.0, side="left")))
            fi1 = min(n_f, int(np.searchsorted(freqs, 1100.0, side="right")))
            if fi1 > fi0:
                f_slice = freqs[fi0:fi1]
                f_profile = np.exp(-0.5 * ((f_slice - 420.0) / 190.0) ** 2)
                pluck_mag = (0.042 * amp) * f_profile[:, None] * env_pluck[None, :]
                power[fi0:fi1, ti0:ti1] += pluck_mag * pluck_mag


def _paint_rhodes_chords(
    power: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    beat_time,
) -> None:
    """Layer 2: Warm Rhodes jazz 7th/9th/13th chord voicings with soft bell overtones."""
    # Spread Bill Evans-style voicings (every chord tone >= 45 Hz apart, zero bin mud)
    # (bar, beat, midi_list, dur, amp, roll_step_s)
    chords = [
        # Bar 1: Am9 (G3, C4, E4, B4)
        (1, 1.00, [55, 60, 64, 71], 0.82, 0.52, 0.012),
        (1, 3.00, [55, 60, 64, 71], 0.36, 0.34, 0.005),
        # Bar 2: Dm9 (F3, C4, E4, A4) with syncopated waltz push on swing & of 2
        (2, 1.00, [53, 60, 64, 69], 0.68, 0.52, 0.009),
        (2, 2.65, [53, 60, 64, 69], 0.50, 0.38, 0.005),
        # Bar 3: G13 (F3, B3, E4, A4) -> G13b9 color (Ab4) on beat 3
        (3, 1.00, [53, 59, 64, 69], 0.80, 0.53, 0.010),
        (3, 3.00, [53, 59, 64, 68], 0.36, 0.35, 0.005),
        # Bar 4: Cmaj9 (E3, B3, D4, G4)
        (4, 1.00, [52, 59, 62, 67], 0.68, 0.54, 0.012),
        (4, 2.65, [52, 59, 62, 67], 0.50, 0.37, 0.005),
        # Bar 5: Bm7b5 (F3, A3, D4, F4) -> E7#9 (G#3, D4, G4, B4)
        (5, 1.00, [53, 57, 62, 65], 0.76, 0.50, 0.008),
        (5, 3.00, [56, 62, 67, 71], 0.40, 0.52, 0.007),
        # Bar 6: Am9 lush rolled closing chord blooming into midnight
        (6, 1.00, [55, 60, 64, 71], 1.18, 0.54, 0.015),
    ]

    # Classic Mark I Rhodes harmonic profile: warm sine-like fundamental + soft bell harmonics
    # (ratio, rel_amp, tau_dec_s, sigma_hz, is_bell)
    rhodes_partials = [
        (1.00, 1.000, 1.15, 13.8, False),
        (2.00, 0.330, 0.55, 13.8, False),
        (3.00, 0.145, 0.22, 14.5, False),
        (4.00, 0.062, 0.11, 15.0, False),
        (5.00, 0.028, 0.07, 15.5, False),
        # Signature slightly inharmonic clamped-free tine bell overtone (~6.27x)
        (6.27, 0.044, 0.065, 16.5, True),
    ]

    tremolo_hz = 4.4

    for bar, beat, midi_list, dur, chord_amp, roll_step in chords:
        t_base = beat_time(bar, beat)
        for idx, midi in enumerate(midi_list):
            t_start = t_base + idx * roll_step
            f0 = _midi_to_hz(midi)
            # Subtle voicing balance: gently emphasize inner guide tones & top voice
            voice_scale = 0.94 if idx == 0 else (1.03 if idx == len(midi_list) - 1 else 1.0)
            tau_rel = 0.14 if bar == 6 else 0.11

            for ratio, h_weight, tau_base, sigma_hz, is_bell in rhodes_partials:
                f_p = f0 * ratio
                if f_p > 5200.0:
                    continue
                part_amp = chord_amp * voice_scale * h_weight
                tau_dec = min(tau_base, dur * 1.35) if not is_bell else tau_base
                t_att = 0.010 if is_bell else 0.020
                t_end = t_start + dur + 6.0 * tau_rel

                def make_f_curve(freq_center: float):
                    def _f_fn(t_rel: np.ndarray) -> np.ndarray:
                        return np.full_like(t_rel, freq_center)
                    return _f_fn

                def make_a_curve(
                    a0: float,
                    d0: float,
                    ta: float,
                    td: float,
                    tr: float,
                    bell_flag: bool,
                ):
                    def _a_fn(t_abs: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
                        env = _note_envelope(t_rel, d0, ta, td, tr)
                        if not bell_flag:
                            # Classic warm suitcase Rhodes tremolo blooming gently after onset
                            trem_ramp = 1.0 - np.exp(-np.maximum(0.0, t_rel - 0.08) / 0.18)
                            trem = 1.0 + 0.10 * trem_ramp * np.sin(
                                2.0 * math.pi * tremolo_hz * t_abs
                            )
                            env = env * trem
                        return a0 * env
                    return _a_fn

                _paint_partial(
                    power,
                    freqs,
                    times,
                    t_start,
                    t_end,
                    make_f_curve(f_p),
                    make_a_curve(part_amp, dur, t_att, tau_dec, tau_rel, is_bell),
                    sigma_hz,
                )


def _paint_melody(
    power: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    beat_time,
) -> None:
    """Layer 3: Syncopated original jazz waltz melody with bluesy passing tones."""
    # (bar, beat, midi, dur, amp, scoop_cents, vib_depth)
    # Sits clearly above Rhodes chords in C5 (523 Hz) .. D6 (1175 Hz)
    melody_notes = [
        # Bar 1 (Am9): Sultry rising syncopated motif
        (1, 1.65, 76, 0.14, 0.78, 0.0, 0.0000),    # E5 pickup
        (1, 2.00, 79, 0.25, 0.88, 0.0, 0.0000),    # G5
        (1, 2.65, 83, 0.40, 1.06, -35.0, 0.0040),  # B5 soaring 9th
        (1, 3.65, 81, 0.14, 0.84, 0.0, 0.0000),    # A5 anticipation
        # Bar 2 (Dm9): Bluesy descending answer with flat-5 blue passing tone (Eb5)
        (2, 1.00, 77, 0.39, 0.98, 0.0, 0.0035),    # F5 minor 3rd
        (2, 2.00, 76, 0.25, 0.86, 0.0, 0.0000),    # E5 9th
        (2, 2.65, 75, 0.14, 0.88, -45.0, 0.0000),  # Eb5 blues b5 scoop
        (2, 3.00, 74, 0.25, 0.90, 0.0, 0.0000),    # D5
        (2, 3.65, 72, 0.14, 0.80, 0.0, 0.0000),    # C5
        # Bar 3 (G13): Expressive blues scoop into 13th + chromatic F#5 passing tone
        (3, 1.00, 76, 0.60, 1.04, -55.0, 0.0045),  # E5 glowing 13th (scooped)
        (3, 2.65, 78, 0.14, 0.80, 0.0, 0.0000),    # F#5 chromatic passing tone
        (3, 3.00, 81, 0.25, 0.94, 0.0, 0.0000),    # A5 9th
        (3, 3.65, 79, 0.14, 0.86, 0.0, 0.0000),    # G5 anticipation
        # Bar 4 (Cmaj9): Radiant lyrical peak on D6
        (4, 1.00, 83, 0.25, 0.96, 0.0, 0.0000),    # B5 major 7th
        (4, 1.65, 86, 0.52, 1.08, -30.0, 0.0048),  # D6 lyrical climax (9th)
        (4, 3.00, 84, 0.25, 0.92, 0.0, 0.0000),    # C6
        (4, 3.65, 83, 0.14, 0.86, 0.0, 0.0000),    # B5
        # Bar 5 (Bm7b5 -> E7#9): Smoky dark blues turnaround (#9 -> b9)
        (5, 1.00, 81, 0.25, 0.96, 0.0, 0.0000),    # A5 b7 of Bm7b5
        (5, 1.65, 77, 0.38, 0.94, 0.0, 0.0038),    # F5 haunting b5
        (5, 2.65, 79, 0.25, 1.04, -50.0, 0.0000),  # G5 stinging #9 blues cry
        (5, 3.30, 77, 0.26, 0.88, 0.0, 0.0000),    # F5 b9 turnaround step
        # Bar 6 (Am9): Tender midnight resolution
        (6, 1.00, 76, 0.25, 0.92, 0.0, 0.0000),    # E5 warm 5th
        (6, 1.65, 81, 0.78, 1.02, -25.0, 0.0045),  # A5 final luminous sigh
    ]

    # Singing warm Rhodes/vibraphone bell-lead overtone recipe
    # (ratio, rel_amp, tau_scale, sigma_hz, is_bell)
    lead_partials = [
        (1.00, 1.000, 1.05, 14.0, False),
        (2.00, 0.420, 0.72, 14.2, False),
        (3.00, 0.215, 0.48, 15.0, False),
        (4.00, 0.105, 0.32, 15.5, False),
        (5.00, 0.052, 0.22, 16.2, False),
        (6.00, 0.024, 0.16, 16.8, False),
        # Soft glassy bell mallet shimmer on attack
        (3.93, 0.048, 0.12, 16.0, True),
    ]

    vib_hz = 5.3

    for bar, beat, midi, dur, amp, scoop_cents, vib_depth in melody_notes:
        t_start = beat_time(bar, beat)
        f0 = _midi_to_hz(midi)
        scoop_ratio = (2.0 ** (scoop_cents / 1200.0)) - 1.0
        tau_rel = 0.14 if (bar == 6 and beat > 1.5) else 0.075

        for ratio, h_weight, tau_scale, sigma_hz, is_bell in lead_partials:
            f_p = f0 * ratio
            if f_p > 7100.0:
                continue
            part_amp = amp * h_weight
            tau_dec = 0.055 if is_bell else max(0.14, dur * tau_scale)
            t_att = 0.010 if is_bell else 0.018
            t_end = t_start + dur + 6.0 * tau_rel

            def make_f_curve(freq_center: float, sc: float, vd: float):
                def _f_fn(t_rel: np.ndarray) -> np.ndarray:
                    pitch_mult = np.ones_like(t_rel)
                    if abs(sc) > 1e-6:
                        pitch_mult = pitch_mult + sc * np.exp(-t_rel / 0.028)
                    if vd > 0.0:
                        vib_ramp = 1.0 - np.exp(-np.maximum(0.0, t_rel - 0.13) / 0.12)
                        pitch_mult = pitch_mult * (
                            1.0 + vd * vib_ramp * np.sin(2.0 * math.pi * vib_hz * t_rel)
                        )
                    return freq_center * pitch_mult
                return _f_fn

            def make_a_curve(a0: float, d0: float, ta: float, td: float, tr: float):
                def _a_fn(t_abs: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
                    return a0 * _note_envelope(t_rel, d0, ta, td, tr)
                return _a_fn

            _paint_partial(
                power,
                freqs,
                times,
                t_start,
                t_end,
                make_f_curve(f_p, scoop_ratio, vib_depth),
                make_a_curve(part_amp, dur, t_att, tau_dec, tau_rel),
                sigma_hz,
            )


def _paint_brushed_ride(
    power: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    beat_time,
    bar_s: float,
    t0: float,
) -> None:
    """Layer 4: Soft brushed high-frequency ride-cymbal shimmer (3.5-7.5 kHz) in 3/4."""
    fi0 = max(0, int(np.searchsorted(freqs, 3200.0, side="left")))
    fi1 = min(freqs.shape[0], int(np.searchsorted(freqs, 7800.0, side="right")))
    if fi1 <= fi0:
        return

    f_band = freqs[fi0:fi1]
    n_fb = f_band.shape[0]
    n_t = times.shape[0]

    # Smooth spectral band mask strictly framing 3.5-7.5 kHz
    low_edge = 1.0 / (1.0 + np.exp(-(f_band - 3650.0) / 140.0))
    high_edge = 1.0 / (1.0 + np.exp((f_band - 7350.0) / 150.0))
    warm_tilt = np.exp(-0.5 * ((f_band - 5350.0) / 1450.0) ** 2)
    band_shape = low_edge * high_edge * (0.45 + 0.55 * warm_tilt)

    # Bright upper-shimmer emphasis for stick/brush tip transient flashes (5.0-7.2 kHz)
    tip_shape = low_edge * high_edge * np.exp(-0.5 * ((f_band - 6100.0) / 950.0) ** 2)

    # Subtle bronze metallic ride-cymbal shimmer modes embedded in 3.5-7.5 kHz
    bronze_modes = np.zeros_like(f_band)
    for f_mode, w_mode, g_mode in [
        (3860.0, 95.0, 0.45),
        (4420.0, 105.0, 0.55),
        (5160.0, 115.0, 0.62),
        (5890.0, 125.0, 0.52),
        (6640.0, 130.0, 0.42),
        (7150.0, 110.0, 0.30),
    ]:
        bronze_modes += g_mode * np.exp(-0.5 * ((f_band - f_mode) / w_mode) ** 2)
    bronze_modes *= low_edge * high_edge

    # Deterministic STFT-consistent stochastic brush texture
    rng = np.random.default_rng(20260304)
    raw_tex = rng.rayleigh(scale=0.80, size=(n_fb, n_t))
    brush_tex = _smooth_2d_separable(raw_tex)

    # Classic 3/4 jazz waltz ride pattern: "1 - 2-& - 3" with occasional "& of 3"
    # (bar, beat, strength, tau_wash)
    hits = []
    for bar in range(1, 6):
        hits.append((bar, 1.00, 1.00, 0.25))  # Downbeat 1 (strongest waltz pulse)
        hits.append((bar, 2.00, 0.76, 0.17))  # Beat 2
        hits.append((bar, 2.65, 0.64, 0.12))  # Swung skip-beat ("&" of 2)
        hits.append((bar, 3.00, 0.74, 0.19))  # Beat 3
        if bar in (2, 4):
            hits.append((bar, 3.65, 0.42, 0.10))  # Subtle swung push into bars 3 & 5
    # Bar 6: glowing final ride shimmer wash decaying gently into silence
    hits.append((6, 1.00, 0.96, 0.62))

    # Build time-varying envelopes for wash, bright tip attack, and metallic shimmer
    env_wash = np.zeros(n_t, dtype=np.float64)
    env_tip = np.zeros(n_t, dtype=np.float64)
    env_bronze = np.zeros(n_t, dtype=np.float64)

    for bar, beat, strength, tau_wash in hits:
        t_hit = beat_time(bar, beat)
        ti0 = max(0, int(np.searchsorted(times, t_hit, side="left")))
        ti1 = min(n_t, int(np.searchsorted(times, t_hit + 5.5 * tau_wash + 0.08, side="right")))
        if ti1 <= ti0:
            continue
        t_rel = times[ti0:ti1] - t_hit
        # Soft brush/stick tip attack (~12 ms) + wash decay
        att = 0.5 * (1.0 - np.cos(math.pi * np.clip(t_rel / 0.012, 0.0, 1.0)))
        w_curve = strength * att * np.exp(-t_rel / tau_wash)
        tip_curve = strength * att * np.exp(-t_rel / 0.032)
        br_curve = strength * att * np.exp(-t_rel / (tau_wash * 1.25))

        # Power-add overlapping shimmer tails smoothly
        env_wash[ti0:ti1] = np.sqrt(env_wash[ti0:ti1] ** 2 + w_curve ** 2)
        env_tip[ti0:ti1] = np.sqrt(env_tip[ti0:ti1] ** 2 + tip_curve ** 2)
        env_bronze[ti0:ti1] = np.sqrt(env_bronze[ti0:ti1] ** 2 + br_curve ** 2)

    # Whisper-soft circular brush swirl pulsing gently at the 3/4 waltz bar rate
    swirl_phase = np.maximum(0.0, times - t0) / bar_s
    swirl_gate = np.clip((times - t0) / 0.15, 0.0, 1.0) * np.exp(
        -np.maximum(0.0, times - (t0 + 5.2 * bar_s)) / 0.55
    )
    env_swirl = swirl_gate * (0.14 + 0.08 * np.cos(2.0 * math.pi * swirl_phase))

    # Calibrated per-bin magnitude so broadband 4 kHz RMS balances warmly (~-14 dB RMS)
    cym_mag = (
        (0.026 * band_shape[:, None] * env_wash[None, :])
        + (0.020 * tip_shape[:, None] * env_tip[None, :])
        + (0.022 * bronze_modes[:, None] * env_bronze[None, :])
        + (0.016 * band_shape[:, None] * env_swirl[None, :])
    ) * brush_tex

    power[fi0:fi1, :] += cym_mag * cym_mag


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    Paint 'Midnight Waltz' — an original 8.0-second 3/4 jazz waltz (~135 BPM)
    for Rhodes electric piano, acoustic upright bass, and brushed ride cymbal —
    directly onto a 2D STFT magnitude spectrogram (in dB, range [-80.0, 0.0]).
    """
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    n_f = freqs.shape[0]
    n_t = times.shape[0]

    # 3/4 Jazz Waltz grid at 135 BPM: 1 beat = 4/9 s, 1 bar = 4/3 s, 6 bars = 8.0 s
    bpm = 135.0
    beat_s = 60.0 / bpm
    bar_s = 3.0 * beat_s
    t0 = 0.04

    def beat_time(bar_1idx: int, beat_1idx: float) -> float:
        return t0 + (bar_1idx - 1) * bar_s + (beat_1idx - 1.0) * beat_s

    # Accumulate incoherent source power directly on the 2D (F, T) canvas
    power = np.zeros((n_f, n_t), dtype=np.float64)

    _paint_upright_bass(power, freqs, times, beat_time)
    _paint_rhodes_chords(power, freqs, times, beat_time)
    _paint_melody(power, freqs, times, beat_time)
    _paint_brushed_ride(power, freqs, times, beat_time, bar_s, t0)

    # Convert total power to magnitude
    mag = np.sqrt(np.maximum(power, 0.0))

    # Gentle sub-40 Hz rolloff to avoid DC bleed
    sub_roll = 1.0 / (1.0 + np.exp(-(freqs - 36.0) / 4.0))
    mag *= sub_roll[:, None]

    # Smooth master fade-in (20 ms) and closing midnight fade-out (235 ms)
    t_end_total = float(times[-1]) if n_t > 0 else 8.0
    fade_in = 0.5 * (1.0 - np.cos(math.pi * np.clip(times / 0.020, 0.0, 1.0)))
    fade_out = 0.5 * (
        1.0 - np.cos(math.pi * np.clip((t_end_total - 0.005 - times) / 0.235, 0.0, 1.0))
    )
    master_env = fade_in * fade_out
    mag *= master_env[None, :]

    # Peak-normalize to 1.0 (0.0 dB)
    peak = float(np.max(mag))
    if peak > 0.0:
        mag = mag / peak

    # Subtle warm room floor (~ -75 dB) fading smoothly to -80 dB at edges
    rng_room = np.random.default_rng(13534)
    room_tex = _smooth_2d_separable(rng_room.rayleigh(scale=0.80, size=(n_f, n_t)))
    room_tilt = np.exp(-freqs / 4200.0)
    room_mag = (1.6e-4 * room_tilt[:, None] * master_env[None, :]) * room_tex
    mag = np.sqrt(mag * mag + room_mag * room_mag)

    # Re-normalize peak cleanly to exact 0.0 dB
    peak2 = float(np.max(mag))
    if peak2 > 0.0:
        mag = mag / peak2

    db = 20.0 * np.log10(np.maximum(mag, 1e-4))
    db = np.clip(db, -80.0, 0.0)
    return db.astype(np.float64, copy=False)
