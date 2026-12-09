import numpy as np
import math


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    # =====================================================================
    #  "Nocturne in D Minor"  -  lo-fi synthwave / ambient miniature
    #  110 BPM, 4/4, ~14.7 beats in 8 s
    #
    #  Harmony (beats):  Dm (0-4) | Bb (4-8) | Gm (8-10) A7 (10-12) | Dm (12-end)
    #  Layers painted directly on the (freq x time) magnitude canvas:
    #    1. Pulsing 8th-note filtered-saw bass + warm detuned pad chords,
    #       side-chain "pumped" by the kick (classic synthwave breathing)
    #    2. Original lead melody in two ~4 s phrases (question / answer),
    #       hollow synth timbre, delayed vibrato, legato glides and a
    #       dotted-eighth echo trail for ambient depth
    #    3. Rhythm: pitch-swept kick (110->48 Hz), noisy clap/snare with a
    #       short room tail, swung hi-hat ticks above 4.5 kHz, open hat
    #    + lo-fi vinyl hiss floor and sparse crackles
    # =====================================================================
    f = np.asarray(freqs_hz, dtype=np.float64)[:, None]     # (F,1)
    t = np.asarray(times_s, dtype=np.float64)               # (T,)
    F, T = len(freqs_hz), len(times_s)
    S = np.zeros((F, T), dtype=np.float64)                  # linear magnitude
    rng = np.random.default_rng(1107)

    BPM = 110.0
    beat = 60.0 / BPM
    t_end = float(t[-1])

    def hz(m):
        return 440.0 * 2.0 ** ((m - 69.0) / 12.0)

    def adsr(t0, dur, a, d, s, r):
        tt = t - t0
        e = np.where(tt < a, tt / a, s + (1.0 - s) * np.exp(-(tt - a) / d))
        Ld = dur / a if dur < a else s + (1.0 - s) * math.exp(-(dur - a) / d)
        e = np.where(tt >= dur, Ld * np.exp(-(tt - dur) / r), e)
        e[tt < 0] = 0.0
        return np.clip(e, 0.0, None)

    def add_partials(f0_t, env, amps, sigma, cutoff):
        """Paint a harmonic stack: Gaussian peaks at h*f0(t), scaled by env(t)."""
        idx = np.nonzero(env > 1e-4)[0]
        if idx.size == 0:
            return
        f0 = f0_t[idx]
        e = env[idx]
        for h, a in enumerate(amps, start=1):
            fc = h * f0
            if fc.min() > 7900.0:
                break
            lp = 1.0 / (1.0 + (fc / cutoff) ** 2)          # gentle analog low-pass
            sig = sigma * (1.0 + 0.015 * h)
            S[:, idx] += (a * e * lp)[None, :] * np.exp(-0.5 * ((f - fc[None, :]) / sig) ** 2)

    # ------------------------------------------------------------------ drums timing
    kick_beats, snare_beats = [], []
    for bar0 in (0, 4, 8, 12):
        kick_beats += [bar0 + 0.0, bar0 + 2.0, bar0 + 2.5]
        snare_beats += [bar0 + 1.0, bar0 + 3.0]
    kick_times = [b * beat for b in kick_beats if b * beat < t_end - 0.05]
    snare_times = [b * beat for b in snare_beats if b * beat < t_end - 0.05]

    # side-chain pump curve driven by the kick
    pump = np.ones(T)
    for kt in kick_times:
        tt = t - kt
        pump *= 1.0 - 0.45 * np.exp(-np.clip(tt, 0, None) / 0.16) * (tt >= 0)

    # ------------------------------------------------------------------ layer 1a: pad chords
    chords = [  # (start beat, length beats, pad voices midi, bass root midi)
        (0.0, 4.0, [50, 57, 62, 65], 38),        # Dm
        (4.0, 4.0, [53, 58, 62, 65], 34),        # Bb
        (8.0, 2.0, [50, 55, 58, 62], 31),        # Gm
        (10.0, 2.0, [49, 55, 57, 64], 33),       # A7 (C# G A E)
        (12.0, 2.7, [50, 57, 62, 65, 69], 38),   # Dm (home)
    ]
    pad_amps = [1.0 / h ** 1.6 for h in range(1, 7)]
    for (b0, bl, voices, _) in chords:
        t0, dur = b0 * beat, bl * beat
        env = adsr(t0, dur, 0.35, 2.0, 0.8, 0.6) * pump
        for k, m in enumerate(voices):
            # slow chorus drift, different per voice (warm, slightly detuned)
            drift = 6.0 * np.sin(2 * np.pi * (0.27 + 0.07 * k) * t + 1.3 * k)
            f0_t = hz(m) * 2.0 ** (drift / 1200.0)
            add_partials(f0_t, 0.20 * env, pad_amps, 18.0, 1700.0)

    # ------------------------------------------------------------------ layer 1b: pulsing bass
    bass_amps = [1.0 / h ** 1.0 for h in range(1, 9)]
    for (b0, bl, _, root) in chords:
        n8 = int(round(bl * 2))
        for i in range(n8):
            tb = b0 + 0.5 * i
            if tb * beat >= t_end:
                break
            m = root + 12 if (i % 8) == 7 else root      # octave pop at bar end
            vel = 1.0 if i % 2 == 0 else 0.72
            env = adsr(tb * beat, 0.42 * beat, 0.008, 0.15, 0.5, 0.06)
            env *= 0.6 + 0.4 * pump
            add_partials(np.full(T, hz(m)), 0.85 * vel * env, bass_amps, 13.0, 650.0)

    # ------------------------------------------------------------------ layer 2: lead melody
    melody = [  # (beat, length, midi, velocity)
        # Phrase 1 - the question: rise to D5, sigh back down to A
        (0.5, 1.0, 69, 0.90), (1.5, 0.5, 72, 0.80), (2.0, 1.5, 74, 1.00),
        (3.5, 0.5, 72, 0.75), (4.0, 1.0, 70, 0.95), (5.0, 0.5, 69, 0.80),
        (5.5, 0.5, 67, 0.75), (6.0, 1.3, 69, 0.90),
        # Phrase 2 - the answer: climb through C#/E tension, resolve home on D
        (7.5, 0.5, 67, 0.80), (8.0, 1.0, 70, 0.95), (9.0, 0.5, 74, 0.85),
        (9.5, 0.5, 72, 0.80), (10.0, 1.0, 73, 0.95), (11.0, 0.5, 76, 0.85),
        (11.5, 0.5, 73, 0.80), (12.0, 1.0, 74, 1.00), (13.0, 0.5, 69, 0.80),
        (13.5, 1.2, 74, 0.95),
    ]
    # hollow lead: odd harmonics favored
    lead_amps = [(1.0 / h ** 1.2) * (1.0 if h % 2 == 1 else 0.55) for h in range(1, 10)]
    prev_m, prev_end = None, -10.0
    for (b, bl, m, vel) in melody:
        t0, dur = b * beat, bl * beat * 0.95
        tt = np.clip(t - t0, 0.0, None)
        pitch = np.full(T, float(m))
        if prev_m is not None and abs(b - prev_end) < 0.05:      # legato glide
            pitch = m + (prev_m - m) * np.exp(-tt / 0.035)
        vib_depth = 18.0 * np.clip((tt - 0.12) / 0.25, 0.0, 1.0)  # delayed vibrato
        cents = vib_depth * np.sin(2 * np.pi * 5.3 * tt)
        f0_t = hz(pitch) * 2.0 ** (cents / 1200.0)
        env = adsr(t0, dur, 0.03, 0.45, 0.7, 0.18)
        add_partials(f0_t, 1.0 * vel * env, lead_amps, 14.0, 3200.0)
        # dotted-eighth echo trail (darker, quieter)
        for k, (g, cut) in enumerate([(0.26, 2200.0), (0.10, 1600.0)], start=1):
            d = 0.75 * beat * k
            env_e = adsr(t0 + d, dur, 0.03, 0.45, 0.7, 0.25)
            tte = np.clip(t - t0 - d, 0.0, None)
            pe = np.full(T, float(m))
            if prev_m is not None and abs(b - prev_end) < 0.05:
                pe = m + (prev_m - m) * np.exp(-tte / 0.035)
            ce = 18.0 * np.clip((tte - 0.12) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.3 * tte)
            add_partials(hz(pe) * 2.0 ** (ce / 1200.0), g * vel * env_e, lead_amps, 15.0, cut)
        prev_m, prev_end = m, b + bl

    # ------------------------------------------------------------------ layer 3: rhythm
    # Kick: sine thump sweeping 110 -> 48 Hz with a tiny click
    for kt in kick_times:
        tt = t - kt
        idx = np.nonzero((tt >= 0) & (tt < 0.5))[0]
        tk = tt[idx]
        fk = 48.0 + 62.0 * np.exp(-tk / 0.03)
        ek = np.exp(-tk / 0.10)
        S[:, idx] += 1.25 * ek[None, :] * np.exp(-0.5 * ((f - fk[None, :]) / 18.0) ** 2)
        S[:, idx] += 0.25 * ek[None, :] * np.exp(-0.5 * ((f - 2 * fk[None, :]) / 20.0) ** 2)
        click = np.exp(-tk / 0.006)
        S[:, idx] += 0.02 * click[None, :] * np.exp(-f / 2500.0)

    # Snare / clap: band-limited noise burst + tonal body + short room tail
    band = np.exp(-0.5 * (np.log(np.maximum(f, 20.0) / 1900.0) / 0.85) ** 2)
    for st in snare_times:
        tt = t - st
        idx = np.nonzero((tt >= 0) & (tt < 0.9))[0]
        ts = tt[idx]
        env = np.exp(-ts / 0.10) + 0.22 * np.exp(-ts / 0.35)
        noise = 0.5 + rng.random((F, idx.size))
        S[:, idx] += 0.075 * band * noise * env[None, :]
        body = np.exp(-ts / 0.06)
        for fb, ab in ((190.0, 0.30), (330.0, 0.15)):
            S[:, idx] += ab * body[None, :] * np.exp(-0.5 * ((f - fb) / 16.0) ** 2)

    # Hi-hats: swung 8ths, highpassed noise above ~4.5 kHz, open hat on last "and"
    hp = 1.0 / (1.0 + np.exp(-(f - 5000.0) / 350.0))
    n_8ths = int(t_end / (0.5 * beat)) + 1
    for i in range(n_8ths):
        off = (i % 2 == 1)
        th = (0.5 * i + (0.08 if off else 0.0)) * beat
        if th >= t_end - 0.02:
            break
        is_open = (i % 8) == 7
        dec = 0.16 if is_open else 0.035
        amp = (0.045 if is_open else (0.030 if off else 0.045))
        tt = t - th
        idx = np.nonzero((tt >= 0) & (tt < 6 * dec))[0]
        env = np.exp(-tt[idx] / dec)
        S[:, idx] += amp * hp * (0.4 + rng.random((F, idx.size))) * env[None, :]

    # ------------------------------------------------------------------ lo-fi atmosphere
    S += 0.0025 * np.exp(-f / 4500.0) * (0.5 + rng.random((F, T)))   # vinyl hiss
    for c in rng.integers(0, T, size=28):                            # crackles
        S[:, c] += 0.012 * (0.3 + rng.random()) * np.exp(-f / 3500.0)[:, 0]

    # gentle master fade-in / fade-out
    fade = np.clip(t / 0.03, 0, 1) * np.clip((t_end - t) / 0.45 + 0.15, 0.15, 1.0)
    fade = np.minimum(fade, 1.0)
    S *= fade[None, :]

    # ------------------------------------------------------------------ to dB, peak-normalized
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    S = np.maximum(S, 1e-10)
    dB = 20.0 * np.log10(S)
    dB -= dB.max()
    dB = np.clip(dB, -80.0, 0.0)
    return dB.astype(np.float64)
