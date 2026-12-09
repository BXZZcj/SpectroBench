import numpy as np
import math


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    'Midnight Waltz': an original 3/4 jazz waltz for a Rhodes / upright bass / ride trio.

    Form: 6 bars of 3/4 at 135 BPM (beat = 0.444 s, bar = 1.333 s, 18 beats = 8.0 s).
      | Am9 | Dm9 | G13 | Cmaj9 | Fmaj9 | E7alt -> Am9 (last beat) |
    It is a ii-V-I chain that ends on a turnaround and resolves back to Am on the final beat.

    Layers painted directly on the (freq x time) magnitude canvas:
      1. Walking upright bass, one note per beat (82-175 Hz). Each note has a plucked
         attack, a slight pitch "bloom", harmonic partials and a soft finger thump.
      2. Rhodes comping in rootless jazz voicings with smooth voice leading. Comping hits
         on beat 1 and a swung "2&", with anticipations. Each note has bell-like tine
         partials (about 4x, 7x and 11x f0) and a gentle suitcase tremolo plus room bloom.
      3. Syncopated Rhodes melody (B4-Bb5) with blue notes: Eb over Dm9, Bb over E7alt,
         and #9/b9 alterations falling into the final resolution.
      4. Brushed ride shimmer band-limited to 3.5-7.5 kHz. The ride plays "ding, ding-da,
         ding" with the downbeat accented, plus a hi-hat chick on 2 and 3 and a
         continuous brush swirl that swells with the waltz pulse.
    """
    F = np.asarray(freqs_hz, dtype=np.float64)
    T = np.asarray(times_s, dtype=np.float64)
    nF, nT = F.size, T.size
    rng = np.random.default_rng(20261205)

    bass_c = np.zeros((nF, nT))
    keys_c = np.zeros((nF, nT))
    mel_c = np.zeros((nF, nT))
    drum_c = np.zeros((nF, nT))

    BEAT = 60.0 / 135.0
    FMAX = float(F[-1])

    # ---------------- helpers ----------------
    def midi_hz(m):
        return 440.0 * 2.0 ** ((m - 69) / 12.0)

    def swing(b):
        # Light swing: off-beat eighths land at 60% of the beat instead of 50%.
        whole = math.floor(b + 1e-9)
        frac = b - whole
        if abs(frac - 0.5) < 1e-6:
            frac = 0.6
        return whole + frac

    def t_of(b):
        return swing(b) * BEAT

    def envelope(t0, dur, att, dec, rel):
        # Linear attack, exponential decay from the onset, exponential release after note-off.
        t = T - t0
        a = np.clip(t / att, 0.0, 1.0)
        d = np.exp(-np.maximum(t, 0.0) / dec)
        r = np.exp(-np.maximum(t - dur, 0.0) / rel)
        return np.where(t >= 0.0, a * d * r, 0.0)

    def add_partial(canvas, f, amp, env, sigma):
        # Paint one Gaussian-shaped partial (it may follow a pitch contour) under an envelope.
        if amp <= 0.0:
            return
        idx = np.nonzero(env > 1e-4)[0]
        if idx.size == 0:
            return
        f_arr = np.broadcast_to(np.asarray(f, dtype=np.float64), (nT,))[idx]
        lo, hi = f_arr.min() - 6.0 * sigma, f_arr.max() + 6.0 * sigma
        if lo > FMAX or hi < 0.0:
            return
        rows = np.nonzero((F >= lo) & (F <= hi))[0]
        if rows.size == 0:
            return
        G = np.exp(-0.5 * ((F[rows, None] - f_arr[None, :]) / sigma) ** 2)
        canvas[np.ix_(rows, idx)] += amp * G * env[idx][None, :]

    # Shared noise texture for percussive and breathy components.
    NZ = 0.55 + 0.45 * rng.random((nF, nT))

    # ---------------- instruments ----------------
    RH_AMPS = [1.0, 0.42, 0.14, 0.09, 0.05, 0.03]

    def rhodes(canvas, m, t0, dur, vel, sigma=15.0, bright=1.0):
        f0 = midi_hz(m)
        for k, a in enumerate(RH_AMPS, start=1):
            fk = f0 * k
            if fk > FMAX - 100.0:
                break
            dec = 2.2 / k ** 0.8
            e = envelope(t0, dur, 0.006, dec, 0.18)
            amp = vel * a * (bright if k > 1 else 1.0)
            add_partial(canvas, fk, amp, e, min(22.0, sigma * (1.0 + 0.04 * (k - 1))))
        # Bell-like tine overtones: slightly inharmonic and fast-decaying.
        for ratio, a, dec in ((4.07, 0.07, 0.35), (7.13, 0.16 * bright, 0.11), (11.2, 0.05 * bright, 0.06)):
            fk = f0 * ratio
            if fk < FMAX - 100.0:
                add_partial(canvas, fk, vel * a, envelope(t0, dur, 0.003, dec, 0.08), 18.0)

    BS_AMPS = [1.0, 0.55, 0.32, 0.20, 0.12, 0.07, 0.04, 0.025]
    thump_shape = np.exp(-0.5 * ((F - 320.0) / 220.0) ** 2)

    def upright(m, t0, dur, vel):
        f0 = midi_hz(m)
        # Small upward pitch bloom on the pluck that settles within about 40 ms.
        glide = 1.0 + 0.012 * np.exp(-np.maximum(T - t0, 0.0) / 0.04)
        for k, a in enumerate(BS_AMPS, start=1):
            dec = 0.9 / k ** 0.6
            e = envelope(t0, dur, 0.010, dec, 0.07)
            add_partial(bass_c, f0 * k * glide, vel * a, e, min(22.0, 12.0 + 1.0 * (k - 1)))
        # Finger thump: a short, soft noise burst in the low mids.
        e = envelope(t0, 1.0, 0.002, 0.03, 0.05)
        bass_c[:, :] += 0.05 * vel * thump_shape[:, None] * e[None, :] * NZ

    # Cymbal spectral band, 3.5-7.5 kHz, with a gentle presence bump.
    band = (1.0 / (1.0 + np.exp(-(F - 3500.0) / 220.0))) * (1.0 / (1.0 + np.exp((F - 7500.0) / 220.0)))
    ride_shape = band * (0.7 + 0.3 * np.exp(-((F - 5200.0) / 1500.0) ** 2))
    hat_shape = band * (0.5 + 0.5 * np.clip((F - 3500.0) / 4000.0, 0.0, 1.0))

    def ride(t0, amp):
        e = envelope(t0, 10.0, 0.002, 0.38, 1.0)
        drum_c[:, :] += 0.022 * amp * ride_shape[:, None] * e[None, :] * NZ
        # Faint inharmonic "ping" of the stick on the ride.
        pe = envelope(t0, 10.0, 0.002, 0.22, 1.0)
        for fp, a in ((3720.0, 0.5), (4580.0, 0.35), (5310.0, 0.3), (6470.0, 0.2)):
            add_partial(drum_c, fp, 0.022 * amp * a, pe, 20.0)

    def hat_chick(t0, amp):
        e = envelope(t0, 10.0, 0.002, 0.045, 1.0)
        drum_c[:, :] += 0.016 * amp * hat_shape[:, None] * e[None, :] * NZ

    # ---------------- 1. walking bass ----------------
    bass_line = [45, 48, 52,   # Am9   : A  C  E
                 50, 53, 44,   # Dm9   : D  F  Ab (chromatic approach to G)
                 43, 47, 49,   # G13   : G  B  C# (approach to C)
                 48, 45, 42,   # Cmaj9 : C  A  F# (approach to F)
                 41, 45, 48,   # Fmaj9 : F  A  C
                 40, 44, 45]   # E7alt : E  G#, then resolve to A
    for i, m in enumerate(bass_line):
        t0 = i * BEAT
        vel = 1.0 if i % 3 == 0 else 0.85
        dur = 0.95 * BEAT if i < len(bass_line) - 1 else 1.2 * BEAT
        upright(m, t0, dur, vel)

    # ---------------- 2. Rhodes comping ----------------
    CH = {
        'Am9':   [60, 64, 67, 71],   # C E G B
        'Dm9':   [60, 64, 65, 69],   # C E F A
        'G13':   [59, 64, 65, 69],   # B E F A
        'Cmaj9': [59, 62, 64, 67],   # B D E G
        'Fmaj9': [57, 60, 64, 67],   # A C E G
        'E7alt': [56, 60, 62, 67],   # G# C D G
    }
    # Each hit is (beat, duration in beats, velocity, chord).
    comp = [
        (0.0, 1.2, 0.90, 'Am9'),   (1.5, 1.0, 0.60, 'Am9'),
        (3.0, 1.0, 0.85, 'Dm9'),   (4.5, 0.5, 0.55, 'Dm9'),
        (5.5, 1.5, 0.90, 'G13'),   (8.0, 0.5, 0.50, 'G13'),     # anticipated push into bar 3
        (9.0, 1.4, 0.90, 'Cmaj9'), (10.5, 1.0, 0.60, 'Cmaj9'),
        (12.0, 1.2, 0.85, 'Fmaj9'), (13.5, 0.5, 0.55, 'Fmaj9'),
        (14.5, 1.5, 0.90, 'E7alt'), (16.0, 0.5, 0.60, 'E7alt'),  # anticipated turnaround
        (17.0, 1.2, 0.90, 'Am9'),                                # resolution rings out
    ]
    for b, d, vel, name in comp:
        t0 = t_of(b)
        dur = t_of(b + d) - t0 if b + d < 18 else (18 - swing(b)) * BEAT
        for j, m in enumerate(CH[name]):
            # Slight upward roll across the voicing, like a pianist's hand.
            rhodes(keys_c, m, t0 + 0.008 * j, dur, 0.30 * vel, sigma=15.0, bright=0.9)

    # ---------------- 3. melody ----------------
    # Each note is (beat, duration in beats, midi, velocity). Syncopated, with blue notes.
    melody = [
        (0.5, 0.5, 76, 0.60), (1.0, 0.5, 79, 0.62), (1.5, 1.0, 81, 0.75), (2.5, 0.5, 79, 0.55),
        (3.0, 1.0, 77, 0.68), (4.0, 0.5, 76, 0.55), (4.5, 0.5, 75, 0.62), (5.0, 1.0, 74, 0.62),
        (6.5, 0.5, 71, 0.55), (7.0, 0.5, 74, 0.60), (7.5, 1.0, 76, 0.72), (8.5, 0.5, 77, 0.60),
        (9.0, 1.5, 76, 0.70), (10.5, 0.5, 74, 0.55), (11.0, 1.0, 71, 0.58),
        (12.5, 0.5, 72, 0.55), (13.0, 0.5, 76, 0.60), (13.5, 0.5, 79, 0.64), (14.0, 0.5, 81, 0.72),
        (14.5, 0.5, 82, 0.68),                       # Bb: the b5 of E7alt, anticipated
        (15.0, 1.0, 80, 0.70), (16.0, 0.5, 79, 0.60), (16.5, 0.5, 77, 0.62),  # G#, #9, b9
        (17.0, 1.0, 76, 0.72),                       # lands on E over Am9
    ]
    for b, d, m, vel in melody:
        t0 = t_of(b)
        dur = t_of(b + d) - t0
        rhodes(mel_c, m, t0, dur * 0.95, vel, sigma=16.0, bright=1.1)

    # Suitcase-style tremolo on the keys, then a soft room bloom (one-pole smear in time).
    trem = 1.0 + 0.12 * np.sin(2.0 * np.pi * 4.2 * T)
    keys_c *= trem[None, :]
    mel_c *= (1.0 + 0.08 * np.sin(2.0 * np.pi * 4.2 * T + 0.7))[None, :]
    a_rev = math.exp(-0.008 / 0.6)
    for canvas, wet in ((keys_c, 0.22), (mel_c, 0.18)):
        room = np.zeros_like(canvas)
        acc = np.zeros(nF)
        for i in range(nT):
            acc = acc * a_rev + canvas[:, i] * (1.0 - a_rev)
            room[:, i] = acc
        canvas += wet * 3.0 * room

    # ---------------- 4. ride, brushes and hi-hat ----------------
    for bar in range(6):
        b0 = 3 * bar
        # "ding, ding-da, ding" with the triplet-swung skip note on the "a" of beat 2.
        ride(b0 * BEAT, 1.0 if bar > 0 else 0.85)
        ride((b0 + 1.0) * BEAT, 0.70)
        ride((b0 + 1.0 + 2.0 / 3.0) * BEAT, 0.45)
        ride((b0 + 2.0) * BEAT, 0.75)
        hat_chick((b0 + 1.0) * BEAT, 0.8)
        hat_chick((b0 + 2.0) * BEAT, 0.6)

    # Continuous brush swirl that swells inside each beat; beat 1 of each bar is brighter.
    ph = (T / BEAT) % 1.0
    barph = (T / BEAT) % 3.0
    accent = np.where(barph < 1.0, 1.0, 0.72)
    swirl = (0.35 + 0.65 * np.sin(np.pi * ph) ** 2) * accent
    swirl *= np.clip(T / 0.25, 0.0, 1.0)
    drum_c += 0.008 * ride_shape[:, None] * swirl[None, :] * NZ

    # ---------------- mix and convert to dB ----------------
    total = 0.85 * bass_c + keys_c + mel_c + drum_c
    # Gentle fade over the last 120 ms so the final Am9 doesn't click off.
    tail = np.clip((T[-1] + 0.008 - T) / 0.12, 0.0, 1.0)
    total *= (0.35 + 0.65 * tail)[None, :]
    total = np.maximum(total, 0.0) + 1e-9

    peak = float(total.max())
    db = 20.0 * np.log10(total / peak)
    db = np.clip(db, -80.0, 0.0)
    db = np.nan_to_num(db, nan=-80.0, posinf=0.0, neginf=-80.0)
    return db.astype(np.float64)
