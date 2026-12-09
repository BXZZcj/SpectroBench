import numpy as np
import math


def paint_spectrogram(freqs_hz: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """
    'Moonlit Bamboo' -- an original 8-second gong-pentatonic miniature on D
    (D, E, F#, A, B), about 90 BPM (eighth note = 1/3 s, 24 eighths in total).

    Form: two 4-second phrases in call-and-response.
      Phrase I  (0-4 s, "call"):     the flute/erhu voice sings a rising line
                                     A4-B4-D5 with huayin slides, then turns back
                                     down to A4 and ends with a falling sigh. Soft
                                     guzheng arpeggios over a D2 (+A2) drone.
      Phrase II (4-8 s, "response"): the guzheng takes the lead with brighter
                                     arpeggios over an A2 (+E3) drone. The flute
                                     answers from F#5 and descends. A rippling
                                     guzheng glissando leads into a final D-major
                                     pentatonic strum with rou-xian (pressed-string)
                                     vibrato. The drone resolves back to D2.

    Everything is painted directly as Gaussian spectral peaks (sigma 12-21 Hz)
    following pitch contours and envelopes on the (freq x time) canvas, plus
    shaped noise for pluck transients and breath. A frequency-dependent
    spectral "hall" tail is added, then the canvas is converted to peak-normalised dB.
    """
    F = np.asarray(freqs_hz, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    nF, nT = F.size, t.size
    S = np.zeros((nF, nT), dtype=np.float64)          # linear magnitude canvas
    if nF == 0 or nT == 0:
        return np.full((nF, nT), -80.0)

    rng = np.random.default_rng(20261205)
    fmax = float(F[-1])
    t0g = float(t[0])
    dt = float(t[1] - t[0]) if nT > 1 else 0.008
    E = 60.0 / 90.0 / 2.0                              # eighth-note length (s)

    def hz(m):
        return 440.0 * 2.0 ** ((np.asarray(m, dtype=np.float64) - 69.0) / 12.0)

    def idx(ts):
        return int(round((ts - t0g) / dt))

    # ---- core painter: one partial following a frequency track ----------------
    def add_track(i0, f_tr, a_tr, sigma):
        n = f_tr.size
        if n == 0 or i0 >= nT:
            return
        n = min(n, nT - i0)
        f_tr, a_tr = f_tr[:n], a_tr[:n]
        a_tr = np.where((f_tr > 25.0) & (f_tr < fmax - 1.5 * sigma), a_tr, 0.0)
        if not np.any(a_tr > 1e-9):
            return
        lo = max(int(np.searchsorted(F, f_tr.min() - 5.0 * sigma)), 0)
        hi = min(int(np.searchsorted(F, f_tr.max() + 5.0 * sigma)) + 1, nF)
        if hi <= lo:
            return
        d = (F[lo:hi, None] - f_tr[None, :]) / sigma
        S[lo:hi, i0:i0 + n] += a_tr[None, :] * np.exp(-0.5 * d * d)

    # ---- (1) guzheng pluck: broadband transient + exponentially decaying partials
    pluck_noise_shape = (1.0 + F / 1500.0) ** -0.7 * (1.0 - np.exp(-F / 300.0))

    def pluck(t_on, midi, amp, tau_mul=1.0, vib=0.0, pos=0.19, nh=12):
        f0 = float(hz(midi))
        i0 = max(0, idx(t_on))
        if i0 >= nT:
            return
        tau0 = 0.9 * tau_mul * (196.0 / f0) ** 0.35     # low strings ring longer
        i1 = min(nT, idx(t_on + 4.5 * tau0) + 1)
        if i1 <= i0:
            return
        tt = np.maximum(t[i0:i1] - t_on, 0.0)
        att = 1.0 - np.exp(-(tt + 0.5 * dt) / 0.004)
        # tension pitch-glide just after the pluck, plus optional rou-xian vibrato
        bend = 1.0 + 0.004 * np.exp(-tt / 0.05)
        if vib > 0.0:
            ramp = np.clip((tt - 0.35) / 0.4, 0.0, 1.0)
            bend = bend * 2.0 ** (vib * ramp * np.sin(2 * np.pi * 4.8 * tt) / 12.0)
        Binh = 0.00015                                  # slight string inharmonicity
        for k in range(1, nh + 1):
            fk = k * f0 * math.sqrt(1.0 + Binh * k * k)
            if fk > fmax - 60.0:
                break
            ak = amp * k ** -0.9 * (0.3 + abs(math.sin(math.pi * k * pos))) / 1.3
            tauk = tau0 / (1.0 + 0.45 * (k - 1) ** 1.15)    # higher harmonics die faster
            add_track(i0, fk * bend, ak * att * np.exp(-tt / tauk), min(20.0, 13.0 + 0.6 * k))
        # sharp broadband "chik" of nail on silk string (about 30 ms)
        for j in range(4):
            ii = i0 + j
            if ii >= nT:
                break
            S[:, ii] += amp * 0.10 * math.exp(-j / 0.9) * pluck_noise_shape * (0.4 + rng.random(nF))

    # ---- (3) resonant low drone ------------------------------------------------
    def drone(ta, tb, midi, amp, nh=14):
        f0 = float(hz(midi))
        i0 = max(0, idx(ta))
        i1 = min(nT, idx(tb) + 1)
        if i1 <= i0:
            return
        tt = t[i0:i1] - ta
        L = tb - ta
        att = np.sin(0.5 * np.pi * np.clip(tt / 0.35, 0.0, 1.0)) ** 2
        rel = np.sin(0.5 * np.pi * np.clip((L - tt) / 0.6, 0.0, 1.0)) ** 2
        breathe = 1.0 + 0.08 * np.sin(2 * np.pi * 0.25 * tt + 0.7 * midi)
        for k in range(1, nh + 1):
            fk = k * f0
            if fk > fmax - 60.0:
                break
            sk = 0.55 / math.sqrt(k)                        # upper partials settle lower
            dec = sk + (1.0 - sk) * np.exp(-tt / (1.2 / k ** 0.6))
            ak = amp * k ** -1.25 * (1.15 if k % 2 == 1 else 0.85)
            add_track(i0, np.full(tt.size, fk), ak * att * rel * dec * breathe, 12.0 + 0.3 * k)

    # Drone plan: Phrase I on D2 (+A2), Phrase II on A2 (+E3), resolving to D2 (+A2) at 6 s
    drone(0.00, 4.15, 38, 0.32); drone(0.00, 4.15, 45, 0.12)
    drone(3.95, 6.15, 45, 0.30); drone(3.95, 6.15, 52, 0.10)
    drone(5.95, 8.20, 38, 0.32); drone(5.95, 8.20, 45, 0.12)
    # low guzheng strings struck to anchor each drone
    pluck(0.00, 38, 0.35, tau_mul=1.4)
    pluck(4.00, 45, 0.35, tau_mul=1.4)
    pluck(6.00, 38, 0.30, tau_mul=1.4)

    # ---- (1) guzheng arpeggios ---------------------------------------------------
    # Phrase I: gentle accompaniment under the flute's call
    arp1 = [50, 57, 62, 66, 69, 66, 62, 57, 59, 62, 66, 71]
    for j, m in enumerate(arp1):
        acc = 1.25 if j % 4 == 0 else 1.0
        pluck(j * E, m, 0.42 * acc, pos=0.17 + 0.03 * (j % 3))
    # Phrase II: the guzheng leads the response, brighter and higher
    arp2 = [57, 64, 69, 71, 76, 71, 69, 64]
    for j, m in enumerate(arp2):
        acc = 1.25 if j % 4 == 0 else 1.0
        pluck((12 + j) * E, m, 0.60 * acc, pos=0.15 + 0.03 * (j % 3))
    # rippling pentatonic glissando (eight quick plucks, crescendo)
    gl = [57, 59, 62, 64, 66, 69, 71, 74]
    for j, m in enumerate(gl):
        pluck(20 * E + j * E / 8.0, m, 0.30 + 0.04 * j, pos=0.13)
    # final rolled D-major-pentatonic strum with pressed-string vibrato
    for j, m in enumerate([50, 57, 62, 66, 69, 74]):
        pluck(21 * E + 0.022 * j, m, 0.55 - 0.03 * j, tau_mul=1.8,
              vib=(0.12 if j >= 2 else 0.0))

    # ---- (2) flute / erhu melody -----------------------------------------------
    # (midi, start_eighth, dur_eighths, huayin slide-from semitones, gain, end-fall)
    notes = [
        (69, 1, 2, -3.0, 0.70, 0.0),    # A4, scooped up from F#4
        (71, 3, 1, 0.0, 0.66, 0.0),     # B4
        (74, 4, 3, -3.0, 0.78, 0.0),    # D5, long note, slides up from B4
        (76, 7, 1, 0.0, 0.70, 0.0),     # E5, peak of the call
        (74, 8, 1, 0.0, 0.66, 0.0),     # D5
        (71, 9, 1, 0.0, 0.62, 0.0),     # B4
        (69, 10, 2, 0.0, 0.64, -1.0),   # A4, ends with a falling sigh
        (78, 14, 2, -2.0, 0.60, 0.0),   # F#5, the answer starts high (slide from E5)
        (76, 16, 1, 0.0, 0.56, 0.0),    # E5
        (74, 17, 1, 0.0, 0.55, 0.0),    # D5
        (71, 18, 2, -2.0, 0.58, 0.0),   # B4, slides from A4
        (69, 20, 1, 0.0, 0.52, 0.0),    # A4
        (74, 21, 3, -3.0, 0.60, 0.0),   # D5, home tonic over the final strum
    ]
    p = np.full(nT, float(notes[0][0]))
    since = np.full(nT, -1.0)
    env = np.zeros(nT)
    chiff_shape = np.exp(-0.5 * ((F - 2600.0) / 1300.0) ** 2)
    for j, (m, se, de, sl, g, fall) in enumerate(notes):
        ts, te = se * E, (se + de) * E
        tn = notes[j + 1][1] * E if j + 1 < len(notes) else t[-1] + 1.0
        hold = (t >= ts) & (t < tn)
        x = t[hold] - ts
        # pitch with huayin scoop (exponential approach) and optional end-fall
        p[hold] = m + sl * np.exp(-x / 0.075) \
            + fall * np.clip((t[hold] - (te - 0.28)) / 0.28, 0.0, 1.0) ** 2
        since[hold] = x
        # amplitude: soft attack, gentle swell, tongued release
        xa = t - ts
        a = np.sin(0.5 * np.pi * np.clip(xa / 0.07, 0.0, 1.0)) ** 2
        swell = 0.85 + 0.15 * np.sin(np.pi * np.clip(xa / (te - ts), 0.0, 1.0))
        rel = np.clip((te + 0.06 - t) / 0.12, 0.0, 1.0)
        envn = np.where(xa >= 0.0, g * a * swell * rel, 0.0)
        env = np.maximum(env, envn)
        # breathy attack "chiff"
        k0 = max(0, idx(ts))
        for q in range(5):
            if k0 + q < nT:
                S[:, k0 + q] += 0.03 * g * math.exp(-q / 1.5) * chiff_shape * (0.5 + rng.random(nF))
    # legato portamento between notes (one-pole glide on the pitch contour)
    alpha = 1.0 - math.exp(-dt / 0.022)
    ps = p.copy()
    for i in range(1, nT):
        ps[i] = ps[i - 1] + alpha * (p[i] - ps[i - 1])
    # delayed, slightly irregular vibrato with matching tremolo
    vr = np.clip((since - 0.18) / 0.35, 0.0, 1.0)
    ph = 2 * np.pi * 5.3 * t + 0.6 * np.sin(2 * np.pi * 0.7 * t)
    f0_tr = hz(ps + 0.2 * vr * np.sin(ph))
    env = env * (1.0 + 0.05 * vr * np.sin(ph))
    h_amps = [1.0, 0.55, 0.32, 0.20, 0.12, 0.07, 0.04, 0.025]   # flute/erhu blend
    for k, hk in enumerate(h_amps, start=1):
        bright = np.power(np.maximum(env, 1e-9), 0.12 * (k - 1))  # louder means brighter
        add_track(0, k * f0_tr, hk * env * bright, 15.0 + 0.7 * k)
    # continuous soft breath noise riding the melody envelope
    S += 0.012 * chiff_shape[:, None] * env[None, :] * rng.random((nF, nT))

    # ---- spectral hall: frequency-dependent decaying tail -------------------------
    g_r = np.exp(-dt / (0.9 / (1.0 + F / 3000.0)))
    R = np.empty_like(S)
    R[:, 0] = S[:, 0]
    for i in range(1, nT):
        R[:, i] = np.maximum(S[:, i], R[:, i - 1] * g_r)
    S = np.sqrt(S * S + (0.22 * R) ** 2)

    # ---- gentle global fade-out, then dB conversion ---------------------------------
    tail = np.clip((t[-1] - t) / 0.4, 0.0, 1.0)
    S *= (0.03 + 0.97 * np.sin(0.5 * np.pi * tail) ** 2)[None, :]

    peak = float(np.max(S))
    if not np.isfinite(peak) or peak <= 0.0:
        return np.full((nF, nT), -80.0)
    D = 20.0 * np.log10(S / peak + 1e-12)
    D = np.nan_to_num(D, nan=-80.0, neginf=-80.0, posinf=0.0)
    return np.clip(D, -80.0, 0.0).astype(np.float64)
