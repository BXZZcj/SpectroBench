"""Unified waveform-free spectrogram renderer for SpectroBench.

All images are pure 2D spectrograms with ZERO waveform strips and opaque sample IDs.
Supports three clean acoustic regimes:
  - speech_wideband: 0-8 kHz wideband Praat-style gray_r (R1, R2, R3)
  - tone_narrowband: 0-1800 Hz narrowband gray_r with 200 Hz grid (R4 Mandarin tones)
  - music_narrowband: 0-2000/2400 Hz narrowband gray_r with 100 Hz grid (R4 chords & melodies)
"""
import os
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram, get_window, resample_poly
from math import gcd
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)


def load_font(size):
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_wav_16k(wav_path, target_sr=16000, trim=True, pad_sec=0.06):
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0
    else:
        data = data.astype(np.float64)
    if sr != target_sr:
        g = gcd(sr, target_sr)
        data = resample_poly(data, target_sr // g, sr // g)
        sr = target_sr
    if trim and len(data) > 0:
        abs_d = np.abs(data)
        mx = float(np.max(abs_d))
        if mx > 1e-6:
            idx = np.where(abs_d > max(0.015 * mx, 1e-4))[0]
            if len(idx) > 0:
                pad = int(pad_sec * sr)
                data = data[max(0, idx[0] - pad) : min(len(data), idx[-1] + pad)]
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    if peak > 1e-6:
        data = data / peak * 0.95
    return sr, data


def compute_stft_norm(data, sr, win_ms, hop_ms, nfft, preemph=0.97, fmax=8000, dyn_range=55.0):
    sig = np.append(data[0], data[1:] - preemph * data[:-1]) if preemph > 0 else data.copy()
    nperseg = max(16, int(round(win_ms * sr / 1000.0)))
    hop = max(4, int(round(hop_ms * sr / 1000.0)))
    nfft = max(nfft, nperseg)
    f, t, Sxx = spectrogram(
        sig, fs=sr, window=get_window("hann", nperseg),
        nperseg=nperseg, noverlap=nperseg - hop, nfft=nfft, mode="magnitude",
    )
    mask = f <= fmax
    Sxx = Sxx[mask, :]
    db = 20.0 * np.log10(Sxx + 1e-10)
    peak = float(np.max(db))
    norm = np.clip((db - (peak - dyn_range)) / dyn_range, 0.0, 1.0)
    return norm[::-1, :]


def render_bench_spectrogram(data, sr, out_png, sample_id, mode="speech_wideband", fmax_override=None):
    """Render pure waveform-free spectrogram PNG with opaque sample ID title."""
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    dur = len(data) / float(sr)

    if mode == "speech_wideband":
        fmax = fmax_override or 8000
        norm = compute_stft_norm(data, sr, win_ms=5.0, hop_ms=1.0, nfft=512, preemph=0.97, fmax=fmax, dyn_range=55.0)
        spec_h = 480
        yticks = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
        grid_step = 1000
        subtitle = "Wideband Spectrogram (0-8 kHz, gray scale, 55 dB)"
    elif mode == "tone_narrowband":
        fmax = fmax_override or 1800
        norm = compute_stft_norm(data, sr, win_ms=45.0, hop_ms=3.0, nfft=2048, preemph=0.0, fmax=fmax, dyn_range=55.0)
        spec_h = 500
        yticks = list(range(0, fmax + 1, 200))
        grid_step = 200
        subtitle = f"Narrowband Spectrogram (0-{fmax} Hz, gray scale, 55 dB)"
    elif mode == "music_narrowband":
        fmax = fmax_override or 2000
        norm = compute_stft_norm(data, sr, win_ms=80.0, hop_ms=5.0, nfft=4096, preemph=0.0, fmax=fmax, dyn_range=55.0)
        spec_h = 540
        yticks = list(range(0, fmax + 1, 200))
        grid_step = 100
        subtitle = f"Narrowband Harmonic Spectrogram (0-{fmax} Hz, 100 Hz grid)"
    else:
        raise ValueError(f"Unknown mode: {mode}")

    W = 1440
    left = 128
    right = 40
    top = 56
    bottom = 66
    plot_w = W - left - right
    H = top + spec_h + bottom

    v = ((1.0 - np.clip(norm, 0.0, 1.0)) * 255.0).astype(np.uint8)
    rgb = np.stack([v, v, v], axis=-1)
    spec_img = Image.fromarray(rgb, mode="RGB").resize((plot_w, spec_h), resample=Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(spec_img, (left, top))
    draw = ImageDraw.Draw(canvas)

    f_title = load_font(20)
    f_label = load_font(15)
    f_tick = load_font(13)

    draw.text((left, 14), f"Sample {sample_id}  |  {subtitle}  |  {sr // 1000} kHz", fill=(18, 18, 18), font=f_title)
    draw.rectangle([left, top, left + plot_w, top + spec_h], outline=(35, 35, 35), width=2)

    # Subtle horizontal grid lines for accurate frequency reading
    for fhz in range(grid_step, fmax, grid_step):
        y = top + int(round((1.0 - fhz / float(fmax)) * spec_h))
        col = (195, 210, 235) if (fhz % (grid_step * 2) == 0 or mode != "music_narrowband") else (225, 232, 245)
        for px in range(left + 2, left + plot_w - 2, 10):
            draw.line([(px, y), (min(px + 5, left + plot_w - 2), y)], fill=col, width=1)

    # Y ticks
    for fhz in yticks:
        if fhz > fmax:
            continue
        y = top + int(round((1.0 - fhz / float(fmax)) * spec_h))
        draw.line([(left - 6, y), (left, y)], fill=(35, 35, 35), width=1)
        lbl = f"{fhz / 1000.0:.0f} kHz" if (mode == "speech_wideband" and fhz > 0) else (f"{fhz} Hz" if fhz > 0 else "0")
        draw.text((left - 68, y - 7), lbl, fill=(35, 35, 35), font=f_tick)

    draw.text((10, top + spec_h // 2 - 10), "Freq", fill=(20, 20, 20), font=f_label)

    # X ticks (Time in seconds)
    if dur <= 1.2:
        tstep = 0.1
    elif dur <= 2.5:
        tstep = 0.2
    elif dur <= 5.0:
        tstep = 0.5
    else:
        tstep = 1.0
    t_val = 0.0
    while t_val <= dur + 1e-6:
        x = left + int(round((t_val / max(dur, 1e-6)) * plot_w))
        if x <= left + plot_w + 2:
            draw.line([(x, top + spec_h), (x, top + spec_h + 6)], fill=(35, 35, 35), width=1)
            # Subtle vertical grid lines
            if 0 < t_val < dur - 1e-3:
                for py in range(top + 2, top + spec_h - 2, 12):
                    draw.line([(x, py), (x, min(py + 4, top + spec_h - 2))], fill=(215, 220, 230), width=1)
            draw.text((x - 14, top + spec_h + 10), f"{t_val:.1f}s", fill=(35, 35, 35), font=f_tick)
        t_val += tstep

    draw.text((left + plot_w // 2 - 42, top + spec_h + 36), "Time (seconds)", fill=(20, 20, 20), font=f_label)
    canvas.save(out_png)
    return out_png
