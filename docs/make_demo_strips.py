"""Render the showcase strips in docs/demos from the exact spectrogram arrays the models wrote.

Each array has 513 pitch rows from 0 to 8 kHz and one column per 8 ms, in dB. It is what the model's code returned.
It was turned into sound only by Griffin-Lim, with no audio library and no synthesizer.

Usage:
    python docs/make_demo_strips.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANVAS = os.path.join(ROOT, "casestudy")
OUT = os.path.join(ROOT, "docs", "demos")
PIECES = [
    ("moonlit_bamboo", "instrumental/canvases/gemini-4-neon__orig_moonlit_pentatonic.npy", 4000),
    ("midnight_jazz_waltz", "instrumental/canvases/gemini-4-neon__orig_jazz_waltz.npy", 4000),
    ("nocturne_in_d_minor", "instrumental/canvases/claude-opus-5-5__orig_nocturne_dminor.npy", 4000),
    ("starlight", "songs/canvases/song1_synth_ballad__vlm_r2.npy", 8000),
    ("blue_rain", "songs/canvases/song3_blues_jazz__vlm_r2.npy", 8000),
    ("xingguang_starlight", "songs_zh/canvases/zh2_mandopop_piano__r2.npy", 8000),
]

if __name__ == "__main__":
    for name, rel, fmax in PIECES:
        S = np.load(os.path.join(CANVAS, rel))
        rows = int(round(fmax / 8000 * (S.shape[0] - 1))) + 1
        fig = plt.figure(figsize=(8, 1.6), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(S[:rows], origin="lower", aspect="auto", cmap="magma", vmin=-70, vmax=0,
                  extent=(0, S.shape[1] * 0.008, 0, fmax / 1000), interpolation="bilinear")
        ax.axis("off")
        fig.savefig(os.path.join(OUT, f"{name}.png"))
        plt.close(fig)
        print("saved", name)
