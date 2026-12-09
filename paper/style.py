"""Shared plotting style and helpers for the paper figures.

Every text element is checked at save time so that no figure contains dashes, brackets or semicolons.
Figures are written to outputs/figures/.
"""
import os
import sys
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Text
import numpy as np
import scipy.signal as sps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "outputs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
from render import load_wav_16k as load_wav_normalized  # noqa: E402  identical loader

# Palette: validated categorical order from the dataviz reference palette
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
VIOLET = "#6250d6"
RED = "#e34948"
BLUE_LIGHT = "#9ec5f4"
GRAY = "#a8a7a2"
GRAY_LIGHT = "#dcdbd6"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#ebeae6"
SURFACE = "#ffffff"

FULL_W = 6.75  # ICML two-column figure width in inches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "axes.labelsize": 7.5,
    "axes.labelcolor": INK2,
    "axes.edgecolor": "#c9c8c3",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
})

FORBIDDEN = set("()[]{};；（）【】—–―‒:：")




def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


def check_text(fig, stem):
    bad = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and any(ch in FORBIDDEN for ch in s):
            bad.append(s)
    if bad:
        raise ValueError(f"{stem}: forbidden characters in figure text: {bad}")


def save(fig, stem):
    fig.canvas.draw()
    check_text(fig, stem)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.04,
                    facecolor=SURFACE)
    plt.close(fig)
    print("saved", stem)


def panel_title(ax, letter, title, pad=6):
    ax.set_title(f"{letter}   {title}", loc="left", pad=pad, color=INK, fontsize=8.5, fontweight="bold")


def light_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def hbar_with_ci(ax, y, k, n, color, small=False, label_fmt="{k}/{n}", height=0.62, xmax=100):
    acc = 100.0 * k / n if n else 0.0
    lo, hi = wilson(k, n)
    if small:
        ax.barh(y, acc, height=height, color=SURFACE, edgecolor=color, hatch="//////", lw=0.8, zorder=2)
    else:
        ax.barh(y, acc, height=height, color=color, edgecolor="none", zorder=2)
    ax.plot([lo, hi], [y, y], color=INK, lw=0.7, zorder=3, solid_capstyle="butt")
    ax.plot([lo, lo], [y - 0.13, y + 0.13], color=INK, lw=0.7, zorder=3)
    ax.plot([hi, hi], [y - 0.13, y + 0.13], color=INK, lw=0.7, zorder=3)
    ax.text(min(hi, xmax) + 2.5, y, label_fmt.format(k=k, n=n), va="center", ha="left", fontsize=6.6,
            color=INK2, zorder=4)


def stft_db(wav_path, win=128, hop=20, nfft=1024, preemph=0.97, trim=False, pad=0.05):
    sr, y = load_wav_normalized(wav_path, target_sr=16000, trim=trim, pad_sec=pad)
    if preemph > 0:
        y = np.append(y[0], y[1:] - preemph * y[:-1])
    f, t, Z = sps.stft(y, fs=sr, window="hann", nperseg=win, noverlap=win - hop, nfft=nfft)
    S = 20.0 * np.log10(np.abs(Z) + 1e-10)
    S -= float(np.max(S))
    return f, t, S


def show_spec(ax, f, t, S, floor=-55.0, fmax=8000.0, cmap="Greys", khz=True):
    m = f <= fmax
    fy = f[m] / 1000.0 if khz else f[m]
    ax.pcolormesh(t, fy, S[m, :], vmin=floor, vmax=0.0, cmap=cmap, shading="gouraud", rasterized=True)
    ax.set_ylim(0, fy[-1])
    ax.set_xlim(t[0], t[-1])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#c9c8c3")
        s.set_linewidth(0.6)


def npy_canvas(path):
    S = np.load(path)
    freqs = np.linspace(0, 8000, S.shape[0])
    times = np.arange(S.shape[1]) / 125.0
    return freqs, times, S


def rbox(fig, x, y, w, h, fc, ec, lw=0.8, r=0.012):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", transform=fig.transFigure,
                       facecolor=fc, edgecolor=ec, lw=lw, zorder=-5)
    fig.add_artist(p)
    return p


def farrow(fig, x0, y0, x1, y1, color=INK2, lw=1.1, style="-|>", rad=0.0):
    from matplotlib.patches import FancyArrowPatch
    a = FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle=style, mutation_scale=9,
                        color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=5)
    fig.add_artist(a)


def spec_axes(fig, rect, f, t, S, floor=-55, fmax=8000, khz=True, cmap="Greys", ticks=False):
    ax = fig.add_axes(rect)
    show_spec(ax, f, t, S, floor=floor, fmax=fmax, khz=khz, cmap=cmap)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    return ax


def mark(ax, x0, x1, y0, y1, color, label, where="top", ls="-"):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, lw=1.1, ls=ls, zorder=4))
    if label:
        ty = y1 if where == "top" else y0
        ax.text((x0 + x1) / 2, ty + (0.15 if where == "top" else -0.15), label, color=color, fontsize=6.0,
                fontweight="bold", ha="center", va="bottom" if where == "top" else "top", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.9))
