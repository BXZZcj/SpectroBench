"""Recreate every figure in the main text of the paper from the files in this repository.

Usage:
    python paper/make_figures.py            # all eight figures
    python paper/make_figures.py 4 5 7      # selected figures, by their number in the paper

Figures are written to outputs/figures/ as PDF and PNG. Figures 2 and 3 show items synthesized with Apple system
voices, which are not shipped, so run `python dataset/synthesize_local.py` on a Mac first. All other figures use
only shipped files. Numbers are computed from results/ and paper/assets/songs, never typed in by hand.
"""
import sys, os, json, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import *  # noqa
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
A = os.path.join(ROOT, "paper", "assets")
B = os.path.join(ROOT, "data")
MS = ["gpt-6.2-astra", "gemini-4-neon", "claude-opus-5-5", "gemini-4-carbon", "minimax-m3", "deepseek-v4-vision"]
NAME = dict(zip(MS, ["GPT 6.2 Astra", "Gemini 4 Neon", "Claude Opus 5.5", "Gemini 4 Carbon", "MiniMax M3", "DeepSeek V4 Vision"]))
MAN = {x["id"]: x for x in json.load(open(f"{B}/manifests/spectrobench_500.json"))}
SUM = json.load(open(f"{ROOT}/results/summary.json"))["models"]
ASR = {r["id"]: r for r in json.load(open(f"{ROOT}/results/draw_asr_results.json"))}
ORD_R = sorted(MS, key=lambda m: -SUM[m]["reading"]["Read_macro"])
ORD_D = sorted(MS, key=lambda m: -SUM[m]["drawing"]["Draw_macro"])
REC = {m: {(r["id"], r["eval_mode"]): r for r in map(json.loads, open(f"{ROOT}/results/model_outputs/{m}.jsonl")) if r.get("ok")} for m in MS}


# Bar style chosen by the user: soft fills, black outline, hard black drop shadow, monospace text.
import matplotlib.patheffects as pe
from matplotlib.colors import to_hex, to_rgb
SOFT = {to_hex(BLUE): "#86afe3", to_hex(GRAY): "#d3d0c8", to_hex(AQUA): "#7ccdaa", to_hex(VIOLET): "#a99de8", to_hex(YELLOW): "#f6d46e"}
BAR_RC = {"font.family": "monospace", "font.monospace": ["Menlo", "DejaVu Sans Mono"]}
SHADOW = [pe.SimplePatchShadow(offset=(1.6, -1.6), shadow_rgbFace="black", alpha=1.0), pe.Normal()]


def lighten(c, f=0.5):
    return to_hex([1 - (1 - x) * f for x in to_rgb(c)])


def style_bars(fig):
    """Restyle every bar and legend patch in the figure."""
    from matplotlib.patches import Rectangle
    from matplotlib.text import Text
    for t in set(fig.findobj(Text)):
        t.set_fontsize(t.get_fontsize() * 0.85)  # monospace glyphs are wider
    for ax in fig.axes:
        for b in ax.patches:
            if isinstance(b, Rectangle):
                fc = to_hex(b.get_facecolor()[:3])
                b.set_facecolor(SOFT.get(fc, fc)); b.set_edgecolor(INK); b.set_linewidth(0.7); b.set_path_effects(SHADOW)
        lg = ax.get_legend()
        for leg in [lg] + list(fig.legends):
            if leg is None: continue
            for h in leg.legend_handles:
                if isinstance(h, Rectangle):
                    fc = to_hex(h.get_facecolor()[:3]); h.set_facecolor(SOFT.get(fc, fc)); h.set_edgecolor(INK); h.set_linewidth(0.6)


def words(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s or "").lower()).split()


def overlap(ref, hyp):
    return sum((collections.Counter(words(ref)) & collections.Counter(words(hyp))).values())


def phrase_hits(m, task, n=None):
    """(hits, total) words of the phrase found in the answer, order ignored."""
    ids = [i for i, x in MAN.items() if x["task"] == task and (n is None or x["nwords"] == n)]
    tot = sum(MAN[i]["nwords"] for i in ids)
    if task == "R3":
        return (sum(overlap(MAN[i]["ground_truth"], REC[m][(i, "read")].get("final_answer")) for i in ids), tot)
    return tuple(sum(overlap(MAN[i]["ground_truth"], ASR.get(f"{m}__{i}", {}).get(k)) for i in ids)
                 for k in ("whisper_norm", "wav2vec2_norm")) + (tot,)


def wav_spec(path, **k):
    return stft_db(path, **{**dict(win=128, hop=20, trim=False), **k})


def drawn(m, i):
    """Audio of a drawing, recreated from the released code exactly as in spectrobench/score_drawing.py."""
    from score_drawing import _worker_synth
    root = os.path.join(ROOT, "outputs", "painted_wavs")
    p = os.path.join(root, m, f"{i}_gl.wav")
    if not os.path.exists(p):
        _worker_synth((m, MAN[i], REC[m][(i, "draw")].get("final_answer", ""), root, False))
    return p


def need(path):
    """Stop with a clear message when a locally generated file is missing."""
    if not os.path.exists(path):
        sys.exit(f"Missing {os.path.relpath(path, ROOT)}. Run `python dataset/synthesize_local.py` on a Mac first.")
    return path


def f1():
    fig = plt.figure(figsize=(FULL_W, 2.95))
    rbox(fig, 0.005, 0.515, 0.99, 0.475, "#f5f8fd", "#d6e4f7")
    rbox(fig, 0.005, 0.01, 0.99, 0.485, "#fbf7f1", "#efe1cf")
    for y, t, s, c in ((0.95, "READ", "picture in\nanswer out", BLUE), (0.455, "DRAW", "request in\npicture out", "#b4541f")):
        fig.text(0.02, y, t, fontsize=9.5, fontweight="bold", color=c, va="top")
        fig.text(0.02, y - 0.085, s, fontsize=6.6, color=INK2, va="top", linespacing=1.35)
    f, t, S = wav_spec(f"{B}/wavs/R1/R1_030.wav")
    ax = spec_axes(fig, [0.15, 0.585, 0.2, 0.31], f, t, S)
    ax.set_title("a real person says one word", fontsize=6.6, fontweight="normal", color=INK2, pad=3, loc="center")
    ax.set_xlabel("time", fontsize=5.8, color=MUTED, labelpad=1); ax.set_ylabel("pitch", fontsize=5.8, color=MUTED, labelpad=1)
    farrow(fig, 0.36, 0.74, 0.405, 0.74)
    rbox(fig, 0.41, 0.64, 0.19, 0.2, SURFACE, BLUE, lw=1.0)
    fig.text(0.505, 0.775, "VLM", ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    fig.text(0.505, 0.695, "sees only the picture", ha="center", va="center", fontsize=6.5, color=INK2)
    farrow(fig, 0.605, 0.74, 0.65, 0.74)
    rbox(fig, 0.655, 0.67, 0.1, 0.14, SURFACE, "#c9c8c3")
    fig.text(0.705, 0.74, "“music”", ha="center", va="center", fontsize=9, fontweight="bold", color=BLUE)
    fig.text(0.785, 0.885, "400 reading items", fontsize=7, fontweight="bold", color=INK, va="top")
    fig.text(0.785, 0.83, "real words\nmade up words\nphrases\nChinese tones\nchords and melodies", fontsize=6.5, color=INK2, va="top", linespacing=1.4)
    rbox(fig, 0.13, 0.17, 0.11, 0.16, SURFACE, "#c9c8c3")
    fig.text(0.185, 0.25, "Draw\n“elephant”", ha="center", va="center", fontsize=7, color=INK, linespacing=1.35)
    farrow(fig, 0.243, 0.25, 0.268, 0.25)
    rbox(fig, 0.272, 0.15, 0.125, 0.2, SURFACE, "#b4541f", lw=1.0)
    fig.text(0.3345, 0.285, "VLM", ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    fig.text(0.3345, 0.205, "writes numpy code", ha="center", va="center", fontsize=6.2, color=INK2)
    farrow(fig, 0.4, 0.25, 0.425, 0.25)
    f, t, S = wav_spec(drawn("gpt-6.2-astra", "D1_%03d" % ELEPHANT))
    ax = spec_axes(fig, [0.43, 0.09, 0.17, 0.31], f, t, S)
    ax.set_title("the drawing", fontsize=6.6, fontweight="normal", color=INK2, pad=3, loc="center")
    farrow(fig, 0.605, 0.25, 0.65, 0.25)
    rbox(fig, 0.655, 0.15, 0.105, 0.2, SURFACE, "#c9c8c3")
    fig.text(0.7075, 0.295, "played as audio", ha="center", va="center", fontsize=5.9, color=INK2)
    fig.text(0.7075, 0.245, "recognizer hears", ha="center", va="center", fontsize=5.9, color=INK2)
    fig.text(0.7075, 0.19, "“elephant”", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#b4541f")
    fig.text(0.785, 0.385, "100 drawing items", fontsize=7, fontweight="bold", color=INK, va="top")
    fig.text(0.785, 0.33, "words\nphrases\nmelodies", fontsize=6.5, color=INK2, va="top", linespacing=1.4)
    save(fig, "figure1_overview")


ELEPHANT = next(int(i[3:]) for i, x in MAN.items() if x["task"] == "D1" and x["ground_truth"] == "elephant")


def f2():
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 3.9), layout="constrained")
    ch = next(i for i, x in MAN.items() if x.get("subtask") == "chord_mc4")
    me = next(i for i, x in MAN.items() if x.get("subtask") == "random_melody")
    r3 = next(i for i, x in MAN.items() if x["ground_truth" if "ground_truth" in x else "id"] == "six smooth stones")
    P = [("a", "Real word", "R1", "R1_055", "paddock", "which word?", 8000), ("b", "Made up word", "R2", "R2_001", "mahv", "four options", 8000),
         ("c", "Phrase", "R3", r3, "six smooth stones", "which words?", 8000), ("d", "Chinese tones", "R4", "R4_001", "3 1 2 4", "which four tones?", 1800),
         ("e", "Chord", "R4", ch, MAN[ch]["ground_truth_quality"].lower(), "which chord type?", 2000), ("f", "Melody", "R4", me, " ".join(MAN[me]["notes"]), "which notes?", 2000)]
    for ax, (l, t0, d, i, ans, q, fm) in zip(axes.flat, P):
        nb = fm < 8000
        f, t, S = wav_spec(need(f"{B}/wavs/{d}/{i}.wav"), **(dict(win=800, hop=64, nfft=2048, preemph=0.0) if nb else {}))
        show_spec(ax, f, t, S, fmax=fm, khz=not nb)
        ax.set_ylabel("Pitch, Hz" if nb else "Pitch, kHz", fontsize=6.6); ax.set_xlabel("Time, s", fontsize=6.6, labelpad=1)
        ax.tick_params(labelsize=6)
        ax.set_title(f"{l}   {t0}, {q}", fontsize=7.2, loc="left", pad=3)
        ax.text(0.98, 0.95, "answer  " + ans, transform=ax.transAxes, ha="right", va="top", fontsize=6.4, fontweight="bold", color=BLUE,
                bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.9))
    save(fig, "figure3_read_tasks")


def f3():
    with plt.rc_context(BAR_RC):
        return _f3()


def _f3():
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 3.7), sharey=True)
    ys = np.arange(6)[::-1]
    g = lambda m, t: SUM[m]["reading"][t]
    P = [("a", "Real word, ten options", lambda m: (g(m, "R1_mc10")["k"], 100), 10, lambda m: g(m, "R1_mc10_text_only")["acc"]),
         ("b", "Real word, no options", lambda m: (g(m, "R1_open")["k"], 100), None, None),
         ("c", "Made up word", lambda m: (g(m, "R2")["k"], 100), 25, lambda m: g(m, "R2_text_only")["acc"]),
         ("d", "Words of a phrase", lambda m: phrase_hits(m, "R3"), None, None),
         ("e", "Chinese tones", lambda m: (g(m, "R4_tone")["tone_k"], 200), 25, None),
         ("f", "Chord type", lambda m: (g(m, "R4_chord")["k"], 25), 25, lambda m: g(m, "R4_chord_text_only")["acc"]),
         ("g", "Melody notes", lambda m: (g(m, "R4_melody")["note_k"], g(m, "R4_melody")["note_n"]), None, None)]
    for ax, (l, t, fn, ch, nt) in zip(axes.flat, P):
        light_grid(ax)
        for y, m in zip(ys, ORD_R):
            k, n = fn(m)
            c = BLUE if m in MS[:4] else GRAY
            hbar_with_ci(ax, y, k, n, c, label_fmt="{k}/{n}" if n != 100 else "{k}%")
            if nt:
                ax.plot(100 * nt(m), y, marker="D", ms=3.6, color=ORANGE, mec=SURFACE, mew=0.6, zorder=6)
        if ch:
            ax.axvline(ch, color=ORANGE, lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)
        ax.set_xlim(0, 135); ax.set_xticks([0, 50, 100]); ax.set_ylim(-0.6, 5.6); ax.tick_params(axis="y", length=0)
        ax.set_title(f"{l}  {t}", fontsize=7.6, color=INK, loc="left", pad=5)
    for ax in axes[:, 0]:
        ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in ORD_R])
    for ax in axes[1, :3]:
        ax.set_xlabel("Correct, %")
    axes[0, 3].set_xlabel("Correct, %")
    ax = axes[1, 3]; ax.axis("off")
    ax.legend(handles=[Patch(color=BLUE, label="four strongest models"), Patch(color=GRAY, label="two weaker models"),
                       Line2D([], [], ls="", marker="D", color=ORANGE, ms=4, label="same question,\nno picture"),
                       Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (1.5, 1.5)), label="chance"),
                       Line2D([], [], color=INK, lw=0.8, label="95% interval")], loc="center", fontsize=7, labelspacing=0.8)
    fig.tight_layout(h_pad=1.2, w_pad=0.5)
    style_bars(fig); fig.tight_layout(h_pad=1.2, w_pad=0.5); save(fig, "figure4_reading_results")


def f4():
    with plt.rc_context(BAR_RC):
        return _f4()


def _f4():
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ids = [i for i, x in MAN.items() if x["task"] == "D1"]
    def d1(m):
        r = [ASR.get(f"{m}__{i}", {}) for i in ids]
        return [sum(x.get(k, False) for x in r) for k in ("whisper_exact", "wav2vec2_exact", "dual_exact")]
    ys = np.arange(6)[::-1] * 1.0
    ax = axes[0]; light_grid(ax)
    order = sorted(MS, key=lambda m: -(d1(m)[0] + d1(m)[1]))
    for y, m in zip(ys, order):
        for j, (c, k) in enumerate(zip((BLUE, AQUA, VIOLET), d1(m))):
            yy = y + (1 - j) * 0.27
            ax.barh(yy, 100 * k / 60, height=0.21, color=c, zorder=2)
            ax.text(100 * k / 60 + 1.5, yy, f"{k}", va="center", fontsize=5.6, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xlabel("Drawn words heard correctly, %"); panel_title(ax, "a", "60 words")
    ax.legend(handles=[Patch(color=BLUE, label="Whisper"), Patch(color=AQUA, label="wav2vec 2.0"), Patch(color=VIOLET, label="both, same word")],
              loc="lower right", fontsize=6.4, handlelength=1)
    ax = axes[1]; light_grid(ax)
    order = sorted(MS, key=lambda m: -sum(phrase_hits(m, "D2")[:2]))
    for y, m in zip(ys, order):
        a_, b_, n = phrase_hits(m, "D2")
        for yy, c, k in ((y + 0.15, BLUE, a_), (y - 0.15, AQUA, b_)):
            ax.barh(yy, 100 * k / n, height=0.24, color=c, zorder=2); ax.text(100 * k / n + 1.5, yy, f"{k}", va="center", fontsize=5.6, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in order], fontsize=6.4); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xlabel("Words heard correctly, %"); panel_title(ax, "b", "70 words in 20 phrases")
    ax = axes[2]; light_grid(ax)
    order = sorted(MS, key=lambda m: -SUM[m]["drawing"]["D3"]["notes_within_50c_k"])
    for y, m in zip(ys, order):
        k = SUM[m]["drawing"]["D3"]["notes_within_50c_k"]
        ax.barh(y, k / 2, height=0.5, color=YELLOW, zorder=2); ax.text(k / 2 + 1.5, y, f"{k}", va="center", fontsize=6, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in order], fontsize=6.4); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 115); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Notes in tune, %"); panel_title(ax, "c", "200 notes in 20 melodies")
    style_bars(fig); save(fig, "figure5_drawing_results")


def f5():
    from PIL import Image
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 3.5), layout="constrained")
    gid = lambda w: next(i for i, x in MAN.items() if x["task"][0] == "D" and x["ground_truth"] == w)
    from sandbox import execute_paint_code
    for ax, (m, w, lab, col) in zip(axes[0], (
            ("gpt-6.2-astra", "bird", "both recognizers hear “bird”", AQUA),
            ("claude-opus-5-5", "hollow lantern", "both recognizers hear it", AQUA),
            ("gpt-6.2-astra", "eight copper buckets", "both recognizers hear it", AQUA),
            ("claude-opus-5-5", "frozen purple berries fill bowls", "Whisper hears it, wav2vec 2.0\nwrites “frosen” and “balls”", BLUE))):
        i = gid(w); r = ASR[f"{m}__{i}"]
        code = re.findall(r"```(?:python)?\s*\n(.*?)```", REC[m][(i, "draw")]["text"], re.S | re.I)[-1]
        Sd, err = execute_paint_code(code); assert not err, err
        show_spec(ax, np.linspace(0, 8000, Sd.shape[0]), np.arange(Sd.shape[1]) / 125.0, Sd, floor=-60)
        ax.set_title((w if len(w) < 25 else "frozen purple berries\nfill bowls") + ", " + NAME[m].split(" 5.5")[0].split(" Astra")[0] if False else (w if len(w) < 25 else "frozen purple berries\nfill bowls"), fontsize=7.2, loc="left")
        ax.set_xlabel(NAME[m] + "\n" + lab, fontsize=6.1, color=col, labelpad=3)
    f, t, S = stft_db(f"{A}/mus_mel_08.wav", win=960, hop=64, nfft=4096, preemph=0.0, trim=True)
    show_spec(axes[1, 0], f, t, S, fmax=1100, khz=False)
    for k, nm in enumerate(("naive_mu_scale", "guided_mu_scale")):
        axes[1, 1 + k].imshow(np.asarray(Image.open(f"{A}/{nm}.jpg").convert("L")), cmap="gray", aspect="auto", extent=(0, 1, 0, 1))
    fr, tt, Sd = npy_canvas(f"{A}/gemini-4-neon__mu_scale.npy"); show_spec(axes[1, 3], fr, tt, Sd, floor=-60, fmax=1100, khz=False)
    for ax, t, s, c in zip(axes[1], ("Real C major scale", "Image model, no pitches given", "Image model, pitches given", "Gemini 4 Neon, code"),
                           ("orange ticks mark the true notes", "looks right, no note in tune", "right shape, about two keys high", "every note in tune"), (INK2, ORANGE, ORANGE, AQUA)):
        ax.set_title(t, fontsize=7.2, loc="left"); ax.set_xlabel(s, fontsize=6.3, color=c, labelpad=3)
    for ax in (axes[1, 0], axes[1, 3]):
        for k in (0, 2, 4, 5, 7, 9, 11, 12):
            for a in (dict(xmax=0.045), dict(xmin=0.955)):
                ax.axhline(261.63 * 2 ** (k / 12), color=ORANGE, lw=1.6, solid_capstyle="butt", **a)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#c9c8c3"); sp.set_linewidth(0.6)
    save(fig, "figure6_drawing_gallery")


def f6():
    """Line chart style chosen by the user: lavender panel, white grid, large round markers, boxed legend on the right."""
    LB, LO, PANEL = "#4472c4", "#ed7d31", "#eaeaf2"
    fig = plt.figure(figsize=(FULL_W, 2.35), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 0.32])
    def style(ax):
        ax.set_facecolor(PANEL); ax.grid(True, color="white", lw=1.0, zorder=0); ax.set_axisbelow(True)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.tick_params(length=0)
    ax = fig.add_subplot(gs[0, 0]); style(ax); ys = np.arange(6)[::-1]
    for y, m in zip(ys, MS):
        k, n = phrase_hits(m, "R3"); a_, b_, q = phrase_hits(m, "D2"); r, d = 100 * k / n, 50 * (a_ + b_) / q
        ax.plot([r, d], [y, y], color="#b8b8c8", lw=1.2, zorder=2)
        ax.plot(r, y, "o", ms=8, color=LB, zorder=4); ax.plot(d, y, "D", ms=7, color=LO, zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in MS]); ax.set_xlim(-4, 100); ax.set_ylim(-0.6, 5.6)
    ax.set_xlabel("Words correct, %"); panel_title(ax, "a", "Each model")
    ax = fig.add_subplot(gs[0, 1]); style(ax); L = [2, 3, 4, 5]
    rd = [100 * sum(phrase_hits(m, "R3", n)[0] for m in MS[:4]) / sum(phrase_hits(m, "R3", n)[1] for m in MS[:4]) for n in L]
    dr = [50 * sum(sum(phrase_hits(m, "D2", n)[:2]) for m in MS[:4]) / sum(phrase_hits(m, "D2", n)[2] for m in MS[:4]) for n in L]
    print("len read", rd, "draw", dr)
    ax.plot(L, rd, color=LB, lw=1.2, marker="o", ms=9, zorder=3); ax.plot(L, dr, color=LO, lw=1.2, marker="D", ms=7.5, zorder=3)
    ax.set_xticks(L); ax.set_xlim(1.6, 5.4); ax.set_ylim(0, 100); ax.set_xlabel("Phrase length, number of words"); ax.set_ylabel("Words correct, %")
    panel_title(ax, "b", "Four strongest models together")
    lax = fig.add_subplot(gs[0, 2]); lax.set_xticks([]); lax.set_yticks([])
    for sp in lax.spines.values(): sp.set_visible(True); sp.set_color("#d4d4dc"); sp.set_linewidth(0.8)
    lax.legend(handles=[Line2D([], [], color=LB, lw=1.2, marker="o", ms=6, label="reading"), Line2D([], [], color=LO, lw=1.2, marker="D", ms=5.5, label="drawing")],
               loc="center", frameon=False, labelspacing=3.0, handlelength=1.6, fontsize=7)
    save(fig, "figure7_read_vs_draw")


def f0():
    """How to read a spectrogram, for Section 3.1."""
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.45), layout="constrained")
    ax = axes[0, 0]
    f, t, S = wav_spec(f"{A}/real_open_01.wav")
    m = (t >= 0.3) & (t <= 1.0)
    show_spec(ax, f, t[m], S[:, m])
    mark(ax, 0.40, 0.58, 4.4, 7.8, RED, "s, hiss", where="bottom")
    mark(ax, 0.59, 0.70, 0.25, 2.6, BLUE, "i, vowel bands")
    mark(ax, 0.70, 0.86, 0.3, 3.9, YELLOW, "k, air blocked", ls=(0, (2, 1.5)))
    mark(ax, 0.87, 0.995, 4.4, 7.8, RED, "s, hiss", where="bottom")
    ax.set_xlabel("Time, s"); ax.set_ylabel("Pitch, kHz")
    panel_title(ax, "a", "A person says “six”")
    ax.text(0.305, 3.75, "darker means louder", fontsize=6.0, color=INK2, va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))

    ax = axes[0, 1]
    f, t, S = wav_spec(need(f"{B}/wavs/examples/len3_01.wav"), trim=True)
    show_spec(ax, f, t, S, fmax=4000)
    mark(ax, 0.14, 0.27, 1.85, 3.0, BLUE, "ee of see, band high")
    mark(ax, 0.62, 0.80, 0.7, 1.25, VIOLET, "oo of soon, band low", where="bottom")
    for x, w in ((0.13, "see"), (0.38, "you"), (0.72, "soon")):
        ax.text(x, 3.85, w, ha="center", va="top", fontsize=6.6, fontweight="bold", color=INK2,
                bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE, ec="none", alpha=0.9))
    ax.set_xlabel("Time, s"); ax.set_ylabel("Pitch, kHz")
    panel_title(ax, "b", "Two vowels in “see you soon”")

    ax = axes[1, 0]
    f, t, S = wav_spec(f"{B}/wavs/R4/R4_076.wav", win=800, hop=64, nfft=2048, preemph=0.0)
    show_spec(ax, f, t, S, fmax=1500, khz=False)
    ax.set_ylim(0, 1700)
    for (a, b), nm in zip(((0.09, 0.44), (0.48, 0.83), (0.87, 1.22), (1.26, 1.61)), MAN["R4_076"]["notes"]):
        ax.text((a + b) / 2, 1665, nm.replace("#", "♯"), ha="center", va="top", fontsize=6.6, fontweight="bold", color=VIOLET)
    ax.annotate("the note", xy=(0.27, 234), xytext=(0.62, 520), fontsize=6.2, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.8), bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none"))
    ax.annotate("overtones", xy=(0.36, 935), xytext=(0.52, 1330), fontsize=6.2, color=INK2, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8), bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none"))
    ax.set_xlabel("Time, s"); ax.set_ylabel("Pitch, Hz")
    panel_title(ax, "c", "Four notes of a melody")

    ax = axes[1, 1]
    f, t, S = wav_spec(need(f"{B}/wavs/R4/R4_001.wav"), win=800, hop=64, nfft=2048, preemph=0.0)
    show_spec(ax, f, t, S, fmax=1200, khz=False)
    ax.set_ylim(0, 1380)
    for (a, b), lab in zip(((0.1, 0.42), (0.66, 1.01), (1.25, 1.57), (1.82, 2.13)), ("3 dipping", "1 level", "2 rising", "4 falling")):
        ax.text((a + b) / 2, 1345, lab, ha="center", va="top", fontsize=6.2, fontweight="bold", color=VIOLET,
                bbox=dict(boxstyle="round,pad=0.18", fc=SURFACE, ec=VIOLET, lw=0.5))
    ax.set_xlabel("Time, s"); ax.set_ylabel("Pitch, Hz")
    panel_title(ax, "d", "Four Chinese tones")
    save(fig, "figure2_spectrogram_primer")


def f8():
    with plt.rc_context(BAR_RC):
        return _f8()


SONGS = [("song1_synth_ballad", "ballad"), ("song2_folk_waltz", "waltz"), ("song3_blues_jazz", "blues")]
VERSIONS = ["none_r0", "vlm_r2", "nonllm_r2"]  # first draft, after the visual critic, after the metric critic


def song_measure(sid, v):
    return json.load(open(f"{A}/songs/measurements/{sid}__{v}__nonllm.json"))


def song_lyrics():
    """Per song, lyric words heard for each version, then the number of lyric words."""
    out = {}
    for sid, name in SONGS:
        n = len(song_measure(sid, "none_r0")["target_lyrics"].replace(",", " ").split())
        out[name] = [round(song_measure(sid, v)["word_recall"] * n) for v in VERSIONS] + [n]
    return out


def song_tempo_errors():
    """Distance between measured and requested beats per minute, averaged over the three songs."""
    return [round(float(np.mean([abs(song_measure(s, v)["est_bpm"] - song_measure(s, v)["target_bpm"]) for s, _ in SONGS])), 2) for v in VERSIONS]


def song_wins():
    """For each version, how many songs each judge ranked first, Claude Opus 5.5 then gpt-6.2-sol."""
    out = []
    judges = [json.load(open(f"{A}/songs/judges/{j}.json"))["within_song_blind_ranks"] for j in ("claude-opus-5-5", "gpt-6.2-sol")]
    for v in VERSIONS:
        out.append(tuple(sum(r["rank_decoded"]["first"] == v for r in J) for J in judges))
    return out


def _f8():
    """Songs case study with horizontal spectrogram strips."""
    fig = plt.figure(figsize=(FULL_W, 6.2), layout="constrained")
    gs = fig.add_gridspec(4, 3, height_ratios=[1.25, 0.8, 0.8, 0.8])
    C = [GRAY, VIOLET, AQUA]; L = ["first draft", "visual critic", "metric critic"]
    ax = fig.add_subplot(gs[0, 0]); light_grid(ax, "y")
    rec = {k: tuple(v) for k, v in song_lyrics().items()}
    w = 0.24
    for i, (song, v) in enumerate(rec.items()):
        n = v[-1]
        for j in range(3):
            x = i + (j - 1) * (w + 0.06)
            ax.bar(x, 100 * v[j] / n, width=w, color=C[j], zorder=2)
            ax.text(x, 100 * v[j] / n + 2, f"{v[j]}", ha="center", fontsize=5.8, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{k}\n{v[-1]} words" for k, v in rec.items()], fontsize=6.6); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 115); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Lyric words heard, %")
    panel_title(ax, "a", "Lyrics heard by Whisper")
    ax = fig.add_subplot(gs[0, 1]); light_grid(ax, "y")
    for j, v in enumerate(song_tempo_errors()):
        ax.bar(j, v, width=0.55, color=C[j], zorder=2); ax.text(j, v + 1.5, f"{v:g}", ha="center", fontsize=6.3, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["first\ndraft", "visual\ncritic", "metric\ncritic"], fontsize=6.6); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 72); ax.set_ylabel("Beats per minute")
    panel_title(ax, "b", "Tempo error, lower is better")
    ax = fig.add_subplot(gs[0, 2]); light_grid(ax, "y")
    wins = song_wins()
    for j, (c1, c2) in enumerate(wins):
        ax.bar(j - 0.16, c1, width=0.26, color=C[j], zorder=2)
        ax.bar(j + 0.16, c2, width=0.26, color=lighten(SOFT.get(to_hex(C[j]), C[j])), zorder=2)
        ax.text(j, max(c1, c2) + 0.12, f"{c1 + c2} of 6", ha="center", fontsize=6.3, color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["first\ndraft", "visual\ncritic", "metric\ncritic"], fontsize=6.6); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 4.7); ax.set_yticks([0, 1, 2, 3]); ax.set_ylabel("Songs, out of 3")
    panel_title(ax, "c", "Judged best version")
    ax.legend(handles=[Patch(facecolor="#8a8984", label="Claude Opus 5.5 judge"), Patch(facecolor="#d6d5d1", label="gpt-6.2-sol judge")], loc="upper left", fontsize=6, handlelength=1)
    strips = [("song3_blues_jazz__none_r0_gl.wav", "d", "Blues song, first draft", "Oh, rain, oh, oh, oh, it's a sweet song."),
              ("song3_blues_jazz__vlm_r2_gl.wav", "e", "Blues song, after the visual critic", "The rain falls so slow. Sing a sweet song."),
              ("song3_blues_jazz__nonllm_r2_gl.wav", "f", "Blues song, after the metric critic", "Blue rain falls so slow. Sing a sweet song.")]
    for k, (fn, l, title, heard) in enumerate(strips):
        ax = fig.add_subplot(gs[1 + k, :])
        f, t, S = stft_db(f"{A}/songs/wavs/{fn}", win=256, hop=64, nfft=1024, preemph=0.97)
        show_spec(ax, f, t, S)
        ax.set_xlim(0, 12); ax.set_yticks([0, 4, 8]); ax.set_ylabel("kHz")
        if k == 2: ax.set_xlabel("Time, s")
        else: ax.tick_params(labelbottom=False)
        ax.set_title(f"{l}   {title}", loc="left", fontsize=7.8, fontweight="bold", color=INK, pad=3)
        ax.set_title("Whisper hears “" + heard.rstrip(".") + "”", loc="right", fontsize=6.6, color=C[k] if k else INK2, pad=3, style="italic")
        for sp in ax.spines.values(): sp.set_color(C[k]); sp.set_linewidth(1.3)
    fig.legend(handles=[Patch(color=c, label=x) for c, x in zip(C, L)], loc="outside upper center", ncol=3, fontsize=7, frameon=False)
    style_bars(fig); save(fig, "figure8_songs")


FIGURES = {1: f1, 2: f0, 3: f2, 4: f3, 5: f4, 6: f5, 7: f6, 8: f8}

if __name__ == "__main__":
    for n in (sys.argv[1:] or [str(k) for k in FIGURES]):
        FIGURES[int(n)]()
