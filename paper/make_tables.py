"""Recreate the three tables in the main text of the paper from the files in this repository.

Usage:
    python paper/make_tables.py

Table 1 is counted from the item list, Table 2 is read from the released model answers, and Table 3 is computed
from the song measurements and the two judges in paper/assets/songs. Tables are printed and also written to
outputs/tables.md.
"""
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "paper", "assets", "songs")
MAN = json.load(open(os.path.join(ROOT, "data", "manifests", "spectrobench_500.json"), encoding="utf-8"))
MODELS = [("gpt-6.2-astra", "GPT-6.2 Astra"), ("gemini-4-neon", "Gemini 4 Neon"), ("claude-opus-5-5", "Claude Opus 5.5"),
          ("gemini-4-carbon", "Gemini 4 Carbon")]


def md(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def table1():
    """Item counts and the range of lengths, per task."""
    t = lambda task, sub=None: [x for x in MAN if x["task"] == task and (sub is None or x.get("subtask") == sub)]
    nw = lambda xs: sorted({int(x["nwords"]) for x in xs})
    nn = lambda xs: sorted({len(x["notes"]) for x in xs})
    r3, d2 = t("R3"), t("D2")
    mel, d3 = t("R4", "random_melody"), t("D3")
    opts = {len(x["options_mc10"]) for x in t("R1")}
    rows = [
        ["Read, real word", len(t("R1")), f"picture, then picture and {opts.pop()} options", "the word"],
        ["Read, made-up word", len(t("R2")), f"picture and {len(t('R2')[0]['options'])} options", "one option"],
        [f"Read, phrase of {nw(r3)[0]} to {nw(r3)[-1]} words", len(r3), "picture", "the words"],
        ["Read, Chinese tones", len(t("R4", "mandarin_tone")), "picture of four syllables", "four tones"],
        ["Read, chord type", len(t("R4", "chord_mc4")), f"picture and {len(t('R4', 'chord_mc4')[0]['options'])} options", "one option"],
        ["Read, melody", len(mel), f"picture of {nn(mel)[0]} to {nn(mel)[-1]} notes", "the notes"],
        ["Draw, word", len(t("D1")), "the word", "code that draws it"],
        [f"Draw, phrase of {nw(d2)[0]} to {nw(d2)[-1]} words", len(d2), "the phrase", "code that draws it"],
        ["Draw, melody", len(d3), f"{nn(d3)[0]} to {nn(d3)[-1]} notes and their lengths", "code that draws it"],
    ]
    total = sum(r[1] for r in rows)
    return md(["Task", "Items", "The model gets", "The model gives"], rows) + f"\n\nTotal: {total} items."


def table2(words=("unpublished", "reflect", "paddock", "swinging", "plant")):
    """Answers to selected real words with no options."""
    rec = {}
    for m, _ in MODELS:
        for line in open(os.path.join(ROOT, "results", "model_outputs", f"{m}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r.get("ok") and r.get("eval_mode") == "read" and r.get("task") == "R1_open":
                rec[(m, r["base_id"])] = r  # later records replace earlier attempts, as in spectrobench/score_all.py
    by_word = {x["ground_truth_word"]: x["id"] for x in MAN if x["task"] == "R1"}
    rows = []
    for w in words:
        cells = []
        for m, _ in MODELS:
            a = re.sub(r"[^a-z ]", "", str(rec.get((m, by_word[w]), {}).get("final_answer", "")).lower()).strip()
            cells.append(f"**{a}**" if a == w else a)
        rows.append([w] + cells)
    return md(["Spoken word"] + [n for _, n in MODELS], rows)


SONGS = ["song1_synth_ballad", "song2_folk_waltz", "song3_blues_jazz"]
VERSIONS = [("none_r0", "First draft"), ("vlm_r2", "After visual critic"), ("nonllm_r2", "After metric critic")]


def table3():
    """Lyric words heard, key, tempo error and how often each version was ranked best."""
    meas = lambda s, v: json.load(open(os.path.join(A, "measurements", f"{s}__{v}__nonllm.json")))
    judges = [json.load(open(os.path.join(A, "judges", f"{j}.json")))["within_song_blind_ranks"] for j in ("claude-opus-5-5", "gpt-6.2-sol")]
    rows = []
    for v, name in VERSIONS:
        n_words = [len(meas(s, "none_r0")["target_lyrics"].replace(",", " ").split()) for s in SONGS]
        heard = sum(round(meas(s, v)["word_recall"] * n) for s, n in zip(SONGS, n_words))
        key = sum(meas(s, v)["detected_key"] == meas(s, v)["target_key"] for s in SONGS)
        tempo = float(np.mean([abs(meas(s, v)["est_bpm"] - meas(s, v)["target_bpm"]) for s in SONGS]))
        best = sum(r["rank_decoded"]["first"] == v for J in judges for r in J)
        rows.append([name, f"{heard} of {sum(n_words)}", f"{key} of {len(SONGS)}", f"{tempo:.1f} beats per minute",
                     f"{best} of {len(SONGS) * len(judges)}"])
    return md(["Version", "Lyric words heard", "Key correct", "Tempo error", "Ranked best"], rows)


if __name__ == "__main__":
    out = "\n\n".join([f"## Table 1. The 500 items of SpectroBench\n\n{table1()}",
                       f"## Table 2. Selected answers with no options given\n\n{table2()}",
                       f"## Table 3. Three English songs\n\n{table3()}"])
    print(out)
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    open(os.path.join(ROOT, "outputs", "tables.md"), "w", encoding="utf-8").write(out + "\n")
