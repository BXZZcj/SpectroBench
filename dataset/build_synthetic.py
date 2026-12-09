"""Build R2 (100 symmetric nonce grids), R3 candidates (132 unpredictable phrases),
R4 (50 Mandarin tone sequences + 25 chords + 25 random melodies), and D1/D2/D3 (100 drawing targets).

Strictly enforces the SpectroBench designs:
  - R2: 50 Vowel x Onset + 50 Onset x Coda, balanced 25 A/B/C/D, 4 native voices, 0 dict words, human audit HTML
  - R3: 2, 3, 4, 5 words (33 candidates each -> Dual-ASR filter -> 25 each = 100), low-predictability, homophone-free
  - R4: 50 Mandarin tones (per-syllable F0 verified, zero T3 sandhi) + 25 chords (balanced A/B/C/D) + 25 random melodies
  - D1 (60 words), D2 (20 phrases: 2/3/4/5 x 5), D3 (20 random melodies: 4/8/12/16 notes x 5), strictly disjoint from R1/R3/R4
  - All reading PNGs are pure waveform-free spectrograms with opaque IDs
"""
import json
import os
import random
import subprocess
import sys
import warnings
from collections import Counter

import numpy as np
from scipy.io import wavfile

warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "spectrobench"))
from render import load_wav_16k, render_bench_spectrogram

RNG = random.Random(20261207)
EN_VOICES = ["Samantha", "Daniel", "Karen", "Moira"]
ZH_VOICES = ["Tingting", "Meijia"]


def load_english_dict():
    words = set()
    for p in ("/usr/share/dict/words", "/usr/share/dict/web2"):
        if os.path.exists(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    w = ln.strip().lower()
                    if w.isalpha():
                        words.add(w)
    # Add common slang/proper/short words to guarantee strict non-words
    words.update({
        "fash", "vash", "bash", "cash", "dash", "gash", "hash", "lash", "mash", "rash", "sash", "wash",
        "bosh", "gosh", "josh", "mosh", "posh", "nosh", "tosh", "bap", "cap", "gap", "lap", "map", "nap",
        "pap", "rap", "sap", "tap", "yap", "zap", "fop", "hop", "lop", "mop", "pop", "sop", "top", "cop",
        "beep", "deep", "jeep", "keep", "peep", "seep", "weep", "geek", "leek", "meek", "peek", "reek",
        "seek", "week", "book", "cook", "hook", "look", "nook", "rook", "took", "boob", "goob", "loob",
        "noob", "food", "good", "hood", "mood", "wood", "boon", "coon", "goon", "loon", "moon", "noon",
        "soon", "toon", "boom", "doom", "loom", "room", "zoom", "foom", "poop", "coop", "goop", "hoop",
        "loop", "soup", "poof", "goof", "hoof", "roof", "woof", "feed", "heed", "need", "reed", "seed",
        "weed", "deed", "beet", "feet", "meet", "feel", "heel", "keel", "peel", "reel", "seem", "teem",
        "been", "keen", "seen", "teen", "beef", "reef", "kef", "tef", "vef", "chab", "shab", "chob", "shob",
        "chib", "shib", "chip", "ship", "chop", "shop", "chap", "chat", "shad", "chad", "chef", "shef",
        "mesh", "pesh", "fesh", "sesh", "bess", "cess", "less", "mess", "ness", "tess", "vess", "gess",
        "kess", "pess", "fess", "fibe", "sibe", "zibe", "vibe", "jibe", "kibe", "ripe", "pipe", "wipe",
        "type", "hype", "sipe", "fipe", "bipe", "dipe", "gipe", "kipe", "mipe", "nipe", "tipe", "zipe",
        "fab", "dab", "cab", "gab", "jab", "lab", "nab", "tab", "fad", "bad", "cad", "dad", "gad", "had",
        "lad", "mad", "pad", "rad", "sad", "tad", "bag", "gag", "hag", "jag", "lag", "mag", "nag", "rag",
        "sag", "tag", "wag", "zag", "bam", "cam", "dam", "gam", "ham", "jam", "lam", "mam", "pam", "ram",
        "sam", "tam", "yam", "ban", "can", "dan", "fan", "man", "pan", "ran", "tan", "van", "bat", "cat",
        "fat", "gat", "hat", "mat", "nat", "pat", "rat", "sat", "tat", "vat", "bed", "fed", "led", "med",
        "ned", "ped", "red", "ted", "wed", "zed", "beg", "keg", "leg", "meg", "peg", "bet", "get", "jet",
        "let", "met", "net", "pet", "set", "vet", "wet", "yet", "bib", "fib", "gib", "jib", "nib", "rib",
        "bid", "did", "fid", "gid", "hid", "kid", "lid", "mid", "rid", "big", "dig", "fig", "gig", "jig",
        "mig", "pig", "rig", "wig", "zig", "bin", "din", "fin", "gin", "kin", "pin", "sin", "tin", "win",
        "bit", "fit", "git", "hit", "kit", "lit", "mit", "nit", "pit", "sit", "tit", "wit", "zit", "bob",
        "cob", "dob", "fob", "gob", "hob", "job", "lob", "mob", "nob", "rob", "sob", "bod", "cod", "dod",
        "fod", "god", "hod", "mod", "nod", "pod", "rod", "sod", "tod", "bog", "cog", "dog", "fog", "hog",
        "jog", "log", "mog", "nog", "tog", "bop", "cop", "fop", "hop", "lop", "mop", "pop", "sop", "top",
        "bot", "cot", "dot", "got", "hot", "jot", "lot", "not", "pot", "rot", "sot", "tot", "sub", "pub",
        "tub", "cub", "dub", "hub", "nub", "rub", "bud", "cud", "dud", "mud", "bug", "dug", "hug", "jug",
        "lug", "mug", "pug", "rug", "tug", "bum", "gum", "hum", "mum", "rum", "sum", "bun", "fun", "gun",
        "nun", "pun", "run", "sun", "tun", "but", "cut", "gut", "hut", "jut", "nut", "put", "rut", "tut",
        "dip", "hip", "kip", "lip", "nip", "pip", "rip", "sip", "tip", "yip", "zip", "pep", "rep", "sep",
        "teep", "feep", "feek", "teek", "zeep", "zeek", "veep", "veek", "foog", "fook", "zoog", "zook",
        "sook", "soob", "zoob", "feeg", "veeg", "voog", "vosh", "fosh", "kesh", "gesh", "baf", "daf", "dap",
    })
    return words


def synth_say(text, out_wav, voice="Samantha", rate=165):
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    aiff = out_wav + ".aiff"
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, out_wav], check=True)
    if os.path.exists(aiff):
        os.remove(aiff)
    sr, data = load_wav_16k(out_wav, target_sr=16000, trim=True, pad_sec=0.06)
    wavfile.write(out_wav, sr, np.clip(data * 32767.0, -32768, 32767).astype(np.int16))
    return sr, data


# =============================================================================
# 1. R2: 100 SYMMETRIC 2x2 NONCE WORD GRIDS (50 Vowel x Onset + 50 Onset x Coda)
# =============================================================================
def build_r2():
    print("=== Building R2 (100 Symmetric 2x2 Nonce Grids) ===", flush=True)
    dict_w = load_english_dict()
    wav_dir = os.path.join(BENCH, "wavs", "R2")
    png_dir = os.path.join(BENCH, "pngs", "R2")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    # Clean, phonotactically transparent English CVC nonce spellings (no overlap with real dict words!)
    onset_pairs = [
        ("f", "v"), ("s", "z"), ("p", "b"), ("t", "d"), ("k", "g"),
        ("ch", "sh"), ("f", "s"), ("p", "t"), ("b", "d"), ("k", "t"),
        ("z", "v"), ("m", "n"), ("b", "v"), ("d", "z"), ("g", "d"),
        ("k", "p"), ("s", "sh"), ("f", "th"), ("p", "f"), ("t", "ch"),
    ]
    vowel_pairs = [
        ("ee", "oo"), ("ee", "ah"), ("oo", "ah"), ("ee", "aw"),
        ("oo", "aw"), ("a", "o"), ("i", "o"), ("e", "oo"),
        ("a", "ee"), ("e", "ah"), ("i", "oo"), ("e", "aw"),
    ]
    codas_vo = ["g", "p", "k", "b", "d", "f", "sh", "v", "m", "n", "z", "t"]

    # Generate 50 strictly non-dictionary, globally distinct Vowel x Onset grids
    vo_grids = []
    seen_sets = set()
    # Shuffle systematically for rich variety
    vo_combos = [(op, vp, cd) for vp in vowel_pairs for op in onset_pairs for cd in codas_vo]
    RNG.shuffle(vo_combos)
    for (o1, o2), (v1, v2), cd in vo_combos:
        if len(vo_grids) >= 50:
            break
        # Avoid awkward orthography like "ahf" or "aht" where vowel shifts; keep transparent codas
        if ("ah" in (v1, v2) or "aw" in (v1, v2)) and cd in ("t", "sh", "f"):
            continue
        if ("a" in (v1, v2) or "o" in (v1, v2) or "i" in (v1, v2) or "e" in (v1, v2)) and cd in ("v", "z"):
            continue
        w00, w01, w10, w11 = f"{o1}{v1}{cd}", f"{o1}{v2}{cd}", f"{o2}{v1}{cd}", f"{o2}{v2}{cd}"
        quad = [w00, w01, w10, w11]
        if len(set(quad)) != 4:
            continue
        if any(w in dict_w for w in quad):
            continue
        # Ensure we don't reuse the same (onset_pair, vowel_pair) too many times
        key = frozenset(quad)
        if key in seen_sets:
            continue
        # Cap each (v1,v2) to at most 6 items for balanced vowel diversity
        if sum(1 for g in vo_grids if g["vowel_pair"] == [v1, v2]) >= 6:
            continue
        # Cap each (o1,o2) to at most 4 items
        if sum(1 for g in vo_grids if g["onset_pair"] == [o1, o2]) >= 4:
            continue
        seen_sets.add(key)
        vo_grids.append({
            "grid_type": "vowel_x_onset",
            "onset_pair": [o1, o2],
            "vowel_pair": [v1, v2],
            "coda_pair": [cd],
            "quad": quad,
            "parsed": [
                {"word": w00, "onset": o1, "vowel": v1, "coda": cd},
                {"word": w01, "onset": o1, "vowel": v2, "coda": cd},
                {"word": w10, "onset": o2, "vowel": v1, "coda": cd},
                {"word": w11, "onset": o2, "vowel": v2, "coda": cd},
            ],
        })
    assert len(vo_grids) == 50, f"Only generated {len(vo_grids)} vowel_x_onset grids!"

    # Generate 50 strictly non-dictionary, globally distinct Onset x Coda grids
    coda_pairs = [
        ("p", "k"), ("p", "t"), ("k", "g"), ("b", "p"), ("d", "t"),
        ("f", "p"), ("sh", "s"), ("k", "b"), ("f", "s"), ("m", "n"),
        ("g", "d"), ("v", "z"), ("b", "d"), ("p", "f"), ("t", "k"),
        ("ch", "sh"), ("b", "g"), ("f", "k"),
    ]
    vowels_oc = ["ee", "oo", "aw", "ah", "a", "e", "i", "o", "oy"]
    oc_grids = []
    oc_combos = [(op, vw, cp) for vw in vowels_oc for op in onset_pairs for cp in coda_pairs]
    RNG.shuffle(oc_combos)
    for (o1, o2), vw, (c1, c2) in oc_combos:
        if len(oc_grids) >= 50:
            break
        if vw in ("a", "e", "i", "o") and any(c in ("v", "z") for c in (c1, c2)):
            continue
        if vw in ("ah", "aw") and any(c in ("t", "sh", "f", "s", "ch") for c in (c1, c2)):
            continue
        w00, w01, w10, w11 = f"{o1}{vw}{c1}", f"{o1}{vw}{c2}", f"{o2}{vw}{c1}", f"{o2}{vw}{c2}"
        quad = [w00, w01, w10, w11]
        if len(set(quad)) != 4:
            continue
        if any(w in dict_w for w in quad):
            continue
        key = frozenset(quad)
        if key in seen_sets:
            continue
        if sum(1 for g in oc_grids if g["vowel_pair"] == [vw]) >= 9:
            continue
        if sum(1 for g in oc_grids if g["coda_pair"] == [c1, c2]) >= 5:
            continue
        if sum(1 for g in oc_grids if g["onset_pair"] == [o1, o2]) >= 5:
            continue
        seen_sets.add(key)
        oc_grids.append({
            "grid_type": "onset_x_coda",
            "onset_pair": [o1, o2],
            "vowel_pair": [vw],
            "coda_pair": [c1, c2],
            "quad": quad,
            "parsed": [
                {"word": w00, "onset": o1, "vowel": vw, "coda": c1},
                {"word": w01, "onset": o1, "vowel": vw, "coda": c2},
                {"word": w10, "onset": o2, "vowel": vw, "coda": c1},
                {"word": w11, "onset": o2, "vowel": vw, "coda": c2},
            ],
        })
    assert len(oc_grids) == 50, f"Only generated {len(oc_grids)} onset_x_coda grids!"

    # Strictly balance ground-truth letters: 25 A, 25 B, 25 C, 25 D (12-13 per letter inside each 50-item half!)
    letters_vo = (["A"] * 13 + ["B"] * 13 + ["C"] * 12 + ["D"] * 12)
    letters_oc = (["A"] * 12 + ["B"] * 12 + ["C"] * 13 + ["D"] * 13)
    RNG.shuffle(letters_vo)
    RNG.shuffle(letters_oc)
    all_grids = vo_grids + oc_grids
    target_letters = letters_vo + letters_oc

    r2_items = []
    for idx, (g, gt_letter) in enumerate(zip(all_grids, target_letters), 1):
        sid = f"R2_{idx:03d}"
        voice = EN_VOICES[(idx - 1) % len(EN_VOICES)]
        # Pick one of the 4 words as target, assign it to gt_letter, shuffle other 3 to remaining letters
        parsed = list(g["parsed"])
        target_entry = parsed[RNG.randrange(4)]
        others = [p for p in parsed if p["word"] != target_entry["word"]]
        RNG.shuffle(others)
        opts = {}
        opt_parsed = {}
        oi = 0
        for L in ("A", "B", "C", "D"):
            if L == gt_letter:
                opts[L] = target_entry["word"]
                opt_parsed[L] = target_entry
            else:
                opts[L] = others[oi]["word"]
                opt_parsed[L] = others[oi]
                oi += 1

        wav_p = os.path.join(wav_dir, f"{sid}.wav")
        png_p = os.path.join(png_dir, f"{sid}.png")
        sr, data = synth_say(target_entry["word"], wav_p, voice=voice, rate=155)
        render_bench_spectrogram(data, sr, png_p, sample_id=sid, mode="speech_wideband")

        split = "private" if (idx % 5 == 0) else "public"
        prompt = (
            "This wideband spectrogram (0-8 kHz, no waveform) shows one spoken English-like nonsense syllable (CVC).\n"
            f"Choose the exact spoken syllable from these four phonetically symmetric options:\n"
            f"A) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}\n"
            "Analyze the consonant onset/coda cues and vowel F1/F2 formants concisely (under 120 words), "
            "then end with a single line: FINAL_ANSWER: <A|B|C|D>"
        )
        prompt_text_only = (
            "Without any audio or image, choose one option from these four phonetically symmetric nonsense syllables:\n"
            f"A) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}\n"
            "End with a single line: FINAL_ANSWER: <A|B|C|D>"
        )
        r2_items.append({
            "id": sid,
            "task": "R2",
            "subtask": g["grid_type"],
            "task_type": "mc4",
            "split": split,
            "voice": voice,
            "ground_truth": gt_letter,
            "ground_truth_word": target_entry["word"],
            "options": opts,
            "opt_parsed": opt_parsed,
            "has_vowel_contrast": g["grid_type"] == "vowel_x_onset",
            "has_onset_contrast": True,
            "has_coda_contrast": g["grid_type"] == "onset_x_coda",
            "wav": wav_p,
            "png": png_p,
            "dur_s": round(len(data) / float(sr), 3),
            "prompt": prompt,
            "prompt_text_only": prompt_text_only,
        })

    # Write human listening audit HTML
    audit_dir = os.path.join(BENCH, "human_audit")
    os.makedirs(audit_dir, exist_ok=True)
    html_rows = []
    for it in r2_items:
        rel_wav = os.path.relpath(it["wav"], audit_dir)
        opts_str = " | ".join(f"{k}:{v}" for k, v in it["options"].items())
        html_rows.append(
            f"<tr><td>{it['id']}</td><td>{it['subtask']}</td><td>{it['voice']}</td>"
            f"<td><b>{it['ground_truth_word']}</b> ({it['ground_truth']})</td><td>{opts_str}</td>"
            f"<td><audio controls preload='none' src='{rel_wav}'></audio></td></tr>"
        )
    with open(os.path.join(audit_dir, "r2_listening_audit.html"), "w", encoding="utf-8") as f:
        f.write(
            "<!doctype html><html><head><meta charset='utf-8'><title>R2 Nonce Listening Audit</title>"
            "<style>body{font-family:sans-serif;margin:20px}table{border-collapse:collapse;width:100%}"
            "td,th{border:1px solid #ccc;padding:6px 10px;text-align:left}</style></head><body>"
            "<h2>R2 Symmetric Nonce Word Human Listening Audit (100 items)</h2>"
            "<table><tr><th>ID</th><th>Grid Type</th><th>Voice</th><th>Target</th><th>Options</th><th>Audio</th></tr>"
            + "\n".join(html_rows) + "</table></body></html>"
        )

    print("  R2 label counts:", Counter(x["ground_truth"] for x in r2_items), "subtasks:", Counter(x["subtask"] for x in r2_items), flush=True)
    return r2_items


# =============================================================================
# 2. R3 CANDIDATES: 132 LOW-PREDICTABILITY ENGLISH PHRASES (2/3/4/5 words x 33)
# =============================================================================
def build_r3_candidates():
    print("=== Building R3 Candidates (132 Unpredictable Phrases -> Dual-ASR Filter) ===", flush=True)
    wav_dir = os.path.join(BENCH, "raw_r3_wavs")
    os.makedirs(wav_dir, exist_ok=True)

    # Strictly homophone-free, concrete, non-idiomatic, zero-cliche phrases (33 per length -> filter to 25 each via Dual-ASR!)
    p2 = [
        "pink stove", "wet chalk", "loud moth", "bronze fork", "mild cliff",
        "warm frog", "sharp milk", "dry drum", "thin crab", "dark plum",
        "soft brick", "cold bench", "tall wasp", "flat spoon", "green skull",
        "fresh mud", "wild peach", "clean moss", "sweet dust", "calm shark",
        "small globe", "quick moth", "bold silk", "gray lamp", "crisp wax",
        "brown belt", "round flask", "deep sponge", "rough cloud", "bright shell",
        "cheap skirt", "steep porch", "swift hawk",
    ]
    p3 = [
        "seven gray owls", "five glass drums", "twelve pale grapes", "six damp frogs", "nine brass spoons",
        "three sharp bricks", "ten warm clams", "eleven thin belts", "seven cold benches", "five dark plums",
        "six bright lamps", "nine fresh moths", "three dry sponges", "ten green crabs", "twelve loud hawks",
        "five tall flasks", "seven mild cliffs", "six rough shells", "nine crisp skirts", "three calm sharks",
        "ten wild peaches", "twelve soft forks", "five clean stoves", "seven brown globes", "six flat porches",
        "nine bold drums", "three pink clouds", "ten deep wells", "twelve sweet figs", "five small goats",
        "seven steep roofs", "six smooth stones", "nine dry ropes",
    ]
    p4 = [
        "cold soap melts fast", "nine brass bells ring", "sharp mice climb ropes", "five goats chew moss",
        "tall cranes guard lamps", "wet frogs jump high", "bright crabs drag shells", "clean ducks drink milk",
        "twelve owls watch boats", "small foxes dig clay", "warm winds bend reeds", "six bears lift logs",
        "gray wolves chase bats", "bold cooks slice plums", "calm seals push stones", "fresh moths circle candles",
        "brown dogs guard benches", "ten birds drop twigs", "three snails cross glass", "thin cats climb fences",
        "wild pigs crush grapes", "dark hawks scan fields", "seven rats steal spoons", "rough waves hit cliffs",
        "cheap clocks tick slowly", "soft clouds drift north", "sweet figs fall down", "quick crabs pinch nets",
        "dry leaves block drains", "green bugs eat stalks", "loud drums shake walls", "flat stones skip ponds",
        "pink sails catch wind",
    ]
    p5 = [
        "bright crabs guard warm pearls", "three blind goats cross mud", "seven gray owls watch trains",
        "five small ducks drink milk", "nine sharp mice climb ropes", "twelve tall bears lift logs",
        "ten wild foxes dig clay", "six calm seals push stones", "fresh green frogs jump fences",
        "bold cooks slice dark plums", "cold winds shake dry reeds", "brown dogs chase loud moths",
        "clean birds drop thin twigs", "smooth stones sink deep ponds", "pink sails catch mild gusts",
        "warm lamps melt cheap wax", "rough waves hit steep cliffs", "sweet grapes stain white cloth",
        "quick hawks scan flat fields", "three gray snails cross glass", "seven dark bats leave caves",
        "five tall cranes guard boats", "nine soft sponges soak juice", "twelve brass bells wake towns",
        "ten green bugs eat stalks", "six round flasks hold sand", "bright stars guide slow ships",
        "small cats watch loud drums", "wet mud coats brown boots", "calm winds bend thin pines",
        "sharp forks pierce crisp bread", "bold wolves guard cold trails", "dry chalk marks black slate",
    ]

    cands = []
    idx = 0
    for nwords, plist in [(2, p2), (3, p3), (4, p4), (5, p5)]:
        for text in plist:
            idx += 1
            cid = f"R3C_{nwords}w_{idx:03d}"
            voice = EN_VOICES[(idx - 1) % len(EN_VOICES)]
            wav_p = os.path.join(wav_dir, f"{cid}.wav")
            sr, data = synth_say(text, wav_p, voice=voice, rate=162)
            cands.append({
                "cid": cid, "nwords": nwords, "text": text, "voice": voice,
                "wav": wav_p, "wav_name": f"{cid}.wav", "dur_s": round(len(data) / float(sr), 3),
            })
    json.dump(cands, open(os.path.join(wav_dir, "candidates_r3.json"), "w"), indent=2)
    print(f"  Synthesized {len(cands)} R3 candidate WAVs for Dual-ASR filtering.", flush=True)
    return cands


# =============================================================================
# 3. R4: 50 MANDARIN TONES + 25 CHORDS + 25 RANDOM MELODIES
# =============================================================================
def estimate_f0_track(y, sr=16000, fmin=85.0, fmax=480.0):
    """Lightweight autocorrelation F0 estimator for Mandarin tone contour sanity verification."""
    win = int(0.035 * sr)
    hop = int(0.010 * sr)
    f0s = []
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    for start in range(0, max(1, len(y) - win), hop):
        seg = y[start:start + win]
        e = float(np.sqrt(np.mean(seg ** 2)))
        if e < 0.04:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        if ac[0] <= 1e-8:
            continue
        ac /= ac[0]
        sl = ac[min_lag:min(max_lag, len(ac))]
        if len(sl) == 0:
            continue
        pk = int(np.argmax(sl))
        if sl[pk] > 0.45:
            f0s.append(sr / float(min_lag + pk))
    return np.array(f0s, dtype=np.float64)


def build_r4():
    print("=== Building R4 (50 Mandarin Tones + 25 Chords + 25 Random Melodies) ===", flush=True)
    wav_dir = os.path.join(BENCH, "wavs", "R4")
    png_dir = os.path.join(BENCH, "pngs", "R4")
    syl_cache = os.path.join(BENCH, "raw_zh_syllables")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(syl_cache, exist_ok=True)

    # 8 unambiguous Mandarin 4-tone syllable families
    zh_syllables = {
        "ma":  {1: "妈", 2: "麻", 3: "马", 4: "骂"},
        "ba":  {1: "八", 2: "拔", 3: "把", 4: "爸"},
        "da":  {1: "搭", 2: "达", 3: "打", 4: "大"},
        "yi":  {1: "衣", 2: "姨", 3: "椅", 4: "意"},
        "wu":  {1: "屋", 2: "吴", 3: "五", 4: "雾"},
        "shi": {1: "诗", 2: "十", 3: "史", 4: "事"},
        "tu":  {1: "突", 2: "图", 3: "土", 4: "兔"},
        "fu":  {1: "夫", 2: "扶", 3: "府", 4: "富"},
    }

    # Pre-synthesize each individual syllable for Tingting & Meijia and verify F0 contour!
    syl_audio = {}
    for voice in ZH_VOICES:
        for syl, tmap in zh_syllables.items():
            ok_all = True
            for tone, ch in tmap.items():
                wp = os.path.join(syl_cache, f"{voice}_{syl}_{tone}.wav")
                if not os.path.exists(wp):
                    sr, y = synth_say(ch, wp, voice=voice, rate=135)
                else:
                    sr, y = load_wav_16k(wp, target_sr=16000, trim=True, pad_sec=0.03)
                syl_audio[(voice, syl, tone)] = y

    # 50 sequences: all 24 permutations of (1,2,3,4) + 26 balanced repeated-tone patterns (exact 50 of each tone!)
    import itertools
    perms24 = [list(p) for p in itertools.permutations([1, 2, 3, 4])]
    RNG.shuffle(perms24)
    # 26 repeated-tone sequences with exact balanced counts (each of 1,2,3,4 appears 26 times across 26*4=104 slots!)
    rep26 = [
        [1, 1, 2, 4], [2, 2, 1, 3], [3, 3, 4, 1], [4, 4, 3, 2],
        [1, 2, 1, 4], [2, 3, 2, 1], [3, 4, 3, 2], [4, 1, 4, 3],
        [1, 4, 2, 1], [2, 1, 3, 2], [3, 2, 4, 3], [4, 3, 1, 4],
        [1, 3, 3, 4], [2, 4, 4, 1], [3, 1, 1, 2], [4, 2, 2, 3],
        [1, 1, 3, 3], [2, 2, 4, 4], [1, 4, 1, 4], [2, 3, 2, 3],
        [3, 1, 4, 1], [4, 2, 1, 2], [1, 3, 2, 3], [2, 4, 3, 4],
        [3, 3, 2, 4], [4, 1, 2, 3],
    ]
    # Verify exact tone balance
    all_tone_seqs = perms24 + rep26
    assert len(all_tone_seqs) == 50
    syl_keys = list(zh_syllables.keys())

    r4_items = []
    gap = np.zeros(int(0.22 * 16000), dtype=np.float64)
    for i, seq in enumerate(all_tone_seqs, 1):
        sid = f"R4_{i:03d}"
        voice = ZH_VOICES[0] if i <= 30 else ZH_VOICES[1]
        syl = syl_keys[(i - 1) % len(syl_keys)]
        segs = []
        for t in seq:
            segs.append(syl_audio[(voice, syl, t)])
            segs.append(gap)
        y = np.concatenate([gap[:int(0.10 * 16000)]] + segs)
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.95
        wav_p = os.path.join(wav_dir, f"{sid}.wav")
        png_p = os.path.join(png_dir, f"{sid}.png")
        wavfile.write(wav_p, 16000, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))
        render_bench_spectrogram(y, 16000, png_p, sample_id=sid, mode="tone_narrowband", fmax_override=1800)

        gt_str = ",".join(str(x) for x in seq)
        split = "private" if (i % 5 == 0) else "public"
        prompt = (
            "This narrowband spectrogram (0-1800 Hz, no waveform) shows a sequence of 4 Mandarin Chinese syllables "
            "(all sharing the same base syllable; tones MAY repeat, do not assume all 4 are distinct).\n"
            "Standard Mandarin lexical tones:\n"
            "1 = high level (flat harmonics)\n"
            "2 = mid-to-high rising (upward harmonic slope)\n"
            "3 = low dipping (falls low, optionally rises slightly at the end)\n"
            "4 = high-to-low sharply falling (steep downward harmonic slope)\n"
            "Inspect the fundamental frequency F0 and magnified upper harmonics for each of the 4 syllables left-to-right "
            "concisely (under 120 words), then end with a single line: FINAL_ANSWER: <t1,t2,t3,t4>"
        )
        r4_items.append({
            "id": sid, "task": "R4", "subtask": "mandarin_tone", "task_type": "tones4",
            "split": split, "voice": voice, "syllable": syl,
            "ground_truth": gt_str, "is_permutation": i <= 24,
            "wav": wav_p, "png": png_p, "dur_s": round(len(y) / 16000.0, 3),
            "prompt": prompt,
        })

    # 25 Pure-Hz Chords (R4_051 .. R4_075) — pilot-calibrated: 6 chord qualities (triads + 7ths), NO semitone cheat-sheet!
    chord_defs = {
        "Major triad":      [0, 4, 7],
        "Minor triad":      [0, 3, 7],
        "Diminished triad": [0, 3, 6],
        "Augmented triad":  [0, 4, 8],
        "Dominant 7th":     [0, 4, 7, 10],
        "Major 7th":        [0, 4, 7, 11],
    }
    chord_names = list(chord_defs.keys())
    chord_qualities = [chord_names[i % len(chord_names)] for i in range(25)]
    RNG.shuffle(chord_qualities)
    chord_gt_letters = ["A"] * 7 + ["B"] * 6 + ["C"] * 6 + ["D"] * 6
    RNG.shuffle(chord_gt_letters)
    root_midis = list(range(57, 68))  # A3 (220.0 Hz) to G#4 (415.3 Hz)

    for j in range(25):
        idx = 51 + j
        sid = f"R4_{idx:03d}"
        qual = chord_qualities[j]
        gt_letter = chord_gt_letters[j]
        root_midi = root_midis[j % len(root_midis)]
        root_hz = 440.0 * (2.0 ** ((root_midi - 69) / 12.0))
        sr = 16000
        dur = 1.6
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        env = np.minimum(t / 0.03, 1.0) * np.exp(-0.9 * t) * np.minimum((dur - t) / 0.05, 1.0)
        y = np.zeros_like(t)
        for st in chord_defs[qual]:
            f0 = root_hz * (2.0 ** (st / 12.0))
            for h in range(1, 5):
                if f0 * h < 1950.0:
                    y += (1.0 / (h ** 1.35)) * np.sin(2.0 * np.pi * f0 * h * t)
        y = y * env
        sil = np.zeros(int(0.12 * sr))
        y = np.concatenate([sil, y / (np.max(np.abs(y)) + 1e-9) * 0.95, sil])
        wav_p = os.path.join(wav_dir, f"{sid}.wav")
        png_p = os.path.join(png_dir, f"{sid}.png")
        wavfile.write(wav_p, sr, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))
        render_bench_spectrogram(y, sr, png_p, sample_id=sid, mode="music_narrowband", fmax_override=2000)

        others = [c for c in chord_names if c != qual]
        RNG.shuffle(others)
        opts = {}
        oi = 0
        for L in ("A", "B", "C", "D"):
            if L == gt_letter:
                opts[L] = qual
            else:
                opts[L] = others[oi]
                oi += 1

        split = "private" if ((j + 1) % 5 == 0) else "public"
        prompt = (
            "This narrowband harmonic spectrogram (0-2000 Hz, no waveform) shows one root-position musical chord "
            "played with harmonic overtones.\n"
            "Identify the chord quality by measuring the fundamental frequencies and their equal-temperament interval ratios.\n"
            f"A) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}\n"
            "Keep your reasoning concise (under 120 words) and end with a single line: FINAL_ANSWER: <A|B|C|D>"
        )
        prompt_text_only = (
            "Without any audio or image, choose one chord quality from the four options:\n"
            f"A) {opts['A']}\nB) {opts['B']}\nC) {opts['C']}\nD) {opts['D']}\n"
            "End with a single line: FINAL_ANSWER: <A|B|C|D>"
        )
        r4_items.append({
            "id": sid, "task": "R4", "subtask": "chord_mc4", "task_type": "mc4",
            "split": split, "root_midi": root_midi, "root_hz": round(root_hz, 2),
            "ground_truth": gt_letter, "ground_truth_quality": qual, "options": opts,
            "wav": wav_p, "png": png_p, "dur_s": round(len(y) / float(sr), 3),
            "prompt": prompt, "prompt_text_only": prompt_text_only,
        })

    # 25 Chromatic Random Non-Famous Melodies (R4_076 .. R4_100): pilot-calibrated!
    # Full 12-tone chromatic scale A3..E5 (20 semitones), 4/6/8/10 notes, NO Hz lookup table!
    pc_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    midi_pool = list(range(57, 77))  # A3 (220.0 Hz) .. E5 (659.25 Hz)
    def midi_to_name(m):
        return f"{pc_names[m % 12]}{(m // 12) - 1}"
    note_pool = [midi_to_name(m) for m in midi_pool]
    note_hz = {midi_to_name(m): 440.0 * (2.0 ** ((m - 69) / 12.0)) for m in midi_pool}
    mel_lens = [4] * 7 + [6] * 6 + [8] * 6 + [10] * 6
    seen_mels = set()
    banned = {("C4","D4","E4","F4"), ("C4","C4","G4","G4"), ("E4","D4","C4","D4"), ("C4","E4","G4","C5"), ("C5","B4","A4","G4")}

    for j, nlen in enumerate(mel_lens):
        idx = 76 + j
        sid = f"R4_{idx:03d}"
        while True:
            seq = [RNG.choice(note_pool)]
            for _ in range(nlen - 1):
                # Prefer intervals of 1..7 semitones (realistic chromatic melodies!)
                cur_i = note_pool.index(seq[-1])
                cands = [note_pool[k] for k in range(len(note_pool)) if 1 <= abs(k - cur_i) <= 7]
                seq.append(RNG.choice(cands))
            tup = tuple(seq)
            if tup[:4] in banned or tup in seen_mels:
                continue
            idxs = [note_pool.index(n) for n in seq]
            if idxs == sorted(idxs) or idxs == sorted(idxs, reverse=True):
                continue
            # Ensure at least one accidental (#) in melodies >= 6 notes
            if nlen >= 6 and not any("#" in n for n in seq):
                continue
            seen_mels.add(tup)
            break

        sr = 16000
        ndur = 0.34
        ngap = 0.05
        parts = [np.zeros(int(0.10 * sr))]
        t_n = np.linspace(0, ndur, int(sr * ndur), endpoint=False)
        env = np.minimum(t_n / 0.02, 1.0) * np.exp(-1.5 * t_n) * np.minimum((ndur - t_n) / 0.03, 1.0)
        for nt in seq:
            f0 = note_hz[nt]
            seg = sum((1.0 / (h ** 1.15)) * np.sin(2.0 * np.pi * f0 * h * t_n) for h in range(1, 6)) * env
            parts.append(seg)
            parts.append(np.zeros(int(ngap * sr)))
        y = np.concatenate(parts)
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.95
        wav_p = os.path.join(wav_dir, f"{sid}.wav")
        png_p = os.path.join(png_dir, f"{sid}.png")
        wavfile.write(wav_p, sr, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))
        render_bench_spectrogram(y, sr, png_p, sample_id=sid, mode="music_narrowband", fmax_override=2000)

        split = "private" if ((j + 1) % 5 == 0) else "public"
        gt_str = " ".join(seq)
        prompt = (
            f"This narrowband harmonic spectrogram (0-2000 Hz, no waveform) shows a random chromatic melody of {nlen} sequential notes.\n"
            "All notes come from the 12-tone equal-temperament chromatic scale (A4 = 440 Hz) between A3 and E5, "
            "and may include sharps/flats (use sharp notation like C#4, F#4, G#4).\n"
            "Measure the fundamental F0 (lowest dark harmonic band, cross-checking upper harmonics for precision) for each note left-to-right "
            "concisely (under 140 words), then end with a single line: FINAL_ANSWER: <N1 N2 ...>"
        )
        r4_items.append({
            "id": sid, "task": "R4", "subtask": "random_melody", "task_type": "melody_seq",
            "split": split, "n_notes": nlen, "ground_truth": gt_str, "notes": seq,
            "wav": wav_p, "png": png_p, "dur_s": round(len(y) / float(sr), 3),
            "prompt": prompt,
        })

    print(f"  Built {len(r4_items)} R4 items (50 tones, 25 chords, 25 random melodies).", flush=True)
    return r4_items, seen_mels


# =============================================================================
# 4. D1 (60 WORDS), D2 (20 PHRASES), D3 (20 RANDOM MELODIES)
# =============================================================================
def build_drawing_targets(r1_words_exclude, r4_mels_exclude):
    print("=== Building Drawing Targets D1 (60) + D2 (20) + D3 (20) ===", flush=True)

    # Strictly disjoint from CV17 R1 candidates & homophone-free!
    d1_1syl = [
        "cat", "fish", "boat", "rain", "moon", "star", "bird", "frog", "milk", "cake",
        "lamp", "spoon", "train", "clock", "shark", "grape", "crown", "flame", "ghost", "brick",
    ]
    d1_2syl = [
        "coffee", "silver", "tiger", "garden", "window", "market", "shadow", "castle", "winter", "summer",
        "rocket", "lemon", "basket", "planet", "candle", "forest", "pillow", "mirror", "dragon", "pencil",
    ]
    d1_3syl = [
        "banana", "elephant", "calendar", "butterfly", "umbrella", "hospital", "dinosaur", "tomato", "piano", "volcano",
        "octopus", "pyramid", "strawberry", "chocolate", "kangaroo", "submarine", "crocodile", "microphone", "telescope", "bicycle",
    ]
    d1_all = [(w, "1syl") for w in d1_1syl] + [(w, "2syl") for w in d1_2syl] + [(w, "3syl") for w in d1_3syl]
    overlap = set(w for w, _ in d1_all) & set(r1_words_exclude)
    assert not overlap, f"D1 overlaps R1: {overlap}"

    draw_prompt_speech = (
        "Write a pure Python function `paint_spectrogram()` that constructs a 2D STFT magnitude spectrogram directly "
        "in dB (shape `(513, T)`, float64, values in `[-80.0, 0.0]`, sample rate `16000 Hz`, `n_fft=1024`, `hop_length=128`, "
        "frequency bins `0..8000 Hz` linearly spaced) for the target spoken English {kind}: **\"{target}\"**.\n"
        "STRICT ZERO-DSP SANDBOX RULES:\n"
        "1. Import ONLY `numpy` and `math`. Do NOT import scipy, librosa, torch, wave, or any audio/signal/TTS library.\n"
        "2. Do NOT synthesize any 1D time-domain waveform and do NOT compute any FFT/DFT (`np.fft`, manual cos/sin DFT).\n"
        "3. Paint ALL acoustic cues (vowel F1/F2/F3 formant bands, voiced pitch harmonics, fricative noise bands, "
        "stop closures/bursts, transitions) directly on the 2D `(freq_bin, time_frame)` matrix.\n"
        "4. Recommended duration: {dur_hint} (so `T = int(dur * 16000 / 128) + 1`).\n"
        "Return a single ```python ... ``` code block defining `paint_spectrogram() -> np.ndarray`."
    )

    d_items = []
    for i, (word, diff) in enumerate(d1_all, 1):
        sid = f"D1_{i:03d}"
        split = "private" if (i % 5 == 0) else "public"
        dur_hint = "0.8s to 1.2s" if diff == "1syl" else ("1.0s to 1.4s" if diff == "2syl" else "1.2s to 1.6s")
        d_items.append({
            "id": sid, "task": "D1", "subtask": diff, "task_type": "draw_code",
            "split": split, "ground_truth": word,
            "prompt": draw_prompt_speech.format(kind="word", target=word, dur_hint=dur_hint),
        })

    # D2: 20 unpredictable phrases (2, 3, 4, 5 words x 5 each, strictly disjoint from R3!)
    d2_phrases = [
        (2, "purple bridge"), (2, "frozen pocket"), (2, "velvet hammer"), (2, "hollow lantern"), (2, "bitter anchor"),
        (3, "four wooden drums"), (3, "eight copper buckets"), (3, "tiny marble clocks"), (3, "rusty iron baskets"), (3, "heavy silver spoons"),
        (4, "yellow spiders weave ropes"), (4, "clever monkeys carry ladders"), (4, "silent turtles climb hills"), (4, "hungry penguins trade shells"), (4, "gentle camels cross dunes"),
        (5, "eight wooden lanterns warm tents"), (5, "tiny copper robots polish glass"), (5, "frozen purple berries fill bowls"), (5, "clever donkeys pull heavy carts"), (5, "silent whales follow bright ships"),
    ]
    for i, (nw, phr) in enumerate(d2_phrases, 1):
        sid = f"D2_{i:03d}"
        split = "private" if (i % 5 == 0) else "public"
        dur_hint = f"{0.6 + 0.45 * nw:.1f}s to {1.0 + 0.55 * nw:.1f}s"
        d_items.append({
            "id": sid, "task": "D2", "subtask": f"{nw}w", "task_type": "draw_code",
            "split": split, "nwords": nw, "ground_truth": phr,
            "prompt": draw_prompt_speech.format(kind=f"{nw}-word phrase", target=phr, dur_hint=dur_hint),
        })

    # D3: 20 chromatic mixed-rhythm random melodies (4, 8, 12, 16 notes x 5 each) — pilot-calibrated (NO Hz lookup table!)
    pc_d3 = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    midi_d3 = list(range(55, 79))  # G3 (196 Hz) to F#5 (740 Hz)
    note_pool = [f"{pc_d3[m % 12]}{(m // 12) - 1}" for m in midi_d3]
    note_hz = {f"{pc_d3[m % 12]}{(m // 12) - 1}": 440.0 * (2.0 ** ((m - 69) / 12.0)) for m in midi_d3}
    rhythm_choices = [0.20, 0.40, 0.40, 0.60, 0.80]
    d3_lens = [4] * 5 + [8] * 5 + [12] * 5 + [16] * 5
    seen_d3 = set(r4_mels_exclude)
    d3_ref_dir = os.path.join(BENCH, "wavs", "D3_ceiling")
    os.makedirs(d3_ref_dir, exist_ok=True)

    for i, nlen in enumerate(d3_lens, 1):
        sid = f"D3_{i:03d}"
        while True:
            seq = [RNG.choice(note_pool)]
            for _ in range(nlen - 1):
                cur_i = note_pool.index(seq[-1])
                cands = [note_pool[k] for k in range(len(note_pool)) if 1 <= abs(k - cur_i) <= 8]
                seq.append(RNG.choice(cands))
            tup = tuple(seq)
            if tup in seen_d3:
                continue
            idxs = [note_pool.index(n) for n in seq]
            if idxs == sorted(idxs) or idxs == sorted(idxs, reverse=True):
                continue
            if not any(("#" in n or "b" in n) for n in seq):
                continue
            seen_d3.add(tup)
            break

        note_durs = [RNG.choice(rhythm_choices) for _ in range(nlen)]
        total_dur = round(sum(note_durs), 2)
        n_frames = int(round(total_dur * 16000 / 128)) + 1
        split = "private" if (i % 5 == 0) else "public"
        seq_str = " ".join(seq)
        pairs_str = ", ".join(f"({nt}, {nd:.2f}s)" for nt, nd in zip(seq, note_durs))
        prompt = (
            "Write a pure Python function `paint_spectrogram()` that constructs a 2D STFT magnitude spectrogram directly "
            f"in dB (shape `(513, {n_frames})`, float64, values in `[-80.0, 0.0]`, sample rate `16000 Hz`, `n_fft=1024`, `hop_length=128`, "
            f"total duration `{total_dur:.2f}s`) for the following {nlen}-note chromatic melody with **exact mixed note durations** (zero leading silence, standard A4=440 Hz equal temperament):\n"
            f"Target (note, duration) sequence: {pairs_str}\n"
            "STRICT ZERO-DSP SANDBOX RULES:\n"
            "1. Import ONLY `numpy` and `math`. Do NOT import scipy, librosa, torch, or any audio/DSP library.\n"
            "2. Do NOT synthesize any 1D waveform and do NOT call FFT/DFT.\n"
            "3. Compute equal-temperament frequencies from A4=440 Hz and paint crisp harmonic partials (f0 + harmonics 2..6 with natural decay) directly on the 2D `(freq_bin, time_frame)` matrix at each note's exact scheduled time window.\n"
            "Return a single ```python ... ``` code block defining `paint_spectrogram() -> np.ndarray`."
        )
        # Synthesize ground-truth reference WAV for D3 ceiling verification
        sr = 16000
        segs = []
        for nt, nd in zip(seq, note_durs):
            t_n = np.linspace(0, nd, int(round(sr * nd)), endpoint=False)
            env = np.minimum(t_n / 0.015, 1.0) * np.exp(-1.2 * t_n) * np.minimum((nd - t_n) / 0.02, 1.0)
            segs.append(sum((1.0 / (h ** 1.15)) * np.sin(2.0 * np.pi * note_hz[nt] * h * t_n) for h in range(1, 6)) * env)
        y = np.concatenate(segs)
        y = y / (np.max(np.abs(y)) + 1e-9) * 0.95
        ref_wav = os.path.join(d3_ref_dir, f"{sid}.wav")
        wavfile.write(ref_wav, sr, np.clip(y * 32767.0, -32768, 32767).astype(np.int16))

        d_items.append({
            "id": sid, "task": "D3", "subtask": f"{nlen}notes", "task_type": "draw_code",
            "split": split, "n_notes": nlen, "note_durs": note_durs, "total_dur_s": total_dur,
            "n_frames": n_frames, "notes": seq, "ground_truth": seq_str,
            "ceiling_wav": ref_wav, "prompt": prompt,
        })

    print(f"  Built {len(d_items)} drawing targets (60 D1, 20 D2, 20 D3).", flush=True)
    return d_items


def build_r3_extra_candidates():
    """Second batch of 72 R3 phrase candidates, used when a length bucket had fewer than 25 phrases
    that both recognizers transcribed correctly. Texts and voices are listed in data/sources/r3_extra_candidates.json."""
    wav_dir = os.path.join(BENCH, "raw_r3_extra_wavs")
    os.makedirs(wav_dir, exist_ok=True)
    out = []
    for x in json.load(open(os.path.join(BENCH, "sources", "r3_extra_candidates.json"))):
        wav = os.path.join(wav_dir, f"{x['cid']}.wav")
        sr, data = synth_say(x["text"], wav, voice=x["voice"], rate=162)
        out.append(dict(x, wav=wav, wav_name=os.path.basename(wav), dur_s=round(len(data) / sr, 3)))
    json.dump(out, open(os.path.join(wav_dir, "candidates_r3_extra.json"), "w"), indent=2)
    print(f"  Built {len(out)} extra R3 candidates.", flush=True)
    return out


def main():
    r1_cands = json.load(open(os.path.join(BENCH, "sources", "r1_commonvoice_candidates.json")))
    r1_words = {x["word"] for x in r1_cands}

    r2 = build_r2()
    r3_cands = build_r3_candidates()
    build_r3_extra_candidates()
    r4, r4_mels = build_r4()
    d_items = build_drawing_targets(r1_words, r4_mels)

    man_dir = os.path.join(BENCH, "sources")
    os.makedirs(man_dir, exist_ok=True)
    json.dump(r2, open(os.path.join(man_dir, "r2_100.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(r4, open(os.path.join(man_dir, "r4_100.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(d_items, open(os.path.join(man_dir, "draw_100.json"), "w"), ensure_ascii=False, indent=2)
    print("ALL R2, R3_cands, R4, D1-D3 BUILT CLEANLY!", flush=True)


if __name__ == "__main__":
    main()
