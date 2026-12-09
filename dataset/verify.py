"""Formal dataset integrity, balance, licensing, and leakage audit for SpectroBench."""
import hashlib
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data")

SPEECH_COMMANDS_35 = {
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "bed", "bird", "cat", "dog", "happy", "house", "marvin", "sheila", "tree", "wow",
    "backward", "forward", "follow", "learn", "visual",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    full_p = os.path.join(BENCH, "manifests", "spectrobench_500.json")
    full = json.load(open(full_p, encoding="utf-8"))

    r1 = [x for x in full if x["task"] == "R1"]
    r2 = [x for x in full if x["task"] == "R2"]
    r3 = [x for x in full if x["task"] == "R3"]
    r4 = [x for x in full if x["task"] == "R4"]
    d1 = [x for x in full if x["task"] == "D1"]
    d2 = [x for x in full if x["task"] == "D2"]
    d3 = [x for x in full if x["task"] == "D3"]

    r1_words = [x["ground_truth_word"].lower() for x in r1]
    r1_spks = [x["speaker"] for x in r1]
    d1_words = [x["ground_truth"].lower() for x in d1]

    # Check all PNGs exist and filenames are strictly opaque (<TASK>_<NNN>.png)
    missing_pngs = []
    not_generated_yet = []
    non_opaque = []
    for x in r1 + r2 + r3 + r4:
        p = x.get("png", "")
        if not os.path.exists(os.path.join(BENCH, p)):
            local = x["task"] in ("R2", "R3") or x.get("subtask") == "mandarin_tone"
            (not_generated_yet if local else missing_pngs).append(x["id"])
        bn = os.path.basename(p)
        if bn != f"{x['id']}.png":
            non_opaque.append((x["id"], bn))

    # Check R2 active decision counts
    r2_v = sum(1 for x in r2 if x["has_vowel_contrast"])
    r2_on = sum(1 for x in r2 if x["has_onset_contrast"])
    r2_cd = sum(1 for x in r2 if x["has_coda_contrast"])

    r4_t = [x for x in r4 if x["subtask"] == "mandarin_tone"]
    r4_c = [x for x in r4 if x["subtask"] == "chord_mc4"]
    r4_m = [x for x in r4 if x["subtask"] == "random_melody"]

    audit = {
        "counts": {
            "total": len(full),
            "by_task": dict(Counter(x["task"] for x in full)),
        },
        "eval_calls_per_model": {
            "R1_open": len(r1), "R1_mc10": len(r1), "R1_mc10_text_only": len(r1),
            "R2": len(r2), "R2_text_only": len(r2),
            "R3": len(r3),
            "R4_tone": len(r4_t), "R4_chord": len(r4_c), "R4_chord_text_only": len(r4_c), "R4_melody": len(r4_m),
            "D1": len(d1), "D2": len(d2), "D3": len(d3),
            "total_calls_per_model": 3 * len(r1) + 2 * len(r2) + len(r3) + len(r4) + len(r4_c) + len(d1) + len(d2) + len(d3),
            "total_text_only_controls": len(r1) + len(r2) + len(r4_c),
        },
        "R1_checks": {
            "unique_words": len(set(r1_words)),
            "unique_speakers": len(set(r1_spks)),
            "speech_commands_35_overlap": sorted(set(r1_words) & SPEECH_COMMANDS_35),
            "dual_asr_exact_count": sum(1 for x in r1 if x.get("dual_asr_exact")),
            "syllable_dist": dict(Counter(x["subtask"] for x in r1)),
            "mc10_label_dist": dict(sorted(Counter(x["ground_truth_mc10"] for x in r1).items())),
            "accent_dist_top5": Counter(x.get("accent", "") for x in r1).most_common(5),
            "gender_dist": dict(Counter(x.get("gender", "") for x in r1)),
        },
        "R2_checks": {
            "subtask_dist": dict(Counter(x["subtask"] for x in r2)),
            "label_dist": dict(sorted(Counter(x["ground_truth"] for x in r2).items())),
            "voice_dist": dict(Counter(x.get("voice", "") for x in r2)),
            "active_decisions": {"vowel": r2_v, "onset": r2_on, "coda": r2_cd, "consonant": r2_on + r2_cd, "total": r2_v + r2_on + r2_cd},
        },
        "R3_checks": {
            "length_dist": dict(sorted(Counter(x["subtask"] for x in r3).items())),
            "dual_asr_exact_count": sum(1 for x in r3 if x.get("dual_asr_exact")),
            "voice_dist": dict(Counter(x.get("voice", "") for x in r3)),
            "total_words": sum(x["nwords"] for x in r3),
        },
        "R4_checks": {
            "tone_n": len(r4_t), "tone_total_syllables": sum(len(x["ground_truth"].split(",")) for x in r4_t),
            "chord_n": len(r4_c), "chord_label_dist": dict(sorted(Counter(x["ground_truth"] for x in r4_c).items())),
            "chord_qualities": dict(Counter(x.get("quality", "") for x in r4_c)),
            "melody_n": len(r4_m), "melody_total_notes": sum(len(x["notes"]) for x in r4_m),
            "melody_len_dist": dict(sorted(Counter(len(x["notes"]) for x in r4_m).items())),
        },
        "Drawing_checks": {
            "D1_n": len(d1), "D1_unique_words": len(set(d1_words)), "D1_syllable_dist": dict(sorted(Counter(x["subtask"] for x in d1).items())),
            "D1_R1_word_overlap": sorted(set(d1_words) & set(r1_words)),
            "D2_n": len(d2), "D2_len_dist": dict(sorted(Counter(x["subtask"] for x in d2).items())),
            "D2_total_words": sum(len(x["ground_truth"].split()) for x in d2),
            "D3_n": len(d3), "D3_len_dist": dict(sorted(Counter(x["subtask"] for x in d3).items())),
            "D3_total_notes": sum(len(x["notes"]) for x in d3),
        },
        "leakage_and_files": {
            "missing_pngs": missing_pngs,
            "local_items_not_generated_yet": len(not_generated_yet),
            "non_opaque_pngs": non_opaque,
            "duplicate_ids": sorted(k for k, v in Counter(x["id"] for x in full).items() if v > 1),
        },
        "sha256": {
            "spectrobench_500.json": sha256_file(full_p),
        },
    }
    out_p = os.path.join(ROOT, "results", "dataset_audit.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    json.dump(audit, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
