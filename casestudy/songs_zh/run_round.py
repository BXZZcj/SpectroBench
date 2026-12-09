"""Run execution, Griffin-Lim inversion, and Non-LLM Mandarin Audio Critic (a remote CPU machine)
for a given list of Exp 6-ZH Chinese vocal song tracks.
"""
import argparse
import os
import sys

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import CODE_DIR, execute_and_invert, run_non_llm_zh_critic_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", required=True, help="List of song_id:uid pairs")
    args = ap.parse_args()

    items = []
    for spec in args.tracks:
        song_id, uid = spec.split(":")
        code_p = os.path.join(CODE_DIR, f"{uid}.py")
        print(f"[Invert] Executing & 96-iter Griffin-Lim inverting {uid}...", flush=True)
        info = execute_and_invert(code_p, uid)
        info["song_id"] = song_id
        items.append(info)
        print(f"  -> OK ({info['code_lines']} lines) wav={info['wav_path']}", flush=True)

    nonllm_res = run_non_llm_zh_critic_batch(items)

    print("\n================ NON-LLM MANDARIN AUDIO CRITIC SUMMARY ================", flush=True)
    for it in items:
        uid = it["uid"]
        r = nonllm_res[uid]
        print(
            f"[{uid}] Comp={r['composite_score_100']:5.1f} | Recall={100*r['char_recall']:4.0f}% "
            f"CharSim={100*r['char_sim']:4.0f}% CER={100*r['cer']:4.0f}% | "
            f"Whisper='{r['whisper_text']}' (Missed={r['missed_chars']}) | "
            f"Key={r['detected_key']} (r={r['detected_key_r']}, tgt_r={r['target_key_r']}, margin={r['top2_key_margin']}) | "
            f"BPM={r['est_bpm']}/{r['target_bpm']} | PitchMAE={r['vocal_pitch_mae_cents']}c r={r['vocal_melody_corr_r']} | "
            f"Pocket={r['vocal_pocket_contrast_db']:+.1f}dB",
            flush=True,
        )
        print(f"  Phrase Whispers: {r['phrase_whispers']}", flush=True)
        print(f"  Feedback:\n{r['non_llm_feedback']}\n", flush=True)


if __name__ == "__main__":
    main()
