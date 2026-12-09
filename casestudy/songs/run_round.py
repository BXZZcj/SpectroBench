"""Run execution, Griffin-Lim inversion, Non-LLM Audio Critic (on a remote CPU machine),
and Cross-Family VLM Critic (Claude Opus 5.5) for a given list of Exp 6 tracks.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("SPECTROBENCH_WORKDIR", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import (
    CODE_DIR, DIAG_DIR, SONGS, execute_and_invert,
    run_non_llm_critic_batch, run_vlm_critic_single,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", required=True, help="List of song_id:uid pairs")
    ap.add_argument("--run-vlm", nargs="*", default=[], help="Subset of uids to run Claude VLM Critic on")
    args = ap.parse_args()

    items = []
    for spec in args.tracks:
        song_id, uid = spec.split(":")
        code_p = os.path.join(CODE_DIR, f"{uid}.py")
        print(f"[Invert] Executing & Griffin-Lim inverting {uid}...", flush=True)
        info = execute_and_invert(code_p, uid)
        info["song_id"] = song_id
        items.append(info)
        print(f"  -> OK ({info['code_lines']} lines) wav={info['wav_path']}", flush=True)

    # Run Non-LLM Audio Critic (on a remote CPU machine) & VLM Critic (Claude CLI) IN PARALLEL!
    vlm_targets = [it for it in items if it["uid"] in set(args.run_vlm)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_nonllm = ex.submit(run_non_llm_critic_batch, items)
        f_vlms = {ex.submit(run_vlm_critic_single, it["uid"], it["song_id"], it["png_path"]): it["uid"] for it in vlm_targets}
        nonllm_res = f_nonllm.result()
        vlm_res = {}
        for fut, uid in f_vlms.items():
            vlm_res[uid] = fut.result()

    print("\n================ NON-LLM AUDIO CRITIC SUMMARY ================", flush=True)
    for it in items:
        uid = it["uid"]
        r = nonllm_res[uid]
        print(f"[{uid}] Comp={r['composite_score_100']:5.1f} | Recall={100*r['word_recall']:4.0f}% CharSim={100*r['char_sim']:4.0f}% WER={100*r['wer']:4.0f}% | "
              f"Whisper='{r['whisper_text']}' | Key={r['detected_key']} (r={r['detected_key_r']}, tgt_r={r['target_key_r']}, margin={r['top2_key_margin']}) | "
              f"BPM={r['est_bpm']}/{r['target_bpm']} | PitchMAE={r['vocal_pitch_mae_cents']}c r={r['vocal_melody_corr_r']} | Pocket={r['vocal_pocket_contrast_db']:+.1f}dB", flush=True)

    if vlm_res:
        print("\n================ CROSS-FAMILY VLM CRITIC SUMMARY ================", flush=True)
        for uid, vr in vlm_res.items():
            print(f"[{uid}] Claude VLM Scores: {vr['scores']}", flush=True)


if __name__ == "__main__":
    main()
